"""What GitHub's failed answers mean to pull-request delivery, over HTTP.

A write is sent once, and any failed answer to it is ambiguous: delivery then reads GitHub's
state instead of writing again. A failed read keeps a code of its own and is never ambiguous.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
from tests.core.test_github_delivery import FakeTransport, _connector, _request

from cayu.delivery.github import (
    GitHubDeliveryState,
    GitHubOperation,
    GitHubProviderError,
    GitHubRestTransport,
    approve_github_delivery,
)

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


def rest_transport(handler: Handler) -> GitHubRestTransport:
    return GitHubRestTransport(httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def _pull(request, **changes: Any) -> dict[str, Any]:
    return {
        "number": 7,
        "node_id": "node-7",
        "html_url": "https://github.example/pr/7",
        "state": "open",
        "draft": True,
        "base": {"ref": "main", "sha": "1" * 40, "repo": {"full_name": "cayu/runtime"}},
        "head": {"ref": "cayu/change", "sha": "2" * 40, "repo": {"full_name": "cayu/runtime"}},
        "title": request.metadata.title,
        "body": request.metadata.body,
        "labels": [],
        **changes,
    }


WRITES = {
    "create": lambda rest, config, request: rest.create_pull_request(config, request),
    "update": lambda rest, config, request: rest.update_pull_request(config, request, 7),
    "labels": lambda rest, config, request: rest.set_labels(config, 7, ("bug",), request.limits),
    "reviewers": lambda rest, config, request: rest.request_reviewers(
        config, 7, ("reviewer",), (), request.limits
    ),
    "ready": lambda rest, config, request: rest.mark_ready(config, 7, request.limits),
}
READS = {
    "find": lambda rest, config, request: rest.find_pull_requests(
        config,
        base_ref=request.repository.base_ref,
        head_ref=request.repository.head_ref,
        limits=request.limits,
    ),
    "get": lambda rest, config, request: rest.get_pull_request(config, 7, request.limits),
    "checks": lambda rest, config, request: rest.observe_checks(config, "2" * 40, request.limits),
    "reviews": lambda rest, config, request: rest.observe_reviews(config, 7, request.limits),
}


def _answer(status: int, **kwargs: Any) -> Callable[[], httpx.Response]:
    return lambda: httpx.Response(status, **({"json": {"message": "no"}} | kwargs))


def _lost(error: type[httpx.TransportError]) -> Callable[[], httpx.Response]:
    def lose() -> httpx.Response:
        raise error("lost")

    return lose


#: Each failure: how GitHub (or the network) gives it, delivery's code, whether it is retryable.
FAILURES = {
    "unauthorized": (_answer(401), "permission_denied", False),
    "forbidden": (_answer(403), "permission_denied", False),
    "primary-limit": (
        _answer(403, headers={"x-ratelimit-remaining": "0"}),
        "rate_limited",
        True,
    ),
    "secondary-limit": (_answer(403, headers={"retry-after": "5"}), "rate_limited", True),
    "not-found": (_answer(404), "not_found", False),
    "conflict": (_answer(409), "provider_rejected", False),
    "invalid": (_answer(422), "provider_rejected", False),
    "too-many": (_answer(429), "rate_limited", True),
    "redirect": (
        _answer(307, headers={"location": "https://elsewhere.example/"}),
        "provider_redirect_forbidden",
        False,
    ),
    "unavailable": (_answer(502), "provider_unavailable", True),
    "bad-json": (
        lambda: httpx.Response(200, content=b'{"number": 7'),
        "malformed_provider_json",
        False,
    ),
    "too-large": (
        lambda: httpx.Response(200, content=b"[" + b" " * (1024 * 1024) + b"]"),
        "provider_response_truncated",
        False,
    ),
    "timeout": (_lost(httpx.ReadTimeout), "provider_timeout", True),
    "cut-off": (_lost(httpx.ReadError), "provider_transport_failure", True),
}


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize("write", WRITES)
def test_a_failed_write_is_sent_once_and_ambiguous(tmp_path, write, failure):
    answer, code, retryable = FAILURES[failure]
    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))
    writes = []

    async def handler(call: httpx.Request) -> httpx.Response:
        if call.method == "GET":
            return httpx.Response(200, json=_pull(request))
        writes.append(call.method)
        return answer()

    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(WRITES[write](rest_transport(handler), config, request))

    assert (caught.value.code, caught.value.retryable) == (code, retryable)
    assert caught.value.ambiguous is True
    assert len(writes) == 1


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize("read", READS)
def test_a_failed_read_keeps_its_code_and_is_not_ambiguous(tmp_path, read, failure):
    answer, code, retryable = FAILURES[failure]
    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))
    reads = []

    async def handler(call: httpx.Request) -> httpx.Response:
        reads.append(call.method)
        return answer()

    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(READS[read](rest_transport(handler), config, request))

    assert (caught.value.code, caught.value.retryable) == (code, retryable)
    assert caught.value.ambiguous is False
    assert reads == ["GET"]


def test_a_missing_ref_is_absent_and_any_other_failure_is_not(tmp_path):
    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))

    def observe(answer: Callable[[], httpx.Response]) -> Any:
        async def handler(call: httpx.Request) -> httpx.Response:
            return answer()

        rest = rest_transport(handler)
        return asyncio.run(rest.observe_ref(config, "refs/heads/main", request.limits))

    assert observe(_answer(404)) is None
    for failure in FAILURES.keys() - {"not-found"}:
        answer, code, _ = FAILURES[failure]
        with pytest.raises(GitHubProviderError) as caught:
            observe(answer)
        assert (caught.value.code, caught.value.ambiguous) == (code, False)


@pytest.mark.parametrize("write", ["create", "update"])
@pytest.mark.parametrize(
    "changes",
    [{"node_id": None}, {"head": {"ref": "cayu/change", "sha": "2" * 40, "repo": None}}],
)
def test_an_accepted_write_whose_answer_is_unusable_is_ambiguous(tmp_path, write, changes):
    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))

    async def handler(call: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_pull(request, **changes))

    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(WRITES[write](rest_transport(handler), config, request))
    assert caught.value.ambiguous is True


def test_a_refused_mark_ready_mutation_is_ambiguous(tmp_path):
    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))

    async def handler(call: httpx.Request) -> httpx.Response:
        if call.method == "GET":
            return httpx.Response(200, json=_pull(request))
        return httpx.Response(200, json={"data": None, "errors": [{"message": "no"}]})

    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(WRITES["ready"](rest_transport(handler), config, request))
    assert (caught.value.code, caught.value.ambiguous) == ("mark_ready_rejected", True)


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize("landed", [True, False])
def test_a_failed_create_is_looked_up_and_never_sent_again(tmp_path, failure, landed):
    answer, _, _ = FAILURES[failure]
    request = _request()
    creates = []

    async def handler(call: httpx.Request) -> httpx.Response:
        path = call.url.path
        if "/git/ref/" in path:
            sha = "1" * 40 if path.endswith("/main") else "2" * 40
            return httpx.Response(200, json={"object": {"sha": sha}})
        if call.method == "POST":
            assert json.loads(call.content)["head"] == "cayu/change"
            creates.append(path)
            return answer()
        assert path == "/repos/cayu/runtime/pulls"
        return httpx.Response(200, json=[_pull(request)] if landed and creates else [])

    async def scenario():
        connector, _ = _connector(tmp_path, request, rest_transport(handler))
        approval = approve_github_delivery(request, approval_id="approval")
        first = await connector.run(request, object(), object(), approval=approval)
        # Only a create GitHub is seen to have carried out goes on; the other stays ambiguous.
        second = None if landed else await connector.run(request, object(), object())
        return first.result, None if second is None else second.result

    first, second = asyncio.run(scenario())

    assert creates == ["/repos/cayu/runtime/pulls"]
    evidence = [item.status for item in first.operations]
    if landed:
        assert (first.state, evidence) == (
            GitHubDeliveryState.PR_UPDATED,
            ["ambiguous", "reconciled"],
        )
    else:
        assert first.state is second.state is GitHubDeliveryState.AMBIGUOUS
        assert evidence == ["ambiguous", "ambiguous"]
        assert {item.operation for item in second.operations} == {
            GitHubOperation.CREATE_PULL_REQUEST
        }


def test_a_base_that_moved_after_an_unclear_create_leaves_it_ambiguous(tmp_path):
    request = _request()
    moved = _pull(request)
    moved["base"] = {**moved["base"], "sha": "3" * 40}
    created = []

    async def handler(call: httpx.Request) -> httpx.Response:
        path = call.url.path
        if "/git/ref/" in path:
            sha = "1" * 40 if path.endswith("/main") else "2" * 40
            return httpx.Response(200, json={"object": {"sha": sha}})
        if call.method == "POST":
            created.append(path)
            return httpx.Response(502)
        return httpx.Response(200, json=[moved] if created else [])

    connector, _ = _connector(tmp_path, request, rest_transport(handler))
    approval = approve_github_delivery(request, approval_id="approval")
    published = asyncio.run(connector.run(request, object(), object(), approval=approval))

    assert published.result.state is GitHubDeliveryState.AMBIGUOUS
    assert published.result.pull_request is None
    assert len(created) == 1


def test_an_unclear_update_is_looked_up_by_its_number(tmp_path):
    request = _request(mode="update", number=7)
    updated = []

    async def handler(call: httpx.Request) -> httpx.Response:
        path = call.url.path
        if "/git/ref/" in path:
            sha = "1" * 40 if path.endswith("/main") else "2" * 40
            return httpx.Response(200, json={"object": {"sha": sha}})
        if call.method == "PATCH":
            updated.append(path)
            return httpx.Response(502)
        if path.endswith("/pulls/7"):
            changes = {} if updated else {"title": "Before"}
            return httpx.Response(200, json=_pull(request, **changes))
        # The same branches had a pull request before, closed since.
        closed = _pull(request, number=5, node_id="node-5", state="closed")
        return httpx.Response(200, json=[closed, _pull(request)])

    connector, _ = _connector(tmp_path, request, rest_transport(handler))
    approval = approve_github_delivery(request, approval_id="approval")
    published = asyncio.run(connector.run(request, object(), object(), approval=approval))

    assert published.result.state is GitHubDeliveryState.PR_UPDATED
    assert published.result.operations[-1].status == "reconciled"
    assert updated == ["/repos/cayu/runtime/pulls/7"]
