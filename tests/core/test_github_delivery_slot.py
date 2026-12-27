"""Pull-request delivery through a connection slot, on the connector's fake GitHub."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from tests.core.test_github_delivery import FakeTransport, _connector, _request
from tests.core.test_github_delivery_write_failures import READS, WRITES, _pull
from tests.unit.test_github_credentials import PRIVATE_KEY

from cayu.connections import ConnectionCallError
from cayu.connectors.github import app_connections, token_connections
from cayu.connectors.github._errors import GitHubAppNotInstalled
from cayu.connectors.github.testing import FakeGitHub, reply
from cayu.delivery.github import (
    GitHubConnectorProfile,
    GitHubDeliveryAdmissionError,
    GitHubDeliveryState,
    GitHubOperation,
    GitHubProviderError,
    GitHubPullRequestConnector,
    GitHubRestTransport,
    GitHubSlotCredentials,
    approve_github_delivery,
)

REPO = "cayu/runtime"
BASE, HEAD = "1" * 40, "2" * 40
NOW = datetime(2026, 8, 30, 12, 0, tzinfo=UTC)


def _github(**settings: Any) -> FakeGitHub:
    """The repository after the push: the change's commit on a branch of its own."""

    fake = FakeGitHub(clock=lambda: NOW, **settings)
    fake.add_commit(REPO, BASE, branch="main")
    fake.add_commit(REPO, HEAD, parents=[BASE])
    fake.add_branch(REPO, "cayu/change", [HEAD, BASE])
    return fake


def _slot(config, connections, slot: str = "github"):
    credentials = GitHubSlotCredentials("github-token", connections, slot)
    return replace(config, credentials=credentials)


def _delivery(tmp_path, request, connections, slot: str = "github") -> GitHubPullRequestConnector:
    connector, config = _connector(tmp_path, request, GitHubRestTransport())
    connector.profile = GitHubConnectorProfile(
        connector_id=connector.profile.connector_id,
        behavior_fingerprint=connector.profile.behavior_fingerprint,
        repositories={"github": _slot(config, connections, slot)},
    )
    return connector


def _writes(fake: FakeGitHub) -> list[tuple[str, str]]:
    return [(call.method, call.path.removeprefix(f"/repos/{REPO}/")) for call in fake.writes()]


def test_a_slot_opens_labels_and_observes_a_pull_request_with_no_token(tmp_path):
    fake = _github()
    request = _request(labels=("bug",), reviewers=("reviewer",))

    async def scenario():
        connector = _delivery(tmp_path, request, fake)
        asked = await connector.run(request, object(), object())
        assert asked.result.state is GitHubDeliveryState.APPROVAL_REQUIRED
        assert fake.writes() == []

        approval = approve_github_delivery(request, approval_id="approval")
        pending = await connector.run(request, object(), object(), approval=approval)
        assert pending.result.state is GitHubDeliveryState.CHECKS_PENDING

        pull = pending.result.pull_request.number
        assert fake.repository(REPO).issues[pull].requested_reviewers == ["reviewer"]
        fake.add_check_run(REPO, HEAD, "test")
        fake.add_status(REPO, HEAD, "test")
        fake.add_review(REPO, pull, "reviewer", state="APPROVED", commit_id=HEAD)
        fake.add_review_thread(REPO, pull, "app.py", "Nice.", author="reviewer", line=3)
        return await connector.run(request, object(), object())

    done = asyncio.run(scenario()).result

    assert done.state is GitHubDeliveryState.APPROVED
    assert {item.kind for item in done.feedback} == {"review", "review_comment"}
    number = done.pull_request.number
    pull = fake.repository(REPO).issues[number]
    assert (pull.labels, pull.requested_reviewers) == (["bug"], [])
    assert _writes(fake) == [
        ("POST", "pulls"),
        ("PUT", f"issues/{number}/labels"),
        ("POST", f"pulls/{number}/requested_reviewers"),
    ]
    assert {call.repository for call in fake.requests} == {REPO}
    assert all("authorization" not in call.headers for call in fake.requests)
    assert fake.unanswered == []


def test_a_slot_updates_a_draft_and_marks_it_ready(tmp_path):
    fake = _github()
    pull = fake.add_pull(REPO, 7, title="Old", head_ref="cayu/change", draft=True)
    request = _request(mode="update", number=7, draft=False)

    async def scenario():
        approval = approve_github_delivery(request, approval_id="approval")
        return await _delivery(tmp_path, request, fake).run(
            request, object(), object(), approval=approval
        )

    result = asyncio.run(scenario()).result

    assert (pull.title, pull.draft) == (request.metadata.title, False)
    assert _writes(fake) == [("PATCH", "pulls/7"), ("POST", "/graphql")]
    assert [item.operation for item in result.operations if item.status == "succeeded"] == [
        GitHubOperation.UPDATE_PULL_REQUEST,
        GitHubOperation.MARK_READY,
    ]


#: What a slot's failure means: the connection's code, delivery's, whether it is retryable and
#: whether GitHub may have carried out a write.
SLOT_FAILURES = [
    ("too_many_calls", "rate_limited", True, False),
    ("credential_unavailable", "provider_unavailable", True, False),
    ("connection_unbound", "connection_refused", False, False),
    ("scope_not_allowed", "connection_refused", False, False),
    ("upstream_failed", "provider_transport_failure", True, True),
    ("upstream_response_too_large", "provider_response_truncated", False, True),
    ("a_code_from_later", "provider_transport_failure", True, True),
    (None, "provider_transport_failure", True, True),
]


@pytest.mark.parametrize(("code", "expected", "retryable", "ambiguous"), SLOT_FAILURES)
@pytest.mark.parametrize("call", [*WRITES, *READS])
def test_a_slots_failure_is_ambiguous_only_when_a_write_may_have_been_sent(
    tmp_path, call, code, expected, retryable, ambiguous
):
    fake = _github()
    fake.add_pull(REPO, 7, title="Old", head_ref="cayu/change", draft=True)
    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))
    method = "GET" if call in READS else "PATCH" if call == "update" else "POST"
    fake.refuse(code, "PUT" if call == "labels" else method)
    send = (WRITES | READS)[call]

    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(send(GitHubRestTransport(), _slot(config, fake), request))

    error = caught.value
    assert (error.code, error.retryable) == (expected, retryable)
    assert error.ambiguous is (ambiguous and call in WRITES)
    assert len(fake.writes()) == (call in WRITES)


@pytest.mark.parametrize(
    ("code", "state"),
    [
        ("too_many_calls", GitHubDeliveryState.RATE_LIMITED),
        ("credential_unavailable", GitHubDeliveryState.PROVIDER_UNAVAILABLE),
    ],
)
def test_a_create_the_slot_never_sent_is_sent_on_the_next_call(tmp_path, code, state):
    fake = _github()
    request = _request()
    fake.refuse(code, "POST")

    async def scenario():
        connector = _delivery(tmp_path, request, fake)
        approval = approve_github_delivery(request, approval_id="approval")
        first = await connector.run(request, object(), object(), approval=approval)
        assert fake.repository(REPO).pulls == []
        return first.result, (await connector.run(request, object(), object())).result

    first, second = asyncio.run(scenario())

    assert (first.state, first.operations[-1].status) == (state, "failed")
    assert second.state is GitHubDeliveryState.CHECKS_PENDING
    assert len(fake.repository(REPO).pulls) == 1


def test_a_create_the_slot_refuses_for_good_fails_the_delivery(tmp_path):
    fake = _github()
    request = _request()
    fake.refuse("scope_not_allowed", "POST")

    async def scenario():
        connector = _delivery(tmp_path, request, fake)
        approval = approve_github_delivery(request, approval_id="approval")
        await connector.run(request, object(), object(), approval=approval)
        return (await connector.run(request, object(), object())).result

    result = asyncio.run(scenario())
    assert (result.state, result.reason_code) == (GitHubDeliveryState.FAILED, "connection_refused")
    assert _writes(fake) == [("POST", "pulls")]


def test_a_create_whose_answer_the_slot_lost_is_found_and_not_repeated(tmp_path):
    fake = _github()
    request = _request()
    fake.fail("POST", status=502, lands=True)

    async def scenario():
        connector = _delivery(tmp_path, request, fake)
        approval = approve_github_delivery(request, approval_id="approval")
        first = await connector.run(request, object(), object(), approval=approval)
        return first.result, (await connector.run(request, object(), object())).result

    first, second = asyncio.run(scenario())
    assert first.state is GitHubDeliveryState.PR_UPDATED
    assert second.state is GitHubDeliveryState.CHECKS_PENDING
    assert _writes(fake) == [("POST", "pulls")]


def test_an_app_that_is_not_installed_refuses_a_write_unsent(tmp_path):
    class NotInstalled(FakeGitHub):
        async def request(self, slot, method, path, **settings):
            raise GitHubAppNotInstalled("no", repository=REPO, method=method, path=path)

    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))
    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(WRITES["create"](GitHubRestTransport(), _slot(config, NotInstalled()), request))
    assert (caught.value.code, caught.value.ambiguous) == ("connection_refused", False)


def test_a_delivery_keeps_the_credential_form_and_slot_it_started_with(tmp_path):
    fake = _github()
    request = _request()

    async def scenario():
        await _delivery(tmp_path, request, fake).run(request, object(), object())
        # The same slot goes on; another slot, or a token of its own, doesn't.
        await _delivery(tmp_path, request, fake).run(request, object(), object())
        other = FakeGitHub(slot="other")
        by_token, _ = _connector(tmp_path, request, GitHubRestTransport())
        for changed in (_delivery(tmp_path, request, other, "other"), by_token):
            with pytest.raises(GitHubDeliveryAdmissionError):
                await changed.run(request, object(), object())
        assert other.requests == []

    asyncio.run(scenario())


def test_slot_credentials_name_a_client_and_never_show_it():
    with pytest.raises(TypeError, match="ConnectionClient"):
        GitHubSlotCredentials("github-token", object())  # type: ignore[arg-type]
    assert "connections" not in repr(GitHubSlotCredentials("github-token", FakeGitHub()))


@pytest.mark.parametrize("kind", ["token", "app", "secret"])
def test_an_enterprise_servers_draft_is_marked_ready_at_its_own_graphql_path(tmp_path, kind):
    base = "https://github.example/api/v3"
    request = _request(mode="update", number=7, draft=False)
    _, config = _connector(tmp_path, request, FakeTransport(request))
    seen = []

    async def handler(call: httpx.Request) -> httpx.Response:
        path = call.url.path
        assert not any(name.startswith("x-cayu") for name in call.headers)
        if path.endswith("/installation"):
            return httpx.Response(200, json={"id": 1})
        if path.endswith("/access_tokens"):
            token = {"token": "ghs_1", "expires_at": "2099-01-01T00:00:00Z"}
            return httpx.Response(201, json=token)
        seen.append((call.method, path))
        if call.method == "GET":
            return httpx.Response(200, json=_pull(request))
        ready = {"pullRequest": {"id": "node-7", "isDraft": False}}
        return httpx.Response(200, json={"data": {"markPullRequestReadyForReview": ready}})

    transport = httpx.MockTransport(handler)
    rest = GitHubRestTransport()
    if kind == "secret":
        config = replace(config, api_base_url=base)
        rest = GitHubRestTransport(transport=transport)
    elif kind == "token":
        config = _slot(config, token_connections("token", api_url=base, transport=transport))
    else:
        app = app_connections(
            "1", PRIVATE_KEY, permissions={"contents": "read"}, api_url=base, transport=transport
        )
        config = _slot(config, app)

    asyncio.run(rest.mark_ready(config, 7, request.limits))

    assert seen == [("GET", f"/api/v3/repos/{REPO}/pulls/7"), ("POST", "/api/graphql")]


def test_a_slot_with_no_answer_in_time_is_a_timeout(tmp_path):
    class Silent(FakeGitHub):
        async def request(self, slot, method, path, **settings):
            try:
                raise httpx.ReadTimeout("late")
            except httpx.ReadTimeout as late:
                raise ConnectionCallError("unreachable") from late

    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))
    for call, ambiguous in ((WRITES["create"], True), (READS["get"], False)):
        with pytest.raises(GitHubProviderError) as caught:
            asyncio.run(call(GitHubRestTransport(), _slot(config, Silent()), request))
        assert (caught.value.code, caught.value.ambiguous) == ("provider_timeout", ambiguous)


class _Body(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes, stall: bool = False, close: Exception | None = None):
        self.chunks, self.stall, self.close = chunks, stall, close
        self.reading = asyncio.Event()

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        self.reading.set()
        if self.stall:
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        if self.close is not None:
            raise self.close


def _direct(tmp_path, kind: str, body: _Body):
    """A transport and repository that read ``body`` over HTTP, by a token or a local slot."""

    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))
    transport = httpx.MockTransport(lambda call: httpx.Response(200, stream=body))
    if kind == "slot":
        config = _slot(config, token_connections("token", transport=transport))
    return GitHubRestTransport(transport=transport), config, request


def test_a_direct_answer_is_read_no_further_than_the_deliverys_limit(tmp_path):
    body = _Body(b"x" * 1024, b"x", stall=True)
    rest, config, request = _direct(tmp_path, "secret", body)
    limits = request.limits.model_copy(update={"max_response_bytes": 1024})

    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(rest.get_pull_request(config, 7, limits))

    assert caught.value.code == "provider_response_truncated"
    assert not body.reading.is_set()


@pytest.mark.parametrize("kind", ["secret", "slot"])
def test_a_failed_cleanup_never_hides_a_cancellation(tmp_path, kind):
    async def scenario():
        body = _Body(b"{", stall=True, close=httpx.CloseError("close failed"))
        rest, config, request = _direct(tmp_path, kind, body)
        call = asyncio.create_task(rest.create_pull_request(config, request))
        await body.reading.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert call.cancelled()

    asyncio.run(scenario())


def test_a_secondary_limit_named_only_in_words_can_be_tried_again(tmp_path):
    class Limited:
        async def request(self, *arguments, **settings):
            return reply(403, {"message": "You have exceeded a secondary rate limit."})

    request = _request()
    _, config = _connector(tmp_path, request, FakeTransport(request))
    with pytest.raises(GitHubProviderError) as caught:
        asyncio.run(
            GitHubRestTransport().get_pull_request(_slot(config, Limited()), 7, request.limits)
        )

    assert (caught.value.code, caught.value.retryable) == ("rate_limited", True)


def test_a_local_slots_token_is_never_kept(tmp_path):
    token = "ghp_host-side-secret"
    request = _request()
    leaking = request.model_copy(
        update={"metadata": request.metadata.model_copy(update={"body": f"by mistake: {token}"})}
    )
    connector = _delivery(tmp_path, leaking, token_connections(token))

    with pytest.raises(GitHubDeliveryAdmissionError, match="authority"):
        asyncio.run(connector.run(leaking, object(), object()))

    kept = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert all(token.encode() not in path.read_bytes() for path in kept)
