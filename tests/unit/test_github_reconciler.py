"""A GitHub comment a restart left unknown: the toolkit's reconciler asks GitHub, and never
writes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import SecretStr
from tests.connector_broker_support import context
from tests.core.test_targeted_tool_grants import _Provider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.connectors import github
from cayu.connectors.github import _reconciler as reconciler_module
from cayu.connectors.github import client as client_module
from cayu.connectors.github._errors import GitHubError
from cayu.connectors.github._reconciler import RECEIPT_SCHEMA, CommentLookupIncomplete
from cayu.connectors.github.testing import Call, FakeGitHub
from cayu.connectors.github.toolkit import call_marker
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime._tool_effect_reconciliation import (
    register_tool_effect_reconciler,
    validate_reconciliation_result,
)
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.tools import Tool, ToolEffect
from cayu.vaults.redaction import SecretRedactor

KEY = "call-key"
BOT = "my-agent[bot]"
REPO = "acme/widgets"
OTHER = "acme/gadgets"


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the client's retry waits."""

    async def skip_wait(seconds: float) -> None:
        pass

    monkeypatch.setattr(client_module, "_sleep", skip_wait)


def _fake(page_size: int = 100) -> FakeGitHub:
    fake = FakeGitHub(login=BOT, page_size=page_size)
    for name in (REPO, OTHER):
        fake.add_repository(name)
        fake.add_pull(name, 7)
    return fake


def _comment_tool(fake: FakeGitHub, **settings: Any) -> Tool:
    [comment] = [
        tool
        for tool in github.tools(fake, include_writes=True, **settings)
        if tool.name == "github_comment"
    ]
    return comment


def _marked(key: str = KEY) -> str:
    return github.with_marker("The weekly report.", call_marker(key))


def _reconcile(
    fake: FakeGitHub,
    receipt: ToolEffectReceipt | None = None,
    repositories: list[str] | None = None,
) -> ToolEffectReconciliationResult:
    if repositories is None:
        repositories = [REPO, OTHER]
    registration = _comment_tool(fake, repositories=repositories or None).tool_effect_reconciler
    assert registration is not None
    registered = register_tool_effect_reconciler(
        registration, effect=ToolEffect.EXTERNAL, redactor=SecretRedactor()
    )
    call_context = ToolEffectReconciliationContext(
        session_id="session-1",
        session_instance_id="instance-1",
        tool_round_id="round-1",
        tool_call_id="call-1",
        tool_name="github_comment",
        idempotency_key=KEY,
        intent_digest="a" * 64,
        arguments_digest="b" * 64,
        record_revision=1,
    )
    result = asyncio.run(registered.operation(context=call_context, receipt=receipt))
    # What the runtime itself checks against the registered contract before settling.
    return validate_reconciliation_result(result, registered=registered, context=call_context)


def _receipt(**structured: Any) -> ToolEffectReceipt:
    return ToolEffectReceipt(
        receipt_id="named-by-a-person",
        receipt_schema=RECEIPT_SCHEMA,
        receipt_schema_version=1,
        tool_call_id="call-1",
        idempotency_key=KEY,
        tool_name="github_comment",
        outcome="completed",
        message="Found it.",
        structured=structured,
        observed_at=datetime(2026, 1, 1, tzinfo=UTC),
        source="operator",
    )


def _unknown(result: ToolEffectReconciliationResult) -> str:
    assert result.observation == "outcome_unknown" and result.receipt is None
    return result.outcome


def test_a_comment_ends_with_its_calls_marker_without_the_key() -> None:
    fake = _fake()
    comment = _comment_tool(fake)
    forged = github.with_marker("Done.", call_marker("another-call"))
    asyncio.run(
        comment.run(context(idempotency_key=KEY), {"repository": REPO, "number": 7, "body": forged})
    )
    raw = _comment_tool(fake, plain_comments=False)
    asyncio.run(
        raw.run(context(idempotency_key=KEY), {"repository": REPO, "number": 7, "body": forged})
    )
    asyncio.run(comment.run(context(), {"repository": REPO, "number": 7, "body": "Done."}))

    plain, kept, unkeyed = (item.body for item in fake.repository(REPO).issues[7].comments)
    for body in (plain, kept):
        assert github.marker_of(body) == call_marker(KEY) and KEY not in body
    assert github.marker_of(unkeyed) is None
    assert call_marker(KEY) != call_marker("another-call")


def test_registering_the_toolkit_registers_the_comment_reconciler() -> None:
    app = CayuApp(enable_logging=False)
    for name, repositories in (("scoped", [REPO]), ("anywhere", None)):
        app.register_agent(
            AgentSpec(name=name, model="test"),
            tools=github.tools(_fake(), include_writes=True, repositories=repositories),
        )
    for name, looks_up in (("scoped", True), ("anywhere", False)):
        tools = app.get_agent(name).tools
        registered = tools["github_comment"].effect_reconciler
        assert registered is not None
        assert registered.material()["supports_lookup"] is looks_up
        # The other writes leave nothing on GitHub that names their call.
        assert all(
            tool.effect_reconciler is None
            for tool_name, tool in tools.items()
            if tool_name != "github_comment"
        )


def test_a_lookup_finds_the_calls_comment_by_the_tools_login_and_never_writes() -> None:
    fake = _fake(page_size=2)
    # Not the call's: another call's comment, and the call's marker by someone else.
    fake.add_comment(OTHER, 7, _marked("another-call"), author=BOT)
    fake.add_comment(OTHER, 7, _marked(), author="mallory")
    posted = fake.add_comment(OTHER, 7, _marked(), author=BOT)
    for n in range(5):
        fake.add_comment(REPO, 7, f"Newer {n}.", author=BOT)
        fake.add_comment(OTHER, 7, f"Newer {n}.", author="octocat")

    result = _reconcile(fake)

    assert (result.outcome, result.observation) == ("completed", "sent")
    assert result.receipt is not None and result.receipt.structured == {
        "repository": OTHER,
        "number": 7,
        "id": posted.id,
        "url": f"https://github.com/{OTHER}/issues/7#issuecomment-{posted.id}",
        "created_at": result.receipt.structured["created_at"],
    }
    assert json.loads(result.receipt.message)["id"] == posted.id
    assert not fake.writes() and not fake.unanswered


def test_a_lookup_that_finds_nothing_or_cant_read_leaves_the_call_unknown() -> None:
    fake = _fake(page_size=2)
    for n in range(3):
        fake.add_comment(REPO, 7, _marked("another-call"), author=BOT)
        fake.add_comment(OTHER, 7, f"Comment {n}.", author=BOT)

    assert _unknown(_reconcile(fake)) == "not_found"
    # Every page of every repository was read before it said so.
    listed = [call for call in fake.requests if call.path.endswith("/issues/comments")]
    assert len(listed) == 4
    # In the toolkit's comment pages, which keep the longest comments within the answer limit.
    assert {call.query["per_page"] for call in listed} == {"25"}

    fake.fail("GET", f"/repos/{OTHER}/issues/comments", status=403, times=1)
    with pytest.raises(GitHubError):
        _reconcile(fake)
    assert not fake.writes() and not fake.unanswered


def test_a_lookup_stops_itself_when_its_wait_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake()
    fake.add_comment(REPO, 7, _marked(), author=BOT)
    # The runtime stops waiting without cancelling the lookup, so the lookup keeps its own time.
    monkeypatch.setattr(reconciler_module, "LOOKUP_TIMEOUT_SECONDS", 0.0)

    with pytest.raises(CommentLookupIncomplete, match="wait of 0 seconds ran out"):
        _reconcile(fake)
    assert not [call for call in fake.requests if call.path.endswith("/issues/comments")]


def test_without_repositories_only_a_receipt_is_checked() -> None:
    fake = _fake()
    posted = fake.add_comment(REPO, 7, _marked(), author=BOT)

    assert _unknown(_reconcile(fake, repositories=[])) == "unsupported"
    named = _receipt(repository=REPO, number=7, id=posted.id, url=None, created_at=None)
    result = _reconcile(fake, named, repositories=[])
    assert result.outcome == "completed"
    assert result.receipt is not None and result.receipt.structured is not None
    assert result.receipt.structured["id"] == posted.id
    assert not fake.writes()


def test_a_receipt_is_checked_against_the_comment_it_names() -> None:
    fake = _fake()
    posted = fake.add_comment(REPO, 7, _marked(), author=BOT)
    forged = fake.add_comment(REPO, 7, _marked(), author="mallory")
    fake.add_pull(REPO, 8)
    elsewhere = fake.add_repository("acme/other")
    fake.add_pull(elsewhere.full_name, 7)
    outside = fake.add_comment(elsewhere.full_name, 7, _marked(), author=BOT)

    found = _reconcile(
        fake, _receipt(repository=REPO, number=7, id=posted.id, url=None, created_at=None)
    )
    assert found.outcome == "completed"
    for wrong in (
        {"repository": REPO, "number": 8, "id": posted.id},  # not the thread it's on
        {"repository": REPO, "number": 7, "id": forged.id},  # not the tool's login
        {"repository": REPO, "number": 7, "id": 999_999},  # not there
        {"repository": "acme/other", "number": 7, "id": outside.id},  # a repository not given
        {"repository": "not a repository", "number": 7, "id": posted.id},
    ):
        result = _reconcile(fake, _receipt(**wrong, url=None, created_at=None))
        assert _unknown(result) == "conflict", wrong
    assert not fake.writes()


def test_a_comment_the_worker_lost_is_settled_by_lookup_without_posting_again() -> None:
    arguments = {"repository": REPO, "number": 7, "body": "The weekly report."}

    class Provider(_Provider):
        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
            self.requests.append(request)
            if len(self.requests) == 1:
                yield ModelStreamEvent.tool_call(
                    id="comment-call", name="github_comment", arguments=arguments
                )
                yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            else:
                yield ModelStreamEvent.text_delta("done")
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

    fake = _fake()

    def commit_then_die(call: Call, groups: tuple[str, ...]) -> Any:
        fake.add_comment(REPO, int(groups[0]), call.json()["body"], author=BOT)
        raise RuntimeError("the worker died before GitHub's answer arrived")

    fake.route("POST", r"issues/(\d+)/comments", commit_then_die)

    async def scenario() -> None:
        codec = PublicAuthorityAliasCodec(
            PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
        )
        store = InMemorySessionStore(public_authority_alias_codec=codec)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(
            AgentSpec(name="reporter", model="fake-model"),
            tools=github.tools(fake, include_writes=True, repositories=[REPO]),
        )
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="weekly",
                        agent_name="reporter",
                        messages=[Message.text("user", "Send the weekly report.")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            started = next(e for e in events if e.type is EventType.TOOL_CALL_STARTED)
            target = await app.inspect_tool_effect(
                "weekly",
                tool_round_id=started.payload["tool_round_id"],
                tool_call_id=started.payload["tool_call_id"],
            )
            request = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
            [event async for event in app.reconcile_tool_effect(request)]

            assert len(fake.writes()) == 1
            assert (await store.load("weekly")).status is SessionStatus.COMPLETED
            [comment] = fake.repository(REPO).issues[7].comments
            [result] = [
                part
                for message in await store.load_transcript("weekly")
                for part in message.content
                if isinstance(part, ToolResultPart)
            ]
            assert json.loads(result.content)["id"] == comment.id
        finally:
            await app.aclose()

    asyncio.run(scenario())
