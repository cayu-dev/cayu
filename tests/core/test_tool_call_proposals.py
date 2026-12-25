"""Application code raises an approval-gated tool call without a model turn."""

from __future__ import annotations

import asyncio
import re
import time
from contextlib import aclosing
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from tests.core.pending_action_conformance import _pending_call

import cayu
from cayu import AgentSpec, CayuApp, Message
from cayu.approvals import (
    ResolutionActor,
    ResolutionActorSource,
    ToolApprovalArgumentsRefused,
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolCallProposalOutcome,
    ToolCallProposalStatus,
    tool_call_proposal_request,
)
from cayu.artifacts import DEFAULT_MAX_FILE_ATTACHMENT_BYTES, file_attachment
from cayu.budgets import (
    BudgetBinding,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetWindow,
    default_price_book,
)
from cayu.context import (
    AdaptiveCompactionContextPolicy,
    ContextPolicy,
    MessageWindowContextPolicy,
    ModelCompactor,
)
from cayu.evals import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.messages import FilePart, TextPart, ToolResultPart
from cayu.observability import EventWatcher, serve_event_watchers
from cayu.providers import ModelProviderError, ModelRequest, ModelStreamEvent
from cayu.runtime import (
    ExecutionProfileBehaviorIdentity,
    ExecutionProfileMismatchError,
    ExecutionProfilePolicy,
)
from cayu.runtime._tool_call_proposals import (
    TOOL_CALL_PROPOSAL_PROVIDER_NAME,
    ToolCallProposalProvider,
    proposal_message,
)
from cayu.sessions import PendingActionQuery, ResumeRequest, SessionIdentity, SessionStatus
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import SQLiteBudgetLedger
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import Task, TaskCreate, TaskHandlerOutcome, TaskQuery, run_task_worker
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import (
    GuardedToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor

FILED: list[dict] = []


class FileIssue(Tool):
    spec = ToolSpec(
        name="file_issue",
        description="File one issue.",
        input_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
            "required": ["title"],
        },
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=64 * 1024,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:proposals:file-issue", behavior_version="1", implementation_version="1"
        ),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        FILED.append(dict(args))
        return ToolResult(content=f"Filed {args['title']}.")


class PinnedTitle:
    """Deny any call whose title is not the stored proposal's."""

    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:proposals:pinned-title", behavior_version="1", implementation_version="1"
    )

    async def check(self, request: ToolPolicyRequest) -> ToolPolicyResult | None:
        if request.arguments.get("title") != "Stored title":
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY, reason="Arguments differ from the proposal."
            )
        return None


def _build(session_store=None, task_store=None, **kwargs) -> CayuApp:
    # No provider is registered: proposals never call a model.
    app = CayuApp(
        session_store=session_store or InMemorySessionStore(),
        task_store=task_store,
        enable_logging=False,
        **kwargs,
    )
    app.register_agent(
        AgentSpec(name="researcher", model="unconfigured-model"),
        tools=[FileIssue()],
        tool_policy=GuardedToolPolicy(
            guards=[PinnedTitle()], then=AlwaysRequireApprovalToolPolicy(tools=["file_issue"])
        ),
    )
    return app


async def _drain(stream) -> list:
    async with aclosing(stream):
        return [event async for event in stream]


def _resolution(outcome: ToolCallProposalOutcome, decision, **fields) -> ToolApprovalRequest:
    assert outcome.approval_id and outcome.tool_round_id and outcome.tool_call_id
    return ToolApprovalRequest(
        session_id=outcome.session_id,
        approval_id=outcome.approval_id,
        tool_round_id=outcome.tool_round_id,
        tool_call_id=outcome.tool_call_id,
        decision=decision,
        **fields,
    )


@pytest.fixture(autouse=True)
def _reset_filed():
    FILED.clear()


def test_approved_proposal_runs_the_tool_once_without_a_provider() -> None:
    async def scenario():
        app = _build()
        pending = await app.propose_tool_call(
            "researcher", "file_issue", {"title": "Stored title", "body": "Exact text."}
        )
        assert pending.status is ToolCallProposalStatus.PENDING_APPROVAL
        assert pending.tool_name == "file_issue" and pending.result is None
        assert FILED == []
        # It is an ordinary pending approval: the dashboard reads the same query.
        actions = await app.session_store.query_pending_actions(
            PendingActionQuery(session_id=pending.session_id)
        )
        [action] = actions.actions
        assert action.approval_id is not None
        session = await app.session_store.load(pending.session_id)
        assert session is not None and session.status is SessionStatus.INTERRUPTED
        assert session.provider_name == TOOL_CALL_PROPOSAL_PROVIDER_NAME

        events = await _drain(
            app.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
        )
        assert events[-1].type is EventType.SESSION_COMPLETED
        settled = ToolCallProposalOutcome.from_events(
            await app.session_store.load_events(pending.session_id)
        )
        cost = await app.get_session_cost(pending.session_id, default_price_book())
        await app.aclose()
        return settled, cost

    settled, cost = asyncio.run(scenario())
    assert FILED == [{"title": "Stored title", "body": "Exact text."}]
    assert settled.status is ToolCallProposalStatus.COMPLETED
    assert settled.result is not None and settled.result.content == "Filed Stored title."
    # Both control steps are priced at zero, with no price book entry needed.
    assert cost.total_cost == 0
    assert cost.model_steps == 2 and cost.unpriced_model_steps == 0


def test_denied_proposal_records_the_denial_and_never_runs() -> None:
    async def scenario():
        app = _build()
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        await _drain(
            app.resolve_tool_approval(
                _resolution(pending, ToolApprovalDecision.DENY, reason="Duplicate.")
            )
        )
        events = await app.session_store.load_events(pending.session_id)
        session = await app.session_store.load(pending.session_id)
        await app.aclose()
        return events, session

    events, session = asyncio.run(scenario())
    assert FILED == []
    assert sum(event.type is EventType.TOOL_CALL_APPROVAL_DENIED for event in events) == 1
    outcome = ToolCallProposalOutcome.from_events(events)
    assert outcome.status is ToolCallProposalStatus.DENIED
    assert outcome.reason == "Duplicate."
    assert session is not None and session.status is SessionStatus.COMPLETED


def test_guarded_policy_applies_to_proposals_and_approval_edits() -> None:
    async def scenario():
        app = _build()
        blocked = await app.propose_tool_call("researcher", "file_issue", {"title": "Rewritten"})
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        # An approver's edit is re-authorized by the same guard and refused.
        with pytest.raises(ToolApprovalArgumentsRefused, match="denied the approved arguments"):
            await _drain(
                app.resolve_tool_approval(
                    _resolution(
                        pending, ToolApprovalDecision.APPROVE, arguments={"title": "Edited"}
                    )
                )
            )
        still = await app.session_store.query_pending_actions(
            PendingActionQuery(session_id=pending.session_id)
        )
        await app.aclose()
        return blocked, still

    blocked, still = asyncio.run(scenario())
    assert blocked.status is ToolCallProposalStatus.BLOCKED
    assert blocked.approval_id is None
    assert blocked.reason == "Arguments differ from the proposal."
    assert len(still.actions) == 1
    assert FILED == []


def test_pending_proposal_resolves_in_a_restarted_process(tmp_path: Path) -> None:
    path = tmp_path / "sessions.sqlite"

    async def scenario():
        first = _build(SQLiteSessionStore(path))
        pending = await first.propose_tool_call(
            "researcher", "file_issue", {"title": "Stored title"}, session_id="restart-proposal"
        )
        await first.aclose()

        second = _build(SQLiteSessionStore(path))
        [action] = (
            await second.session_store.query_pending_actions(
                PendingActionQuery(session_id="restart-proposal")
            )
        ).actions
        assert action.approval_id and action.round_id and action.tool_call_id
        events = await _drain(
            second.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="restart-proposal",
                    approval_id=action.approval_id,
                    tool_round_id=action.round_id,
                    tool_call_id=action.tool_call_id,
                    decision=ToolApprovalDecision.APPROVE,
                )
            )
        )
        await second.aclose()
        return pending, events

    pending, events = asyncio.run(scenario())
    assert pending.status is ToolCallProposalStatus.PENDING_APPROVAL
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert FILED == [{"title": "Stored title"}]


def test_attached_task_hands_off_and_completes_after_approval(tmp_path: Path) -> None:
    session_path = tmp_path / "sessions.sqlite"
    task_path = tmp_path / "tasks.sqlite"

    async def propose(app: CayuApp, task: Task, worker_id: str) -> TaskHandlerOutcome:
        outcome = await app.propose_tool_call(
            "researcher",
            "file_issue",
            task.input,
            session_id="task-proposal",
            task_id=task.id,
            task_worker_id=worker_id,
            task_lease_expires_at=task.lease_expires_at,
        )
        assert outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
        return TaskHandlerOutcome.SESSION_INTERRUPTED

    async def scenario():
        first = _build(SQLiteSessionStore(session_path), SQLiteTaskStore(task_path))
        await first.create_task(
            TaskCreate(task_id="file-task", type="file", input={"title": "Stored title"})
        )
        handled = await run_task_worker(
            first,
            first.task_store,
            propose,
            worker_id="worker-a",
            query=TaskQuery(type="file"),
            max_tasks=1,
            poll_interval_s=0.05,
            reclaim=False,
        )
        assert handled == 1
        handed_off = await first.task_store.load_task("file-task")
        await first.aclose()

        second = _build(SQLiteSessionStore(session_path), SQLiteTaskStore(task_path))
        continuation = (
            await second.task_store.claim_interrupted_task_continuation(
                "control-plane", TaskQuery(type="file"), handoff_id=str(uuid4())
            )
        ).task
        assert continuation is not None
        [action] = (
            await second.session_store.query_pending_actions(
                PendingActionQuery(session_id="task-proposal")
            )
        ).actions
        await _drain(
            second.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="task-proposal",
                    task_worker_id="control-plane",
                    task_handoff_id=continuation.interrupted_handoff_id,
                    approval_id=action.approval_id,
                    tool_round_id=action.round_id,
                    tool_call_id=action.tool_call_id,
                    decision=ToolApprovalDecision.APPROVE,
                )
            )
        )
        completed = await second.task_store.load_task("file-task")
        await second.aclose()
        return handed_off, completed

    handed_off, completed = asyncio.run(scenario())
    assert handed_off is not None and handed_off.status == "running"
    assert handed_off.worker_id is None
    assert completed is not None and completed.status == "completed"
    assert FILED == [{"title": "Stored title"}]


def test_proposal_refuses_secrets_owned_fields_and_unknown_agents() -> None:
    app = _build(secret_redactor=SecretRedactor("sk-live-canary"))

    async def scenario():
        with pytest.raises(ValueError, match="registered secret"):
            await app.propose_tool_call("researcher", "file_issue", {"title": "sk-live-canary"})
        with pytest.raises(ValueError, match="owns these RunRequest fields: max_steps"):
            await app.propose_tool_call("researcher", "file_issue", {"title": "x"}, max_steps=5)
        with pytest.raises(KeyError):
            await app.propose_tool_call("nobody", "file_issue", {"title": "x"})
        await app.aclose()

    asyncio.run(scenario())
    with pytest.raises(ValueError, match="runtime-owned"):
        CayuApp(enable_logging=False).register_provider(ToolCallProposalProvider())


def test_proposal_request_composes_with_run_and_keeps_caller_fields() -> None:
    request = tool_call_proposal_request(
        "researcher",
        "file_issue",
        {"title": "Stored title"},
        tool_call_id="call-1",
        session_id="composed",
        title="File finding 7",
        labels={"finding": "7"},
    )
    assert request.session_id == "composed" and request.title == "File finding 7"
    assert request.labels == {"finding": "7"}
    assert request.target is not None
    assert request.target.provider_name == TOOL_CALL_PROPOSAL_PROVIDER_NAME
    assert request.max_steps == 2

    async def scenario():
        app = _build()
        events = await _drain(app.run(request))
        await app.aclose()
        return ToolCallProposalOutcome.from_events(events)

    outcome = asyncio.run(scenario())
    assert outcome.status is ToolCallProposalStatus.PENDING_APPROVAL


def test_provider_raises_the_call_from_the_durable_transcript() -> None:
    """A replayed first step (for example after a crash) raises the same call."""

    provider = ToolCallProposalProvider()
    proposal = proposal_message(
        tool_name="file_issue", arguments={"title": "Stored title"}, tool_call_id="call-1"
    )

    async def stream(messages):
        request = ModelRequest(model="tool-proposal", messages=messages)
        return [event async for event in provider.stream(request)]

    first = asyncio.run(stream([proposal]))
    again = asyncio.run(stream([proposal]))
    assert first == again
    assert first[0] == ModelStreamEvent.tool_call(
        name="file_issue", arguments={"title": "Stored title"}, id="call-1"
    )
    result = Message(
        role="tool",
        content=[ToolResultPart(tool_call_id="call-1", tool_name="file_issue", content="ok")],
    )
    settled = asyncio.run(stream([proposal, result]))
    assert [event.type for event in settled][-1] == first[-1].type
    assert not any(event.type == first[0].type for event in settled)
    ordinary = asyncio.run(stream([Message.text("user", "Please file it.")]))
    assert not any(event.type == first[0].type for event in ordinary)


def test_watcher_reacts_to_a_denied_proposal() -> None:
    seen: list[tuple[str, str]] = []

    def record(context) -> None:
        seen.append((context.record.event.type.value, context.record.event.session_id))

    watcher = EventWatcher(
        name="approval-outcomes",
        query=EventQuery(
            event_types=(EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_APPROVAL_DENIED)
        ),
        handler=record,
    )

    async def scenario():
        app = _build()
        assert app.register_event_watcher(watcher) is watcher
        with pytest.raises(ValueError, match="already registered"):
            app.register_event_watcher(watcher)
        stop = asyncio.Event()
        loop = asyncio.create_task(serve_event_watchers(app, stop, poll_interval_seconds=0.05))
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        await _drain(app.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.DENY)))
        async with asyncio.timeout(10):
            while not seen:
                await asyncio.sleep(0.02)
        stop.set()
        await asyncio.wait_for(loop, 5)
        await app.aclose()
        return pending

    pending = asyncio.run(scenario())
    assert seen == [("tool.call.approval_denied", pending.session_id)]
    assert FILED == []


def test_watcher_loop_returns_when_the_application_closes() -> None:
    async def scenario():
        app = _build()
        app.register_event_watcher(
            EventWatcher(name="noop", query=EventQuery(), handler=lambda context: None)
        )
        loop = asyncio.create_task(
            serve_event_watchers(app, asyncio.Event(), poll_interval_seconds=0.01)
        )
        await asyncio.sleep(0.05)
        await app.aclose()
        await asyncio.wait_for(loop, 5)
        with pytest.raises(RuntimeError, match="before the application shuts down"):
            app.register_event_watcher(
                EventWatcher(name="late", query=EventQuery(), handler=lambda context: None)
            )

    asyncio.run(scenario())


def test_secret_hidden_by_json_escaping_is_refused_before_any_session() -> None:
    secret = 'private"credential\\value'
    app = _build(secret_redactor=SecretRedactor(secret))

    async def scenario():
        for fields in (
            {"arguments": {"title": secret}},
            {"arguments": {"nested": [{"value": f"prefix {secret}\n"}]}},
            {"arguments": {secret: "key"}},
            {"arguments": {"title": "x"}, "tool_call_id": secret},
        ):
            with pytest.raises(ValueError, match="registered secret"):
                await app.propose_tool_call("researcher", "file_issue", **fields)
        page = await app.session_store.list_sessions()
        await app.aclose()
        return page

    assert asyncio.run(scenario()).sessions == []


def test_expired_approval_is_reported_as_expired_not_denied() -> None:
    async def scenario():
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_agent(
            AgentSpec(name="researcher", model="unconfigured-model"),
            tools=[FileIssue()],
            tool_policy=AlwaysRequireApprovalToolPolicy(expires_in_seconds=0.05),
        )
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Late"})
        await asyncio.sleep(0.2)
        await _drain(app.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE)))
        events = await app.session_store.load_events(pending.session_id)
        await app.aclose()
        return events

    events = asyncio.run(scenario())
    assert any(event.type is EventType.TOOL_CALL_APPROVAL_EXPIRED for event in events)
    outcome = ToolCallProposalOutcome.from_events(events)
    assert outcome.status is ToolCallProposalStatus.EXPIRED
    assert outcome.decided_by is not None
    assert outcome.decided_by.source is ResolutionActorSource.SYSTEM
    assert FILED == []


def test_approved_but_unsettled_call_is_no_longer_pending() -> None:
    async def scenario():
        app = _build()
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        await _drain(app.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE)))
        events = await app.session_store.load_events(pending.session_id)
        await app.aclose()
        return events

    events = asyncio.run(scenario())
    for event_type in (EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_STARTED):
        cut = next(index for index, event in enumerate(events) if event.type is event_type)
        outcome = ToolCallProposalOutcome.from_events(events[: cut + 1])
        assert outcome.status is ToolCallProposalStatus.UNSETTLED


def test_proposal_that_quotes_the_redaction_marker_runs_exactly(tmp_path: Path) -> None:
    """Quoting the marker is not a redaction, even after a restart."""

    path = tmp_path / "sessions.sqlite"
    arguments = {
        "title": "Stored title",
        "body": f"Cayu writes {REDACTED_SECRET} where a secret was.",
        "labels": [REDACTED_SECRET],
        REDACTED_SECRET: "a quoted key",
    }

    async def scenario():
        first = _build(SQLiteSessionStore(path))
        pending = await first.propose_tool_call(
            "researcher", "file_issue", arguments, session_id="quoted-marker"
        )
        await first.aclose()

        second = _build(SQLiteSessionStore(path))
        events = await _drain(
            second.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
        )
        await second.aclose()
        return pending, events

    pending, events = asyncio.run(scenario())
    assert pending.status is ToolCallProposalStatus.PENDING_APPROVAL
    assert ToolCallProposalOutcome.from_events(events).status is ToolCallProposalStatus.COMPLETED
    assert [arguments] == FILED


def test_proposal_redacted_in_the_transcript_is_never_raised() -> None:
    secret = "sk-live-proposal-canary"

    async def scenario():
        app = _build(secret_redactor=SecretRedactor(secret))
        # Unlike propose_tool_call, the request builder does not refuse a
        # secret, so the transcript records this proposal redacted.
        request = tool_call_proposal_request(
            "researcher",
            "file_issue",
            {"title": "Stored title", "body": f"{REDACTED_SECRET} and {secret}"},
        )
        events = await _drain(app.run(request))
        await app.aclose()
        return events

    events = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_FAILED
    assert "redacted in the session transcript" in events[-1].payload["error"]
    assert not any(event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED for event in events)
    assert FILED == []


def test_proposal_message_tells_a_quoted_marker_from_a_redaction() -> None:
    secret = "sk-live-proposal-canary"
    provider = ToolCallProposalProvider()
    arguments = {"body": f"{REDACTED_SECRET} {secret}", REDACTED_SECRET: [REDACTED_SECRET]}
    proposal = proposal_message(tool_name="file_issue", arguments=arguments, tool_call_id="c")
    [part] = proposal.content
    assert REDACTED_SECRET not in part.text

    async def stream(message):
        request = ModelRequest(model="tool-proposal", messages=[message])
        return [event async for event in provider.stream(request)]

    raised = asyncio.run(stream(proposal))
    assert raised[0] == ModelStreamEvent.tool_call(name="file_issue", arguments=arguments, id="c")
    redacted = Message.text("user", SecretRedactor(secret).redact_text(part.text))
    with pytest.raises(ModelProviderError, match="redacted") as refused:
        asyncio.run(stream(redacted))
    assert refused.value.retryable is False
    # A short secret inside the escape breaks the JSON; that is still a
    # redacted proposal, never "nothing was proposed".
    broken = Message.text("user", SecretRedactor("005bRED").redact_text(part.text))
    with pytest.raises(ModelProviderError, match="redacted"):
        asyncio.run(stream(broken))
    # Another part that merely mentions the envelope key and the marker is
    # context, not a proposal.
    note = TextPart(text=f'Notes: "cayu_tool_call_proposal" may quote {REDACTED_SECRET}.')
    with_note = Message(role="user", content=[note, part])
    assert asyncio.run(stream(with_note))[0] == raised[0]


@pytest.mark.parametrize("secret", ["SECRET", "005bRED"])
def test_secret_inside_the_stored_marker_escape_is_refused_before_any_session(
    secret: str,
) -> None:
    app = _build(secret_redactor=SecretRedactor(secret))
    arguments = {"title": "Stored title", "body": f"quote {REDACTED_SECRET}"}

    async def scenario():
        with pytest.raises(ValueError, match="altered by secret redaction"):
            await app.propose_tool_call("researcher", "file_issue", arguments)
        page = await app.session_store.list_sessions()
        await app.aclose()
        return page

    assert asyncio.run(scenario()).sessions == []


def test_failed_proposal_session_reports_its_error_as_the_reason() -> None:
    secret = "sk-live-proposal-canary"

    async def scenario():
        app = _build(secret_redactor=SecretRedactor(secret))
        # Unlike propose_tool_call, the request builder does not refuse a
        # secret. The transcript records the proposal redacted, so the session
        # fails instead of raising the call.
        request = tool_call_proposal_request("researcher", "file_issue", {"title": secret})
        events = await _drain(app.run(request))
        await app.aclose()
        return events

    events = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_FAILED
    error = events[-1].payload["error"]
    assert type(error) is str and secret not in error
    outcome = ToolCallProposalOutcome.from_events(events)
    assert outcome.status is ToolCallProposalStatus.UNSETTLED
    assert outcome.reason == error
    assert FILED == []


def test_closed_pending_proposal_reports_the_close_and_not_a_loss() -> None:
    async def scenario():
        app = _build()
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        await app.close_session(
            pending.session_id,
            reason="Newer evidence replaced it.",
            closed_by=ResolutionActor(subject="proposer", claims={"role": "admin"}),
            waiting_on=pending.approval_id,
        )
        outcome = await app.read_tool_call_proposal(pending.session_id)
        events = await app.session_store.load_events(pending.session_id)
        await app.aclose()
        return outcome, events

    outcome, events = asyncio.run(scenario())
    [failed] = [event for event in events if event.type is EventType.SESSION_FAILED]
    assert outcome is not None and outcome.status is ToolCallProposalStatus.CLOSED
    assert outcome.reason == "Newer evidence replaced it."
    assert outcome.closed_by == ResolutionActor(subject="proposer")
    assert outcome.closed_at == failed.timestamp and outcome.abandoned
    assert outcome.decided_by is None and outcome.decided_at is None
    assert ToolCallProposalOutcome.from_events(events).status is ToolCallProposalStatus.CLOSED
    # Finishing a stopped close may publish its failure again; it reads the same.
    assert ToolCallProposalOutcome.from_events([*events, failed]).closed_at == outcome.closed_at
    assert FILED == []


def test_close_after_the_call_started_stays_unsettled() -> None:
    async def scenario():
        app = _build()
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        await _drain(
            app.resolve_tool_approval(
                _resolution(
                    pending,
                    ToolApprovalDecision.APPROVE,
                    resolved_by=ResolutionActor(subject="ada"),
                )
            )
        )
        events = await app.session_store.load_events(pending.session_id)
        other = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        await app.close_session(other.session_id, reason="Given up.")
        closed = await app.session_store.load_events(other.session_id)
        await app.aclose()
        return events, next(e for e in closed if e.type is EventType.SESSION_FAILED)

    events, close = asyncio.run(scenario())

    def outcome_after(event_type, failure):
        cut = next(index for index, event in enumerate(events) if event.type is event_type)
        return ToolCallProposalOutcome.from_events([*events[: cut + 1], failure])

    # Approved, and closed before it ran: nothing happened, and both people are named.
    approved = outcome_after(EventType.TOOL_CALL_APPROVED, close)
    assert approved.status is ToolCallProposalStatus.CLOSED
    assert approved.decided_by == ResolutionActor(subject="ada")
    # It may have had its effect, so the close doesn't make it safe to raise again.
    started = outcome_after(EventType.TOOL_CALL_STARTED, close)
    assert started.status is ToolCallProposalStatus.UNSETTLED
    assert started.reason == "Given up." and started.closed_at == close.timestamp
    assert started.abandoned
    # A worker's failure is no close, and the session can still be recovered.
    lost = close.model_copy(update={"payload": {"error": "Worker stopped."}})
    crashed = outcome_after(EventType.TOOL_CALL_APPROVED, lost)
    assert crashed.status is ToolCallProposalStatus.UNSETTLED
    assert crashed.reason == "Worker stopped."
    assert crashed.closed_at is None and not crashed.abandoned


@pytest.mark.parametrize("decision", list(ToolApprovalDecision))
def test_outcome_names_who_decided_and_when(decision) -> None:
    async def scenario():
        app = _build()
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        assert pending.decided_by is None and pending.decided_at is None
        actor = ResolutionActor(subject="ada", tenant="acme", claims={"role": "admin"})
        await _drain(app.resolve_tool_approval(_resolution(pending, decision, resolved_by=actor)))
        outcome = await app.read_tool_call_proposal(pending.session_id)
        events = await app.session_store.load_events(pending.session_id)
        await app.aclose()
        return outcome, events

    outcome, events = asyncio.run(scenario())
    decided = (EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_APPROVAL_DENIED)
    [event] = [event for event in events if event.type in decided]
    assert outcome is not None
    assert outcome.decided_by == ResolutionActor(subject="ada", tenant="acme")
    assert outcome.decided_at == event.timestamp
    assert not outcome.abandoned and outcome.closed_at is None


class FileIssueV2(FileIssue):
    spec = FileIssue.spec.model_copy(
        update={
            "execution_profile_identity": ExecutionProfileBehaviorIdentity(
                name="tests:proposals:file-issue", behavior_version="2", implementation_version="1"
            )
        }
    )


def _approving(
    store,
    *tools: Tool,
    agent: str = "researcher",
    prompt=None,
    policy=None,
    context_policy=None,
    **kwargs,
) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False, **kwargs)
    app.register_agent(
        AgentSpec(name=agent, model="unconfigured-model", system_prompt=prompt),
        tools=list(tools),
        tool_policy=policy or AlwaysRequireApprovalToolPolicy(tools=["file_issue"]),
        context_policy=context_policy,
    )
    return app


def test_waiting_call_a_new_build_cannot_run_says_so(tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        first = _approving(SQLiteSessionStore(path), FileIssue())
        pending = await first.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        await first.aclose()

        async def read(app):
            outcome = await app.read_tool_call_proposal(pending.session_id)
            assert outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
            return outcome.approval_refusal

        same = _approving(SQLiteSessionStore(path), FileIssue())
        assert await read(same) is None
        await same.aclose()
        renamed = _approving(SQLiteSessionStore(path), FileIssue(), agent="writer")
        assert "researcher" in (await read(renamed) or "")
        await renamed.aclose()

        changed = _approving(SQLiteSessionStore(path), FileIssueV2())
        before = await changed.session_store.load_events(pending.session_id)
        refusal = await read(changed)
        assert await changed.session_store.load_events(pending.session_id) == before
        # The prediction is what an approval meets, and the call still waits after it.
        with pytest.raises(ExecutionProfileMismatchError, match="tool_implementations"):
            await _drain(
                changed.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
            )
        assert await read(changed) == refusal
        # A denial still settles it, and then there is nothing left to refuse.
        await _drain(
            changed.resolve_tool_approval(
                _resolution(
                    pending,
                    ToolApprovalDecision.DENY,
                    reason="No.",
                    resolved_by=ResolutionActor(subject="ada"),
                )
            )
        )
        denied = await changed.read_tool_call_proposal(pending.session_id)
        await changed.aclose()
        return refusal, denied

    refusal, denied = asyncio.run(scenario())
    assert refusal is not None and "tool_implementations" in refusal
    assert "finalization" not in refusal
    assert denied.status is ToolCallProposalStatus.DENIED and denied.reason == "No."
    assert denied.decided_by == ResolutionActor(subject="ada")
    assert denied.approval_refusal is None and denied.closed_at is None
    assert FILED == []


@pytest.mark.parametrize("configured", [False, True])
def test_cayu_upgrade_is_refused_only_under_a_profile_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    """The prediction agrees with what the approval then does."""

    async def scenario():
        path = tmp_path / "sessions.sqlite"
        first = _approving(SQLiteSessionStore(path), FileIssue())
        pending = await first.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        await first.aclose()
        monkeypatch.setattr(
            "cayu.runtime._execution_profile_continuation._runtime_version", lambda: "999.0.0"
        )
        policy = {"execution_profile_policy": AdoptWhenAsked()} if configured else {}
        second = _approving(SQLiteSessionStore(path), FileIssue(), **policy)
        outcome = await second.read_tool_call_proposal(pending.session_id)
        try:
            await _drain(
                second.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
            )
            refused = False
        except ExecutionProfileMismatchError:
            refused = True
        await second.aclose()
        return outcome, refused

    outcome, refused = asyncio.run(scenario())
    assert refused is configured
    assert (outcome.approval_refusal is not None) is configured
    assert len(FILED) == (0 if configured else 1)


def test_prompt_change_does_not_refuse_the_approval(tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        first = _approving(SQLiteSessionStore(path), FileIssue(), prompt="Old words.")
        pending = await first.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        await first.aclose()
        second = _approving(SQLiteSessionStore(path), FileIssue(), prompt="New words.")
        outcome = await second.read_tool_call_proposal(pending.session_id)
        await _drain(
            second.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
        )
        await second.aclose()
        return outcome

    assert asyncio.run(scenario()).approval_refusal is None
    assert FILED == [{"title": "Issue"}]


def test_expired_approval_is_refused_by_any_profile_change(tmp_path: Path) -> None:
    """Approving an expired call denies it, and a denial compares the whole profile."""

    async def scenario():
        path = tmp_path / "sessions.sqlite"
        policy = AlwaysRequireApprovalToolPolicy(expires_in_seconds=3600)
        first = _approving(SQLiteSessionStore(path), FileIssue(), policy=policy)
        pending = await first.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        await first.aclose()
        second = _approving(
            SQLiteSessionStore(path),
            FileIssue(),
            policy=policy,
            context_policy=MessageWindowContextPolicy(max_messages=7),
        )
        in_time = await second.read_tool_call_proposal(pending.session_id)
        now = second._clock()
        second._clock = lambda: now + timedelta(hours=2)
        late = await second.read_tool_call_proposal(pending.session_id)
        await second.aclose()
        return in_time, late

    in_time, late = asyncio.run(scenario())
    assert in_time.approval_refusal is None
    assert late.status is ToolCallProposalStatus.PENDING_APPROVAL
    assert "context_selection" in (late.approval_refusal or "")


class Search(FileIssue):
    spec = FileIssue.spec.model_copy(update={"name": "search", "effect": ToolEffect.NONE})


def test_reordered_tools_read_as_a_changed_profile(tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        first = _approving(SQLiteSessionStore(path), Search(), FileIssue())
        pending = await first.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        await first.aclose()
        second = _approving(SQLiteSessionStore(path), FileIssue(), Search())
        outcome = await second.read_tool_call_proposal(pending.session_id)
        with pytest.raises(ExecutionProfileMismatchError):
            await _drain(
                second.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
            )
        await second.aclose()
        return outcome

    outcome = asyncio.run(scenario())
    assert outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
    assert "direct_tools" in (outcome.approval_refusal or "")


def test_actor_altered_by_redaction_is_left_out() -> None:
    async def scenario():
        store = InMemorySessionStore()
        app = _build(store)
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        await app.close_session(
            pending.session_id,
            reason="Gone.",
            closed_by=ResolutionActor(subject="ada", source=ResolutionActorSource.REQUEST),
        )
        redacting = _build(store, secret_redactor=SecretRedactor("request"))
        outcome = await redacting.read_tool_call_proposal(pending.session_id)
        await app.aclose()
        return outcome

    outcome = asyncio.run(scenario())
    assert outcome.status is ToolCallProposalStatus.CLOSED
    assert outcome.closed_by is None and outcome.closed_at is not None


def test_session_abandoned_after_its_failure_reads_as_abandoned() -> None:
    """Abandoning it publishes no second failure, so only its record says so."""

    async def scenario():
        store = InMemorySessionStore()
        app = _build(store)
        request = tool_call_proposal_request(
            "researcher", "file_issue", {"title": "Stored title"}, session_id="failed"
        )
        await store.create(
            request,
            identity=SessionIdentity(
                provider_name=TOOL_CALL_PROPOSAL_PROVIDER_NAME, model="tool-proposal"
            ),
        )
        round_ids = {
            "model_step_id": "mstep_" + "a" * 32,
            "model_attempt_id": "matt_" + "a" * 32,
            "tool_round_id": "tround_" + "a" * 32,
        }
        await store.append_events(
            "failed",
            [
                Event(
                    type=EventType.TOOL_CALL_STARTED,
                    session_id="failed",
                    tool_name="file_issue",
                    payload={**round_ids, "tool_call_id": "call"},
                ),
                Event(
                    type=EventType.SESSION_FAILED,
                    session_id="failed",
                    payload={"error": "Worker stopped."},
                ),
            ],
        )
        call = _pending_call("call", "file_issue", arguments={"title": "Stored title"})
        await store.checkpoint(
            "failed",
            {
                "pending_tool_round": {
                    **round_ids,
                    "agent_name": "researcher",
                    "tool_calls": [call],
                }
            },
        )
        await store.update_status("failed", SessionStatus.FAILED)
        before = await app.read_tool_call_proposal("failed")
        await app.abandon_session("failed")
        after = await app.read_tool_call_proposal("failed")
        await app.aclose()
        return before, after

    before, after = asyncio.run(scenario())
    assert before.status is after.status is ToolCallProposalStatus.UNSETTLED
    assert before.reason == after.reason == "Worker stopped."
    assert (before.abandoned, after.abandoned) == (False, True)


def test_stranded_proposal_is_raised_again_once(tmp_path: Path) -> None:
    """The guide's recipe, with two workers and one that died after its close."""

    guide = Path(cayu.__file__).parent / "guides" / "long-running.md"
    [recipe] = [
        block
        for block in re.findall(r"```python\n(.*?)```", guide.read_text("utf-8"), re.DOTALL)
        if "async def current_proposal" in block
    ]
    namespace: dict = {}
    exec(compile(recipe, "long-running", "exec"), namespace)
    current_proposal = namespace["current_proposal"]

    async def scenario():
        path = tmp_path / "sessions.sqlite"
        first = _approving(SQLiteSessionStore(path), FileIssue())
        for session_id in ("shared", "died"):
            await first.propose_tool_call(
                "researcher", "file_issue", {"title": "Issue"}, session_id=session_id
            )
        await first.aclose()
        app = _approving(SQLiteSessionStore(path), FileIssueV2())

        async def propose(session_id):
            return await app.propose_tool_call(
                "researcher", "file_issue", {"title": "Issue"}, session_id=session_id
            )

        async def dies(session_id):
            raise RuntimeError("worker died")

        raced = await asyncio.gather(
            *(current_proposal(app, "shared", propose) for _ in range(2)), return_exceptions=True
        )
        with pytest.raises(RuntimeError, match="worker died"):
            await current_proposal(app, "died", dies)
        recovered = await current_proposal(app, "died", propose)
        again = await current_proposal(app, "shared", propose)
        waiting = await app.session_store.query_pending_actions(PendingActionQuery())
        await app.aclose()
        return raced, recovered, again, waiting

    raced, recovered, again, waiting = asyncio.run(scenario())
    assert any(isinstance(item, ToolCallProposalOutcome) for item in raced)
    assert recovered.session_id == "died-again" and again.session_id == "shared-again"
    for outcome in (recovered, again):
        assert outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
        assert outcome.approval_refusal is None
    assert sorted(action.session.id for action in waiting.actions) == ["died-again", "shared-again"]


class AdoptWhenAsked(ExecutionProfilePolicy):
    identity = "tests:proposals:adopt-when-asked"

    async def decide(self, request):
        return ExecutionProfilePolicyResult(
            action=ExecutionProfilePolicyAction.ADOPT,
            reason="Reviewed.",
            authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
        )


def test_provider_finds_the_proposal_beside_context_policy_parts() -> None:
    from cayu.memory.context import _overlay_manifest

    provider = ToolCallProposalProvider()
    proposal = proposal_message(
        tool_name="file_issue", arguments={"title": "Stored title"}, tool_call_id="call-1"
    )
    [enriched] = _overlay_manifest([proposal], anchor_index=0, manifest_text="Recalled notes.")
    assert len(enriched.content) == 2

    async def stream():
        request = ModelRequest(model="tool-proposal", messages=[enriched])
        return [event async for event in provider.stream(request)]

    assert asyncio.run(stream())[0] == ModelStreamEvent.tool_call(
        name="file_issue", arguments={"title": "Stored title"}, id="call-1"
    )


def test_watcher_registration_refuses_subclasses_that_delivery_would_reject() -> None:
    class CustomWatcher(EventWatcher):
        pass

    custom = CustomWatcher(name="custom", query=EventQuery(), handler=lambda context: None)
    app = _build()
    with pytest.raises(TypeError, match="requires an EventWatcher"):
        app.register_event_watcher(custom)
    with pytest.raises(TypeError, match="EventWatcher instances"):
        asyncio.run(serve_event_watchers(app, asyncio.Event(), watchers=[custom]))
    asyncio.run(app.aclose())


def test_backlogged_watcher_does_not_starve_later_watchers() -> None:
    order: list[str] = []

    async def scenario():
        stop = asyncio.Event()

        def outcomes(context) -> None:
            order.append("outcomes")
            stop.set()

        app = _build()
        for _ in range(3):
            await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        total = len(await app.session_store.query_events(EventQuery()))
        app.register_event_watcher(
            EventWatcher(name="busy", query=EventQuery(), handler=lambda c: order.append("busy"))
        )
        app.register_event_watcher(
            EventWatcher(
                name="outcomes",
                query=EventQuery(event_types=(EventType.TOOL_CALL_APPROVAL_REQUESTED,)),
                handler=outcomes,
            )
        )
        await asyncio.wait_for(
            serve_event_watchers(app, stop, poll_interval_seconds=0.05, limit=2), 10
        )
        await app.aclose()
        return total

    total = asyncio.run(scenario())
    # The later watcher ran in the first pass, long before the backlog drained.
    assert order.index("outcomes") <= 2 < total


def test_failing_watcher_is_retried_at_the_poll_interval_while_others_progress() -> None:
    attempts: list[float] = []

    def flaky(context) -> None:
        attempts.append(time.monotonic())  # Synchronous handlers run in a thread.
        raise RuntimeError("downstream unavailable")

    async def scenario():
        app = _build()
        for _ in range(3):
            await app.propose_tool_call("researcher", "file_issue", {"title": "Stored title"})
        app.register_event_watcher(
            EventWatcher(name="busy", query=EventQuery(), handler=lambda c: None, batch_size=1)
        )
        app.register_event_watcher(
            EventWatcher(
                name="flaky",
                query=EventQuery(event_types=(EventType.TOOL_CALL_APPROVAL_REQUESTED,)),
                handler=flaky,
            )
        )
        stop = asyncio.Event()
        loop = asyncio.create_task(serve_event_watchers(app, stop, poll_interval_seconds=0.3))
        async with asyncio.timeout(10):
            while len(attempts) < 2:
                await asyncio.sleep(0.01)
        stop.set()
        await asyncio.wait_for(loop, 5)
        await app.aclose()

    asyncio.run(scenario())
    assert attempts[1] - attempts[0] >= 0.25


def test_secret_inside_an_immutable_json_array_is_refused() -> None:
    secret = "sk-live-canary"
    app = _build(secret_redactor=SecretRedactor(secret))
    # Tool results hold their JSON in Cayu's immutable mappings and arrays.
    frozen = ToolResult(content="x", structured={"items": [secret]}).structured
    assert frozen is not None and type(frozen["items"]) is not list

    async def scenario():
        with pytest.raises(ValueError, match="registered secret"):
            await app.propose_tool_call("researcher", "file_issue", frozen)
        page = await app.session_store.list_sessions()
        await app.aclose()
        return page

    assert asyncio.run(scenario()).sessions == []


class RefusingContextPolicy(ContextPolicy):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:proposals:refusing-context", behavior_version="1", implementation_version="1"
    )

    async def build(self, request):
        raise ValueError("This policy only builds requests a model reads.")


def _adaptive() -> AdaptiveCompactionContextPolicy:
    return AdaptiveCompactionContextPolicy(
        compactor=ModelCompactor(
            provider=ScriptedModelProvider([], name="openai"), model="gpt-6-astra"
        )
    )


def _monthly_budget(**fields) -> BudgetPolicy:
    """A strict agent budget: a step the price book does not price is refused."""

    return BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="agent",
                key="researcher",
                max_estimated_cost=100,
                pricing=default_price_book(),
                window=BudgetWindow.calendar(period="month"),
                **fields,
            ),
        )
    )


def _priced_app(path: Path, context_policy, budget_policy) -> CayuApp:
    app = CayuApp(
        session_store=SQLiteSessionStore(path),
        budget_ledger=SQLiteBudgetLedger(path.with_name("budgets.sqlite")),
        enable_logging=False,
        budget_policy=budget_policy,
    )
    app.register_provider(ScriptedModelProvider([], name="openai"), default=True)
    app.register_agent(
        AgentSpec(name="researcher", model="gpt-6-astra"),
        tools=[FileIssue()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["file_issue"]),
        context_policy=context_policy,
    )
    return app


@pytest.mark.parametrize("restart", [False, True], ids=["same-app", "restarted"])
@pytest.mark.parametrize(
    ("context_policy", "budget_policy"),
    [
        pytest.param(_adaptive, lambda: None, id="unsized-model"),
        pytest.param(RefusingContextPolicy, lambda: None, id="refusing-policy"),
        pytest.param(lambda: None, _monthly_budget, id="strict-budget"),
        pytest.param(
            lambda: None,
            lambda: _monthly_budget(
                reservation=BudgetReservation(
                    max_input_tokens=1000, max_output_tokens=1000, max_web_search_calls=1
                )
            ),
            id="strict-budget-reserving-web-search",
        ),
        pytest.param(_adaptive, _monthly_budget, id="both"),
    ],
)
def test_proposal_needs_no_context_window_and_no_price(
    tmp_path: Path, context_policy, budget_policy, restart: bool
) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app = _priced_app(path, context_policy(), budget_policy())
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        assert pending.status is ToolCallProposalStatus.PENDING_APPROVAL, pending.reason
        assert FILED == []
        if restart:
            await app.aclose()
            app = _priced_app(path, context_policy(), budget_policy())
        # The policy and the budget are checked again before the tool and after it.
        events = await _drain(
            app.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
        )
        settled = await app.read_tool_call_proposal(pending.session_id)
        cost = await app.get_session_cost(pending.session_id, default_price_book())
        await app.aclose()
        return events, settled, cost

    events, settled, cost = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
    assert settled.status is ToolCallProposalStatus.COMPLETED
    assert FILED == [{"title": "Issue"}]
    assert cost.total_cost == 0 and cost.unpriced_model_steps == 0


def _oversized_file(artifact_id: str) -> dict:
    return file_attachment(
        artifact_id=artifact_id,
        kind="document",
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=DEFAULT_MAX_FILE_ATTACHMENT_BYTES + 1,
    )


class AttachReport(FileIssue):
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        FILED.append(dict(args))
        return ToolResult(content="Attached.", artifacts=[_oversized_file("art_result")])


def test_proposal_steps_resolve_no_files() -> None:
    """No model reads them, so a file no request could carry does not fail the session."""

    async def scenario():
        app = _approving(InMemorySessionStore(), AttachReport())
        pending = await app.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        approved = await _drain(
            app.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
        )
        # A file a person sends into the finished session is not read either.
        resumed = await _drain(
            app.resume(
                ResumeRequest(
                    session_id=pending.session_id,
                    messages=[
                        Message(
                            role="user",
                            content=(FilePart(attachment=_oversized_file("art_prompt")),),
                        )
                    ],
                )
            )
        )
        transcript = await app.session_store.load_transcript(pending.session_id)
        await app.aclose()
        return approved, resumed, transcript

    approved, resumed, transcript = asyncio.run(scenario())
    assert FILED == [{"title": "Issue"}]
    assert approved[-1].type is EventType.SESSION_COMPLETED, approved[-1].payload
    assert resumed[-1].type is EventType.SESSION_COMPLETED, resumed[-1].payload
    # The transcript keeps both.
    parts = [part for message in transcript for part in message.content]
    assert [p.artifacts[0]["artifact_id"] for p in parts if isinstance(p, ToolResultPart)] == [
        "art_result"
    ]
    assert [p.attachment["artifact_id"] for p in parts if isinstance(p, FilePart)] == ["art_prompt"]


class RecordNote(FileIssue):
    """A tool with no external effect, which common-root admission lets run."""

    spec = FileIssue.spec.model_copy(update={"effect": ToolEffect.NONE})


def _pinned_app(path: Path, *, provider: ScriptedModelProvider | None = None, **pins) -> CayuApp:
    """An app whose every dispatch is bound to one root budget with ``pins``."""

    limit = BudgetLimit(
        scope="causal",
        key="root",
        max_estimated_cost=100,
        pricing=default_price_book(),
        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
    )
    binding = BudgetBinding(
        binding_id="binding",
        application_scope="app",
        initiator="person",
        sponsor="team",
        purpose="proposals",
        root_budget_id="root",
        limits=(limit,),
        ledger_owner="ledger",
        receiver_id="receiver",
        receiver_generation=1,
        allowance=2,
        retention_policy="conservative",
        settlement_policy="exact-or-conservative",
        **pins,
    )

    class Receiver:
        async def resolve_budget_binding(self, *, request):
            return binding

    app = CayuApp(
        session_store=SQLiteSessionStore(path),
        budget_ledger=SQLiteBudgetLedger(path.with_name("budgets.sqlite")),
        budget_binding_receiver=Receiver(),
        enable_common_root_budget_binding=True,
        enable_logging=False,
    )
    app.register_provider(provider or ScriptedModelProvider([], name="openai"), default=True)
    app.register_agent(
        AgentSpec(name="researcher", model="gpt-6-astra"),
        tools=[RecordNote()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["file_issue"]),
    )
    return app


@pytest.mark.parametrize("restart", [False, True], ids=["same-app", "restarted"])
@pytest.mark.parametrize(
    "pins",
    [
        {"provider_name": "openai", "model": "gpt-6-astra"},
        {"provider_name": "openai"},
        {"model": "gpt-6-astra"},
    ],
    ids=["provider-and-model", "provider", "model"],
)
def test_proposal_runs_under_a_budget_binding_pinned_to_a_model(
    tmp_path: Path, pins, restart: bool
) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app = _pinned_app(path, **pins)
        pending = await app.propose_tool_call(
            "researcher", "file_issue", {"title": "Issue"}, causal_budget_id="root"
        )
        assert pending.status is ToolCallProposalStatus.PENDING_APPROVAL, pending.reason
        assert FILED == []
        if restart:
            await app.aclose()
            app = _pinned_app(path, **pins)
        events = await _drain(
            app.resolve_tool_approval(_resolution(pending, ToolApprovalDecision.APPROVE))
        )
        stored = await app.session_store.load_events(pending.session_id)
        records = [
            await app.budget_ledger.load_reservation(event.payload["reservation_id"])
            for event in stored
            if event.type is EventType.BUDGET_RESERVED
        ]
        await app.aclose()
        return events, records

    events, records = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
    assert FILED == [{"title": "Issue"}]
    # Both steps stay bound to the root and settle there at zero.
    assert [(r.status, r.reserved_amount, r.actual_amount) for r in records] == [
        ("reconciled", 0, 0),
        ("reconciled", 0, 0),
    ]
    assert {r.settlement_event_payload["budget_binding_id"] for r in records} == {"binding"}


def test_a_pinned_environment_still_applies_to_a_proposal(tmp_path: Path) -> None:
    async def scenario():
        app = _pinned_app(tmp_path / "sessions.sqlite", environment_name="elsewhere")
        outcome = await app.propose_tool_call("researcher", "file_issue", {"title": "Issue"})
        await app.aclose()
        return outcome

    outcome = asyncio.run(scenario())
    assert outcome.status is not ToolCallProposalStatus.PENDING_APPROVAL
    assert outcome.reason == "Budget binding conflicts with the model dispatch identity."


def test_only_the_runtime_provider_is_exempt_from_a_pinned_model(tmp_path: Path) -> None:
    """A provider that bills as the runtime's own, or extends it, is still a model provider."""

    class Lookalike(ToolCallProposalProvider):
        name = "lookalike"

    async def scenario():
        app = _pinned_app(
            tmp_path / "sessions.sqlite",
            provider=Lookalike(),
            provider_name="openai",
            model="gpt-6-astra",
        )
        events = await _drain(
            app.run(
                cayu.RunRequest(agent_name="researcher", messages=[Message.text("user", "Go.")])
            )
        )
        await app.aclose()
        return events

    events = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_FAILED
    assert (
        events[-1].payload["error"] == "Budget binding conflicts with the model dispatch identity."
    )
