"""What a proposal reads as when its session stops before the call's own events say so."""

from __future__ import annotations

import asyncio
import re
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from itertools import permutations
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_continuation_deadlines import skip_ahead
from tests.core.test_deleted_session_repeats import _delete
from tests.core.test_tool_call_once import SendMail, _once
from tests.core.test_tool_call_once import _app as _mail_app

import cayu
from cayu import AgentSpec, CayuApp
from cayu.approvals import (
    ResolutionActor,
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolCallProposalOutcome,
    ToolCallProposalStatus,
)
from cayu.budgets import RunLimits
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded, task_event_deadline_scope
from cayu.events import Event, EventType
from cayu.observability import EventWatcher, run_event_watchers_until_idle
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.runtime import ExecutionProfileBehaviorIdentity, _tool_call_proposal_reader
from cayu.runtime._continuation_environment import ContinuationEnvironment
from cayu.sessions import EventQuery, InterruptSessionRequest, SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import open_application_stores
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, UserInputTool
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.vaults.redaction import SecretRedactor

__all__ = ["conformance_postgres_dsn", "session_store_case", "skip_ahead"]

ADA = ResolutionActor(subject="ada")
PENDING = ToolCallProposalStatus.PENDING_APPROVAL
UNSETTLED = ToolCallProposalStatus.UNSETTLED


class Pay(Tool):
    def __init__(self, version: str = "1", *, raises: bool = False) -> None:
        self.raises = raises
        self.declines: str | None = None
        self.runs = 0
        self.spec = ToolSpec(
            name="pay",
            description="Pay one invoice.",
            input_schema={"type": "object", "properties": {"invoice": {"type": "string"}}},
            effect=ToolEffect.EXTERNAL,
            max_terminal_payload_bytes=4096,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:reads:pay", behavior_version=version, implementation_version="1"
            ),
        )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.runs += 1
        if self.raises:
            raise RuntimeError("The bank did not answer.")
        if self.declines is not None and args.get("invoice") == self.declines:
            return ToolResult(content="Payment declined.", is_error=True)
        return ToolResult(content="Paid.")


def _read_between_writes(app: CayuApp, reader: CayuApp) -> list[ToolCallProposalOutcome]:
    """Read after each write of ``app`` that ends the wait, before the event that says so."""

    outcomes: list[ToolCallProposalOutcome] = []
    store = app._runtime_session_store

    def reading_after(write):
        async def written(*args, **kwargs):
            result = await write(*args, **kwargs)
            outcomes.append(await _read(reader))
            return result

        return written

    for name in ("transition_status_and_checkpoint", "apply_invocation_lifecycle_command"):
        setattr(store, name, reading_after(getattr(store, name)))
    return outcomes


def _app(store, tool: Tool | None = None, *, expires_in_seconds=None, **kwargs) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False, **kwargs)
    app.register_agent(
        AgentSpec(name="payer", model="unused"),
        tools=[tool or Pay(), UserInputTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(
            tools=["pay"], expires_in_seconds=expires_in_seconds
        ),
    )
    return app


async def _ask(app: CayuApp, **fields) -> ToolCallProposalOutcome:
    outcome = await app.propose_tool_call(
        "payer", "pay", {"invoice": "7"}, session_id="invoice-7", **fields
    )
    assert outcome.status is PENDING
    return outcome


async def _question(app: CayuApp) -> None:
    await app.propose_tool_call("payer", "ask_user", {"question": "Which?"}, session_id="invoice-7")


async def _read(app: CayuApp) -> ToolCallProposalOutcome:
    outcome = await app.read_tool_call_proposal("invoice-7")
    assert outcome is not None
    return outcome


async def _drain(stream) -> None:
    async with aclosing(stream):
        async for _ in stream:
            pass


async def _decide(app: CayuApp, asked: ToolCallProposalOutcome, decision: str, **fields) -> None:
    await _drain(
        app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=asked.session_id,
                approval_id=asked.approval_id or "",
                tool_round_id=asked.tool_round_id or "",
                tool_call_id=asked.tool_call_id or "",
                decision=ToolApprovalDecision(decision),
                resolved_by=ADA,
                **fields,
            )
        )
    )


async def _stop(app: CayuApp) -> None:
    await _drain(
        app.interrupt_session(InterruptSessionRequest(session_id="invoice-7", reason="Stop."))
    )


async def _pass_deadline(store) -> None:
    session = await store.load("invoice-7")
    await store.replace_execution_deadline(
        "invoice-7",
        ExecutionDeadline(expires_at=datetime.now(UTC) + timedelta(seconds=0.2)),
        expected_session_instance_id=session.instance_id,
        expected_run_epoch=session.run_epoch,
    )
    await asyncio.sleep(0.3)


def test_approval_stopped_by_a_run_limit_names_who_approved() -> None:
    async def scenario():
        tool = Pay()
        app = _app(InMemorySessionStore(), tool)
        asked = await _ask(app, limits=RunLimits(max_elapsed_seconds=3600, scope="session"))
        now = datetime.now(UTC)
        app._run_limit_controller._clock = lambda: now + timedelta(hours=2)
        await _decide(app, asked, "approve", reason="Checked.")
        outcome = await _read(app)
        events = await app.session_store.load_events("invoice-7")
        await app.aclose()
        return tool, outcome, events

    tool, outcome, events = asyncio.run(scenario())
    assert not any(event.type is EventType.TOOL_CALL_APPROVED for event in events)
    [resumed] = [event for event in events if event.type is EventType.SESSION_RESUMED]
    assert outcome.status is ToolCallProposalStatus.FAILED and tool.runs == 0
    assert outcome.decision == "approved"
    assert (outcome.decided_by, outcome.decided_at) == (ADA, resumed.timestamp)
    assert outcome.decision_reason == "Checked." != outcome.reason


@pytest.mark.parametrize(("decision", "expected"), [("approve", "approved"), ("deny", "denied")])
def test_decision_cut_off_before_the_calls_events_no_longer_waits(decision, expected) -> None:
    async def scenario():
        app = _app(InMemorySessionStore())
        await _decide(app, await _ask(app), decision)
        events = await app.session_store.load_events("invoice-7")
        await app.aclose()
        return events

    events = asyncio.run(scenario())
    [cut] = [i for i, event in enumerate(events) if event.type is EventType.SESSION_RESUMED]
    pending = ToolCallProposalOutcome.from_events(events[:cut])
    assert pending.status is PENDING and pending.decision is None
    outcome = ToolCallProposalOutcome.from_events(events[: cut + 1])
    assert outcome.status is UNSETTLED and outcome.decision == expected
    assert (outcome.decided_by, outcome.decided_at) == (ADA, events[cut].timestamp)
    # The call's own decision event is the one that counts once it is there.
    [own] = [
        e for e in events if e.type.value in ("tool.call.approved", "tool.call.approval_denied")
    ]
    settled = ToolCallProposalOutcome.from_events(events)
    assert settled.decision == expected and settled.decided_at == own.timestamp


def test_expiry_cut_off_before_the_calls_events_is_no_ones_decision() -> None:
    async def scenario():
        app = _app(InMemorySessionStore(), expires_in_seconds=0.05)
        asked = await _ask(app)
        await asyncio.sleep(0.1)
        await _decide(app, asked, "approve")
        events = await app.session_store.load_events("invoice-7")
        await app.aclose()
        return events

    events = asyncio.run(scenario())
    [cut] = [i for i, event in enumerate(events) if event.type is EventType.SESSION_RESUMED]
    outcome = ToolCallProposalOutcome.from_events(events[: cut + 1])
    assert outcome.status is UNSETTLED and outcome.decision == "expired"
    assert outcome.decided_by is None and outcome.decided_at is None
    expired = ToolCallProposalOutcome.from_events(events)
    assert expired.status is ToolCallProposalStatus.EXPIRED and expired.decision == "expired"
    assert outcome.decision_reason is None and expired.decision_reason is None


def test_stopped_while_it_waited_reads_unsettled() -> None:
    async def scenario():
        store = InMemorySessionStore()
        app, reader = _app(store), _app(store)
        asked = await _ask(app)
        meanwhile = _read_between_writes(app, reader)
        await _stop(app)
        after = await _read(reader)
        events = ToolCallProposalOutcome.from_events(await store.load_events("invoice-7"))
        # What the reading says: there is nothing left to approve.
        with pytest.raises(RuntimeError, match="no pending tool approval"):
            await _decide(app, asked, "approve")
        await app.aclose()
        await reader.aclose()
        return meanwhile, after, events

    meanwhile, after, events = asyncio.run(scenario())
    assert meanwhile
    for outcome in (*meanwhile, after, events):
        assert outcome.status is UNSETTLED and outcome.approval_id
        assert outcome.decision is None and outcome.decided_at is None and not outcome.abandoned


def test_deadline_that_passed_while_it_waited_refuses_the_approval() -> None:
    async def scenario():
        store = InMemorySessionStore()
        tool = Pay()
        app = _app(store, tool)
        hour = ExecutionDeadline(expires_at=datetime.now(UTC) + timedelta(hours=1))
        asked = await _ask(app, execution_deadline=hour)
        in_time = await _read(app)
        await _pass_deadline(store)
        late = await _read(app)
        with pytest.raises(ExecutionDeadlineExceeded):
            await _decide(app, asked, "approve")
        still = await _read(app)
        # The way out the refusal names.
        await _decide(app, asked, "approve", execution_deadline=hour)
        paid = await _read(app)
        await app.aclose()
        return tool, in_time, late, still, paid

    tool, in_time, late, still, paid = asyncio.run(scenario())
    assert in_time.status is late.status is still.status is PENDING
    assert in_time.approval_refusal is None
    assert "deadline passed" in (late.approval_refusal or "")
    assert still.approval_refusal == late.approval_refusal
    assert paid.status is ToolCallProposalStatus.COMPLETED and tool.runs == 1


async def _raised(app: CayuApp) -> None:
    await _decide(app, await _ask(app), "approve")


async def _stopped(app: CayuApp) -> None:
    await _ask(app)
    await _stop(app)


@pytest.mark.parametrize(
    ("before", "status"),
    [
        (_ask, ToolCallProposalStatus.CLOSED),
        (_question, ToolCallProposalStatus.CLOSED),
        (_stopped, ToolCallProposalStatus.CLOSED),
        # It may have been paid, so its close doesn't make it safe to ask again.
        (_raised, UNSETTLED),
    ],
    ids=["waiting", "question", "stopped", "outcome_unknown"],
)
def test_close_cut_off_before_its_event_reads_as_that_close(monkeypatch, before, status) -> None:
    async def scenario():
        store = InMemorySessionStore()
        app = _app(store, Pay(raises=True), secret_redactor=SecretRedactor("canary-value"))
        await before(app)

        async def dies(*args, **kwargs):
            raise RuntimeError("The process died.")

        with monkeypatch.context() as patch:
            patch.setattr(app._session_abandonment, "_finish", dies)
            with pytest.raises(RuntimeError, match="process died"):
                await app.close_session("invoice-7", reason="Not canary-value.", closed_by=ADA)
        session = await store.load("invoice-7")
        cut = await _read(app)
        await app.close_session("invoice-7", reason="Repeated.")
        finished = await _read(app)
        await app.aclose()
        return session, cut, finished

    session, cut, finished = asyncio.run(scenario())
    assert session.status is SessionStatus.FAILED
    assert cut.status is finished.status is status
    assert cut.closed_by == finished.closed_by == ADA
    assert cut.closed_at == session.updated_at and cut.abandoned
    assert cut.reason == finished.reason and "canary-value" not in (cut.reason or "")
    assert cut.approval_refusal is None
    assert cut.model_copy(update={"closed_at": finished.closed_at}) == finished


def test_denial_that_ends_its_session_reads_denied_before_its_event() -> None:
    async def scenario():
        store = InMemorySessionStore()
        first = _app(store)
        asked = await _ask(first)
        app, reader = _app(store, Pay("2")), _app(store, Pay("2"))
        meanwhile = _read_between_writes(app, reader)
        await _decide(app, asked, "deny", reason="Not this one.")
        after = await _read(reader)
        for each in (first, app, reader):
            await each.aclose()
        return meanwhile, after

    meanwhile, after = asyncio.run(scenario())
    assert after.status is ToolCallProposalStatus.DENIED
    assert after.decided_by == ADA and after.reason == "Not this one."
    assert (meanwhile[-1].decision_reason, after.decision_reason) == (
        "Not this one.",
        "Not this one.",
    )
    # Records of denials are kept by the time of the decision, so it must not move.
    between = meanwhile[-1]
    assert (between.status, between.decided_by, between.decided_at, between.reason) == (
        after.status,
        after.decided_by,
        after.decided_at,
        after.reason,
    )
    assert between.abandoned and between.approval_id


@pytest.mark.parametrize(
    ("decision", "status"),
    [("approve", ToolCallProposalStatus.COMPLETED), ("deny", ToolCallProposalStatus.DENIED)],
)
def test_decision_made_during_the_read_is_read(monkeypatch, tmp_path, decision, status) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app, reader = _app(SQLiteSessionStore(path)), _app(SQLiteSessionStore(path))
        asked = await _ask(app)
        load = reader.session_store.load_checkpoint

        async def decided_first(session_id):
            monkeypatch.undo()
            await _decide(app, asked, decision)
            return await load(session_id)

        monkeypatch.setattr(reader.session_store, "load_checkpoint", decided_first)
        outcome = await _read(reader)
        await app.aclose()
        await reader.aclose()
        return outcome

    outcome = asyncio.run(scenario())
    assert outcome.status is status and outcome.decided_by == ADA


class SlowPay(Pay):
    """Pays only once the test has looked."""

    def __init__(self) -> None:
        super().__init__()
        self.running, self.looked = asyncio.Event(), asyncio.Event()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.running.set()
        await self.looked.wait()
        return await super().run(ctx, args)


def test_an_approval_made_during_the_read_is_read_while_its_tool_runs(
    session_store_case, monkeypatch
) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        # A memory store lives in one process, so there both applications share it.
        shared = session_store_case[0] == "memory"
        other = store if shared else await _open_store(session_store_case)
        tool = SlowPay()
        app, reader = _app(store, tool), _app(other)
        asked = await _ask(app)
        refusal, approving = _tool_call_proposal_reader.approval_refusal, []

        async def approved_meanwhile(*args):
            monkeypatch.undo()
            approving.append(asyncio.create_task(_decide(app, asked, "approve")))
            await tool.running.wait()
            return await refusal(*args)

        # The reader has the events by now, and hasn't read the checkpoint yet.
        monkeypatch.setattr(_tool_call_proposal_reader, "approval_refusal", approved_meanwhile)
        during = await _read(reader)
        runs = tool.runs
        tool.looked.set()
        await approving[0]
        after = await _read(reader)
        for each in (app, reader):
            await each.aclose()
        for each in (store,) if shared else (store, other):
            await _close_store(each)
        return during, runs, after

    during, runs, after = asyncio.run(scenario())
    assert runs == 0 and during.status is UNSETTLED
    assert during.decided_by == ADA and during.approval_refusal is None
    assert after.status is ToolCallProposalStatus.COMPLETED
    assert during.decided_at == after.decided_at is not None


@pytest.mark.parametrize(("decision", "expected"), [("approve", "approved"), ("deny", "denied")])
@pytest.mark.parametrize("expired", [False, True], ids=["in_time", "expired"])
def test_a_stored_decision_is_read_before_any_event_says_so(decision, expected, expired) -> None:
    async def scenario():
        app = _app(InMemorySessionStore(), expires_in_seconds=0.05 if expired else 3600)
        asked = await _ask(app)
        if expired:
            await asyncio.sleep(0.1)
        before = datetime.now(UTC)
        meanwhile = _read_between_writes(app, app)
        await _decide(app, asked, decision)
        after = await _read(app)
        events = await app.session_store.load_events("invoice-7")
        await app.aclose()
        return before, meanwhile[0], after, events

    before, claimed, after, events = asyncio.run(scenario())
    [resumed] = [event for event in events if event.type is EventType.SESSION_RESUMED]
    assert claimed.status is UNSETTLED and not claimed.abandoned
    # Who decided isn't in the checkpoint. An expiry is nobody's decision.
    assert claimed.decided_by is None and claimed.approval_refusal is None
    if expired:
        assert claimed.decision == "expired" and after.decision == "expired"
        assert claimed.decided_at is None
    else:
        assert claimed.decision == expected and after.decision == expected
        assert before <= claimed.decided_at <= resumed.timestamp


def test_a_stored_decision_keeps_its_time_after_a_stop_that_no_event_explains(
    monkeypatch,
) -> None:
    async def scenario():
        store = InMemorySessionStore()
        app, operator = _app(store), _app(store)
        asked = await _ask(app)
        stops = []

        async def stopped_and_failed(self):
            stops.append(asyncio.create_task(_stop(operator)))
            while (await store.load("invoice-7")).status is not SessionStatus.INTERRUPTING:
                await asyncio.sleep(0.01)
            raise RuntimeError("The environment is gone.")
            yield

        monkeypatch.setattr(ContinuationEnvironment, "reconnect", stopped_and_failed)
        before = datetime.now(UTC)
        await _decide(app, asked, "approve")
        await asyncio.gather(*stops, return_exceptions=True)
        outcome = await _read(operator)
        events = await store.load_events("invoice-7")
        for each in (app, operator):
            await each.aclose()
        return before, outcome, events

    before, outcome, events = asyncio.run(scenario())
    assert not any(event.type is EventType.SESSION_RESUMED for event in events)
    assert events[-1].payload["interruption_type"] == "operator_requested"
    assert outcome.status is UNSETTLED and outcome.decision == "approved"
    assert outcome.decided_by is None
    assert outcome.decided_at is not None and before <= outcome.decided_at <= events[-1].timestamp


async def _changed_build(store) -> CayuApp:
    await _ask(_app(store))
    return _app(store, Pay("2"))


async def _late(store) -> CayuApp:
    app = _app(store)
    hour = ExecutionDeadline(expires_at=datetime.now(UTC) + timedelta(hours=1))
    await _ask(app, execution_deadline=hour)
    await _pass_deadline(store)
    return app


async def _waiting(store) -> CayuApp:
    app = _app(store)
    await _ask(app)
    return app


async def _expired_changed_build(store) -> CayuApp:
    await _ask(_app(store, expires_in_seconds=0.05))
    await asyncio.sleep(0.1)
    return _app(store, Pay("2"), expires_in_seconds=0.05)


async def _started(store) -> CayuApp:
    app = _app(store, Pay(raises=True))
    await _raised(app)
    return app


async def _deny(app: CayuApp) -> None:
    asked = await _read(app)
    await _decide(app, asked, "deny", reason="Not this one.")


async def _close(app: CayuApp) -> None:
    await app.close_session("invoice-7", reason="Given up.", closed_by=ADA)


async def _abandon(app: CayuApp) -> None:
    await app.abandon_session("invoice-7", reason="Nobody knows.", inactive_for_seconds=0)


def _said(outcome: ToolCallProposalOutcome) -> ToolCallProposalOutcome:
    # A denial's result is only in its event, a close is dated by its own, and each event
    # has its own public aliases of the call's identifiers.
    aliases = ("approval_id", "tool_round_id", "tool_call_id")
    assert all(getattr(outcome, name) for name in aliases)
    return outcome.model_copy(update=dict.fromkeys((*aliases, "result", "closed_at")))


@pytest.mark.parametrize(
    ("before", "end", "status"),
    [
        (_changed_build, _deny, ToolCallProposalStatus.DENIED),
        (_expired_changed_build, _deny, ToolCallProposalStatus.DENIED),
        (_late, _deny, ToolCallProposalStatus.DENIED),
        (_waiting, _close, ToolCallProposalStatus.CLOSED),
        (_started, _close, UNSETTLED),
        (_started, _abandon, UNSETTLED),
        (_waiting, _stop, UNSETTLED),
    ],
    ids=[
        "denied_changed_build",
        "denied_expired_changed_build",
        "denied_late",
        "closed",
        "closed_started",
        "abandoned",
        "stopped",
    ],
)
def test_an_ending_reads_the_same_whichever_of_its_events_are_there(
    monkeypatch, before, end, status
) -> None:
    async def scenario():
        store = InMemorySessionStore()
        app = await before(store)
        known = len(await store.load_events("invoice-7"))
        await end(app)
        whole = await _read(app)
        events = await _tool_call_proposal_reader._public_events(app, "invoice-7")
        added = [
            event
            for event in events[known:]
            if event.type
            in {
                EventType.TOOL_CALL_APPROVAL_DENIED,
                EventType.SESSION_FAILED,
                EventType.SESSION_INTERRUPTED,
            }
        ]
        read = []
        for count in range(len(added) + 1):
            for there in permutations(added, count):

                async def partly(app, session_id, there=there):
                    return [*events[:known], *there]

                monkeypatch.setattr(_tool_call_proposal_reader, "_public_events", partly)
                read.append(([event.type.value for event in there], await _read(app)))
        await app.aclose()
        return whole, added, read

    whole, added, read = asyncio.run(scenario())
    assert whole.status is status and len(added) == (2 if end is _deny else 1)
    assert whole.abandoned is (end is not _stop)
    assert (whole.decided_by, whole.closed_by) == (
        ADA if end is _deny or before is _started else None,
        ADA if end is _close else None,
    )
    assert whole.decision == (
        "denied" if end is _deny else "approved" if before is _started else None
    )
    for there, outcome in read:
        assert _said(outcome) == _said(whole), there


@pytest.mark.parametrize("before", [_changed_build, _late], ids=["changed_build", "late"])
def test_a_denial_finished_by_the_sweep_reads_as_that_denial(monkeypatch, before) -> None:
    """The sweep publishes ``session.failed`` alone; the repeated denial adds its own event."""

    async def scenario():
        store = InMemorySessionStore()
        app = await before(store)
        asked = await _read(app)

        async def dies(*args, **kwargs):
            raise RuntimeError("The process died.")

        with monkeypatch.context() as patch:
            patch.setattr(app._incomplete_recovery, "_publish_stranded_approval_denial", dies)
            with pytest.raises(RuntimeError, match="process died"):
                await _decide(app, asked, "deny", reason="Not this one.")
        read = [await _read(app)]
        await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        swept = {event.type for event in await store.load_events("invoice-7")}
        read.append(await _read(app))
        await _decide(app, asked, "deny", reason="Not this one.")
        types = [event.type for event in await store.load_events("invoice-7")]
        read.append(await _read(app))
        await app.aclose()
        return swept, types, read

    swept, types, read = asyncio.run(scenario())
    assert EventType.SESSION_FAILED in swept and EventType.TOOL_CALL_APPROVAL_DENIED not in swept
    assert types.index(EventType.SESSION_FAILED) < types.index(EventType.TOOL_CALL_APPROVAL_DENIED)
    assert types.count(EventType.SESSION_FAILED) == 1
    assert read[0].status is ToolCallProposalStatus.DENIED and read[0].abandoned
    assert (read[0].decided_by, read[0].reason) == (ADA, "Not this one.")
    assert read[0].decided_at is not None
    assert _said(read[0]) == _said(read[1]) == _said(read[2])


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_a_settled_call_is_read_without_the_checkpoint(monkeypatch, decision) -> None:
    async def scenario():
        app = _app(InMemorySessionStore())
        await _decide(app, await _ask(app), decision)

        async def unneeded(session_id):
            raise AssertionError("The events tell all of it.")

        monkeypatch.setattr(app.session_store, "load_checkpoint", unneeded)
        outcome = await _read(app)
        await app.aclose()
        return outcome

    outcome = asyncio.run(scenario())
    assert outcome.decided_by == ADA and not outcome.abandoned


@pytest.mark.parametrize("own_minutes", [20, 180])
def test_a_task_events_deadline_that_passed_asks_for_no_new_one(skip_ahead, own_minutes) -> None:
    async def scenario():
        app = _app(InMemorySessionStore())
        event = ExecutionDeadline.after(30 * 60, source="task_event")
        async with task_event_deadline_scope(event):
            asked = await _ask(app, execution_deadline=ExecutionDeadline.after(own_minutes * 60))
        skip_ahead(40 * 60)
        late = await _read(app)
        with pytest.raises(ExecutionDeadlineExceeded):
            await _decide(
                app, asked, "approve", execution_deadline=ExecutionDeadline.after(3 * 60 * 60)
            )
        await _decide(app, asked, "deny")
        denied = await _read(app)
        await app.aclose()
        return late, denied

    late, denied = asyncio.run(scenario())
    assert late.status is PENDING
    assert "task event" in late.approval_refusal and "can't extend" in late.approval_refusal
    assert denied.status is ToolCallProposalStatus.DENIED


@pytest.mark.parametrize("raises", [False, True])
def test_the_reason_of_an_approval_is_there_whatever_the_call_came_to(raises: bool) -> None:
    async def scenario():
        app = _app(InMemorySessionStore(), Pay(raises=raises))
        await _decide(app, await _ask(app), "approve", reason="Checked with the vendor.")
        outcome = await _read(app)
        await app.aclose()
        return outcome

    outcome = asyncio.run(scenario())
    # Nobody knows how far a payment came that raised.
    assert outcome.status.value == ("unsettled" if raises else "completed")
    assert outcome.decision_reason == "Checked with the vendor."
    assert outcome.reason != outcome.decision_reason


class _FrozenAccount(RuntimeHook):
    name = "frozen-account"

    async def before_tool_call(self, context: Any) -> BeforeToolCallDecision | None:
        if context.arguments.get("invoice") != "9":
            return None
        return BeforeToolCallDecision(action="block", block_reason="Frozen account.")


def _guides_keeper() -> dict[str, Any]:
    guide = Path(cayu.__file__).parent / "guides" / "long-running.md"
    [example] = [
        block
        for block in re.findall(r"```python\n(.*?)```", guide.read_text("utf-8"), re.DOTALL)
        if "def outcome_keeper" in block
    ]
    names: dict[str, Any] = {}
    exec(compile(example, "long-running", "exec"), names)
    return names


def test_the_guides_keeper_tells_what_became_of_each_call_after_the_deletion(
    tmp_path: Path,
) -> None:
    names = _guides_keeper()
    pay = Pay()
    pay.declines = "10"

    async def scenario():
        stores = open_application_stores(None, sqlite_path=tmp_path / "cayu.db")
        async with stores:
            app = _app(stores.session_store, pay, runtime_hooks=[_FrozenAccount()])
            app.register_event_watcher(names["outcome_keeper"](app))
            answers = [("7", "approve"), ("8", "deny"), ("9", "approve"), ("10", "approve")]
            for invoice, decision in [*answers, (None, "deny")]:
                asked = await app.propose_tool_call(
                    "payer",
                    "pay",
                    {"invoice": invoice or "11"},
                    metadata={} if invoice is None else {"invoice": invoice},
                )
                await _decide(app, asked, decision, reason=f"Because {decision}.")
                await names["delete_kept_session"](app, asked.session_id)
                assert await app.read_tool_call_proposal(asked.session_id) is None
            await app.aclose()

    asyncio.run(scenario())
    kept = names["KEPT"]
    assert {invoice: row["status"] for invoice, row in kept.items()} == {
        "7": "completed",
        "8": "denied",
        "9": "blocked",
        "10": "failed",
    }
    assert {invoice: row["decision"] for invoice, row in kept.items()} == {
        "7": "approved",
        "8": "denied",
        "9": "approved",
        "10": "approved",
    }
    assert [row["decision_reason"] for row in kept.values()] == [
        "Because approve.",
        "Because deny.",
        "Because approve.",
        "Because approve.",
    ]
    assert kept["9"]["reason"] == "Frozen account."
    assert kept["10"]["reason"] is None
    assert "Payment declined." in kept["10"]["result"]["content"]
    assert all(row["decided_by"]["subject"] == "ada" and row["decided_at"] for row in kept.values())


def test_the_guides_deletion_saves_what_the_watcher_gave_up_and_never_an_older_answer(
    tmp_path: Path,
) -> None:
    names = _guides_keeper()
    table = names["KEPT"]

    class Offline(dict):
        def __setitem__(self, key: str, value: object) -> None:
            raise ConnectionError("The table is offline.")

    async def scenario():
        stores = open_application_stores(None, sqlite_path=tmp_path / "cayu.db")
        async with stores:
            app = _app(stores.session_store)
            app.register_event_watcher(names["outcome_keeper"](app))

            async def answer(decision: str) -> str:
                asked = await app.propose_tool_call(
                    "payer", "pay", {"invoice": "7"}, metadata={"invoice": "7"}
                )
                await _decide(app, asked, decision, reason=f"Because {decision}.")
                return asked.session_id

            older = await answer("approve")
            await run_event_watchers_until_idle(app)
            assert table["7"]["status"] == "completed"

            names["KEPT"] = Offline()
            newer = await answer("deny")
            for _ in range(10):
                [result] = await run_event_watchers_until_idle(app)
                if result.reason == "nothing_waiting":
                    break
            assert result.reason == "nothing_waiting"
            assert await stores.event_watcher_store.list_dead_letters("kept-outcomes")
            assert table["7"]["status"] == "completed"
            with pytest.raises(ConnectionError):
                await names["delete_kept_session"](app, newer)
            assert (await app.read_tool_call_proposal(newer)).status.value == "denied"

            # Nothing is resolved while the table can't take the outcome.
            with pytest.raises(ConnectionError):
                await names["save_given_up"](app)
            assert await stores.event_watcher_store.list_dead_letters("kept-outcomes")

            names["KEPT"] = table
            await names["save_given_up"](app)
            assert table["7"]["status"] == "denied"
            assert not await stores.event_watcher_store.list_dead_letters("kept-outcomes")
            table["7"]["status"] = "completed"
            await names["delete_kept_session"](app, newer)
            assert table["7"]["status"] == "denied"
            await names["delete_kept_session"](app, older)
            assert table["7"]["decision_reason"] == "Because deny."
            assert await app.read_tool_call_proposal(newer) is None
            assert await app.read_tool_call_proposal(older) is None
            await app.aclose()

    asyncio.run(scenario())


def test_the_guides_deletion_waits_for_an_answer_and_for_every_watcher(tmp_path: Path) -> None:
    names = _guides_keeper()

    async def scenario():
        stores = open_application_stores(None, sqlite_path=tmp_path / "cayu.db")
        async with stores:
            app = _app(stores.session_store)
            app.register_event_watcher(names["outcome_keeper"](app))
            down = True

            def mail(_context: object) -> None:
                if down:
                    raise ConnectionError("The mail server is down.")

            approved = EventQuery(event_type=EventType.TOOL_CALL_APPROVED)
            app.register_event_watcher(EventWatcher(name="mail", query=approved, handler=mail))
            asked = await app.propose_tool_call(
                "payer", "pay", {"invoice": "7"}, metadata={"invoice": "7"}
            )
            with pytest.raises(ValueError, match="interrupted"):
                await names["delete_kept_session"](app, asked.session_id)
            assert names["KEPT"] == {}

            await _decide(app, asked, "approve", reason="Checked.")
            with pytest.raises(RuntimeError, match="mail isn't done: failed"):
                await names["delete_kept_session"](app, asked.session_id)
            assert await app.read_tool_call_proposal(asked.session_id) is not None

            down = False
            await names["delete_kept_session"](app, asked.session_id)
            assert await app.read_tool_call_proposal(asked.session_id) is None
            assert names["KEPT"]["7"]["status"] == "completed"
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("how", ["app", "store"])
@pytest.mark.parametrize("stands", ["settled", "waiting", "closed"])
def test_a_proposal_deleted_between_two_reads_is_never_an_error(
    session_store_case, how, stands
) -> None:
    """After each read of the one reader, whatever its session holds."""

    async def scenario() -> None:
        store = await _open_store(session_store_case)
        policy = None if stands == "settled" else AlwaysRequireApprovalToolPolicy()
        app = _mail_app(SendMail(), store, tool_policy=policy)
        reads = ("load", "query_events", "load_checkpoint")
        deleted_after = []
        while True:
            mail = f"mail-{uuid4().hex}"
            assert await _once(app, mail) is not None
            if stands == "closed":
                await app.close_session(mail, reason="Nobody needs it.")
            whole = await app.read_tool_call_proposal(mail)
            left = len(deleted_after)
            passed = []

            def patched(method, read, left=left, mail=mail, passed=passed):
                async def then_deleted(*args, **options):
                    value = await read(*args, **options)
                    passed.append(method)
                    if len(passed) == left + 1:
                        for name in reads:
                            delattr(store, name)
                        await _delete(app, how, mail)
                    return value

                return then_deleted

            for name in reads:
                setattr(store, name, patched(name, getattr(store, name)))
            outcome = await app.read_tool_call_proposal(mail)
            if len(passed) <= left:
                for name in reads:
                    delattr(store, name)
                assert outcome == whole
                break
            deleted_after.append(passed[left])
            assert outcome is None or outcome.session_id == mail
        assert {"load", "query_events"} <= set(deleted_after)
        await app.aclose()
        await _close_store(store)

    asyncio.run(scenario())


def test_a_call_that_never_asked_anyone_has_no_decision() -> None:
    async def scenario():
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_agent(AgentSpec(name="payer", model="unused"), tools=[Pay()])
        proposed = await app.propose_tool_call("payer", "pay", {"invoice": "7"}, session_id="allow")
        read = await app.read_tool_call_proposal("allow")
        await app.aclose()
        return proposed, read

    proposed, read = asyncio.run(scenario())
    assert proposed.status is ToolCallProposalStatus.COMPLETED and proposed.decision is None
    assert read is not None and read.status is ToolCallProposalStatus.COMPLETED
    assert read.decision is None


def test_call_events_set_decision_and_a_new_request_clears_it() -> None:
    approved = Event(
        type=EventType.TOOL_CALL_APPROVED,
        session_id="invoice-7",
        tool_name="pay",
        payload={"approval_id": "a1", "resolved_by": ADA.model_dump(mode="json")},
    )
    denied = Event(
        type=EventType.TOOL_CALL_APPROVAL_DENIED,
        session_id="invoice-7",
        tool_name="pay",
        payload={"approval_id": "a1", "resolved_by": ADA.model_dump(mode="json")},
    )
    expired = Event(
        type=EventType.TOOL_CALL_APPROVAL_EXPIRED,
        session_id="invoice-7",
        tool_name="pay",
        payload={"approval_id": "a1"},
    )
    asked_again = Event(
        type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
        session_id="invoice-7",
        tool_name="pay",
        payload={"approval_id": "a2"},
    )
    assert ToolCallProposalOutcome.from_events([approved]).decision == "approved"
    assert ToolCallProposalOutcome.from_events([denied]).decision == "denied"
    assert ToolCallProposalOutcome.from_events([expired]).decision == "expired"
    reasked = ToolCallProposalOutcome.from_events([approved, asked_again])
    assert reasked.status is PENDING and reasked.decision is None
    assert reasked.decided_by is None and reasked.decided_at is None
