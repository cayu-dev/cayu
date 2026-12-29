"""Everything that says how an approval ended says the same, whatever ended it."""

from __future__ import annotations

import asyncio

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from fastapi.testclient import TestClient
from tests.core.test_decided_approval_review import (
    EXPIRES,
    SESSION,
    _app,
    _asked,
    _ChangedPay,
    _copies_after_each_write,
    _decide,
    _Pay,
    _read,
    _review,
)

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.proposals import ToolCallProposalOutcome, ToolCallProposalStatus
from cayu.events import Event
from cayu.runtime._abandoned_session_recovery import _abandoned_execution
from cayu.runtime._session_abandonment import stranded_approval_denial
from cayu.runtime.evidence import RuntimeEvidenceRequest, runtime_evidence
from cayu.runtime.human_attention import HumanAttentionRequest, observe_human_attention
from cayu.server import ServerConfig, create_server
from cayu.sessions import IncompleteSessionRecoveryRequest, PendingActionQuery
from cayu.sessions._pending_approval_reader import approval_resolution_intent_from_checkpoint
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import ToolResult

DECIDER, CLOSER = (
    ResolutionActor(subject=subject, source=ResolutionActorSource.REQUEST)
    for subject in ("decider", "closer")
)


class _Blocked(_Pay):
    """A command policy blocks what the tool does, whoever approved the call."""

    async def run(self, ctx, args):
        blocked = ToolResult(content="Payments are frozen.", is_error=True)
        ctx._record_policy_denial(
            source=self,
            denied_by="command_policy",
            decision="deny",
            reason="Payments are frozen.",
            result=blocked,
        )
        return blocked


async def _close(app):
    await app.close_session(SESSION, reason="Not needed.", closed_by=CLOSER)


async def _ended_waiting(path, how):
    app = _app(path)
    action = await _asked(app)
    if how == "closed":
        await _close(app)
    else:
        request = InterruptSessionRequest(
            session_id=SESSION, reason="Not needed.", requested_by=CLOSER
        )
        async for _ in app.interrupt_session(request):
            pass
    await app.aclose()
    return path, action


async def _ended_decided(path, decision, *, late=0, tool=None):
    app = _app(path)
    action = await _asked(app)
    await app.aclose()
    await _decide(app := _app(path, late=late, tool=tool), action, decision, resolved_by=DECIDER)
    await app.aclose()
    return path, action


async def _died_and_closed(path, decision, left_behind, *, late=0, tool=None, **options):
    """The process died after the first write for which ``left_behind``; then a person closed.

    Returns the approval as it was asked for, and as it waits again after the recovery.
    """

    app = _app(path)
    action = await _asked(app)
    await app.aclose()
    copies = await _copies_after_each_write(
        path, _app(path, late=late, tool=tool), action, decision, resolved_by=DECIDER, **options
    )
    for copy in copies:
        app = _app(copy, tool=tool)
        types = {event.type for event in await app.session_store.load_events(SESSION)}
        checkpoint = await app.session_store.load_checkpoint(SESSION)
        if left_behind(types, checkpoint, action):
            with _abandoned_execution(await app.session_store.load(SESSION)):
                await app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=SESSION)
                )
            again = await app.session_store.query_pending_actions(
                PendingActionQuery(session_id=SESSION)
            )
            await _close(app)
            await app.aclose()
            return copy, action, *again.actions
        await app.aclose()
    raise AssertionError("No write left the session like this.")


def _only_claimed(types, checkpoint, action):
    claim = approval_resolution_intent_from_checkpoint(checkpoint)
    return claim is not None and EventType.SESSION_RESUMED not in types


def _only_resumed(types, checkpoint, action):
    return EventType.SESSION_RESUMED in types and EventType.TOOL_CALL_APPROVED not in types


def _only_in_the_record(types, checkpoint, action):
    denial = stranded_approval_denial(checkpoint, action.approval_id)
    return denial is not None and EventType.TOOL_CALL_APPROVAL_DENIED not in types


@pytest.mark.parametrize(
    ("end", "expected"),
    [
        (lambda path: _ended_waiting(path, "closed"), (None, "cancelled", "dismiss", "closed")),
        (lambda path: _ended_waiting(path, "stopped"), (None, "cancelled", "dismiss", "unsettled")),
        (
            lambda path: _died_and_closed(path, "approve", _only_claimed),
            ("approved", "resolved", "approve", "closed"),
        ),
        (
            lambda path: _died_and_closed(path, "deny", _only_claimed),
            ("denied", "cancelled", "deny", "denied"),
        ),
        (
            lambda path: _died_and_closed(path, "approve", _only_claimed, late=EXPIRES + 1),
            ("expired", "expired", "expire", "expired"),
        ),
        (
            lambda path: _died_and_closed(path, "deny", _only_resumed),
            ("denied", "cancelled", "deny", "denied"),
        ),
        (
            lambda path: _ended_decided(path, "approve", tool=_Blocked()),
            ("approved", "resolved", "approve", "blocked"),
        ),
        (
            lambda path: _died_and_closed(path, "approve", _only_resumed),
            ("approved", "resolved", "approve", "closed"),
        ),
        (
            lambda path: _died_and_closed(path, "deny", _only_in_the_record, tool=_ChangedPay()),
            ("denied", "cancelled", "deny", "denied"),
        ),
        (
            lambda path: _ended_decided(path, "deny", tool=_ChangedPay()),
            ("denied", "cancelled", "deny", "denied"),
        ),
        (
            lambda path: _ended_decided(path, "approve"),
            ("approved", "resolved", "approve", "completed"),
        ),
        (lambda path: _ended_decided(path, "deny"), ("denied", "cancelled", "deny", "denied")),
        (
            lambda path: _ended_decided(path, "approve", late=EXPIRES + 1),
            ("expired", "expired", "expire", "expired"),
        ),
    ],
    ids=[
        "closed-waiting",
        "stopped-waiting",
        "approved-in-the-claim-only",
        "denied-in-the-claim-only",
        "expired-in-the-claim-only",
        "denied-then-closed",
        "approved-then-blocked",
        "approved-then-closed",
        "denied-in-the-record-only",
        "denial-ended-the-session",
        "approved",
        "denied",
        "expired",
    ],
)
def test_five_readers_agree_on_how_an_approval_ended(tmp_path, end, expected):
    decision, attention, settled, proposal = expected

    async def read():
        path, action, *again = await end(tmp_path / "sessions.sqlite")
        app = _app(path, review=_review("payee"))
        view = await _read(app, action)
        assert view.decision == decision
        report = await runtime_evidence(
            app, RuntimeEvidenceRequest(root_session_id=SESSION, max_sessions=10, max_events=200)
        )
        [approval] = report.sessions[0].approvals
        # Evidence and human attention have one word for an ending without a decision.
        assert approval.decision == (decision or "cancelled")
        # A request that paused again after its decision is still the same request.
        references = [
            HumanAttentionRequest.from_pending_action(each).reference for each in (action, *again)
        ]
        for reference in references:
            observed = await observe_human_attention(app.session_store, reference)
            assert (observed.state, observed.reason) == (attention, "durable_closure")
        stored = await app.session_store.load_events(SESSION)
        # This denial names nobody until its own event is written.
        recorded_only = decision == "denied" and not any(
            event.payload.get("resolved_by") or event.payload.get("approval_decision")
            for event in stored
        )
        shown = [await app._project_emitted_event_for_public_api(event) for event in stored]
        for events in (stored, shown):
            outcome = ToolCallProposalOutcome.from_events(events)
            assert outcome.status == proposal and outcome.decision == decision
            if decision in ("approved", "denied") and not recorded_only:
                assert outcome.decided_by == DECIDER
        await app.aclose()
        return path, references

    path, references = asyncio.run(read())
    app = _app(path)
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        items = [_inbox_item(client, app, reference) for reference in references]
    for item in items:
        assert (item["status"], item["settlement"]["decision"]) == ("settled", settled)
        if settled != "expire":
            who = CLOSER if settled == "dismiss" else DECIDER
            assert item["settlement"]["decided_by"]["subject"] == who.subject


def _inbox_item(client, app, reference):
    from cayu.server._inbox_routes import _session_item_id, _SessionLocator

    locator = _SessionLocator(
        "approval",
        app.project_session_id_for_exposure(SESSION),
        reference.source_sequence,
        reference.attention_id,
    )
    response = client.get(f"/api/inbox/{_session_item_id(locator)}")
    assert response.status_code == 200, response.text
    return response.json()


def test_a_close_tells_all_of_a_decision_that_no_event_told(tmp_path):
    async def scenario():
        changed = {"payee": "payee-0", "amount": "10", "note": "private"}
        path, action, *_ = await _died_and_closed(
            tmp_path / "sessions.sqlite",
            "approve",
            _only_claimed,
            reason="Paid.",
            arguments=changed,
        )
        app = _app(path, review=_review("payee"))
        view = await _read(app, action)
        assert (view.decision, view.changed_by_approver) == ("approved", True)
        events = await app.session_store.load_events(SESSION)
        assert EventType.SESSION_RESUMED not in {event.type for event in events}
        outcome = ToolCallProposalOutcome.from_events(events)
        assert outcome.decision == "approved"
        assert (outcome.decided_by, outcome.decision_reason) == (DECIDER, "Paid.")
        assert (outcome.closed_by, outcome.reason) == (CLOSER, "Not needed.")
        assert outcome.decided_at < outcome.closed_at
        [failed] = [event for event in events if event.type == EventType.SESSION_FAILED]
        # The close keeps the decision, not what was approved.
        assert "payee-0" not in str(failed.payload)
        assert "claims" not in failed.payload["approval_decision"]["resolved_by"]
        await app.aclose()

    asyncio.run(scenario())


def test_what_happened_after_the_ending_is_not_read(tmp_path):
    async def scenario():
        path, action = await _ended_waiting(tmp_path / "sessions.sqlite", "stopped")
        app = _app(path)
        store = app.session_store
        ended = (await store.load_events(SESSION))[-1]
        assert ended.type == EventType.SESSION_INTERRUPTED
        # The session goes on, and each later approval leaves more decisions behind.
        later = [
            Event(
                type=EventType.SESSION_RESUMED,
                session_id=SESSION,
                payload={"approval_id": f"later-{number}", "decision": "approve"},
            )
            for number in range(3)
        ]
        await store.append_events(SESSION, later)
        read, query = [], store.query_events

        async def query_events(asked):
            read.extend(records := await query(asked))
            return records

        store.query_events = query_events
        reference = HumanAttentionRequest.from_pending_action(action).reference
        assert (await observe_human_attention(store, reference)).state == "cancelled"
        assert ended.id in {record.event.id for record in read}
        assert not {event.id for event in later} & {record.event.id for record in read}
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("decision", "expected_decision", "expected_status"),
    [
        ("approve", "approved", ToolCallProposalStatus.COMPLETED),
        ("deny", "denied", ToolCallProposalStatus.DENIED),
    ],
)
@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_inbox_settle_proposal_reads_decision_at_resumed_and_after_settling(
    tmp_path, decision, expected_decision, expected_status, store_kind
):
    async def scenario():
        store = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / "sessions.sqlite")
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_agent(
            AgentSpec(name="payer", model="unused"),
            tools=[_Pay()],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["pay"]),
        )
        asked = await app.propose_tool_call(
            "payer", "pay", {"payee": "payee-0", "amount": "10"}, session_id=SESSION
        )
        assert asked.status is ToolCallProposalStatus.PENDING_APPROVAL and asked.decision is None

        at_resumed, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        resolve = app.resolve_tool_approval

        async def paused_after_resumed(*args, **kwargs):
            try:
                async for event in resolve(*args, **kwargs):
                    yield event
                    if event.type is EventType.SESSION_RESUMED:
                        at_resumed.set()
                        await release.wait()
            finally:
                finished.set()

        app.resolve_tool_approval = paused_after_resumed  # type: ignore[method-assign]
        server = create_server(app, config=ServerConfig.local_development())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server), base_url="http://test"
        ) as client:
            items = (await client.get("/api/inbox")).json()["items"]
            item = next(i for i in items if i["session_id"] == SESSION)
            answer = await client.post(
                f"/api/inbox/{item['id']}/settle",
                json={"decision": decision, "reason": "Not this month."},
            )
            try:
                assert answer.status_code == 200, answer.text
                assert answer.json()["item"]["status"] == "settled"
                assert at_resumed.is_set()
                at_resume = await app.read_tool_call_proposal(SESSION)
                events_at_resume = [e.type for e in await app.session_store.load_events(SESSION)]
            finally:
                release.set()
            await finished.wait()
            after = await app.read_tool_call_proposal(SESSION)
        await app.aclose()
        return at_resume, events_at_resume, after

    at_resume, events_at_resume, after = asyncio.run(scenario())
    assert EventType.SESSION_RESUMED in events_at_resume
    assert EventType.TOOL_CALL_APPROVED not in events_at_resume
    assert EventType.TOOL_CALL_APPROVAL_DENIED not in events_at_resume
    assert at_resume is not None
    assert at_resume.status is ToolCallProposalStatus.UNSETTLED
    assert at_resume.decision == expected_decision
    assert at_resume.decided_at is not None
    assert at_resume.decision_reason == "Not this month."
    assert after is not None
    assert after.status is expected_status
    assert after.decision == expected_decision
    assert after.decision_reason == "Not this month."
