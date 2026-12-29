"""A decided tool approval stays in pending actions when its caller stops before close."""

from __future__ import annotations

import asyncio
import contextlib
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from tests.core.pending_action_conformance import (
    _TOOL_ROUND_ID,
    _approval_checkpoint,
    _approval_request_event,
    _identity,
    _round_checkpoint,
    _tool_round_identity_payload,
)
from tests.core.session_store_conformance.support import (
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_finish_tool_approval import NOW, SESSION, _another, _Host

from cayu import AgentSpec, CayuApp, Event, EventType, Message, RunRequest
from cayu.approvals import ResolutionActor, ToolApprovalDecision
from cayu.providers.base import ModelStreamEvent
from cayu.server import ServerConfig, ServerLifecycleConfig, create_server
from cayu.sessions import (
    InterruptSessionRequest,
    PendingActionKind,
    PendingActionQuery,
    SessionStatus,
)
from cayu.sessions.pending_action_contracts import (
    PENDING_ACTION_EVENT_TYPE_VALUES,
    PendingActionDecision,
    PendingActionIssueCode,
)
from cayu.sessions.pending_actions import (
    pending_action_from_records,
    pending_action_source_is_invalid,
    project_pending_action_checkpoint,
    project_pending_action_event_record,
)
from cayu.sessions.records import EventRecord, PendingActionSession
from cayu.sessions.recovery import RecoveryPlanRequest, RecoveryPlanSelection
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

__all__ = ["conformance_postgres_dsn", "session_store_case"]

ACTOR = ResolutionActor(subject="approver-a")
_OTHER_ROUND_ID = f"tround_{'9' * 32}"
_OTHER_STEP_ID = f"mstep_{'9' * 32}"
_OTHER_ATTEMPT_ID = f"matt_{'9' * 32}"


def _decided_intent(
    approval_id: str,
    tool_call_id: str,
    *,
    decision: Any = "approve",
    pause_resolved_at: Any = None,
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "approval_id": approval_id,
        "tool_call_id": tool_call_id,
        **_tool_round_identity_payload(),
        "decision": decision,
    }
    if pause_resolved_at is not None:
        payload["pause_resolved_at"] = pause_resolved_at
    payload.update(overrides)
    return payload


def _resolution_request(subject: Any = "approver-a") -> dict[str, Any]:
    return {"request": {"resolved_by": {"subject": subject}}}


async def _seed_session(
    store: Any,
    session_id: str,
    *,
    status: SessionStatus,
    events: list[Event],
    checkpoint: dict[str, Any],
) -> None:
    session = await store.create(
        RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[Message.text("user", "continue")],
        ),
        identity=_identity(),
    )
    if events:
        await store.append_events(session.id, events)
    await store.checkpoint(session.id, checkpoint)
    await store.update_status(session.id, status)


async def _assert_counts(
    store: Any,
    store_kind: str,
    session_id: str,
    expected: dict[PendingActionKind, int],
) -> None:
    if store_kind == "memory":
        return
    counts = await store.count_pending_actions(PendingActionQuery(session_id=session_id))
    assert counts == expected


@pytest.mark.store_semantics
@pytest.mark.parametrize(
    ("decision", "stop_point", "calls", "expire_first"),
    [
        ("approve", EventType.SESSION_RESUMED, 1, False),
        ("deny", EventType.SESSION_RESUMED, 1, False),
        ("approve", EventType.TOOL_CALL_APPROVED, 1, False),
        ("approve", EventType.TOOL_CALL_APPROVAL_EXPIRED, 1, True),
        ("deny", EventType.TOOL_CALL_APPROVAL_DENIED, 2, False),
        ("approve", EventType.TOOL_CALL_COMPLETED, 2, False),
    ],
)
def test_decided_approval_remains_pending_across_stop_points(
    session_store_case,
    decision: str,
    stop_point: EventType,
    calls: int,
    expire_first: bool,
) -> None:
    async def scenario() -> None:
        store_kind = session_store_case[0]
        host = _Host(
            await _open_store(session_store_case),
            calls=calls,
            expires=60 if expire_first else None,
        )
        await host.ask()
        before = await host.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        assert len(before.actions) == 1 and before.issues == []
        pause_sequence = before.actions[0].event.sequence

        request = await host.request(decision, resolved_by=ACTOR)
        if expire_first:
            host.now = NOW + timedelta(minutes=2)
        expected_decided_at = host.now
        await host.resolve_and_close(request, stop_point)

        session = await host.store.load(SESSION)
        assert session is not None and session.status is SessionStatus.INTERRUPTED

        page = await host.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        assert page.issues == []
        assert len(page.actions) == 1
        action = page.actions[0]
        assert action.kind is PendingActionKind.TOOL_APPROVAL
        assert action.approval_id == request.approval_id
        assert action.event.sequence == pause_sequence
        assert action.decision == PendingActionDecision(
            decision=ToolApprovalDecision(decision),
            decided_by=ACTOR.subject,
            decided_at=expected_decided_at,
        )

        await _assert_counts(
            host.store,
            store_kind,
            SESSION,
            {
                PendingActionKind.TOOL_APPROVAL: 1,
                PendingActionKind.USER_INPUT: 0,
                PendingActionKind.MANUAL_RECOVERY: 0,
            },
        )

        if stop_point is EventType.SESSION_RESUMED:
            lifecycle = ServerLifecycleConfig(finish_stored_approvals=False)
            server = create_server(
                host.app,
                config=ServerConfig.local_development(lifecycle=lifecycle),
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server),
                base_url="http://test",
            ) as client:
                response = await client.get("/api/pending-actions")
                inbox = await client.get("/api/inbox")
                assert inbox.status_code == 200, inbox.text
                [item] = inbox.json()["items"]
                assert item["decisions"] == []
                assert decision in item["title"] and ACTOR.subject in item["title"]
                opposite = "approve" if decision == "deny" else "deny"
                refused = await client.post(
                    f"/api/inbox/{item['id']}/settle", json={"decision": opposite}
                )
                assert refused.status_code == 409, refused.text
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["issues"] == []
            assert len(payload["actions"]) == 1
            shown = payload["actions"][0]
            assert shown["session"]["id"] == SESSION
            assert shown["kind"] == PendingActionKind.TOOL_APPROVAL.value
            assert shown["approval_id"]
            assert shown["decision"]["decision"] == decision
            assert shown["decision"]["decided_by"] == ACTOR.subject

        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("how", ["operator_interrupt", "shutdown", "after_tool_started"])
def test_decided_approval_stopped_by_operator_shutdown_or_after_start(
    session_store_case,
    how: str,
) -> None:
    async def scenario() -> None:
        store_kind = session_store_case[0]
        started = asyncio.Event()
        release = asyncio.Event()

        class BlockingPay(Tool):
            spec = ToolSpec(
                name="pay",
                description="Pay one invoice.",
                input_schema={"type": "object", "properties": {"amount": {"type": "integer"}}},
                effect=ToolEffect.EXTERNAL,
                max_terminal_payload_bytes=4096,
            )

            async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
                started.set()
                await release.wait()
                return ToolResult(content="Paid.")

        store = await _open_store(session_store_case)
        host = _Host(store)
        if how == "after_tool_started":
            blocking_app = CayuApp(session_store=store, enable_logging=False, clock=lambda: NOW)
            blocking_app.register_provider(host.provider, default=True)
            blocking_app.register_agent(
                AgentSpec(name="payer", model="test"),
                tools=[BlockingPay()],
                tool_policy=AlwaysRequireApprovalToolPolicy(tools=["pay"]),
            )
            host.app = blocking_app
        await host.ask()
        before = await host.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        assert len(before.actions) == 1 and before.issues == []
        approval_id = before.actions[0].approval_id
        assert approval_id is not None
        request = await host.request("approve", resolved_by=ACTOR)

        reached = asyncio.Event()
        hold = asyncio.Event()

        async def resolve_until_stopped() -> None:
            async with contextlib.aclosing(host.app.resolve_tool_approval(request)) as events:
                async for event in events:
                    if how == "after_tool_started":
                        if event.type is EventType.TOOL_CALL_STARTED:
                            reached.set()
                    elif event.type is EventType.TOOL_CALL_APPROVED:
                        reached.set()
                        await hold.wait()

        task = asyncio.create_task(resolve_until_stopped())
        await reached.wait()

        if how == "operator_interrupt":
            async for _ in host.app.interrupt_session(
                InterruptSessionRequest(session_id=SESSION, reason="operator pause")
            ):
                pass
            hold.set()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        elif how == "shutdown":
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await host.app.aclose()
        else:
            await started.wait()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        page = await host.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        assert page.issues == []
        assert len(page.actions) == 1
        action = page.actions[0]
        if how == "after_tool_started":
            assert action.kind is PendingActionKind.MANUAL_RECOVERY
            assert action.approval_id == approval_id
            assert action.tool_call_id == request.tool_call_id
            await _assert_counts(
                host.store,
                store_kind,
                SESSION,
                {
                    PendingActionKind.TOOL_APPROVAL: 0,
                    PendingActionKind.USER_INPUT: 0,
                    PendingActionKind.MANUAL_RECOVERY: 1,
                },
            )
        else:
            assert action.kind is PendingActionKind.TOOL_APPROVAL
            assert action.approval_id == approval_id
            assert action.decision == PendingActionDecision(
                decision=ToolApprovalDecision.APPROVE,
                decided_by=ACTOR.subject,
                decided_at=NOW,
            )
            await _assert_counts(
                host.store,
                store_kind,
                SESSION,
                {
                    PendingActionKind.TOOL_APPROVAL: 1,
                    PendingActionKind.USER_INPUT: 0,
                    PendingActionKind.MANUAL_RECOVERY: 0,
                },
            )

        if how != "shutdown":
            await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.store_semantics
def test_decided_approval_cycles_retries_and_request_only_pause(session_store_case) -> None:
    async def scenario() -> None:
        store = await _open_store(session_store_case)
        host = _Host(store)
        turn_two_ask = [
            ModelStreamEvent.tool_call(id="call-2", name="pay", arguments={"amount": 2}),
            ModelStreamEvent.completed(),
        ]
        host.provider._responses = [host.asks, turn_two_ask, host.done]

        # Cycle 1: pause, approve, and run into a second tool-approval pause.
        await host.ask()
        first_request = await host.request("approve", resolved_by=ACTOR)
        async for _ in host.app.resolve_tool_approval(first_request):
            pass

        # Cycle 2: decide the second approval and stop after SESSION_RESUMED twice.
        second_request = await host.request("approve", resolved_by=ACTOR)
        assert second_request.approval_id != first_request.approval_id
        await host.resolve_and_close(second_request, EventType.SESSION_RESUMED)
        await host.resolve_and_close(second_request, EventType.SESSION_RESUMED)

        resumed_events = await host.events(EventType.SESSION_RESUMED)
        assert len(resumed_events) >= 3

        page = await host.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        assert page.issues == []
        assert len(page.actions) == 1
        assert page.actions[0].kind is PendingActionKind.TOOL_APPROVAL
        assert page.actions[0].approval_id == second_request.approval_id
        assert page.actions[0].decision == PendingActionDecision(
            decision=ToolApprovalDecision.APPROVE,
            decided_by=ACTOR.subject,
            decided_at=NOW,
        )

        # Direct multi-session.resumed projection (as the recovery planner builds it).
        loaded_session = await host.store.load(SESSION)
        assert loaded_session is not None
        raw_checkpoint = await host.store.load_checkpoint(SESSION)
        projected_checkpoint = project_pending_action_checkpoint(raw_checkpoint)
        projected_records = [
            project_pending_action_event_record(EventRecord(sequence=index + 1, event=event))
            for index, event in enumerate(await host.store.load_events(SESSION))
            if str(event.type) in PENDING_ACTION_EVENT_TYPE_VALUES
        ]
        projected_records.reverse()
        projected_session = PendingActionSession.from_session(loaded_session)
        rebuilt = pending_action_from_records(
            projected_session, projected_records, projected_checkpoint
        )
        assert rebuilt is not None
        assert not pending_action_source_is_invalid(
            projected_session, projected_checkpoint, rebuilt, projected_records
        )
        assert rebuilt.kind is PendingActionKind.TOOL_APPROVAL
        assert rebuilt.approval_id == second_request.approval_id
        assert rebuilt.decision == page.actions[0].decision

        plan = await host.app.plan_recovery(
            RecoveryPlanRequest(selection=RecoveryPlanSelection(session_ids=(SESSION,)))
        )
        assert len(plan.items) == 1
        assert len(plan.items[0].pending_actions) == 1
        assert plan.items[0].pending_actions[0].kind is PendingActionKind.TOOL_APPROVAL

        # Request-only pause (no session.interrupted(tool_approval_required)) decided and resumed.
        request_only_id = "request-only-decided"
        checkpoint = _approval_checkpoint("approval-req-only", "call-req-only", "deploy")
        checkpoint["approval_resolution_intent"] = _decided_intent(
            "approval-req-only",
            "call-req-only",
            decision="approve",
            pause_resolved_at=NOW.isoformat(),
        )
        checkpoint["approval_resolution_request"] = _resolution_request(ACTOR.subject)
        await _seed_session(
            store,
            request_only_id,
            status=SessionStatus.INTERRUPTED,
            events=[
                _approval_request_event(
                    event_id="evt-req-only",
                    session_id=request_only_id,
                    approval_id="approval-req-only",
                    tool_call_id="call-req-only",
                    tool_name="deploy",
                ),
                Event(
                    id="evt-req-only-resumed",
                    type=EventType.SESSION_RESUMED,
                    session_id=request_only_id,
                    payload=_tool_round_identity_payload(),
                ),
                Event(
                    id="evt-req-only-stopped",
                    type=EventType.SESSION_INTERRUPTED,
                    session_id=request_only_id,
                    payload={"interruption_type": "runtime_interrupted"},
                ),
            ],
            checkpoint=checkpoint,
        )
        req_only_page = await store.query_pending_actions(
            PendingActionQuery(session_id=request_only_id)
        )
        assert req_only_page.issues == []
        assert len(req_only_page.actions) == 1
        assert req_only_page.actions[0].kind is PendingActionKind.TOOL_APPROVAL
        assert req_only_page.actions[0].approval_id == "approval-req-only"
        assert req_only_page.actions[0].event.event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        assert req_only_page.actions[0].decision == PendingActionDecision(
            decision=ToolApprovalDecision.APPROVE,
            decided_by=ACTOR.subject,
            decided_at=NOW,
        )
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("session_store_case", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize(
    "kill_point", ["claimed", EventType.SESSION_RESUMED, EventType.TOOL_CALL_APPROVED]
)
def test_decided_approval_after_process_kill_between_durable_writes(
    session_store_case,
    kill_point,
) -> None:
    async def scenario() -> None:
        host = _Host(await _open_store(session_store_case))
        await host.ask()
        request = await host.request("approve", resolved_by=ACTOR)
        await host.resolve_and_die(request, kill_point)

        reopened = _another(session_store_case)
        await reopened.recover()

        page = await reopened.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        assert page.issues == []
        assert len(page.actions) == 1
        assert page.actions[0].kind is PendingActionKind.TOOL_APPROVAL
        assert page.actions[0].approval_id == request.approval_id
        assert page.actions[0].decision == PendingActionDecision(
            decision=ToolApprovalDecision.APPROVE,
            decided_by=ACTOR.subject,
            decided_at=NOW,
        )
        counts = await reopened.store.count_pending_actions(PendingActionQuery(session_id=SESSION))
        assert counts == {
            PendingActionKind.TOOL_APPROVAL: 1,
            PendingActionKind.USER_INPUT: 0,
            PendingActionKind.MANUAL_RECOVERY: 0,
        }
        await reopened.app.aclose()

    asyncio.run(scenario())


@pytest.mark.store_semantics
def test_decided_approval_corruption_mismatches_and_null_parity(session_store_case) -> None:
    async def scenario() -> None:
        store = await _open_store(session_store_case)

        def base_events(session_id: str, approval_id: str, call_id: str) -> list[Event]:
            return [
                _approval_request_event(
                    event_id=f"{session_id}-req",
                    session_id=session_id,
                    approval_id=approval_id,
                    tool_call_id=call_id,
                    tool_name="deploy",
                ),
            ]

        async def check_invalid(
            session_id: str, events: list[Event], checkpoint: dict[str, Any]
        ) -> None:
            await _seed_session(
                store,
                session_id,
                status=SessionStatus.INTERRUPTED,
                events=events,
                checkpoint=checkpoint,
            )
            page = await store.query_pending_actions(PendingActionQuery(session_id=session_id))
            assert page.actions == [], f"{session_id} unexpectedly returned actions: {page.actions}"
            assert [issue.code for issue in page.issues] == [
                PendingActionIssueCode.SOURCE_INVALID
            ], f"{session_id} issues: {page.issues}"

        # 1. Undecided approval followed by matching session.resumed -> source_invalid.
        await check_invalid(
            "undecided-resumed",
            [
                *base_events("undecided-resumed", "appr-1", "call-1"),
                Event(
                    id="undecided-resumed-evt",
                    type=EventType.SESSION_RESUMED,
                    session_id="undecided-resumed",
                    payload=_tool_round_identity_payload(),
                ),
            ],
            _approval_checkpoint("appr-1", "call-1", "deploy"),
        )

        # 2. Decided approval followed by session.resumed for a different round or empty payload.
        for label, resumed_payload in (
            ("other-round", {**_tool_round_identity_payload(_OTHER_ROUND_ID)}),
            ("other-step", {**_tool_round_identity_payload(), "model_step_id": _OTHER_STEP_ID}),
            (
                "other-attempt",
                {**_tool_round_identity_payload(), "model_attempt_id": _OTHER_ATTEMPT_ID},
            ),
            ("empty-payload", {}),
        ):
            sid = f"decided-wrong-resume-{label}"
            cp = _approval_checkpoint("appr-2", "call-2", "deploy")
            cp["approval_resolution_intent"] = _decided_intent("appr-2", "call-2")
            await check_invalid(
                sid,
                [
                    *base_events(sid, "appr-2", "call-2"),
                    Event(
                        id=f"{sid}-resumed",
                        type=EventType.SESSION_RESUMED,
                        session_id=sid,
                        payload=resumed_payload,
                    ),
                ],
                cp,
            )

        # 3. Decided approval followed by session.failed or session.completed barrier.
        for barrier_type in (EventType.SESSION_FAILED, EventType.SESSION_COMPLETED):
            sid = f"decided-barrier-{barrier_type.value.replace('.', '-')}"
            cp = _approval_checkpoint("appr-3", "call-3", "deploy")
            cp["approval_resolution_intent"] = _decided_intent("appr-3", "call-3")
            await check_invalid(
                sid,
                [
                    *base_events(sid, "appr-3", "call-3"),
                    Event(
                        id=f"{sid}-barrier",
                        type=barrier_type,
                        session_id=sid,
                        payload=_tool_round_identity_payload(),
                    ),
                ],
                cp,
            )

        # 4. Decided approval + matching session.resumed with altered or missing request event.
        cp_mismatch_evt = _approval_checkpoint("appr-4", "call-4", "deploy")
        cp_mismatch_evt["approval_resolution_intent"] = _decided_intent("appr-4", "call-4")
        await check_invalid(
            "decided-altered-request",
            [
                _approval_request_event(
                    event_id="altered-req",
                    session_id="decided-altered-request",
                    approval_id="appr-4",
                    tool_call_id="call-4",
                    tool_name="other_tool",
                ),
                Event(
                    id="altered-resumed",
                    type=EventType.SESSION_RESUMED,
                    session_id="decided-altered-request",
                    payload=_tool_round_identity_payload(),
                ),
            ],
            cp_mismatch_evt,
        )
        await check_invalid(
            "decided-missing-request",
            [
                Event(
                    id="missing-resumed",
                    type=EventType.SESSION_RESUMED,
                    session_id="decided-missing-request",
                    payload=_tool_round_identity_payload(),
                ),
            ],
            deepcopy(cp_mismatch_evt),
        )

        # 5. Corrupted approval_resolution_intent and actor subject variants -> source_invalid.
        corrupt_cases: list[tuple[str, dict[str, Any]]] = [
            (
                "wrong-approval-id",
                {"approval_resolution_intent": _decided_intent("other-appr", "call-5")},
            ),
            (
                "wrong-tool-call-id",
                {"approval_resolution_intent": _decided_intent("appr-5", "other-call")},
            ),
            (
                "wrong-round-id",
                {
                    "approval_resolution_intent": _decided_intent(
                        "appr-5", "call-5", tool_round_id=_OTHER_ROUND_ID
                    )
                },
            ),
            (
                "wrong-step-id",
                {
                    "approval_resolution_intent": _decided_intent(
                        "appr-5", "call-5", model_step_id=_OTHER_STEP_ID
                    )
                },
            ),
            (
                "wrong-attempt-id",
                {
                    "approval_resolution_intent": _decided_intent(
                        "appr-5", "call-5", model_attempt_id=_OTHER_ATTEMPT_ID
                    )
                },
            ),
            (
                "invalid-decision-str",
                {
                    "approval_resolution_intent": _decided_intent(
                        "appr-5", "call-5", decision="maybe"
                    )
                },
            ),
            (
                "invalid-decision-int",
                {"approval_resolution_intent": _decided_intent("appr-5", "call-5", decision=123)},
            ),
            ("intent-string", {"approval_resolution_intent": "corrupt"}),
            ("intent-list", {"approval_resolution_intent": ["corrupt"]}),
            ("intent-int", {"approval_resolution_intent": 42}),
            (
                "invalid-timestamp-str",
                {
                    "approval_resolution_intent": _decided_intent(
                        "appr-5", "call-5", pause_resolved_at="not-a-timestamp"
                    )
                },
            ),
            (
                "naive-timestamp-str",
                {
                    "approval_resolution_intent": _decided_intent(
                        "appr-5", "call-5", pause_resolved_at="2026-01-01T12:00:00"
                    )
                },
            ),
            (
                "invalid-timestamp-int",
                {
                    "approval_resolution_intent": _decided_intent(
                        "appr-5", "call-5", pause_resolved_at=12345
                    )
                },
            ),
            (
                "invalid-actor-subject-int",
                {
                    "approval_resolution_intent": _decided_intent("appr-5", "call-5"),
                    "approval_resolution_request": _resolution_request(123),
                },
            ),
            (
                "invalid-actor-subject-dict",
                {
                    "approval_resolution_intent": _decided_intent("appr-5", "call-5"),
                    "approval_resolution_request": _resolution_request({"nested": 1}),
                },
            ),
        ]
        for label, extra in corrupt_cases:
            sid = f"corrupt-intent-{label}"
            cp = _approval_checkpoint("appr-5", "call-5", "deploy")
            cp.update(extra)
            await check_invalid(sid, base_events(sid, "appr-5", "call-5"), cp)

        # Naive pause_resolved_at followed by matching session.resumed must not cross the barrier.
        naive_resumed_id = "corrupt-intent-naive-timestamp-resumed"
        naive_resumed_cp = _approval_checkpoint("appr-naive", "call-naive", "deploy")
        naive_resumed_cp["approval_resolution_intent"] = _decided_intent(
            "appr-naive", "call-naive", pause_resolved_at="2026-01-01T12:00:00"
        )
        await check_invalid(
            naive_resumed_id,
            [
                *base_events(naive_resumed_id, "appr-naive", "call-naive"),
                Event(
                    id=f"{naive_resumed_id}-evt",
                    type=EventType.SESSION_RESUMED,
                    session_id=naive_resumed_id,
                    payload=_tool_round_identity_payload(),
                ),
            ],
            naive_resumed_cp,
        )

        # 6. Dangling approval_resolution_intent on a tool round without pending_tool_approval.
        dangling_cp = _round_checkpoint(_TOOL_ROUND_ID, "call-dangling")
        dangling_cp["approval_resolution_intent"] = _decided_intent(
            "appr-dangling", "call-dangling"
        )
        await check_invalid(
            "dangling-intent-on-round",
            [
                Event(
                    id="dangling-started",
                    type=EventType.TOOL_CALL_STARTED,
                    session_id="dangling-intent-on-round",
                    tool_name="charge",
                    payload={
                        **_tool_round_identity_payload(),
                        "tool_call_id": "call-dangling",
                        "arguments": {},
                    },
                )
            ],
            dangling_cp,
        )

        # 7. approval_resolution_intent: None (JSON null) -> undecided across all 3 stores.
        null_cp = _approval_checkpoint("appr-null", "call-null", "deploy")
        null_cp["approval_resolution_intent"] = None
        await _seed_session(
            store,
            "intent-null-undecided",
            status=SessionStatus.INTERRUPTED,
            events=base_events("intent-null-undecided", "appr-null", "call-null"),
            checkpoint=null_cp,
        )
        null_page = await store.query_pending_actions(
            PendingActionQuery(session_id="intent-null-undecided")
        )
        assert null_page.issues == []
        assert len(null_page.actions) == 1
        assert null_page.actions[0].kind is PendingActionKind.TOOL_APPROVAL
        assert null_page.actions[0].decision is None

        # JSON null intent followed by matching session.resumed still fails closed.
        await check_invalid(
            "intent-null-resumed",
            [
                *base_events("intent-null-resumed", "appr-null", "call-null"),
                Event(
                    id="intent-null-resumed-evt",
                    type=EventType.SESSION_RESUMED,
                    session_id="intent-null-resumed",
                    payload=_tool_round_identity_payload(),
                ),
            ],
            deepcopy(null_cp),
        )

        # 8. Non-dict approval_resolution_request containers never crash and yield decided_by=None.
        for label, bad_request in (
            ("str", "corrupt"),
            ("bad-inner-request", {"request": "corrupt"}),
            ("bad-resolved-by", {"request": {"resolved_by": "corrupt"}}),
        ):
            sid = f"non-dict-request-{label}"
            cp = _approval_checkpoint("appr-req", "call-req", "deploy")
            cp["approval_resolution_intent"] = _decided_intent("appr-req", "call-req")
            cp["approval_resolution_request"] = bad_request
            await _seed_session(
                store,
                sid,
                status=SessionStatus.INTERRUPTED,
                events=[
                    *base_events(sid, "appr-req", "call-req"),
                    Event(
                        id=f"{sid}-resumed",
                        type=EventType.SESSION_RESUMED,
                        session_id=sid,
                        payload=_tool_round_identity_payload(),
                    ),
                ],
                checkpoint=cp,
            )
            req_page = await store.query_pending_actions(PendingActionQuery(session_id=sid))
            assert req_page.issues == []
            assert len(req_page.actions) == 1
            assert req_page.actions[0].decision == PendingActionDecision(
                decision=ToolApprovalDecision.APPROVE,
                decided_by=None,
                decided_at=None,
            )

        # 9. Legacy explicit null pause_resolved_at and non-UTC offset timestamps stay valid.
        for label, raw_timestamp, expected_at in (
            ("explicit-null", None, None),
            ("offset-utc", "2026-01-01T14:00:00+02:00", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
        ):
            sid = f"valid-timestamp-{label}"
            cp = _approval_checkpoint("appr-ts", "call-ts", "deploy")
            intent = _decided_intent("appr-ts", "call-ts")
            intent["pause_resolved_at"] = raw_timestamp
            cp["approval_resolution_intent"] = intent
            await _seed_session(
                store,
                sid,
                status=SessionStatus.INTERRUPTED,
                events=[
                    *base_events(sid, "appr-ts", "call-ts"),
                    Event(
                        id=f"{sid}-resumed",
                        type=EventType.SESSION_RESUMED,
                        session_id=sid,
                        payload=_tool_round_identity_payload(),
                    ),
                ],
                checkpoint=cp,
            )
            ts_page = await store.query_pending_actions(PendingActionQuery(session_id=sid))
            assert ts_page.issues == []
            assert len(ts_page.actions) == 1
            ts_decision = ts_page.actions[0].decision
            assert ts_decision == PendingActionDecision(
                decision=ToolApprovalDecision.APPROVE,
                decided_by=None,
                decided_at=expected_at,
            )
            if expected_at is not None:
                assert ts_decision is not None and ts_decision.decided_at is not None
                assert ts_decision.decided_at.tzinfo is UTC

        close: Any = getattr(store, "close", None)
        if close is not None:
            await close()

    asyncio.run(scenario())


@pytest.mark.store_semantics
def test_raw_checkpoint_stored_decision_key_is_ignored_without_intent(
    session_store_case,
) -> None:
    async def scenario() -> None:
        store = await _open_store(session_store_case)

        # 1. Spoofed raw "stored_decision" dict without approval_resolution_intent must NOT
        # bypass the session.resumed barrier (and must match SQLite/PostgreSQL parity).
        spoofed_id = "raw-stored-decision-spoofed"
        spoofed_cp = _approval_checkpoint("appr-spoof", "call-spoof", "deploy")
        spoofed_cp["stored_decision"] = {
            "decision": "approve",
            "decided_by": "spoofed",
            "decided_at": None,
        }
        await _seed_session(
            store,
            spoofed_id,
            status=SessionStatus.INTERRUPTED,
            events=[
                _approval_request_event(
                    event_id="spoof-req",
                    session_id=spoofed_id,
                    approval_id="appr-spoof",
                    tool_call_id="call-spoof",
                    tool_name="deploy",
                ),
                Event(
                    id="spoof-resumed",
                    type=EventType.SESSION_RESUMED,
                    session_id=spoofed_id,
                    payload=_tool_round_identity_payload(),
                ),
            ],
            checkpoint=spoofed_cp,
        )
        spoofed_page = await store.query_pending_actions(PendingActionQuery(session_id=spoofed_id))
        assert spoofed_page.actions == []
        assert [issue.code for issue in spoofed_page.issues] == [
            PendingActionIssueCode.SOURCE_INVALID
        ]

        # Recovery-planner / direct checkpoint projection must ignore raw "stored_decision" too.
        projected_spoofed = project_pending_action_checkpoint(spoofed_cp)
        assert projected_spoofed is not None
        assert "stored_decision" not in projected_spoofed
        spoofed_session = await store.load(spoofed_id)
        assert spoofed_session is not None
        spoofed_records = [
            project_pending_action_event_record(EventRecord(sequence=index + 1, event=event))
            for index, event in enumerate(await store.load_events(spoofed_id))
            if str(event.type) in PENDING_ACTION_EVENT_TYPE_VALUES
        ]
        spoofed_records.reverse()
        spoofed_proj_session = PendingActionSession.from_session(spoofed_session)
        assert (
            pending_action_from_records(spoofed_proj_session, spoofed_records, projected_spoofed)
            is None
        )
        assert pending_action_source_is_invalid(
            spoofed_proj_session, projected_spoofed, None, spoofed_records
        )

        # 2. Arbitrary non-dict raw "stored_decision" value without approval_resolution_intent
        # must be ignored (undecided approval, not source_invalid) across all 3 stores.
        opaque_id = "raw-stored-decision-opaque"
        opaque_cp = _approval_checkpoint("appr-opaque", "call-opaque", "deploy")
        opaque_cp["stored_decision"] = "user-data"
        await _seed_session(
            store,
            opaque_id,
            status=SessionStatus.INTERRUPTED,
            events=[
                _approval_request_event(
                    event_id="opaque-req",
                    session_id=opaque_id,
                    approval_id="appr-opaque",
                    tool_call_id="call-opaque",
                    tool_name="deploy",
                ),
            ],
            checkpoint=opaque_cp,
        )
        opaque_page = await store.query_pending_actions(PendingActionQuery(session_id=opaque_id))
        assert opaque_page.issues == []
        assert len(opaque_page.actions) == 1
        assert opaque_page.actions[0].kind is PendingActionKind.TOOL_APPROVAL
        assert opaque_page.actions[0].decision is None

        projected_opaque = project_pending_action_checkpoint(opaque_cp)
        assert projected_opaque is not None
        assert "stored_decision" not in projected_opaque

        close: Any = getattr(store, "close", None)
        if close is not None:
            await close()

    asyncio.run(scenario())
