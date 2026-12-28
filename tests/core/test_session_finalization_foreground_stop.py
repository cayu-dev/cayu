"""Stopping a delegated interaction revokes automatic continuation by its child."""

import pytest
from tests.core.test_foreground_approval_pause_keeps_interrupt import _PauseStore
from tests.core.test_foreground_subagent_recovery import _app, _Provider
from tests.runtime.operator_interrupt_support import OPERATOR_REASON, OperatorInterrupt

from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.approvals.tools import ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.providers import ModelStreamEvent
from cayu.sessions._invocation_lifecycle import SettleInvocationCommand
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tasks.dispatch import DispatchRequest
from cayu.tools.user_input import UserInputTool


class _AtomicPauseStore(_PauseStore):
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1


@pytest.mark.anyio
@pytest.mark.parametrize("store_type", [_PauseStore, _AtomicPauseStore])
@pytest.mark.parametrize("gate", ["approval", "ordinary"])
async def test_operator_stop_without_initial_decision_blocks_late_child_resume(
    store_type, gate, monkeypatch
):
    store = store_type()
    provider = _Provider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="delegate", name="subagent", arguments={"agent": "child", "task": "work"}
                ),
                ModelStreamEvent.completed(),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="ask", name="ask_user", arguments={"question": "Continue?"}
                ),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("child finished"), ModelStreamEvent.completed()],
            [ModelStreamEvent.text_delta("parent must not run"), ModelStreamEvent.completed()],
        ]
    )
    worker = _app(store, provider, gate=gate, child_tools=[UserInputTool()])
    api = _app(store, _Provider([]), gate=gate, child_tools=[UserInputTool()])
    operator = OperatorInterrupt(api, store, session_id="parent")
    request_id = None

    async def stop_before_pause():
        nonlocal request_id
        await operator.commit()
        checkpoint = await store.load_checkpoint("parent")
        assert invocation_terminal_decision_from_checkpoint(checkpoint) is None
        request_id = checkpoint["pending_session_interrupt"]["interruption_request_id"]

    if store_type is _AtomicPauseStore:
        # Model the API reading the pending round just before the worker installs
        # the wait. The stop transaction itself sees the real, retained wait.
        load = api._runtime_session_store.load_checkpoint

        async def read_before_wait(session_id):
            checkpoint = await load(session_id)
            if session_id == "parent":
                monkeypatch.setattr(api._runtime_session_store, "load_checkpoint", load)
                checkpoint.pop("foreground_child_wait")
            return checkpoint

        monkeypatch.setattr(api._runtime_session_store, "load_checkpoint", read_before_wait)

    if gate == "ordinary":
        publish = worker._session_finalization.publish_sibling_interaction_transition

        async def interrupt_before_transition(**kwargs):
            if kwargs["session"].id == "parent":
                monkeypatch.setattr(
                    worker._session_finalization, "publish_sibling_interaction_transition", publish
                )
                await stop_before_pause()
            return await publish(**kwargs)

        monkeypatch.setattr(
            worker._session_finalization,
            "publish_sibling_interaction_transition",
            interrupt_before_transition,
        )

    try:
        events = [
            event
            async for event in worker.run(
                RunRequest(
                    session_id="parent", agent_name="parent", messages=[Message.text("user", "go")]
                )
            )
        ]
        if gate == "approval":
            approval = (await store.load_checkpoint("parent"))["pending_tool_approval"]
            store.before_pause = stop_before_pause
            request = ToolApprovalRequest(
                session_id="parent",
                approval_id=approval["approval_id"],
                tool_round_id=approval["tool_round_id"],
                tool_call_id=approval["tool_call_id"],
                decision="approve",
            )
            events = [event async for event in worker.resolve_tool_approval(request)]
        await operator.settle()
        assert await worker.drain_background_interruptions(timeout_s=5)
        stopped = await store.load_events("parent")
        assert stopped[-1].type is EventType.SESSION_INTERRUPTED
        assert stopped[-1].payload["interruption_type"] == "operator_requested"
        assert stopped[-1].payload["reason"] == OPERATOR_REASON
        assert stopped[-1].payload["interruption_request_id"] == request_id
        assert events[-1].payload["interruption_type"] == "operator_requested"
        retry = [
            event
            async for event in api.interrupt_session(
                InterruptSessionRequest(session_id="parent", reason=OPERATOR_REASON)
            )
        ]
        assert retry[-1].id == events[-1].id
        checkpoint = await store.load_checkpoint("parent")
        # The stop closed the round, so nothing of the wait is left to resume.
        assert not {"foreground_child_wait", "pending_tool_round", "pending_tool_approval"} & {
            *checkpoint
        }
        started = next(e for e in stopped if e.type is EventType.INTERACTION_STARTED)
        closed = [e for e in stopped if e.type is EventType.INTERACTION_INTERRUPTED]
        assert [e.interaction_id for e in closed] == [started.interaction_id]
        if store_type is _AtomicPauseStore:
            decision = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
            assert decision is not None and decision.interruption_request_id == request_id

        failed = next(e for e in stopped if e.type is EventType.TOOL_CALL_FAILED)
        child_id = failed.payload["result"]["structured"]["child_session_id"]
        question = (await store.load_checkpoint(child_id))["pending_user_input"]["input_id"]
        answer = UserInputResponse(session_id=child_id, input_id=question, answer="yes")
        _ = [event async for event in worker.resolve_user_input(answer)]
        await worker.recover_persisted_event_side_effects()
        assert (await store.load(answer.session_id)).status is SessionStatus.COMPLETED
        assert (await store.load("parent")).status is SessionStatus.INTERRUPTED
        assert await store.load_events("parent") == stopped
        assert len(provider.requests) == 3
    finally:
        await worker.aclose()
        await api.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("queued", [False, True], ids=["same-app", "queued-dispatch"])
async def test_operator_stop_during_foreground_pause_write(queued, monkeypatch):
    # A local stop cancels the run with only its marker committed. A remote
    # stop of a queued run elects the terminal decision before the write.
    store = _AtomicPauseStore() if queued else _PauseStore()
    responses = [
        [
            ModelStreamEvent.tool_call(
                id="delegate", name="subagent", arguments={"agent": "child", "task": "work"}
            ),
            ModelStreamEvent.completed(),
        ],
        [
            ModelStreamEvent.tool_call(id="ask", name="ask_user", arguments={"question": "Go?"}),
            ModelStreamEvent.completed(),
        ],
    ]
    if queued:
        responses.insert(0, [ModelStreamEvent.text_delta("ready"), ModelStreamEvent.completed()])
    worker = _app(store, _Provider(responses), child_tools=[UserInputTool()])
    api = _app(store, _Provider([]), child_tools=[UserInputTool()]) if queued else worker
    operator = OperatorInterrupt(api, store, session_id="parent")
    runtime_store = worker._runtime_session_store
    apply = runtime_store.apply_invocation_lifecycle_command
    request_id = None

    async def interrupt_during_pause(command):
        nonlocal request_id
        if (
            isinstance(command, SettleInvocationCommand)
            and command.session_id == "parent"
            and command.transition.event.type is EventType.INTERACTION_PAUSED
        ):
            await operator.commit()
            checkpoint = await store.load_checkpoint("parent")
            request_id = checkpoint["pending_session_interrupt"]["interruption_request_id"]
            assert (invocation_terminal_decision_from_checkpoint(checkpoint) is not None) is queued
        return await apply(command)

    monkeypatch.setattr(runtime_store, "apply_invocation_lifecycle_command", interrupt_during_pause)
    try:
        request = RunRequest(
            session_id="parent", agent_name="parent", messages=[Message.text("user", "go")]
        )
        events = [event async for event in worker.run(request)]
        if queued:
            envelope = await worker._prepare_queued_dispatch(
                DispatchRequest(session_id="parent", messages=[Message.text("user", "work")]),
                queue_task_id="queue-task",
            )
            events = [event async for event in worker._dispatch_queued(envelope)]
        await operator.settle()
        assert await worker.drain_background_interruptions(timeout_s=5)
        assert (await store.load("parent")).status is SessionStatus.INTERRUPTED
        assert "pending_tool_round" not in await store.load_checkpoint("parent")
        stops = [
            e for e in await store.load_events("parent") if e.type is EventType.SESSION_INTERRUPTED
        ]
        assert len(stops) == 1
        assert stops[0].payload["interruption_type"] == "operator_requested"
        assert stops[0].payload["reason"] == OPERATOR_REASON
        assert stops[0].payload["interruption_request_id"] == request_id
        assert events[-1].id == operator.outcome["events"][-1].id
        if queued:
            assert stops[0].id == envelope.terminal_event_id
            assert stops[0].payload["session_run_operation_id"] == envelope.dispatch_operation_id
            replay = [event async for event in worker._dispatch_queued(envelope)]
            assert [event.id for event in replay] == [events[-1].id]
    finally:
        await worker.aclose()
        if queued:
            await api.aclose()
