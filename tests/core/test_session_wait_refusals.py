"""Typed RuntimeError subclasses for blocking approval, input, and wake checkpoints."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from tests.core.test_require_final_tool import _ApprovalPolicy
from tests.core.test_tool_completion import FinalTool, app_for, call

import cayu.sessions as cayu_sessions
from cayu import AgentSpec, CayuApp, Message, ResumeRequest, TurnRequest, send_turn
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import BoundWorkspace, WorkspaceBinding
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime._session_checkpoint_admission import _reject_unresumable_session_checkpoint
from cayu.sessions import (
    ForkSessionRequest,
    InMemorySessionStore,
    PendingActionKind,
    PendingActionQuery,
    SessionApprovalCheckpointPending,
    SessionInputCheckpointPending,
    SessionWakeCheckpointPending,
)
from cayu.tasks import SessionWakeNotContinued
from cayu.tasks.session_wakes import deliver_session_wake
from cayu.tools import UserInputTool
from cayu.vaults.redaction import SecretRedactor

CHECKPOINT_WAIT_ERRORS = (
    SessionApprovalCheckpointPending,
    SessionInputCheckpointPending,
    SessionWakeCheckpointPending,
)
_ASLEEP_TEXT = (
    "Session is asleep in sleep_until; it continues when its wake task runs. "
    "Interrupt it to stop waiting."
)
_USER_INPUT_MESSAGES = (
    "Session is awaiting user input. Answer it with "
    "resolve_user_input(...) before resuming with new messages.",
    "Session is awaiting user input.",
)
_EXPECTED_MESSAGES: dict[tuple[type[RuntimeError], bool], tuple[str, str]] = {
    (SessionApprovalCheckpointPending, False): (
        "Session has a pending tool approval. Resolve it with "
        "resolve_tool_approval(...) before resuming with new messages.",
        "Session has a pending tool approval.",
    ),
    (SessionInputCheckpointPending, False): _USER_INPUT_MESSAGES,
    (SessionWakeCheckpointPending, True): (_ASLEEP_TEXT, _ASLEEP_TEXT),
    (SessionWakeCheckpointPending, False): _USER_INPUT_MESSAGES,
}


async def _drain_resume(app: CayuApp, session_id: str) -> None:
    req = ResumeRequest(session_id=session_id, messages=[Message.text("user", "follow-up")])
    async for _ in app.resume(req):
        pass


async def assert_checkpoint_wait_refused(
    app: CayuApp,
    store,
    session_id: str,
    agent: str,
    expected: type[RuntimeError],
    *,
    action_kinds: tuple[PendingActionKind, ...],
    sleeping: bool = False,
    calls: list | None = None,
) -> None:
    resume_text, guard_text = _EXPECTED_MESSAGES[(expected, sleeping)]
    before = (
        await store.load(session_id),
        await store.load_checkpoint(session_id),
        await store.load_transcript(session_id),
        await store.load_events(session_id),
    )
    before_calls = None if calls is None else len(calls)
    turn = TurnRequest(
        agent_name=agent, session_id=session_id, messages=[Message.text("user", "follow-up")]
    )
    for action in (lambda: _drain_resume(app, session_id), lambda: send_turn(app, turn)):
        with pytest.raises(CHECKPOINT_WAIT_ERRORS) as caught:
            await action()
        assert type(caught.value) is expected and isinstance(caught.value, RuntimeError)
        assert str(caught.value) == resume_text and caught.value.__dict__ == {}
    with pytest.raises(CHECKPOINT_WAIT_ERRORS) as guard_exc:
        _reject_unresumable_session_checkpoint(before[0], before[1], redactor=SecretRedactor())
    assert type(guard_exc.value) is expected and isinstance(guard_exc.value, RuntimeError)
    assert str(guard_exc.value) == guard_text and guard_exc.value.__dict__ == {}
    assert (
        await store.load(session_id),
        await store.load_checkpoint(session_id),
        await store.load_transcript(session_id),
        await store.load_events(session_id),
    ) == before
    if calls is not None:
        assert len(calls) == before_calls
    actions = (await store.query_pending_actions(PendingActionQuery(session_id=session_id))).actions
    assert [action.kind for action in actions] == list(action_kinds)


def test_wait_refusal_classes_are_plain_direct_runtime_error_subclasses() -> None:
    for cls in CHECKPOINT_WAIT_ERRORS:
        assert cls.__bases__ == (RuntimeError,)
        err = cls("detail")
        assert str(err) == "detail" and err.__dict__ == {}
    for removed in ("SessionPendingToolApproval", "SessionAwaitingUserInput", "SessionAsleep"):
        assert not hasattr(cayu_sessions, removed)


def test_pending_tool_approval_refuses_with_typed_error_without_admission() -> None:
    async def scenario() -> None:
        store, provider, tool = InMemorySessionStore(), ScriptedModelProvider([call()]), FinalTool()
        app = app_for(store, provider, tool, tool_policy=_ApprovalPolicy())
        paused = await send_turn(
            app,
            TurnRequest(
                agent_name="support",
                session_id="approval-wait",
                messages=[Message.text("user", "go")],
            ),
        )
        assert paused.interruption is not None and paused.interruption.kind == "tool_approval"
        await assert_checkpoint_wait_refused(
            app,
            store,
            "approval-wait",
            "support",
            SessionApprovalCheckpointPending,
            action_kinds=(PendingActionKind.TOOL_APPROVAL,),
            calls=provider.requests,
        )
        assert tool.calls == 0

    asyncio.run(scenario())


def test_ordinary_user_input_refuses_with_typed_error_without_admission() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="ask", name="ask_user", arguments={"question": "Which?"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="m"), tools=[UserInputTool()])
        paused = await send_turn(
            app,
            TurnRequest(
                agent_name="assistant",
                session_id="input-wait",
                messages=[Message.text("user", "go")],
            ),
        )
        assert paused.interruption is not None and paused.interruption.kind == "user_input"
        await assert_checkpoint_wait_refused(
            app,
            store,
            "input-wait",
            "assistant",
            SessionInputCheckpointPending,
            action_kinds=(PendingActionKind.USER_INPUT,),
            calls=provider.requests,
        )

    asyncio.run(scenario())


def test_sleep_until_and_stopped_wake_handover_refuse_as_wake_checkpoint(tmp_path, request) -> None:
    from tests.core.test_sleep_until import _app as sleep_app
    from tests.core.test_sleep_until import _Clock, _sleeping, _stores

    class FlakyBinding(WorkspaceBinding):
        def __init__(self) -> None:
            self.binds = 0

        async def bind(self, workspace, runner, **kwargs):
            del kwargs
            self.binds += 1
            if self.binds == 2:
                raise RuntimeError("environment could not reconnect")
            return BoundWorkspace(workspace=workspace, source_workspace=workspace, runner=runner)

        async def finalize(self, bound, **kwargs):
            del bound, kwargs

    async def scenario() -> None:
        clock = _Clock(datetime.now(UTC))
        sessions, tasks = _stores("memory", tmp_path, request, clock)
        calls: list = []
        app = sleep_app(sessions, tasks, clock, calls=calls, arguments={"duration_seconds": 1})
        app.register_environment(
            Environment(EnvironmentSpec(name="flaky"), binding=FlakyBinding()), default=True
        )
        try:
            pending = await _sleeping(app, sessions, "sleep-wait")
            cp = await sessions.load_checkpoint("sleep-wait")
            assert cp is not None and "pending_wake" in cp
            await assert_checkpoint_wait_refused(
                app,
                sessions,
                "sleep-wait",
                "sleeper",
                SessionWakeCheckpointPending,
                action_kinds=(PendingActionKind.WAKE,),
                sleeping=True,
                calls=calls,
            )
            with pytest.raises(RuntimeError) as fork_exc:
                async for _ in app.fork_session(ForkSessionRequest(source_session_id="sleep-wait")):
                    pass
            assert type(fork_exc.value) is RuntimeError and str(fork_exc.value) == _ASLEEP_TEXT

            clock.advance(1.1)
            with pytest.raises(SessionWakeNotContinued):
                await deliver_session_wake(
                    app, session_id="sleep-wait", wake_id=pending["input_id"]
                )
            handed = await sessions.load_checkpoint("sleep-wait")
            assert handed is not None and "pending_wake" not in handed
            assert handed["pending_user_input"]["wake"] is not None
            await assert_checkpoint_wait_refused(
                app,
                sessions,
                "sleep-wait",
                "sleeper",
                SessionWakeCheckpointPending,
                action_kinds=(PendingActionKind.WAKE,),
                calls=calls,
            )
        finally:
            await app.aclose()

    asyncio.run(scenario())
