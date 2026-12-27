"""A standing worker can consume the exact original completion after a pause."""

import asyncio
import json
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from tests.core.test_answered_delivery import _Clock
from tests.core.test_standing import _Clock as _StandingClock
from tests.core.test_standing import _stores
from tests.core.test_standing_deployment import _approved, _Registry, _Tool

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import SyncBinding
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime import _session_outcome_publication as publication
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, PendingActionKind, SessionRunFenced, SessionStatus
from cayu.sessions._invocation_scope import _activate_session_run_fence
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
    owed_decision_event_id,
)
from cayu.standing import StandingEventStatus, StandingScope, register_standing_agent
from cayu.tasks import (
    InMemoryTaskStepStore,
    InMemoryTaskStore,
    TaskQuery,
    TaskStatus,
    run_task_worker,
)
from cayu.tasks.session_wakes import (
    SESSION_WAKE_TASK_TYPE,
    SessionWakeNotContinued,
    SessionWakeOutcome,
    deliver_session_wake,
)
from cayu.tools import SleepUntilTool, UserInputTool
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.workspaces.local import LocalWorkspace

# A wake and a retry can become due together.
_DELAY = 30


class _Script(ScriptedModelProvider):
    @property
    def execution_profile_identity(self):
        return ExecutionProfileBehaviorIdentity(
            name=self.name, behavior_version="1", implementation_version="1"
        )


def _call(name, **arguments):
    return [
        ModelStreamEvent.tool_call(id="call_" + name, name=name, arguments=arguments),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


async def _resolve(app, action, clock, work):
    if action.kind == PendingActionKind.WAKE:
        clock.now = action.wake_at
        await work(TaskQuery(type=SESSION_WAKE_TASK_TYPE))
        return
    if action.kind == PendingActionKind.USER_INPUT:
        stream = app.resolve_user_input(
            UserInputResponse(session_id=action.session.id, input_id=action.input_id, answer="blue")
        )
    else:
        assert action.kind == PendingActionKind.TOOL_APPROVAL
        stream = app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=action.session.id,
                approval_id=action.approval_id,
                tool_round_id=action.round_id,
                tool_call_id=action.tool_call_id,
                decision=ToolApprovalDecision.APPROVE,
            )
        )
    async for _ in stream:
        pass


@pytest.mark.parametrize("settled", [False, True], ids=["first", "settled"])
@pytest.mark.parametrize(
    "pauses",
    [
        (PendingActionKind.USER_INPUT,),
        (PendingActionKind.TOOL_APPROVAL,),
        (PendingActionKind.WAKE,),
        pytest.param((PendingActionKind.USER_INPUT, PendingActionKind.TOOL_APPROVAL), id="upgrade"),
    ],
)
def test_answered_queue(pauses, settled):
    asyncio.run(_scenario(pauses, settled))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("settled", [False, True], ids=["first", "settled"])
def test_wake_closes_before_turn_publication(tmp_path, backend, settled):
    asyncio.run(_early_wake(tmp_path, backend, settled))


@pytest.mark.parametrize("conflict", ["decision", "epoch"])
def test_wake_handover_keeps_publication_fences(tmp_path, conflict):
    asyncio.run(_early_wake(tmp_path, "memory", False, conflict=conflict))


async def _early_wake(tmp_path, backend, settled, *, conflict=None):
    clock = _StandingClock()
    sessions, tasks, steps = _stores(backend, tmp_path, clock)
    outcomes = []
    done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
    script = ([done] if settled else []) + [_call("sleep_until", duration_seconds=_DELAY), done]
    async with CayuApp(
        session_store=sessions,
        task_store=tasks,
        task_step_store=steps,
        owned_resources=(sessions, tasks, steps) if backend == "sqlite" else (),
        clock=lambda: clock.now,
        enable_logging=False,
    ) as app:
        app.register_provider(_Script(script), default=True)
        app.register_agent(AgentSpec(name="plain", model="local"), tools=[SleepUntilTool()])
        agent = register_standing_agent(
            app,
            "plain",
            scope=StandingScope("tasks", "sessions", "operator", "local"),
            defer_seconds=_DELAY,
            on_outcome=outcomes.append,
        )
        sid = agent.session_id("thread")

        async def work():
            return await run_task_worker(
                app, tasks, agent.handler, worker_id="worker", query=agent.query, max_tasks=1
            )

        if settled:
            await agent.enqueue(app, thread_key="thread", event_id="seed", text="seed")
            assert await work() == 1 and outcomes.pop().status == StandingEventStatus.COMPLETED
        original = await agent.enqueue(app, thread_key="thread", event_id="sleep", text="sleep")
        paused = asyncio.get_running_loop().create_future()
        closed = asyncio.Event()
        emit = app._session_finalization.emit_turn_completed_once
        resolve = app._resolve_user_input_private
        decided_by = publication._decided_by

        def match_decision(state, event):
            if conflict == "decision" and event and event.type == EventType.INTERACTION_PAUSED:
                # Only the decision lookup sees a different event. Keep the
                # real event intact for durable projection to the caller.
                event = event.model_copy(update={"id": "unrelated"})
            return decided_by(state, event)

        async def before_turn(**kwargs):
            if kwargs["status"] == SessionStatus.INTERRUPTED and not paused.done():
                paused.set_result(None)
                await closed.wait()
                if conflict == "epoch":
                    # Use a different invocation's fence in an isolated context.
                    async def stale_append():
                        session = kwargs["session"]
                        _activate_session_run_fence(
                            session.model_copy(update={"run_epoch": session.run_epoch + 1})
                        )
                        return await emit(**kwargs)

                    with pytest.raises(SessionRunFenced, match="run epoch"):
                        await asyncio.create_task(stale_append())
                    # Inspect before the real publisher can finish the decision.
                    events = await sessions.load_events(sid)
                    assert not any(event.type == EventType.TURN_COMPLETED for event in events)
            return await emit(**kwargs)

        async def after_close(response, **kwargs):
            # The independent timer has handed over the checkpoint. Keep its
            # continuation out of admission until the original publisher exits.
            assert kwargs["wake_delivery"]
            closed.set()
            assert await producer == 1
            row = await tasks.load_task(original.id)
            if conflict == "decision":
                assert row and row.status == TaskStatus.FAILED and row.error
                assert row.error["error"] == "SessionRunFenced", row.error
                assert "another terminal decision" in row.error["message"]
                assert not outcomes
                return
            assert row and row.status == TaskStatus.PENDING, row.error if row else None
            [admitted] = outcomes
            assert decision is not None
            assert admitted.status == StandingEventStatus.ADMITTED
            assert admitted.kind == ("settled" if settled else "first")
            assert admitted.interaction_id == decision.interaction_id
            released = await sessions.load(sid)
            assert released and released.status == SessionStatus.INTERRUPTED
            assert released.run_epoch == decision.run_epoch + 1
            async for event in resolve(response, **kwargs):
                yield event

        with (
            patch.object(publication, "_decided_by", match_decision),
            patch.object(app._session_finalization, "emit_turn_completed_once", before_turn),
            patch.object(app, "_resolve_user_input_private", after_close),
        ):
            producer = asyncio.create_task(work())
            try:
                await asyncio.wait({paused, producer}, return_when=asyncio.FIRST_COMPLETED)
                assert paused.done()
                decision = invocation_terminal_decision_from_checkpoint(
                    await sessions.load_checkpoint(sid)
                )
                assert decision is not None
                [wake] = await tasks.list_tasks(TaskQuery(type=SESSION_WAKE_TASK_TYPE))
                assert wake.available_at and wake.input["session_id"] == sid
                clock.now = wake.available_at
                wake_id = wake.input["wake_id"]
                assert wake_id == decision.terminal_payload["wake_id"]
                delivery = deliver_session_wake(app, session_id=sid, wake_id=wake_id)
                if conflict == "decision":
                    with pytest.raises(SessionWakeNotContinued):
                        await delivery
                else:
                    assert await delivery == SessionWakeOutcome.CONTINUED
            finally:
                closed.set()
                await producer
        handover = await sessions.load_runtime_publication_receipt(sid, f"wake-close:{wake_id}")
        assert handover and handover.source_run_epoch == decision.run_epoch
        events = await sessions.load_events(sid)
        [pause] = [event for event in events if event.type == EventType.INTERACTION_PAUSED]
        assert pause.id == decision.interaction_event_id
        assert pause.payload["pending_action_kind"] == "wake"
        ids = [event.id for event in events]
        if conflict == "decision":
            assert owed_decision_event_id(decision, "turn_completed") not in ids
            assert decision.terminal_event_id not in ids
            assert not any(event.type == EventType.INTERACTION_RESUMED for event in events)
            return
        assert (
            ids.index(pause.id)
            < ids.index(handover.appended_event_ids[0])
            < ids.index(owed_decision_event_id(decision, "turn_completed"))
            < ids.index(decision.terminal_event_id)
        )
        [resumed] = [event for event in events if event.type == EventType.INTERACTION_RESUMED]
        assert resumed.interaction_id == pause.interaction_id
        completed = await sessions.load(sid)
        assert completed and completed.status == SessionStatus.COMPLETED
        assert completed.run_epoch == decision.run_epoch + 3


def test_expired_approval_releases_the_next_event():
    asyncio.run(_scenario((PendingActionKind.TOOL_APPROVAL,), settled=False, expire=True))


@pytest.mark.parametrize("settled", [False, True], ids=["first", "settled"])
def test_workspace_copy_back_releases_the_next_event(tmp_path, settled):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    environment = Environment(
        EnvironmentSpec(name="local"),
        workspace=LocalWorkspace(source, workspace_id="source"),
        binding=SyncBinding(target_workspace=LocalWorkspace(target, workspace_id="target")),
    )

    def provider(batches):
        def respond(request):
            (target / "result").write_text(str(len(batches)))
            return batches.pop(0)

        return _Script(response_factory=respond)

    asyncio.run(
        _scenario(
            (PendingActionKind.USER_INPUT,), settled, environment=environment, provider=provider
        )
    )
    assert (source / "result").read_text() == "1"


async def _scenario(pauses, settled, *, expire=False, environment=None, provider=_Script):
    clock = _Clock()
    clock.now = datetime.now(UTC)
    sessions = InMemorySessionStore(ownership_clock=clock)
    tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
    steps, registry, outcomes = InMemoryTaskStepStore(), _Registry(), []
    upgrade = len(pauses) > 1
    record, write = _Tool("record"), _Tool("write")
    calls = {
        PendingActionKind.USER_INPUT: _call("ask_user", question="Which colour?"),
        PendingActionKind.TOOL_APPROVAL: _call("record", value="blue"),
        PendingActionKind.WAKE: _call("sleep_until", duration_seconds=_DELAY),
    }
    done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
    script = ([done] if settled else []) + [calls[kind] for kind in pauses] + [done, done]

    async with AsyncExitStack() as stack:

        async def register(batches, additions=()):
            app = await stack.enter_async_context(
                CayuApp(
                    session_store=sessions,
                    task_store=tasks,
                    task_step_store=steps,
                    clock=clock,
                    enable_logging=False,
                )
            )
            if environment is not None:
                app.register_environment(environment, default=True)
            app.register_provider(provider(batches), default=True)
            app.register_agent(
                AgentSpec(name="plain", model="local"),
                tools=[UserInputTool(), SleepUntilTool(), record, *([write] if additions else [])],
                tool_policy=AlwaysRequireApprovalToolPolicy(
                    tools=["record"], expires_in_seconds=_DELAY if expire else None
                ),
            )
            deployment = None
            if upgrade:
                deployment = await _approved(
                    app, registry, "new" if additions else "old", additions
                )
            return app, register_standing_agent(
                app,
                "plain",
                scope=StandingScope("tasks", "sessions", "operator", "local"),
                deployment=deployment,
                defer_seconds=_DELAY,
                on_outcome=outcomes.append,
            )

        app, agent = await register(script)
        sid = agent.session_id("thread")

        async def work(query=None):
            assert (
                await run_task_worker(
                    app,
                    tasks,
                    agent.handler,
                    worker_id="worker",
                    query=query or agent.query,
                    max_tasks=1,
                )
                == 1
            )

        async def send(event):
            task = await agent.enqueue(app, thread_key="thread", event_id=event, text=event)
            await work()
            assert outcomes[-1].event_id == event
            return await tasks.load_task(task.id)

        if settled:
            assert (await send("seed")).status == TaskStatus.COMPLETED
        original = await send("original")
        admitted = outcomes[-1]
        assert (
            original.status == TaskStatus.PENDING
            and admitted.status == StandingEventStatus.ADMITTED
        )
        assert admitted.kind == ("settled" if settled else "first")
        clock.now = max(clock.now, datetime.now(UTC)) + timedelta.resolution
        waiting = await send("later")
        assert outcomes[-1].status == StandingEventStatus.DEFERRED
        assert waiting.available_at > original.available_at and not await steps.list_steps(
            waiting.id
        )
        for kind in pauses:
            (action,) = (await sessions.query_pending_actions_for_sessions([sid])).actions
            assert action.kind == kind
            if expire:
                clock.now += timedelta(seconds=_DELAY)
            await _resolve(app, action, clock, work)
        if expire:
            events = await sessions.load_events(sid)
            assert any(e.type == EventType.TOOL_CALL_APPROVAL_EXPIRED for e in events)
        assert record.calls == (
            [{"value": "blue"}] if PendingActionKind.TOOL_APPROVAL in pauses and not expire else []
        )

        clock.now = max(clock.now, original.available_at)
        await work()
        proof = outcomes[-1]
        assert proof.status == StandingEventStatus.COMPLETED and not proof.elected
        assert proof.interaction_id == admitted.interaction_id and proof.completion_event_id
        assert proof.admitted_run_epoch == admitted.admitted_run_epoch
        assert proof.released_run_epoch == admitted.admitted_run_epoch + 2 * len(pauses) + 1
        completed = await tasks.load_task(original.id)
        assert completed and completed.result == proof.to_result_dict()

        clock.now = max(clock.now, waiting.available_at)
        # Neither a different completion nor a missing closure can authorize this turn.
        if upgrade:
            app, agent = await register([_call("write", value="go"), done], ("write",))
            page = await tasks.list_tasks()
            for task in page:
                if task.id == original.id:
                    assert task.result
                    task.result["completion_event_id"] = "unrelated"
            missing = patch.object(tasks, "list_tasks", return_value=page)
        elif environment is not None:
            load = sessions._load_historical_interaction_settlement_record
            reads = 0

            async def lose_terminal(session_id, event_id, *, terminal=False):
                nonlocal reads
                if terminal:
                    reads += 1
                    if reads == 2:
                        return None
                return await load(session_id, event_id, terminal=terminal)

            missing = patch.object(
                sessions, "_load_historical_interaction_settlement_record", lose_terminal
            )
        else:
            missing = patch.object(sessions, "load_runtime_publication_receipt", return_value=None)
        with missing:
            await work()
        assert outcomes[-1].reason == "unresolved_predecessor_proof"
        assert not await steps.list_steps(waiting.id) and not write.calls
        retry = await tasks.load_task(waiting.id)
        assert retry and retry.available_at
        clock.now = retry.available_at
        await work()
        delivered = await tasks.load_task(waiting.id)
        assert delivered and delivered.status == TaskStatus.COMPLETED
        assert delivered.result and delivered.result["event_id"] == "later"
        assert delivered.result["session_instance_id"] == proof.session_instance_id
        assert delivered.result["admitted_run_epoch"] == proof.released_run_epoch + 1
        assert delivered.result["interaction_id"] != proof.interaction_id
        assert write.calls == ([{"value": "go"}] if upgrade else [])
        if upgrade:
            (saved,) = [r for r in map(json.loads, registry.records.values()) if "creation" in r]
            assert saved["creation"]["admitted_run_epoch"] == 1
            assert saved["creation"]["released_run_epoch"] == (
                2 if settled else proof.released_run_epoch
            )
            assert saved["latest"]["completion_event_id"] == delivered.result["completion_event_id"]
