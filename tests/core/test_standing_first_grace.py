"""A standing worker can finish a first delivery during handler grace."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from tests.core.test_continuation_deadlines import skip_ahead as skip_ahead
from tests.core.test_managed_delivery import (
    _ACCESS,
    _SCOPE,
    _TASK_LABELS,
    _create_scoped_delivery,
    _DeliveryPolicy,
    _make_app,
    _make_stores,
)
from tests.core.test_standing import _app, _Clock, _scope, _stores, _text, _tool_call

from cayu import EventType
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.approvals.user_input import UserInputResponse
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    HandlerTimeLimit,
    current_handler_time_limit,
    default_run_deadline,
    execution_deadline_scope,
    task_event_deadline_scope,
)
from cayu.evals import ScriptedModelProvider
from cayu.resource_access import admit_access, execution_access
from cayu.runtime._first_delivery import _FirstDeliveryPin
from cayu.sessions.event_queries import EventQuery
from cayu.standing import StandingEventStatus, register_standing_agent
from cayu.tasks import TaskStatus, run_task_worker
from cayu.tasks._managed_delivery import (
    _ManagedDeliveryOwnershipError,
    _ManagedDeliveryStateError,
    _run_managed_text_delivery,
)
from cayu.tasks.handler_cancellation import TaskCancellationRequested, TaskCancellationSignal
from cayu.tasks.steps import TaskSteps
from cayu.tools import UserInputTool


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_answered_first_replays_during_grace(backend, tmp_path, monkeypatch, skip_ahead):
    async def scenario():
        clock = _Clock()
        sessions, tasks, steps = _stores(backend, tmp_path, clock)
        provider = ScriptedModelProvider(
            [_tool_call("ask_user", {"question": "Which colour?"}, "ask"), _text("blue")]
        )
        async with _app(sessions, tasks, steps, provider, tools=[UserInputTool()]) as app:
            outcomes = []
            agent = register_standing_agent(
                app, "triage", scope=_scope(), defer_seconds=5, on_outcome=outcomes.append
            )
            sid = agent.session_id("thread")
            task = await agent.enqueue(app, thread_key="thread", event_id="ask", text="ask")

            async def work():
                assert (
                    await run_task_worker(
                        app,
                        tasks,
                        agent.handler,
                        query=agent.query,
                        worker_id="worker",
                        max_tasks=1,
                        execution_timeout_s=120,
                        execution_grace_s=60,
                    )
                    == 1
                )

            await work()
            (admitted,) = outcomes
            assert admitted.kind == "first" and admitted.status is StandingEventStatus.ADMITTED
            pending = await tasks.load_task(task.id)
            assert pending.status is TaskStatus.PENDING
            (action,) = (await sessions.query_pending_actions_for_sessions([sid])).actions
            async for _ in app.resolve_user_input(
                UserInputResponse(session_id=sid, input_id=action.input_id, answer="blue")
            ):
                pass
            (completed,) = await sessions.query_events(
                EventQuery(session_id=sid, event_types=(EventType.INTERACTION_COMPLETED,))
            )
            assert completed.event.interaction_id == admitted.interaction_id
            assert len(provider.requests) == 2
            saved = await steps.list_steps(task.id)
            clock.now = pending.available_at

            # Spend the retry's soft budget reading the existing claim.
            claim = TaskSteps.claim
            entered_grace = False

            async def slow_claim(self, step):
                nonlocal entered_grace
                result = await claim(self, step)
                if not entered_grace:
                    assert result is not None
                    limit = current_handler_time_limit()
                    assert limit is not None and not limit.expired
                    skip_ahead(limit.soft_timeout_s + limit.grace_s / 2)
                    assert limit.expired and not limit.cancelled
                    entered_grace = True
                return result

            monkeypatch.setattr(TaskSteps, "claim", slow_claim)
            await work()
            assert entered_grace
            replay = await tasks.load_task(task.id)
            assert replay.status is TaskStatus.COMPLETED, replay.error
            assert replay.result["completion_event_id"] == completed.event.id
            assert not outcomes[-1].elected
            assert await steps.list_steps(task.id) == saved
            assert len(provider.requests) == 2

    asyncio.run(scenario())


def test_first_grace_preserves_submission_and_replay_guards(skip_ahead):
    async def scenario():
        sessions, tasks, steps = _make_stores("memory", None)
        policy, calls = _DeliveryPolicy(), []
        async with _make_app(sessions, tasks, steps, calls, policy=policy) as app:
            access = await admit_access(app, "member")
            await _create_scoped_delivery(access, _FirstDeliveryPin("target", "plain", "begin"))
            task = await tasks.claim_task("worker")

            async def deliver(*, replay_only):
                return await _run_managed_text_delivery(
                    app, tasks, task, "worker", scope=_SCOPE, replay_only=replay_only
                )

            async with execution_access(
                task.invocation.resource_access, policy, _TASK_LABELS, kind="tasks"
            ):
                # Both fresh-run gates must refuse before reserving a delivery.
                async with HandlerTimeLimit(120, grace_s=60) as limit:
                    skip_ahead(70)
                    with pytest.raises(ExecutionDeadlineExceeded) as denied:
                        await deliver(replay_only=False)
                    assert denied.value.time_limit is limit
                    with pytest.raises(_ManagedDeliveryStateError, match="lost its saved"):
                        await deliver(replay_only=True)
                with (
                    default_run_deadline(limit.run_deadline()),
                    pytest.raises(ExecutionDeadlineExceeded),
                ):
                    await deliver(replay_only=False)
                assert not await steps.list_steps(task.id)
                assert not calls and await sessions.load("target") is None

                original = await deliver(replay_only=False)
                assert original.elected and original.completion is not None
                saved = await steps.list_steps(task.id)
                async with HandlerTimeLimit(120, grace_s=60):
                    skip_ahead(70)
                    for scope in (execution_deadline_scope, task_event_deadline_scope):
                        with pytest.raises(ExecutionDeadlineExceeded) as expired:
                            async with scope(ExecutionDeadline.after(10)):
                                skip_ahead(11)
                                await deliver(replay_only=True)
                        assert expired.value.diagnostics["denied_stage"] == "run"
                    with TaskCancellationSignal().bind() as cancellation:
                        cancellation.request()
                        with pytest.raises(TaskCancellationRequested):
                            await deliver(replay_only=True)
                    policy.sessions = replace(_ACCESS, inspect_state=())
                    with pytest.raises(ResourceAccessDenied):
                        await deliver(replay_only=True)
                    policy.sessions = replace(_ACCESS, create=(), execute=())
                    assert (await deliver(replay_only=True)).completion == original.completion
                    await tasks.release_task(
                        task.id, "worker", claim_generation=task.claim_generation
                    )
                    with pytest.raises(_ManagedDeliveryOwnershipError):
                        await deliver(replay_only=True)
                assert await steps.list_steps(task.id) == saved
                assert calls == [1]

    asyncio.run(scenario())
