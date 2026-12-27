"""A worker ends with a cancellation only when it was cancelled, not when a handler was."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from cayu._exception_groups import exception_tree_contains
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    HandlerTimeLimit,
    execution_deadline_scope,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.external_agents import ExternalAgentEvent, run_external_agent
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.sessions import InterruptSessionRequest, RunRequest
from cayu.sessions.outcomes import run_to_completion
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    complete_managed_task,
    run_task_worker,
)
from cayu.workspaces.observation_recovery import (
    retain_workspace_observation_pending_cancellation_requests,
    workspace_observation_pending_cancellation_requests,
)

# The limit is shorter than a heartbeat's interval, so it comes before an operator's stop.
LIMIT_S, GIVE_UP_S = 0.5, 120.0
# The first 13 event-loop turns cover a run's admission.
STARTING = range(13)


class SilentProvider(ScriptedModelProvider):
    async def stream(self, request):
        await asyncio.Event().wait()
        yield ModelStreamEvent.completed()


def _held_clock(monkeypatch):
    """Hold the loop's and the deadlines' clock; the result moves it to a second."""

    loop = asyncio.get_running_loop()
    start, wall, moved = loop.time(), datetime.now(UTC), [0.0]
    monkeypatch.setattr(loop, "time", lambda: start + moved[0])
    monkeypatch.setattr("cayu.deadlines.time", SimpleNamespace(monotonic=loop.time))
    monkeypatch.setattr(
        "cayu.deadlines.datetime",
        SimpleNamespace(now=lambda tz: wall + timedelta(seconds=moved[0])),
    )

    def move_to(second):
        moved[0] = second
        loop.call_soon(lambda: None)

    return move_to


async def _turns(count):
    for _ in range(count):
        await asyncio.sleep(0)


def _run(scenario):
    async def bounded():
        # The loop's own clock may be held, so the limit counts on another.
        waiting = asyncio.create_task(scenario())
        give_up = datetime.now(UTC) + timedelta(seconds=GIVE_UP_S)
        while not waiting.done():
            assert datetime.now(UTC) < give_up
            await asyncio.sleep(0)
        return waiting.result()

    return asyncio.run(bounded())


async def _start(first_handler, *, grace_s=None, restartable=False):
    """A worker with two tasks: the handler under test, and one that just completes."""

    store = InMemoryTaskStore()
    app = CayuApp(task_store=store, enable_logging=False)
    app.register_provider(SilentProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted"))
    tasks = [
        await store.create_task(TaskCreate(type=name, restartable=restartable))
        for name in ("first", "second")
    ]
    entered = asyncio.Event()

    async def handler(app, task, worker_id):
        if task.id == tasks[0].id:
            entered.set()
            return await first_handler(app)
        await complete_managed_task(app.task_store, task, worker_id, {})
        return None

    worker = asyncio.create_task(
        run_task_worker(
            app,
            store,
            handler,
            worker_id="w",
            max_tasks=2,
            execution_timeout_s=LIMIT_S,
            execution_grace_s=grace_s,
        )
    )
    await entered.wait()
    return store, tasks, worker


async def _one_run(app):
    await run_to_completion(
        app, RunRequest(agent_name="agent", messages=[Message.text("user", "go")])
    )


async def _stop(worker, move_to):
    """Let the clock run on until this task has ended: its waits use it too."""

    now = LIMIT_S
    while not worker.done():
        now += 0.01
        move_to(now)
        await _turns(1)


@pytest.mark.parametrize("cancelled_by", [None, "operator", "worker"])
@pytest.mark.parametrize("grace_s", [0, 0.1])
def test_a_time_limit_ends_the_task_and_not_the_worker(monkeypatch, grace_s, cancelled_by):
    """The run's own deadline and the worker's limit pass together, at each turn of a run."""

    async def ends_right(turn):
        with monkeypatch.context() as patch:
            move_to = _held_clock(patch)
            store, tasks, worker = await _start(_one_run, grace_s=grace_s)
            if cancelled_by == "operator":
                await store.cancel_task(tasks[0].id, {"code": "operator"})
            await _turns(turn)
            if cancelled_by == "worker":
                worker.cancel()
            move_to(LIMIT_S)
            await _stop(worker, move_to)
            first, second = [await store.load_task(task.id) for task in tasks]
            if cancelled_by == "worker":
                assert worker.cancelled(), turn
                assert second.status is TaskStatus.PENDING, turn
                assert first.status is TaskStatus.CANCELLED, turn
                assert first.error == {"code": "task_worker_owner_cancelled"}, turn
                return
            assert not worker.cancelled(), turn
            assert worker.result() == 2, turn
            assert second.status is TaskStatus.COMPLETED, turn
            if cancelled_by == "operator":
                assert first.status is TaskStatus.CANCELLED, turn
                assert first.error == {"code": "operator"}, turn
            else:
                assert first.status is TaskStatus.FAILED, turn
                assert first.error["error"] == "ExecutionDeadlineExceeded", turn
                assert first.error["scope"] == "task_handler", turn

    async def scenario():
        # Later turns of a run, up to its model call, are sampled.
        for turn in (*STARTING, *(() if cancelled_by else range(13, 45, 4))):
            await ends_right(turn)

    _run(scenario)


def test_a_time_limit_hears_of_its_own_cancellation_when_a_runs_deadline_passes_too(monkeypatch):
    """Without a worker: the block ends with its own error, and its task isn't left cancelled."""

    async def outcome_at(turn):
        with monkeypatch.context() as patch:
            move_to = _held_clock(patch)
            app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
            app.register_provider(SilentProvider([]), default=True)
            app.register_agent(AgentSpec(name="agent", model="scripted"))

            async def bounded():
                async with HandlerTimeLimit(LIMIT_S, grace_s=0) as limit:
                    await run_to_completion(
                        app,
                        RunRequest(
                            agent_name="agent",
                            messages=[Message.text("user", "go")],
                            execution_deadline=limit.run_deadline(),
                        ),
                    )

            block = asyncio.create_task(bounded())
            await _turns(turn + 1)
            move_to(LIMIT_S)
            await _stop(block, move_to)
            return block

    async def scenario():
        for turn in STARTING:
            block = await outcome_at(turn)
            assert not block.cancelled(), turn
            assert isinstance(block.exception(), ExecutionDeadlineExceeded), turn
            assert block.cancelling() == 0, turn

    _run(scenario)


@pytest.mark.parametrize("restartable", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_a_handler_that_ends_cancelled_by_itself_fails_only_its_task(grouped, restartable):
    """As any other error of a handler does: the task isn't tried again."""

    async def scenario():
        async def cancelled(app):
            cancellation = asyncio.CancelledError("the provider's own")
            if grouped:
                raise BaseExceptionGroup("cleanup", [cancellation, RuntimeError("cleanup")])
            raise cancellation

        store, tasks, worker = await _start(cancelled, restartable=restartable)
        assert await worker == 2
        first, second = [await store.load_task(task.id) for task in tasks]
        assert first.status is TaskStatus.FAILED
        assert first.error["code"] == "task_handler_cancelled"
        assert second.status is TaskStatus.COMPLETED

    _run(scenario)


@pytest.mark.parametrize("run_owns_the_task", [False, True])
def test_an_interrupted_external_agent_run_does_not_end_the_worker(run_owns_the_task):
    """An operator interrupts its session at each turn while the run ends."""

    async def interrupted_at(turn):
        begun, sessions, ended = asyncio.Event(), [], []

        class Adapter:
            name, provider_name, model = "external", "external", "external"

            async def stream(self, context):
                sessions.append(context.session_id)
                begun.set()
                try:
                    await _turns(3)
                    yield ExternalAgentEvent("result", {"output": "done"}, "result")
                finally:
                    await _turns(3)

        async def handler(app, task, worker_id):
            if sessions:
                await complete_managed_task(app.task_store, task, worker_id, {})
                return
            owned = {
                "task_id": task.id,
                "task_worker_id": worker_id,
                "task_lease_expires_at": task.lease_expires_at,
            }
            try:
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(60),
                        **(owned if run_owns_the_task else {}),
                    ),
                    Adapter(),
                    prompt="go",
                )
            finally:
                ended.append(True)

        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        tasks = [await store.create_task(TaskCreate(type=name)) for name in ("first", "second")]
        worker = asyncio.create_task(
            run_task_worker(app, store, handler, worker_id="w", max_tasks=2)
        )
        await begun.wait()
        await _turns(turn)
        if ended:
            await worker
            return False
        async for _ in app.interrupt_session(InterruptSessionRequest(session_id=sessions[0])):
            pass
        await asyncio.wait({worker})
        assert not worker.cancelled(), turn
        first, second = [await store.load_task(task.id) for task in tasks]
        assert first.status in {TaskStatus.CANCELLED, TaskStatus.FAILED, TaskStatus.COMPLETED}
        assert second.status is TaskStatus.COMPLETED, turn
        return True

    async def scenario():
        turn = 0
        while await interrupted_at(turn):
            turn += 1
        assert turn > 5

    _run(scenario)


@pytest.mark.parametrize("caller_cancels", [False, True])
def test_a_deadline_retires_only_its_own_request_from_an_error(caller_cancels):
    """Cleanup takes a caller's request off the task, and only the error remembers it."""

    async def scenario():
        task = asyncio.current_task()
        failure = RuntimeError("cleanup")
        with pytest.raises(RuntimeError) as raised:
            async with execution_deadline_scope(ExecutionDeadline.after(0.01)):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if caller_cancels:
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.sleep(0)
                    retain_workspace_observation_pending_cancellation_requests(
                        failure, task.cancelling()
                    )
                    if caller_cancels:
                        task.uncancel()
                    raise failure from None
        assert raised.value is failure and task.cancelling() == 0
        retained = workspace_observation_pending_cancellation_requests(failure)
        assert retained == (1 if caller_cancels else 0)

    _run(scenario)


@pytest.mark.parametrize("asking", [("caller",), ("limit",), ("limit", "caller")], ids=" and ".join)
@pytest.mark.parametrize("started", [6, "at the model"])
@pytest.mark.parametrize("deadline_first", [True, False])
def test_each_owner_keeps_its_request_while_a_run_ends_at_its_deadline(
    monkeypatch, deadline_first, started, asking
):
    """The run's deadline and the others, one at each turn of the other's cleanup."""

    async def asked_at(turn):
        begun = asyncio.Event()

        class Provider(SilentProvider):
            async def stream(self, request):
                begun.set()
                async for event in super().stream(request):
                    yield event

        app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
        app.register_provider(Provider([]), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        deadline_s, others_s = (0.5, 1.0) if deadline_first else (1.0, 0.5)
        limit_s = others_s if "limit" in asking else 1000.0

        async def handler():
            async with HandlerTimeLimit(limit_s, grace_s=0):
                request = RunRequest(
                    agent_name="agent",
                    messages=[Message.text("user", "go")],
                    execution_deadline=ExecutionDeadline.after(deadline_s),
                )
                async for _ in app.run(request):
                    pass

        with monkeypatch.context() as patch:
            move_to = _held_clock(patch)
            task = asyncio.create_task(handler())
            if started == "at the model":
                await begun.wait()
            else:
                await _turns(started)

            async def others_ask():
                if "limit" in asking:
                    move_to(others_s)
                    await _turns(1)
                if "caller" in asking and not task.done():
                    task.cancel()

            if deadline_first:
                move_to(deadline_s)
            else:
                await others_ask()
            await _turns(turn)
            if task.done():
                return False
            if deadline_first:
                await others_ask()
            else:
                move_to(deadline_s)
            now = 1.0
            while not task.done():
                now += 0.01
                move_to(now)
                await _turns(1)
        left = task.cancelling()
        if "caller" not in asking:
            assert left == 0 and type(task.exception()) is ExecutionDeadlineExceeded, turn
        elif left:
            # Bare, or in a group with what the run's cleanup raised.
            assert left == 1, turn
            assert task.cancelled() or exception_tree_contains(
                task.exception(), asyncio.CancelledError
            ), turn
        else:
            # It had already ended when the caller would have asked.
            assert "limit" in asking and not task.cancelled(), turn
        return True

    async def scenario():
        turn = 0
        while turn < 40 and await asked_at(turn):
            turn += 1
        assert turn > 3

    _run(scenario)
