"""A queued dispatch whose run ended waits for the run's cleanup under a kept claim.

The queue task of a session that has ended is not settled while that run still
owns terminal hooks or trailing environment cleanup. A brokered sandbox whose
copy-back was refused is such cleanup: the run's ownership is released only
once the broker reports the sandbox gone, which in service is when its lease
lapses, minutes later. Meanwhile later queued work of the same task type must
still run, on the same worker too, and the waiting task must still settle, once.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from tests.core.test_human_review import identity

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments import EnvironmentLifecyclePolicy, EnvironmentSpec
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import DurableWorkerMetrics
from cayu.sandbox_broker import BrokeredSandboxCodingEnvironmentFactory
from cayu.sandbox_broker import runner as runner_module
from cayu.sessions import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryResult,
    InMemorySessionStore,
    SessionStatus,
)
from cayu.storage import SQLiteTaskStore
from cayu.tasks import (
    DispatchRequest,
    DispatchStatus,
    InMemoryTaskStore,
    TaskOrder,
    TaskQuery,
    TaskStatus,
    TaskStore,
    TaskStoreDispatcher,
)
from cayu.tasks import dispatch as dispatch_module
from cayu.tasks.cancellation import _task_cancellation_requested
from cayu.tasks.dispatch import _QueuedDispatchSettlement
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.testing.sandbox_broker import _error
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.workspaces import LocalWorkspace

if TYPE_CHECKING:
    import httpx

pytestmark = pytest.mark.store_semantics

STORES = ["memory", "sqlite", "postgres"]
_TERMINAL_TASK = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
_TERMINAL_EVENTS = {
    EventType.SESSION_COMPLETED,
    EventType.SESSION_FAILED,
    EventType.SESSION_INTERRUPTED,
}


class _Provider(ModelProvider):
    """Edits once in a session with the edit tool; answers at once in any other."""

    name = "retained-cleanup"
    execution_profile_identity = identity("retained-cleanup-provider")

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        if request.tools and not (request.messages and request.messages[-1].role == "tool"):
            yield ModelStreamEvent.tool_call(id="call-edit", name="edit_project", arguments={})
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _EditTool(Tool):
    spec = ToolSpec(
        name="edit_project",
        parallel_safe=False,
        workspace_mutation=True,
        max_terminal_payload_bytes=1024,
    )
    execution_profile_identity = identity("retained-cleanup-edit")

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        assert ctx.workspace is not None
        await ctx.workspace.create_bytes(f"{ctx.session_id}-{uuid4().hex}.txt", b"edited\n")
        return ToolResult(content="edited")


class _RefusingBroker(FakeBroker):
    """Once armed, refuses every copy-back read, so the sandbox is retained."""

    refuse_copies_out = False

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if (
            self.refuse_copies_out
            and request.method == "POST"
            and request.url.path.endswith("/copies")
            and json.loads(request.content)["direction"] == "out"
        ):
            self.requests.append(request)
            return _error(403, "scope_required")
        return await super().handle(request)


@contextlib.asynccontextmanager
async def _task_store(kind: str, request: pytest.FixtureRequest, tmp_path: Path):
    if kind == "memory":
        yield InMemoryTaskStore()
        return
    if kind == "sqlite":
        store = SQLiteTaskStore(tmp_path / "tasks.sqlite")
    else:
        from cayu.storage import PostgresTaskStore
        from cayu.storage.migrations import SchemaMode

        store = PostgresTaskStore(
            request.getfixturevalue("postgres_dsn"),
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.CREATE,
        )
    try:
        yield store
    finally:
        await store.close()


class _Harness:
    def __init__(self, tmp_path: Path, tasks: TaskStore, broker: _RefusingBroker) -> None:
        source = tmp_path / "source"
        source.mkdir()
        (source / "calc.py").write_bytes(b"def add(a, b):\n    return a - b\n")
        self.sessions = InMemorySessionStore()
        self.tasks = tasks
        self.broker = broker
        # A per-run task type keeps a shared PostgreSQL database's rows apart.
        self.dispatcher = TaskStoreDispatcher(
            tasks, task_type=f"cayu.dispatch.retained.{os.getpid()}.{uuid4().hex}"
        )
        self.app = CayuApp(
            session_store=self.sessions,
            task_store=tasks,
            dispatcher=self.dispatcher,
            enable_logging=False,
        )
        self.app.register_provider(_Provider(), default=True)
        self.app.register_environment_factory(
            EnvironmentSpec(
                name="sandbox",
                execution_profile_identity=identity("brokered"),
                lifecycle_policy=EnvironmentLifecyclePolicy(),
            ),
            BrokeredSandboxCodingEnvironmentFactory(
                broker=broker.client(),
                source_workspace=LocalWorkspace(source, workspace_id="project"),
                egress="none",
            ),
        )
        self.app.register_agent(
            AgentSpec(name="coder", model="scripted-model"), tools=[_EditTool()]
        )
        self.app.register_agent(AgentSpec(name="assistant", model="scripted-model"))
        self.queue_tasks: dict[str, str] = {}
        # Session ids unique to this test: a binding a failed test leaves
        # behind must not meet the next test's session of the same name.
        self._suffix = uuid4().hex[:12]

    def session_id(self, name: str) -> str:
        return f"{name}-{self._suffix}"

    async def close(self) -> None:
        """End every sandbox the test left alive, then close the application."""

        for sandbox in self.broker.live():
            self.broker.expire(sandbox.id)
        await self.app.drain_environment_cleanups(timeout_s=10)
        await self.app.aclose()

    async def create(
        self, name: str, agent_name: str = "assistant", environment_name: str | None = None
    ) -> None:
        events = []
        async with asyncio.timeout(30):
            async for event in self.app.run(
                RunRequest(
                    session_id=self.session_id(name),
                    agent_name=agent_name,
                    environment_name=environment_name,
                    messages=[Message.text("user", "start")],
                )
            ):
                events.append(event)
        assert events[-1].type == EventType.SESSION_COMPLETED, events[-1].payload

    async def submit(self, name: str) -> str:
        handle = await self.app.dispatch(
            DispatchRequest(
                session_id=self.session_id(name),
                dispatch_id=f"dispatch-{name}",
                messages=[Message.text("user", "queued work")],
            )
        )
        self.queue_tasks[name] = handle.metadata["queue_task_id"]
        return self.queue_tasks[name]

    async def events(self, name: str) -> list:
        return await self.sessions.load_events(self.session_id(name))

    async def resumed(self, name: str) -> int:
        events = await self.events(name)
        return sum(1 for event in events if event.type == EventType.SESSION_RESUMED)

    async def terminal_events(self, name: str) -> list[str]:
        events = await self.events(name)
        return [event.type for event in events if event.type in _TERMINAL_EVENTS]

    async def settled(self, name: str) -> bool:
        task = await self.tasks.load_task(self.queue_tasks[name])
        return task is not None and task.status in _TERMINAL_TASK

    async def start_retained_run(self) -> str:
        """Run the first session's queued dispatch until it fails and keeps its sandbox."""

        await self.create("first", "coder", "sandbox")
        # The creating run's sandbox is released before the queued run binds
        # the same source again.
        assert await self.app.drain_environment_cleanups(timeout_s=15)
        # From now on copy-back is refused: the queued run fails and its
        # sandbox is kept for a finalize retry until the broker reports it
        # destroyed, which the test holds back.
        self.broker.refuse_copies_out = True
        return await self.submit("first")


@contextlib.asynccontextmanager
async def _worker(h: _Harness, worker_id: str, **options) -> AsyncIterator[asyncio.Task[None]]:
    """A worker that is asked to stop, and must have within seconds, on leaving."""

    stop = asyncio.Event()
    worker = asyncio.create_task(
        h.dispatcher.run_worker(
            h.app, worker_id=worker_id, stop=stop, poll_interval_s=0.1, **options
        )
    )
    try:
        yield worker
        stop.set()
        await asyncio.wait({worker}, timeout=10)
        assert worker.done(), "the worker did not stop when asked"
        if not worker.cancelled():
            worker.result()
    finally:
        stop.set()
        if not worker.done():
            worker.cancel()
            await asyncio.wait({worker}, timeout=10)


async def _until(
    condition: Callable[[], Awaitable[bool]],
    *,
    timeout_s: float,
    worker: asyncio.Task[None] | None = None,
) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        if worker is not None and worker.done():
            worker.result()
            raise AssertionError("the worker stopped by itself")
        if await condition():
            return True
        await asyncio.sleep(0.05)
    return bool(await condition())


async def _first_run_failed(h: _Harness) -> bool:
    events = await h.events("first")
    failed = [event for event in events if event.type == EventType.SESSION_FAILED]
    if not failed:
        return False
    # The run failed because its copy-back was refused, so its sandbox is kept.
    finalize_error = failed[-1].payload.get("binding_finalize_error") or {}
    assert finalize_error.get("error_type") == "SandboxBrokerRefusedError", (
        failed[-1].payload.get("error"),
        len(failed),
    )
    return True


async def _kept_by(h: _Harness, task_id: str, worker_id: str) -> bool:
    """The worker holds one claim of the task, under which no run started.

    A task that is claimed and given back over and over is claimed at times
    too, so the same claim must still be there half a second later.
    """

    async def claim() -> int | None:
        task = await h.tasks.load_task(task_id)
        assert task is not None
        held = (
            task.status is TaskStatus.CLAIMED
            and task.worker_id == worker_id
            and task.started_at is None
        )
        return task.claim_generation if held else None

    first = await claim()
    if first is None:
        return False
    await asyncio.sleep(0.5)
    return await claim() == first


@contextlib.asynccontextmanager
async def _harness(store: str, request: pytest.FixtureRequest, tmp_path: Path):
    async with _task_store(store, request, tmp_path) as tasks:
        h = _Harness(tmp_path, tasks, _RefusingBroker(tmp_path / "cloud"))
        try:
            yield h
        finally:
            await h.close()


@pytest.mark.parametrize("store", STORES)
def test_one_worker_runs_later_work_while_a_finished_run_keeps_its_sandbox(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest, store: str
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness(store, request, tmp_path) as h:
            later = ["second", "third"]
            for name in later:
                await h.create(name)
            # Two queued dispatches of one type; the older one's run will end
            # with its sandbox kept.
            first_task = await h.start_retained_run()
            await h.submit("second")
            metrics = DurableWorkerMetrics()
            async with _worker(h, "worker-a", metrics=metrics) as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker), (
                    "the first queued run did not end"
                )
                (sandbox,) = h.broker.live()
                # The only worker there is must still run the later task.
                assert await _until(lambda: h.settled("second"), timeout_s=20, worker=worker), (
                    "the later queued dispatch never ran"
                )

                # The first task waits under a claim no run started under, and
                # the worker keeping it is not running a handler.
                async def idle_with_the_first_task_kept() -> bool:
                    return (
                        await _kept_by(h, first_task, "worker-a")
                        and metrics.snapshot().active_handlers == 0
                    )

                assert await _until(idle_with_the_first_task_kept, timeout_s=10, worker=worker)
                kept = await h.tasks.load_task(first_task)
                assert kept is not None
                # Work that arrives while it waits is not held back either.
                await h.submit("third")
                assert await _until(lambda: h.settled("third"), timeout_s=20, worker=worker)
                assert not await _until(lambda: h.settled("first"), timeout_s=1, worker=worker)
                # It is one claim, kept: the task was not claimed again and again.
                assert await _until(idle_with_the_first_task_kept, timeout_s=10, worker=worker)
                still = await h.tasks.load_task(first_task)
                assert still is not None and still.claim_generation == kept.claim_generation
                # ... whose lease the worker goes on renewing.
                assert kept.lease_expires_at is not None and still.lease_expires_at is not None
                assert still.lease_expires_at > kept.lease_expires_at

                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker), (
                    "the first task was not settled after its cleanup ended"
                )
            first = await h.tasks.load_task(first_task)
            assert first is not None and first.status is TaskStatus.FAILED
            assert first.error is not None and first.error["status"] == DispatchStatus.FAILED
            # One run, one terminal outcome: the queued run was never repeated.
            assert await h.resumed("first") == 1
            assert await h.terminal_events("first") == [
                EventType.SESSION_COMPLETED,
                EventType.SESSION_FAILED,
            ]
            for name in later:
                task = await h.tasks.load_task(h.queue_tasks[name])
                assert task is not None and task.status is TaskStatus.COMPLETED
                assert await h.resumed(name) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("store", STORES)
def test_a_stopping_worker_returns_the_waiting_task_to_the_queue(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest, store: str
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness(store, request, tmp_path) as h:
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker), (
                    "the first queued run did not end"
                )
                (sandbox,) = h.broker.live()
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                # Leaving the block asks the worker to stop; it must have
                # within seconds, giving the claim back.
            released = await h.tasks.load_task(first_task)
            assert released is not None and released.status is TaskStatus.PENDING
            # Another worker settles it once the sandbox is gone.
            async with _worker(h, "worker-b") as worker:
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-b"), timeout_s=10, worker=worker
                )
                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker)
            settled = await h.tasks.load_task(first_task)
            assert settled is not None and settled.status is TaskStatus.FAILED
            assert await h.resumed("first") == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("store", STORES)
def test_a_waiting_claim_whose_worker_was_lost_is_reclaimed_and_settled(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest, store: str
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness(store, request, tmp_path) as h:
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                (sandbox,) = h.broker.live()
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
            # What a worker that died while waiting leaves behind: the claim,
            # with no run started under it, and nobody renewing its lease.
            lost = await h.tasks.claim_task(
                "worker-lost",
                TaskQuery(type=h.dispatcher.task_type, order_by=TaskOrder.CREATED_AT_ASC),
                lease_seconds=1,
            )
            assert lost is not None and lost.id == first_task and lost.started_at is None
            async with _worker(h, "worker-b", reclaim_every_s=0.2) as worker:
                # Once the lease has lapsed the task is pending again, not
                # fenced, and the next worker waits with it in turn.
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-b"), timeout_s=20, worker=worker
                ), "the lost worker's claim was not reclaimed"
                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker)
            settled = await h.tasks.load_task(first_task)
            assert settled is not None and settled.status is TaskStatus.FAILED
            assert await h.resumed("first") == 1
            assert await h.terminal_events("first") == [
                EventType.SESSION_COMPLETED,
                EventType.SESSION_FAILED,
            ]

    asyncio.run(scenario())


def test_cancelling_the_waiting_task_settles_it_as_cancelled(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            await h.create("second")
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                await h.tasks.cancel_task(first_task, {"code": "operator_cancelled"})
                assert await _until(lambda: h.settled("first"), timeout_s=15, worker=worker)
                cancelled = await h.tasks.load_task(first_task)
                assert cancelled is not None and cancelled.status is TaskStatus.CANCELLED
                # The worker goes on working.
                await h.submit("second")
                assert await _until(lambda: h.settled("second"), timeout_s=20, worker=worker)
            assert await h.resumed("first") == 1

    asyncio.run(scenario())


def test_cancelling_a_kept_claim_skips_extra_recovery_and_settles_even_after_lease_expiry(
    tmp_path: Path, monkeypatch
) -> None:
    """Operator cancellation while a claim is kept must not start another
    stalled-session recovery after the heartbeat exits, and must still settle
    the task as cancelled even if the lease expired before release_task ran."""

    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        tasks = InMemoryTaskStore(ownership_clock=lambda: now[0])
        h = _Harness(tmp_path, tasks, _RefusingBroker(tmp_path / "cloud"))
        try:
            first_task = await h.start_retained_run()
            heartbeat_saw_cancel = False
            recover_calls_after_heartbeat_exit = 0
            real_recover = h.app.recover_incomplete_session
            real_heartbeat = tasks.heartbeat

            async def track_heartbeat(task_id, worker_id, **kwargs):
                nonlocal heartbeat_saw_cancel
                updated = await real_heartbeat(task_id, worker_id, **kwargs)
                if task_id == first_task and _task_cancellation_requested(updated):
                    heartbeat_saw_cancel = True
                return updated

            async def track_recover(recovery_request):
                nonlocal recover_calls_after_heartbeat_exit
                if heartbeat_saw_cancel:
                    recover_calls_after_heartbeat_exit += 1
                return await real_recover(recovery_request)

            monkeypatch.setattr(tasks, "heartbeat", track_heartbeat)
            monkeypatch.setattr(h.app, "recover_incomplete_session", track_recover)
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                real_release = tasks.release_task

                async def release_after_lease_lapses(task_id, worker_id, **kwargs):
                    # Simulate the lease lapsing before release_task reaches the store.
                    if task_id == first_task:
                        now[0] += timedelta(seconds=h.dispatcher._lease_seconds + 1)
                    return await real_release(task_id, worker_id, **kwargs)

                monkeypatch.setattr(tasks, "release_task", release_after_lease_lapses)
                await tasks.cancel_task(first_task, {"code": "operator_cancelled"})
                assert await _until(lambda: h.settled("first"), timeout_s=15, worker=worker)
                settled = await tasks.load_task(first_task)
                assert settled is not None and settled.status is TaskStatus.CANCELLED
                assert heartbeat_saw_cancel
                assert recover_calls_after_heartbeat_exit == 0
        finally:
            await h.close()

    asyncio.run(scenario())


def test_a_cancelled_worker_returns_the_waiting_task_to_the_queue(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                # Cancelled, not asked to stop: the task is still not cancelled.
                worker.cancel()
                async with asyncio.timeout(10):
                    await asyncio.wait({worker})
                assert worker.cancelled()
                released = await h.tasks.load_task(first_task)
                assert released is not None and released.status is TaskStatus.PENDING

    asyncio.run(scenario())


def test_cancelling_a_stopping_worker_during_claim_release_does_not_interrupt_caller_cleanup(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            stop = asyncio.Event()
            releasing = asyncio.Event()
            finish_release = asyncio.Event()
            cleanup_ran = False
            cleanup_cancelled = False

            async def worker_with_cleanup() -> None:
                nonlocal cleanup_ran, cleanup_cancelled
                try:
                    await h.dispatcher.run_worker(
                        h.app, worker_id="worker-a", stop=stop, poll_interval_s=0.1
                    )
                finally:
                    try:
                        await asyncio.sleep(0)
                        cleanup_ran = True
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                        raise

            worker = asyncio.create_task(worker_with_cleanup())
            try:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                real_release = h.tasks.release_task

                async def slow_release(*args, **kwargs):
                    releasing.set()
                    await finish_release.wait()
                    return await real_release(*args, **kwargs)

                monkeypatch.setattr(h.tasks, "release_task", slow_release)
                stop.set()
                await asyncio.wait_for(releasing.wait(), 10)
                worker.cancel("supervisor shutdown")
                await asyncio.sleep(0)
                assert not worker.done()
                finish_release.set()
                async with asyncio.timeout(10):
                    await asyncio.wait({worker})
                assert worker.cancelled()
                assert cleanup_ran
                assert not cleanup_cancelled
                released = await h.tasks.load_task(first_task)
                assert released is not None and released.status is TaskStatus.PENDING
            finally:
                finish_release.set()
                stop.set()
                if not worker.done():
                    worker.cancel()
                    await asyncio.wait({worker}, timeout=10)

    asyncio.run(scenario())


def test_cancelling_during_claim_release_preserves_pending_settlement_owner(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    from cayu.tasks._execution_settlement import (
        TaskExecutionSettlement,
        TaskExecutionSettlementPending,
        pending_task_execution_settlements,
    )

    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            stop = asyncio.Event()
            releasing = asyncio.Event()
            finish_release = asyncio.Event()
            trigger_pending = asyncio.Event()
            settlement = TaskExecutionSettlement(h.tasks)
            pending_error = TaskExecutionSettlementPending(settlement)
            real_process_next = h.dispatcher.process_next

            async def maybe_fail_step(*args, **kwargs):
                if trigger_pending.is_set():
                    raise pending_error
                return await real_process_next(*args, **kwargs)

            monkeypatch.setattr(h.dispatcher, "process_next", maybe_fail_step)

            worker = asyncio.create_task(
                h.dispatcher.run_worker(
                    h.app, worker_id="worker-a", stop=stop, poll_interval_s=0.05
                )
            )
            try:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                real_release = h.tasks.release_task

                async def slow_release(*args, **kwargs):
                    releasing.set()
                    await finish_release.wait()
                    return await real_release(*args, **kwargs)

                monkeypatch.setattr(h.tasks, "release_task", slow_release)
                trigger_pending.set()
                await h.create("second")
                await h.submit("second")
                await asyncio.wait_for(releasing.wait(), 10)
                worker.cancel("supervisor shutdown")
                await asyncio.sleep(0)
                assert not worker.done()
                finish_release.set()
                with pytest.raises(asyncio.CancelledError, match="supervisor shutdown") as raised:
                    await asyncio.wait_for(worker, 10)
                assert pending_task_execution_settlements(raised.value) == [settlement]
                released = await h.tasks.load_task(first_task)
                assert released is not None and released.status is TaskStatus.PENDING
            finally:
                finish_release.set()
                stop.set()
                if not worker.done():
                    worker.cancel()
                    await asyncio.wait({worker}, timeout=10)

    asyncio.run(scenario())


def test_a_closing_application_gets_the_waiting_task_back_in_the_queue(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                (sandbox,) = h.broker.live()
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                # The worker was not asked to stop. Closing must not wait for
                # the kept claim longer than it takes to give it back.
                closing = asyncio.create_task(h.app.aclose(timeout_s=30))

                async def released() -> bool:
                    task = await h.tasks.load_task(first_task)
                    return task is not None and task.status is TaskStatus.PENDING

                assert await _until(released, timeout_s=10)
                async with asyncio.timeout(10):
                    await worker
                # Only the sandbox still holds the application open.
                h.broker.expire(sandbox.id)
                async with asyncio.timeout(30):
                    await closing

    asyncio.run(scenario())


def test_a_settlement_read_that_fails_does_not_give_the_kept_claim_up(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                (sandbox,) = h.broker.live()
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                kept = await h.tasks.load_task(first_task)
                assert kept is not None
                read = h.app._queued_dispatch_settlement_state
                failed_reads = 0

                async def unavailable(envelope):
                    nonlocal failed_reads
                    failed_reads += 1
                    raise ConnectionError("session store unavailable")

                monkeypatch.setattr(h.app, "_queued_dispatch_settlement_state", unavailable)

                async def read_failed_twice() -> bool:
                    return failed_reads >= 2

                assert await _until(read_failed_twice, timeout_s=15, worker=worker)
                still = await h.tasks.load_task(first_task)
                assert still is not None and still.status is TaskStatus.CLAIMED
                assert still.claim_generation == kept.claim_generation
                monkeypatch.setattr(h.app, "_queued_dispatch_settlement_state", read)

                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker)
            settled = await h.tasks.load_task(first_task)
            assert settled is not None and settled.status is TaskStatus.FAILED
            assert settled.claim_generation == kept.claim_generation

    asyncio.run(scenario())


async def _claimed_again(h: _Harness, task_id: str, *, after: int, times: int) -> bool:
    task = await h.tasks.load_task(task_id)
    assert task is not None
    return task.claim_generation >= after + times


def test_a_worker_that_cannot_recover_the_session_gives_the_claim_back(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                (sandbox,) = h.broker.live()
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                kept = await h.tasks.load_task(first_task)
                assert kept is not None
                recover = h.app.recover_incomplete_session

                async def agent_not_registered(recovery_request):
                    return IncompleteSessionRecoveryResult(
                        session_id=recovery_request.session_id,
                        previous_status=SessionStatus.FAILED,
                        status=SessionStatus.FAILED,
                        actions=(IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,),
                        message="Agent not registered; session left untouched.",
                    )

                monkeypatch.setattr(h.app, "recover_incomplete_session", agent_not_registered)
                # A worker able to recover the session must get its turn: the
                # claim goes back to the queue instead of being renewed here.
                assert await _until(
                    lambda: _claimed_again(h, first_task, after=kept.claim_generation, times=2),
                    timeout_s=15,
                    worker=worker,
                ), "the claim was held by a worker that cannot recover the session"
                assert not await h.settled("first")
                monkeypatch.setattr(h.app, "recover_incomplete_session", recover)

                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker)
            settled = await h.tasks.load_task(first_task)
            assert settled is not None and settled.status is TaskStatus.FAILED
            assert await h.resumed("first") == 1

    asyncio.run(scenario())


def test_a_run_without_its_terminal_event_is_not_waited_for_under_a_kept_claim(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            read = h.app._queued_dispatch_settlement_state

            async def without_terminal_event(envelope):
                # What the settlement of a run that has not published its
                # terminal event looks like: pending, with nothing awaited.
                settlement = await read(envelope)
                if settlement.awaiting_release:
                    return _QueuedDispatchSettlement(settlement.state)
                return settlement

            monkeypatch.setattr(h.app, "_queued_dispatch_settlement_state", without_terminal_event)
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                (sandbox,) = h.broker.live()
                seen = await h.tasks.load_task(first_task)
                assert seen is not None
                # Such a run may need a recovery only another worker can do,
                # so each claim gives the task back.
                # Its start and its end both count, so a claim that is kept stops at 2.
                assert await _until(
                    lambda: _claimed_again(h, first_task, after=seen.claim_generation, times=4),
                    timeout_s=15,
                    worker=worker,
                )
                monkeypatch.setattr(h.app, "_queued_dispatch_settlement_state", read)

                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker)
            assert await h.resumed("first") == 1

    asyncio.run(scenario())


def test_a_backlog_does_not_keep_a_finished_run_waiting_for_its_settlement(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)
    claimed: list[str] = []

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            backlog = ["one", "two"]
            for name in backlog:
                await h.create(name)
            first_task = await h.start_retained_run()
            for name in backlog:
                await h.submit(name)
            claim_task = h.tasks.claim_task

            async def counted(*args, **kwargs):
                task = await claim_task(*args, **kwargs)
                if task is not None:
                    claimed.append(task.id)
                return task

            monkeypatch.setattr(h.tasks, "claim_task", counted)
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: h.settled("two"), timeout_s=60, worker=worker)
                # Its own run first, then the claim that is kept until its cleanup is done.
                assert claimed == [first_task, first_task, *(h.queue_tasks[n] for n in backlog)]
                (sandbox,) = h.broker.live()
                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker)

    asyncio.run(scenario())


def test_a_worker_keeping_all_it_may_claims_nothing_more_until_one_is_done(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            await h.create("second")
            first_task = await h.start_retained_run()
            async with _worker(h, "worker-a") as worker:
                assert await _until(lambda: _first_run_failed(h), timeout_s=60, worker=worker)
                (sandbox,) = h.broker.live()
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-a"), timeout_s=10, worker=worker
                )
                # One kept claim is now all this worker may keep.
                monkeypatch.setattr(dispatch_module, "_KEPT_CLAIMS_PER_WORKER", 1)
                submitted = await h.tasks.load_task(await h.submit("second"))
                assert submitted is not None
                assert not await _until(lambda: _resumed(h, "second"), timeout_s=1.5, worker=worker)
                second = await h.tasks.load_task(submitted.id)
                assert second is not None and second.status is TaskStatus.PENDING
                assert second.claim_generation == submitted.claim_generation
                # A full worker still ends at once when cancelled, and gives
                # its claim back.
                worker.cancel()
                async with asyncio.timeout(10):
                    await asyncio.wait({worker})
                assert worker.cancelled()
            released = await h.tasks.load_task(first_task)
            assert released is not None and released.status is TaskStatus.PENDING

            async with _worker(h, "worker-b") as worker:
                assert await _until(
                    lambda: _kept_by(h, first_task, "worker-b"), timeout_s=10, worker=worker
                )
                assert await h.resumed("second") == 0
                # Once the kept claim is settled, the worker has room again.
                h.broker.expire(sandbox.id)
                assert await _until(lambda: h.settled("first"), timeout_s=20, worker=worker)
                assert await _until(lambda: h.settled("second"), timeout_s=20, worker=worker)
            first = await h.tasks.load_task(first_task)
            assert first is not None and first.status is TaskStatus.FAILED
            assert await h.resumed("first") == 1
            assert await h.resumed("second") == 1

    asyncio.run(scenario())


def test_a_direct_caller_returns_the_waiting_task_to_the_queue_at_once(
    tmp_path: Path, monkeypatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(runner_module, "_DESTROYED_POLL_SECONDS", 0.02)

    async def scenario() -> None:
        async with _harness("memory", request, tmp_path) as h:
            first_task = await h.start_retained_run()
            # Nothing outlives a direct call to keep a claim alive, so each
            # call gives the task back, as it always has.
            for _ in range(2):
                async with asyncio.timeout(60):
                    handle = await h.dispatcher.process_next(h.app, worker_id="worker-a")
                assert handle is not None and handle.metadata.get("requeued") is True
                assert "awaiting_cleanup" not in handle.metadata
                task = await h.tasks.load_task(first_task)
                assert task is not None and task.status is TaskStatus.PENDING
            assert await _first_run_failed(h)
            (sandbox,) = h.broker.live()
            h.broker.expire(sandbox.id)

            async def settled_by_a_direct_call() -> bool:
                await h.dispatcher.process_next(h.app, worker_id="worker-a")
                return await h.settled("first")

            assert await _until(settled_by_a_direct_call, timeout_s=20)
            assert await h.resumed("first") == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("store", STORES)
def test_ordinary_dispatches_are_still_claimed_oldest_first(
    tmp_path: Path, request: pytest.FixtureRequest, store: str
) -> None:
    async def scenario() -> None:
        async with _harness(store, request, tmp_path) as h:
            order = ["one", "two", "three"]
            for name in order:
                await h.create(name)
            for name in order:
                await h.submit(name)
            by_task = {task_id: name for name, task_id in h.queue_tasks.items()}
            started: list[str] = []
            for _ in order:
                handle = await h.dispatcher.process_next(h.app, worker_id="worker-a")
                assert handle is not None and handle.status is DispatchStatus.COMPLETED
                started.append(by_task[handle.metadata["queue_task_id"]])
            assert started == order
            assert await h.dispatcher.process_next(h.app, worker_id="worker-a") is None

    asyncio.run(scenario())


async def _resumed(h: _Harness, name: str) -> bool:
    return await h.resumed(name) >= 1
