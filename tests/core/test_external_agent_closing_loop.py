"""Closing-loop idempotency, recovery, Codex teardown, and runtime_name queries."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cayu import CayuApp, Message, RunRequest, SessionStatus
from cayu.deadlines import ExecutionDeadline
from cayu.events import Event, EventType
from cayu.external_agents import (
    CodexAgentAdapter,
    ExternalAgentContext,
    ExternalAgentError,
    ExternalAgentEvent,
    ExternalAgentLaunch,
    continue_kept_runs,
    recover_external_agent_run,
    run_external_agent,
)
from cayu.external_agents._cleanup import close_external_guest
from cayu.external_agents._kept import _host
from cayu.external_agents.recording import _emit_session_event_once
from cayu.observability.events import EventSink
from cayu.sessions import (
    InterruptSessionRequest,
    PersistedEventSideEffectStatus,
    SessionOrder,
    SessionQuery,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import copy_session_query
from cayu.sessions.records import Session, SessionIdentity
from cayu.sessions.requests import run_request_with_task_invocation
from cayu.storage import (
    PostgresSessionStore,
    PostgresTaskStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.storage.migrations import SchemaMode
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    run_task_worker,
)

_TERMINAL_EVENTS = {
    SessionStatus.COMPLETED: EventType.SESSION_COMPLETED,
    SessionStatus.FAILED: EventType.SESSION_FAILED,
    SessionStatus.INTERRUPTED: EventType.SESSION_INTERRUPTED,
}
_BACKENDS = ["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)]


@asynccontextmanager
async def _open_stores(
    backend: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    *,
    isolated_postgres: bool = False,
):
    if backend == "memory":
        session_store: Any = InMemorySessionStore()
        task_store: Any = InMemoryTaskStore()
        yield session_store, task_store
        return
    if backend == "sqlite":
        session_store = SQLiteSessionStore(tmp_path / "sessions.db")
        task_store = SQLiteTaskStore(tmp_path / "tasks.db")
        try:
            yield session_store, task_store
        finally:
            await task_store.close()
            await session_store.close()
        return
    dsn = request.getfixturevalue("postgres_test_dsn" if isolated_postgres else "postgres_dsn")
    session_store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
    task_store = PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE)
    await session_store.ensure_schema()
    await task_store.ensure_schema()
    try:
        yield session_store, task_store
    finally:
        await task_store.close()
        await session_store.close()


def _cancel_after_commit_once(
    store: Any,
    method_name: str,
    predicate: Any,
    *,
    fired: list[bool],
) -> None:
    """Wrap one store method to commit first and then cancel the current task once."""

    original = getattr(store, method_name)

    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        result = await original(*args, **kwargs)
        if not fired and predicate(args, kwargs, result):
            fired.append(True)
            raise asyncio.CancelledError("closing loop after commit")
        return result

    setattr(store, method_name, wrapped)


class _RecordingSink(EventSink):
    def __init__(self) -> None:
        self.events: list[Event] = []

    async def emit(self, event: Event) -> None:
        self.events.append(event)


class _ScriptedAdapter:
    name = "vendor"
    provider_name = "test"
    model = "test"

    def __init__(
        self,
        *,
        fail: bool = False,
        wait_for_interrupt: asyncio.Event | None = None,
        begun: asyncio.Event | None = None,
    ) -> None:
        self.fail = fail
        self.wait_for_interrupt = wait_for_interrupt
        self.begun = begun
        self.session_id: str | None = None

    async def stream(self, context: ExternalAgentContext) -> Any:
        self.session_id = context.session_id
        if self.begun is not None:
            self.begun.set()
        yield ExternalAgentEvent("usage", {"input_tokens": 5}, "usage:1")
        if self.wait_for_interrupt is not None:
            await self.wait_for_interrupt.wait()
        if self.fail:
            raise RuntimeError("adapter crashed")
        yield ExternalAgentEvent("result", {"output": "final answer"}, "result:1")


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "boundary",
    [
        "append_transcript",
        "transition_completed",
        "emit_completed",
        "complete_task",
        "transition_failed",
        "emit_unknown_usage",
        "emit_failed",
        "fail_task",
        "cancel_task",
    ],
)
def test_terminal_commit_then_cancel_is_idempotent_across_stores(
    backend: str,
    boundary: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    async def scenario() -> None:
        async with _open_stores(backend, tmp_path, request) as (session_store, task_store):
            fired: list[bool] = []
            if boundary == "append_transcript":
                _cancel_after_commit_once(
                    session_store,
                    "append_transcript_messages",
                    lambda args, _kw, _res: any(m.role == "assistant" for m in args[1]),
                    fired=fired,
                )
            elif boundary == "transition_completed":
                _cancel_after_commit_once(
                    session_store,
                    "transition_status",
                    lambda _a, kw, _r: kw.get("to_status") is SessionStatus.COMPLETED,
                    fired=fired,
                )
            elif boundary == "emit_completed":
                _cancel_after_commit_once(
                    session_store,
                    "append_event",
                    lambda args, _kw, _r: args[1].type is EventType.SESSION_COMPLETED,
                    fired=fired,
                )
            elif boundary == "complete_task":
                _cancel_after_commit_once(
                    task_store,
                    "complete_task",
                    lambda _a, _kw, _r: True,
                    fired=fired,
                )
            elif boundary == "transition_failed":
                _cancel_after_commit_once(
                    session_store,
                    "transition_status",
                    lambda _a, kw, _r: kw.get("to_status") is SessionStatus.FAILED,
                    fired=fired,
                )
            elif boundary == "emit_unknown_usage":
                _cancel_after_commit_once(
                    session_store,
                    "append_event",
                    lambda args, _kw, _r: (
                        args[1].type is EventType.MODEL_COMPLETED
                        and args[1].payload.get("usage_outcome") == "unknown_after_interruption"
                    ),
                    fired=fired,
                )
            elif boundary == "emit_failed":
                _cancel_after_commit_once(
                    session_store,
                    "append_event",
                    lambda args, _kw, _r: args[1].type is EventType.SESSION_FAILED,
                    fired=fired,
                )
            elif boundary == "fail_task":
                _cancel_after_commit_once(
                    task_store,
                    "fail_task",
                    lambda _a, _kw, _r: True,
                    fired=fired,
                )
            elif boundary == "cancel_task":
                _cancel_after_commit_once(
                    task_store,
                    "cancel_task",
                    lambda _a, _kw, _r: True,
                    fired=fired,
                )

            sink = _RecordingSink()
            app = CayuApp(
                session_store=session_store,
                task_store=task_store,
                event_sinks=[sink],
                enable_logging=False,
            )
            fail_mode = boundary in {
                "transition_failed",
                "emit_unknown_usage",
                "emit_failed",
                "fail_task",
            }
            cancel_mode = boundary == "cancel_task"
            begun = asyncio.Event()
            blocker = asyncio.Event() if cancel_mode else None
            adapter = _ScriptedAdapter(fail=fail_mode, wait_for_interrupt=blocker, begun=begun)
            run_request = RunRequest(
                agent_name="vendor",
                messages=[],
                execution_deadline=ExecutionDeadline.after(600),
            )

            if cancel_mode:
                caller = asyncio.create_task(
                    run_external_agent(app, run_request, adapter, prompt="go")
                )
                await begun.wait()
                caller.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await caller
            elif fail_mode:
                with pytest.raises(ExternalAgentError):
                    await run_external_agent(app, run_request, adapter, prompt="go")
            else:
                result = await run_external_agent(app, run_request, adapter, prompt="go")
                assert result.output == "final answer"

            assert fired == [True]
            assert adapter.session_id is not None
            session = await session_store.load(adapter.session_id)
            assert session is not None
            expected_status = (
                SessionStatus.INTERRUPTED
                if cancel_mode
                else (SessionStatus.FAILED if fail_mode else SessionStatus.COMPLETED)
            )
            assert session.status is expected_status
            events = await session_store.load_events(adapter.session_id)
            terminal = [e for e in events if e.type in _TERMINAL_EVENTS.values()]
            assert [e.type for e in terminal] == [_TERMINAL_EVENTS[expected_status]]
            sink_terminal = [e for e in sink.events if e.type in _TERMINAL_EVENTS.values()]
            assert [e.type for e in sink_terminal] == [_TERMINAL_EVENTS[expected_status]]
            terminal_delivery = await session_store.get_persisted_event_side_effect_delivery(
                session_id=adapter.session_id,
                event_id=terminal[0].id,
            )
            assert terminal_delivery is not None
            assert terminal_delivery.status is PersistedEventSideEffectStatus.DELIVERED
            if fail_mode or cancel_mode:
                unknown = [
                    e
                    for e in events
                    if e.type is EventType.MODEL_COMPLETED
                    and e.payload.get("usage_outcome") == "unknown_after_interruption"
                ]
                assert len(unknown) == 1
                sink_unknown = [
                    e
                    for e in sink.events
                    if e.type is EventType.MODEL_COMPLETED
                    and e.payload.get("usage_outcome") == "unknown_after_interruption"
                ]
                assert len(sink_unknown) == 1
                unknown_delivery = await session_store.get_persisted_event_side_effect_delivery(
                    session_id=adapter.session_id,
                    event_id=unknown[0].id,
                )
                assert unknown_delivery is not None
                assert unknown_delivery.status is PersistedEventSideEffectStatus.DELIVERED
            else:
                transcript = await session_store.load_transcript(adapter.session_id)
                assert sum(message.role == "assistant" for message in transcript) == 1
            [task] = await task_store.list_tasks(TaskQuery(session_id=adapter.session_id))
            expected_task = {
                SessionStatus.COMPLETED: TaskStatus.COMPLETED,
                SessionStatus.FAILED: TaskStatus.FAILED,
                SessionStatus.INTERRUPTED: TaskStatus.CANCELLED,
            }[expected_status]
            assert task.status is expected_task
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("boundary", ["transition_interrupted", "request_task_cancellation"])
def test_operator_interrupted_worker_commit_then_cancel_preserves_state(
    backend: str,
    boundary: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    async def scenario() -> None:
        async with _open_stores(backend, tmp_path, request) as (session_store, task_store):
            sink = _RecordingSink()
            app = CayuApp(
                session_store=session_store,
                task_store=task_store,
                event_sinks=[sink],
                enable_logging=False,
            )
            begun = asyncio.Event()
            blocker = asyncio.Event()
            adapter = _ScriptedAdapter(wait_for_interrupt=blocker, begun=begun)
            errors: list[BaseException] = []

            async def handler(_app: CayuApp, task: Any, worker_id: str) -> None:
                try:
                    await run_external_agent(
                        app,
                        RunRequest(
                            agent_name="vendor",
                            messages=[],
                            execution_deadline=ExecutionDeadline.after(600),
                            task_id=task.id,
                            task_worker_id=worker_id,
                            task_lease_expires_at=task.lease_expires_at,
                        ),
                        adapter,
                        prompt="go",
                    )
                except BaseException as exc:
                    errors.append(exc)
                    raise

            job = await task_store.create_task(TaskCreate(type="vendor-job"))
            worker = asyncio.create_task(
                run_task_worker(app, task_store, handler, worker_id="worker-a", max_tasks=1)
            )
            await asyncio.wait_for(begun.wait(), timeout=10.0)
            fired: list[bool] = []
            if boundary == "transition_interrupted":
                _cancel_after_commit_once(
                    session_store,
                    "transition_status",
                    lambda _a, kw, _r: kw.get("to_status") is SessionStatus.INTERRUPTED,
                    fired=fired,
                )
            else:
                _cancel_after_commit_once(
                    task_store,
                    "request_claimed_task_cancellation",
                    lambda _a, _kw, _r: True,
                    fired=fired,
                )
            assert adapter.session_id is not None
            async for _ in app.interrupt_session(
                InterruptSessionRequest(session_id=adapter.session_id)
            ):
                pass
            await asyncio.wait_for(worker, timeout=10.0)

            assert fired == [True]
            assert errors and "interrupted by its operator" in str(errors[0])
            session = await session_store.load(adapter.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            events = await session_store.load_events(adapter.session_id)
            terminal = [e for e in events if e.type in _TERMINAL_EVENTS.values()]
            assert [e.type for e in terminal] == [EventType.SESSION_INTERRUPTED]
            assert [e.type for e in sink.events if e.type in _TERMINAL_EVENTS.values()] == [
                EventType.SESSION_INTERRUPTED
            ]
            delivery = await session_store.get_persisted_event_side_effect_delivery(
                session_id=adapter.session_id,
                event_id=terminal[0].id,
            )
            assert delivery is not None
            assert delivery.status is PersistedEventSideEffectStatus.DELIVERED
            loaded_task = await task_store.load_task(job.id)
            assert loaded_task is not None and loaded_task.status is TaskStatus.CANCELLED
            await app.aclose()

    asyncio.run(scenario())


def _write_kept_dir(keep_in: Path, session: Session) -> Path:
    keep_in.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = keep_in / session.id
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    (directory / "run.json").write_text(
        json.dumps(
            {
                "instance_id": session.instance_id,
                "host": _host(),
                "nonce": "nonce",
                "checks": {},
                "deadline": ExecutionDeadline.after(600).model_dump(mode="json"),
                "budget_limits": [],
                "directories": [str(directory)],
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.mark.parametrize(
    "status", [SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED]
)
@pytest.mark.parametrize("task_already_settled", [False, True])
@pytest.mark.parametrize("mode", ["quiesce", "keep_in"])
def test_recover_external_agent_run_publishes_missing_terminal_event_when_task_settled(
    status: SessionStatus,
    task_already_settled: bool,
    mode: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            enable_logging=False,
        )
        assert app.task_store is not None
        task = await app.create_task(TaskCreate(type="external_agent"))
        snapshot = await app.task_store.load_invocation_snapshot(task.id)
        assert snapshot is not None
        bound = run_request_with_task_invocation(
            RunRequest(
                agent_name="vendor",
                messages=[],
                execution_deadline=ExecutionDeadline.after(600),
                task_id=task.id,
            ),
            snapshot,
        )
        session = await app.session_store.create(
            bound,
            identity=SessionIdentity(
                provider_name="test", model="test", runtime_name="external_agent"
            ),
        )
        session = await app.session_store.transition_status(
            session.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
        )
        await app._session_tasks.start_task(
            task_id=task.id, session=session, worker_id=None, lease_expires_at=None
        )
        session = await app.session_store.transition_status(
            session.id, from_statuses={SessionStatus.RUNNING}, to_status=status
        )
        if task_already_settled:
            if status is SessionStatus.COMPLETED:
                await app.task_store.complete_task(task.id, {"session_id": session.id})
            elif status is SessionStatus.FAILED:
                await app.task_store.fail_task(task.id, {"error": "boom"})
            else:
                await app.task_store.cancel_task(task.id)

        keep_in = tmp_path / "keep"
        kept_dir = _write_kept_dir(keep_in, session) if mode == "keep_in" else None
        quiesce_calls: list[str] = []

        async def quiesce(target: Session) -> None:
            quiesce_calls.append(target.id)

        if mode == "quiesce":
            recovered = await recover_external_agent_run(
                app, session.id, quiesce=quiesce, evidence_id="ev-1"
            )
        else:
            recovered = await recover_external_agent_run(
                app, session.id, keep_in=keep_in, evidence_id="ev-1"
            )

        assert recovered.status is status
        events = await app.session_store.load_events(session.id)
        terminal = [e for e in events if e.type in _TERMINAL_EVENTS.values()]
        assert [e.type for e in terminal] == [_TERMINAL_EVENTS[status]]
        unknown = [
            e
            for e in events
            if e.type is EventType.MODEL_COMPLETED
            and e.payload.get("usage_outcome") == "unknown_after_crash"
        ]
        if status is SessionStatus.COMPLETED:
            assert unknown == []
        else:
            assert len(unknown) == 1
        loaded_task = await app.task_store.load_task(task.id)
        assert loaded_task is not None and loaded_task.status in {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
        if kept_dir is not None:
            assert not kept_dir.exists()

        # Once the terminal event exists, a second call returns early without calling quiesce.
        if mode == "quiesce":

            async def must_not_run(_target: Session) -> None:
                raise AssertionError("quiesce must not be called when already settled")

            await recover_external_agent_run(
                app, session.id, quiesce=must_not_run, evidence_id="ev-2"
            )
            assert quiesce_calls == [session.id]

        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("settled", [False, True])
def test_recover_external_agent_run_non_kept_restartable_task_gate(settled: bool) -> None:
    async def scenario() -> None:
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            enable_logging=False,
        )
        assert app.task_store is not None
        task = await app.create_task(TaskCreate(type="external_agent", restartable=True))
        claimed = await app.task_store.claim_task("worker-r", lease_seconds=300)
        assert claimed is not None and claimed.id == task.id
        snapshot = await app.task_store.load_invocation_snapshot(task.id)
        assert snapshot is not None
        bound = run_request_with_task_invocation(
            RunRequest(
                agent_name="vendor",
                messages=[],
                execution_deadline=ExecutionDeadline.after(600),
                task_id=task.id,
                task_worker_id="worker-r",
                task_lease_expires_at=claimed.lease_expires_at,
            ),
            snapshot,
        )
        session = await app.session_store.create(
            bound,
            identity=SessionIdentity(
                provider_name="test", model="test", runtime_name="external_agent"
            ),
        )
        session = await app.session_store.transition_status(
            session.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
        )
        attached = await app._session_tasks.start_task(
            task_id=task.id,
            session=session,
            worker_id="worker-r",
            lease_expires_at=claimed.lease_expires_at,
        )
        if settled:
            await app.task_store.release_attached_task_worker(
                task.id, "worker-r", claim_generation=attached.claim_generation
            )
            await app.task_store.cancel_task(task.id, {"error": "worker-lost"})

        async def quiesce(_target: Session) -> None:
            pass

        if not settled:
            with pytest.raises(ValueError, match="exact-lease task recovery"):
                await recover_external_agent_run(
                    app, session.id, quiesce=quiesce, evidence_id="ev-restart"
                )
        else:
            recovered = await recover_external_agent_run(
                app, session.id, quiesce=quiesce, evidence_id="ev-restart"
            )
            assert recovered.status is SessionStatus.INTERRUPTED
            events = await app.session_store.load_events(session.id)
            assert [e.type for e in events if e.type in _TERMINAL_EVENTS.values()] == [
                EventType.SESSION_INTERRUPTED
            ]
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "status", [SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED]
)
def test_continue_kept_runs_repairs_missing_terminal_event_before_discard(
    status: SessionStatus,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        session_store = SQLiteSessionStore(tmp_path / "sessions.db")
        task_store = SQLiteTaskStore(tmp_path / "tasks.db")
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        try:
            task = await app.create_task(TaskCreate(type="external_agent"))
            claimed = await task_store.claim_task("old-worker", lease_seconds=300)
            assert claimed is not None and claimed.id == task.id
            snapshot = await task_store.load_invocation_snapshot(task.id)
            assert snapshot is not None
            bound = run_request_with_task_invocation(
                RunRequest(
                    agent_name="vendor",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(600),
                    task_id=task.id,
                ),
                snapshot,
            )
            session = await session_store.create(
                bound,
                identity=SessionIdentity(
                    provider_name="test", model="test", runtime_name="external_agent"
                ),
            )
            session = await session_store.transition_status(
                session.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
            )
            attached = await app._session_tasks.start_task(
                task_id=task.id,
                session=session,
                worker_id="old-worker",
                lease_expires_at=claimed.lease_expires_at,
            )
            session = await session_store.transition_status(
                session.id, from_statuses={SessionStatus.RUNNING}, to_status=status
            )
            if status is SessionStatus.COMPLETED:
                await task_store.complete_task(
                    task.id,
                    {"session_id": session.id},
                    worker_id="old-worker",
                    claim_generation=attached.claim_generation,
                )
            elif status is SessionStatus.FAILED:
                await task_store.fail_task(
                    task.id,
                    {"error": "boom"},
                    worker_id="old-worker",
                    claim_generation=attached.claim_generation,
                )
            else:
                await task_store.release_attached_task_worker(
                    task.id, "old-worker", claim_generation=attached.claim_generation
                )
                await task_store.cancel_task(task.id, {"error": "cancelled"})

            keep_in = tmp_path / "keep"
            kept_dir = _write_kept_dir(keep_in, session)

            async def unused_handler(_app: CayuApp, _task: Any, _worker_id: str) -> None:
                raise AssertionError("settled run should not invoke rejoin handler")

            await continue_kept_runs(
                app,
                unused_handler,
                keep_in=keep_in,
                worker_id="next-worker",
                lease_seconds=30,
            )

            assert not kept_dir.exists()
            events = await session_store.load_events(session.id)
            assert [e.type for e in events if e.type in _TERMINAL_EVENTS.values()] == [
                _TERMINAL_EVENTS[status]
            ]
        finally:
            await app.aclose()
            await task_store.close()
            await session_store.close()

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_session_query_filters_by_runtime_name_across_stores(
    backend: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    async def scenario() -> None:
        async with _open_stores(backend, tmp_path, request, isolated_postgres=True) as (
            session_store,
            _task_store,
        ):
            native_running = await session_store.create(
                RunRequest(agent_name="native-a", messages=[Message.text("user", "hi")]),
                identity=SessionIdentity(provider_name="test", model="m1", runtime_name="cayu"),
            )
            await session_store.transition_status(
                native_running.id,
                from_statuses={SessionStatus.PENDING},
                to_status=SessionStatus.RUNNING,
            )
            ext_running_1 = await session_store.create(
                RunRequest(agent_name="ext-a", messages=[Message.text("user", "hi")]),
                identity=SessionIdentity(
                    provider_name="test", model="m1", runtime_name="external_agent"
                ),
            )
            await session_store.transition_status(
                ext_running_1.id,
                from_statuses={SessionStatus.PENDING},
                to_status=SessionStatus.RUNNING,
            )
            ext_running_2 = await session_store.create(
                RunRequest(agent_name="ext-b", messages=[Message.text("user", "hi")]),
                identity=SessionIdentity(
                    provider_name="test", model="m1", runtime_name="external_agent"
                ),
            )
            await session_store.transition_status(
                ext_running_2.id,
                from_statuses={SessionStatus.PENDING},
                to_status=SessionStatus.RUNNING,
            )
            ext_completed = await session_store.create(
                RunRequest(agent_name="ext-c", messages=[Message.text("user", "hi")]),
                identity=SessionIdentity(
                    provider_name="test", model="m1", runtime_name="external_agent"
                ),
            )
            await session_store.transition_status(
                ext_completed.id,
                from_statuses={SessionStatus.PENDING},
                to_status=SessionStatus.RUNNING,
            )
            await session_store.transition_status(
                ext_completed.id,
                from_statuses={SessionStatus.RUNNING},
                to_status=SessionStatus.COMPLETED,
            )

            all_ext = await session_store.list_sessions(
                SessionQuery(runtime_name="external_agent", include_total_count=True)
            )
            assert {s.id for s in all_ext.sessions} == {
                ext_running_1.id,
                ext_running_2.id,
                ext_completed.id,
            }
            assert all_ext.total_count == 3

            all_native = await session_store.list_sessions(SessionQuery(runtime_name="cayu"))
            assert [s.id for s in all_native.sessions] == [native_running.id]

            # Filter by runtime_name + status with keyset cursor pagination.
            found: list[str] = []
            query = copy_session_query(
                SessionQuery(
                    runtime_name="external_agent",
                    status=SessionStatus.RUNNING,
                    order_by=SessionOrder.CREATED_AT_ASC,
                    limit=1,
                )
            )
            assert query.runtime_name == "external_agent"
            while True:
                page = await session_store.list_sessions(query)
                found.extend(s.id for s in page.sessions)
                if page.next_cursor is None:
                    break
                query = query.model_copy(update={"cursor": page.next_cursor})
            assert set(found) == {ext_running_1.id, ext_running_2.id}

            with pytest.raises(ValueError, match="runtime_name"):
                SessionQuery(runtime_name="   ")

    asyncio.run(scenario())


def test_codex_close_runs_guest_and_transport_teardown_on_closing_loop_during_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cayu.external_agents.codex as module

    async def scenario() -> None:
        in_approval = asyncio.Event()
        in_cleanup_wait = asyncio.Event()
        release_approval = asyncio.Event()
        launch_closed: list[bool] = []
        transport_stopped: list[bool] = []
        client_closed: list[bool] = []
        stop_sdk = threading.Event()

        class FakeClient:
            def __init__(self, _config: Any, approval_handler: Any) -> None:
                self.approval = approval_handler

            def start(self) -> None:
                pass

            def initialize(self) -> None:
                self.approval("item/commandExecution/requestApproval", {"itemId": "item-1"})
                stop_sdk.wait(5)
                raise RuntimeError("transport stopped")

            def close(self) -> None:
                client_closed.append(True)
                stop_sdk.set()

        orig_stop = module.BoundedCodexTransport.stop_transport

        def tracked_stop(self: Any) -> None:
            transport_stopped.append(True)
            orig_stop(self)

        monkeypatch.setattr(module.BoundedCodexTransport, "stop_transport", tracked_stop)
        monkeypatch.setattr(
            module,
            "import_module",
            lambda _name: SimpleNamespace(CodexClient=FakeClient, CodexConfig=SimpleNamespace),
        )

        async def close_launch() -> None:
            launch_closed.append(True)

        @asynccontextmanager
        async def launch(_context: ExternalAgentContext) -> Any:
            yield ExternalAgentLaunch("/sandbox/codex", "/checkout", close_launch)

        async def authorize(_name: str, _args: dict[str, Any], _call_id: str) -> bool:
            in_approval.set()
            try:
                await asyncio.Event().wait()
            finally:
                # Hold approval_tasks open so close() is awaiting asyncio.gather(*approval_tasks)
                # when the closing loop cancels every task.
                in_cleanup_wait.set()
                await release_approval.wait()
            return False

        adapter = CodexAgentAdapter(model="codex", base_url="http://gateway", launch=launch)

        async def drive() -> None:
            async for _ in adapter.stream(
                ExternalAgentContext(
                    "session-codex",
                    "review",
                    ExecutionDeadline.after(30),
                    authorize=authorize,
                )
            ):
                pass

        runner = asyncio.create_task(drive())
        await asyncio.wait_for(in_approval.wait(), timeout=5.0)
        runner.cancel()
        await asyncio.wait_for(in_cleanup_wait.wait(), timeout=5.0)
        # Simulate a closing event loop cancelling all tasks (including close() inside join_cleanup).
        me = asyncio.current_task()
        for task in asyncio.all_tasks() - {me}:
            task.cancel()
        release_approval.set()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(runner, timeout=5.0)

        assert launch_closed == [True]
        assert transport_stopped == [True]
        assert client_closed == [True]

    asyncio.run(scenario())


def test_emit_session_event_once_duplicate_value_error_finishes_side_effect_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        session_store = InMemorySessionStore()
        sink = _RecordingSink()
        app = CayuApp(
            session_store=session_store,
            task_store=InMemoryTaskStore(),
            event_sinks=[sink],
            enable_logging=False,
        )
        session = await session_store.create(
            RunRequest(agent_name="vendor", messages=[Message.text("user", "hi")]),
            identity=SessionIdentity(
                provider_name="test", model="test", runtime_name="external_agent"
            ),
        )
        event_id = f"external-ended-{session.instance_id}-{session.run_epoch}"
        raced_event = Event(
            id=event_id,
            type=EventType.SESSION_FAILED,
            session_id=session.id,
            agent_name=session.agent_name,
            payload={"provider_name": session.provider_name, "model": session.model},
        )
        original_append = session_store.append_event
        injected = False

        async def append_with_concurrent_duplicate(sid: str, event: Event) -> Any:
            nonlocal injected
            if not injected and event.id == event_id:
                injected = True
                # Persist the event without running side-effect fan-out, then collide on ID.
                await original_append(sid, raced_event)
            return await original_append(sid, event)

        monkeypatch.setattr(session_store, "append_event", append_with_concurrent_duplicate)
        await _emit_session_event_once(
            app,
            session,
            None,
            event_id,
            EventType.SESSION_FAILED,
            {"error": "boom"},
        )
        assert injected
        assert [e.type for e in sink.events if e.type is EventType.SESSION_FAILED] == [
            EventType.SESSION_FAILED
        ]
        delivery = await session_store.get_persisted_event_side_effect_delivery(
            session_id=session.id,
            event_id=event_id,
        )
        assert delivery is not None
        assert delivery.status is PersistedEventSideEffectStatus.DELIVERED
        await app.aclose()

    asyncio.run(scenario())


def test_codex_teardown_runs_stop_transport_before_close_without_concurrent_threads_on_closing_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cayu.external_agents.codex as module

    async def scenario() -> None:
        entered = asyncio.Event()
        in_stop = asyncio.Event()
        in_close = asyncio.Event()
        release_stop = threading.Event()
        release_close = threading.Event()
        stop_sdk = threading.Event()
        loop = asyncio.get_running_loop()

        lock = threading.Lock()
        active = 0
        max_concurrent = 0
        stop_calls = 0
        close_calls = 0
        order: list[str] = []

        class FakeClient:
            def __init__(self, _config: Any, approval_handler: Any) -> None:
                del approval_handler

            def start(self) -> None:
                pass

            def initialize(self) -> None:
                loop.call_soon_threadsafe(entered.set)
                stop_sdk.wait(5)
                raise RuntimeError("transport stopped")

            def close(self) -> None:
                nonlocal active, max_concurrent, close_calls
                with lock:
                    close_calls += 1
                    active += 1
                    max_concurrent = max(max_concurrent, active)
                    order.append("close_start")
                loop.call_soon_threadsafe(in_close.set)
                release_close.wait(5)
                with lock:
                    order.append("close_end")
                    active -= 1
                stop_sdk.set()

        def tracked_stop(self: Any) -> None:
            nonlocal active, max_concurrent, stop_calls
            del self
            with lock:
                stop_calls += 1
                active += 1
                max_concurrent = max(max_concurrent, active)
                order.append("stop_start")
            loop.call_soon_threadsafe(in_stop.set)
            release_stop.wait(5)
            with lock:
                order.append("stop_end")
                active -= 1

        monkeypatch.setattr(module.BoundedCodexTransport, "stop_transport", tracked_stop)
        monkeypatch.setattr(
            module,
            "import_module",
            lambda _name: SimpleNamespace(CodexClient=FakeClient, CodexConfig=SimpleNamespace),
        )

        async def close_launch() -> None:
            pass

        @asynccontextmanager
        async def launch(_context: ExternalAgentContext) -> Any:
            yield ExternalAgentLaunch("/sandbox/codex", "/checkout", close_launch)

        adapter = CodexAgentAdapter(model="codex", base_url="http://gateway", launch=launch)

        async def drive() -> None:
            async for _ in adapter.stream(
                ExternalAgentContext(
                    "session-codex-teardown", "review", ExecutionDeadline.after(30)
                )
            ):
                pass

        runner = asyncio.create_task(drive())
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        runner.cancel()

        await asyncio.wait_for(in_stop.wait(), timeout=5.0)
        me = asyncio.current_task()
        for task in asyncio.all_tasks() - {me}:
            task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        release_stop.set()

        await asyncio.wait_for(in_close.wait(), timeout=5.0)
        for task in asyncio.all_tasks() - {me}:
            task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        release_close.set()

        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(runner, timeout=5.0)

        assert stop_calls == 1
        assert close_calls == 1
        assert max_concurrent == 1
        assert order == ["stop_start", "stop_end", "close_start", "close_end"]

    asyncio.run(scenario())


@pytest.mark.parametrize("trigger", ["cancel_all_tasks", "asyncio_run_shutdown"])
def test_closing_loop_during_cleanup_pending_exits_bounded_when_close_keeps_failing(
    trigger: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_store = InMemorySessionStore()
    task_store = InMemoryTaskStore()
    closes = 0
    captured_session_id: list[str] = []

    class AlwaysFailCloseAdapter:
        name = "vendor"
        provider_name = "test"
        model = "test"

        async def stream(self, context: ExternalAgentContext) -> Any:
            captured_session_id.append(context.session_id)

            async def close() -> None:
                nonlocal closes
                closes += 1
                await asyncio.sleep(0)
                raise OSError("guest still running")

            try:
                yield ExternalAgentEvent("result", {"output": "done"}, "result:1")
            finally:
                await close_external_guest(close)

    async def scenario() -> None:
        in_cleanup_pending = asyncio.Event()
        release_cleanup_pending = asyncio.Event()
        original_append = session_store.append_event
        intercepted = False

        async def slow_cleanup_pending(session_id: str, event: Event) -> Any:
            nonlocal intercepted
            if not intercepted and event.type == "custom.external_agent.cleanup_pending":
                intercepted = True
                in_cleanup_pending.set()
                await release_cleanup_pending.wait()
            return await original_append(session_id, event)

        monkeypatch.setattr(session_store, "append_event", slow_cleanup_pending)
        app = CayuApp(
            session_store=session_store,
            task_store=task_store,
            enable_logging=False,
        )
        run_request = RunRequest(
            agent_name="vendor",
            messages=[],
            execution_deadline=ExecutionDeadline.after(600),
        )
        caller = asyncio.create_task(
            run_external_agent(app, run_request, AlwaysFailCloseAdapter(), prompt="go")
        )
        await asyncio.wait_for(in_cleanup_pending.wait(), timeout=5.0)
        if trigger == "cancel_all_tasks":
            me = asyncio.current_task()
            for task in asyncio.all_tasks() - {me}:
                task.cancel()
            release_cleanup_pending.set()
            await asyncio.wait_for(asyncio.wait({caller}), timeout=5.0)
            assert caller.cancelled()
            await app.aclose()
        else:
            # Returning from main() triggers real asyncio.run() shutdown, which cancels
            # every remaining task once while attempt 1 of cleanup_pending is blocked.
            # Retry attempt 2 sees intercepted=True and writes cleanup_pending directly.
            return

    async def verify_state() -> None:
        assert closes == 2
        assert len(captured_session_id) == 1
        session_id = captured_session_id[0]
        session = await session_store.load(session_id)
        assert session is not None and session.status is SessionStatus.RUNNING
        [task] = await task_store.list_tasks(TaskQuery(session_id=session_id))
        assert task.status is TaskStatus.RUNNING
        events = await session_store.load_events(session_id)
        assert not [e for e in events if e.type in _TERMINAL_EVENTS.values()]
        assert any(e.type == "custom.external_agent.cleanup_pending" for e in events)

    if trigger == "asyncio_run_shutdown":
        done = threading.Event()
        errors: list[BaseException] = []

        def run_loop() -> None:
            try:
                asyncio.run(scenario())
            except BaseException as exc:
                errors.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        assert done.wait(timeout=5.0), "asyncio.run() hung during cleanup_pending shutdown"
        assert not errors, errors[0]
    else:
        asyncio.run(scenario())

    asyncio.run(verify_state())


def test_closing_loop_during_first_close_exits_bounded_when_close_keeps_failing() -> None:
    async def scenario() -> None:
        session_store = InMemorySessionStore()
        task_store = InMemoryTaskStore()
        app = CayuApp(
            session_store=session_store,
            task_store=task_store,
            enable_logging=False,
        )
        in_first_close = asyncio.Event()
        closes = 0
        captured_session_id: list[str] = []

        class BlockingAlwaysFailCloseAdapter:
            name = "vendor"
            provider_name = "test"
            model = "test"

            async def stream(self, context: ExternalAgentContext) -> Any:
                captured_session_id.append(context.session_id)

                async def close() -> None:
                    nonlocal closes
                    closes += 1
                    if closes == 1:
                        in_first_close.set()
                        await asyncio.Event().wait()
                    raise OSError("guest still running")

                try:
                    yield ExternalAgentEvent("result", {"output": "done"}, "result:1")
                finally:
                    await close_external_guest(close)

        caller = asyncio.create_task(
            run_external_agent(
                app,
                RunRequest(
                    agent_name="vendor",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(600),
                ),
                BlockingAlwaysFailCloseAdapter(),
                prompt="go",
            )
        )
        await asyncio.wait_for(in_first_close.wait(), timeout=5.0)
        me = asyncio.current_task()
        for task in asyncio.all_tasks() - {me}:
            task.cancel()
        await asyncio.wait_for(asyncio.wait({caller}), timeout=5.0)
        assert caller.cancelled()
        assert closes == 2
        session_id = captured_session_id[0]
        session = await session_store.load(session_id)
        assert session is not None and session.status is SessionStatus.RUNNING
        [task] = await task_store.list_tasks(TaskQuery(session_id=session_id))
        assert task.status is TaskStatus.RUNNING
        await app.aclose()

    asyncio.run(scenario())


def test_codex_nested_launch_cleanup_preserves_closing_loop_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cayu.external_agents.codex as module

    session_store = InMemorySessionStore()
    task_store = InMemoryTaskStore()
    close_calls = 0
    captured_session_id: list[str] = []
    in_stop = threading.Event()
    release_stop = threading.Event()
    stop_sdk = threading.Event()

    class FakeClient:
        def __init__(self, _config: Any, approval_handler: Any) -> None:
            del approval_handler

        def start(self) -> None:
            pass

        def initialize(self) -> None:
            stop_sdk.wait(5)
            raise RuntimeError("transport stopped")

        def close(self) -> None:
            stop_sdk.set()

    def tracked_stop(self: Any) -> None:
        del self
        in_stop.set()
        release_stop.wait(5)

    monkeypatch.setattr(module.BoundedCodexTransport, "stop_transport", tracked_stop)
    monkeypatch.setattr(
        module,
        "import_module",
        lambda _name: SimpleNamespace(CodexClient=FakeClient, CodexConfig=SimpleNamespace),
    )

    async def runner_close() -> None:
        nonlocal close_calls
        close_calls += 1
        await asyncio.sleep(0)
        raise OSError("docker unavailable")

    @asynccontextmanager
    async def launch(context: ExternalAgentContext) -> Any:
        captured_session_id.append(context.session_id)
        try:
            yield ExternalAgentLaunch("/sandbox/codex", "/checkout", runner_close)
        finally:
            await close_external_guest(runner_close)

    async def scenario() -> None:
        app = CayuApp(
            session_store=session_store,
            task_store=task_store,
            enable_logging=False,
        )
        adapter = CodexAgentAdapter(model="codex", base_url="http://gateway", launch=launch)
        caller = asyncio.create_task(
            run_external_agent(
                app,
                RunRequest(
                    agent_name="vendor",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(600),
                ),
                adapter,
                prompt="go",
            )
        )
        while not captured_session_id:
            await asyncio.sleep(0.01)
        caller.cancel()
        while not in_stop.is_set():
            await asyncio.sleep(0.01)
        # Return from main() so asyncio.run() performs its single shutdown cancellation
        # sweep while stop_transport is still blocked, before outer launch.__aexit__ runs
        # a nested close_external_guest(runner_close).
        return

    done = threading.Event()
    errors: list[BaseException] = []

    def run_loop() -> None:
        try:
            asyncio.run(scenario())
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=run_loop, daemon=True)
    thread.start()
    assert in_stop.wait(timeout=5.0)
    # Give asyncio.run() shutdown a moment to deliver its cancellation sweep before releasing.
    threading.Event().wait(0.1)
    release_stop.set()
    assert done.wait(timeout=5.0), "asyncio.run() hung on nested close_external_guest"
    assert not errors, errors[0]

    async def verify_state() -> None:
        assert close_calls == 3
        session_id = captured_session_id[0]
        session = await session_store.load(session_id)
        assert session is not None and session.status is SessionStatus.RUNNING
        [task] = await task_store.list_tasks(TaskQuery(session_id=session_id))
        assert task.status is TaskStatus.RUNNING

    asyncio.run(verify_state())


def test_continue_kept_runs_interrupted_without_terminal_event_preserves_running_task(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        session_store = SQLiteSessionStore(tmp_path / "sessions.db")
        task_store = SQLiteTaskStore(tmp_path / "tasks.db")
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        try:
            task = await app.create_task(TaskCreate(type="external_agent", restartable=True))
            claimed = await task_store.claim_task("old-worker", lease_seconds=300)
            assert claimed is not None and claimed.id == task.id
            snapshot = await task_store.load_invocation_snapshot(task.id)
            assert snapshot is not None
            bound = run_request_with_task_invocation(
                RunRequest(
                    agent_name="vendor",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(600),
                    task_id=task.id,
                    task_worker_id="old-worker",
                    task_lease_expires_at=claimed.lease_expires_at,
                ),
                snapshot,
            )
            session = await session_store.create(
                bound,
                identity=SessionIdentity(
                    provider_name="test", model="test", runtime_name="external_agent"
                ),
            )
            session = await session_store.transition_status(
                session.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
            )
            await app._session_tasks.start_task(
                task_id=task.id,
                session=session,
                worker_id="old-worker",
                lease_expires_at=claimed.lease_expires_at,
            )
            # Worker stopped the session as INTERRUPTED, then died before writing
            # session.interrupted and before requeuing the running task.
            session = await session_store.transition_status(
                session.id,
                from_statuses={SessionStatus.RUNNING},
                to_status=SessionStatus.INTERRUPTED,
            )
            keep_in = tmp_path / "keep"
            kept_dir = _write_kept_dir(keep_in, session)

            async def unused_handler(_app: CayuApp, _task: Any, _worker_id: str) -> None:
                raise AssertionError("interrupted run should not invoke rejoin handler")

            await continue_kept_runs(
                app,
                unused_handler,
                keep_in=keep_in,
                worker_id="next-worker",
                lease_seconds=30,
            )

            assert not kept_dir.exists()
            events = await session_store.load_events(session.id)
            assert [e.type for e in events if e.type in _TERMINAL_EVENTS.values()] == [
                EventType.SESSION_INTERRUPTED
            ]
            assert any(
                e.type is EventType.MODEL_COMPLETED
                and e.payload.get("usage_outcome") == "unknown_after_crash"
                for e in events
            )
            loaded_task = await task_store.load_task(task.id)
            assert loaded_task is not None and loaded_task.status is TaskStatus.RUNNING
        finally:
            await app.aclose()
            await task_store.close()
            await session_store.close()

    asyncio.run(scenario())
