"""Wait-for-pending-interruption-cascade contracts across continuation boundaries."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.context import CheckpointCompactionContextPolicy
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    execution_deadline_scope,
)
from cayu.events import Event, EventType
from cayu.messages import Message, TextPart
from cayu.observability.events import EventSink
from cayu.observability.hooks import RuntimeHook, RuntimeHookContext
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import SessionInterruptionCascadePending
from cayu.sessions.forks import ForkRefusalReason, ForkRefused
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity, SessionStatus, SessionStatusConflict
from cayu.sessions.requests import (
    CompactSessionRequest,
    ForkSessionRequest,
    InterruptSessionRequest,
    ResumeRequest,
    RunRequest,
)
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tools.subagents import (
    SubagentExecutionMode,
    SubagentResultTool,
    SubagentSpec,
    SubagentTool,
)
from cayu.tools.user_input import UserInputTool

_SHARED_PROVIDER_IDENTITY = ExecutionProfileBehaviorIdentity(
    name="test.cascade_wait.provider",
    behavior_version="1",
    implementation_version="1",
)


class _ThreeTurnPauseProvider(ModelProvider):
    """Completes turns 1 and 2, pauses on turn 3, and replies cleanly afterwards."""

    name = "fake"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _SHARED_PROVIDER_IDENTITY

    def __init__(self, *, mode: str = "user_input") -> None:
        self.mode = mode
        self.third_turn_started = asyncio.Event()
        self.calls = 0

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.calls += 1
        if self.calls in (1, 2):
            yield ModelStreamEvent.text_delta(f"turn {self.calls} complete")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
            return
        if self.calls == 3:
            if self.mode == "user_input":
                yield ModelStreamEvent.tool_call(
                    id="call_ask_user",
                    name="ask_user",
                    arguments={"question": "Proceed?"},
                )
                yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
                return
            self.third_turn_started.set()
            await asyncio.Event().wait()
        yield ModelStreamEvent.text_delta("resumed ok")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _ReplyOnlyProvider(ModelProvider):
    name = "fake"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _SHARED_PROVIDER_IDENTITY

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        yield ModelStreamEvent.text_delta("reply ok")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _ParentWithBackgroundChildProvider(ModelProvider):
    """Spawns a background subagent, blocks both parent and child, then replies on resume."""

    name = "fake"

    def __init__(self) -> None:
        self.child_started = asyncio.Event()
        self.parent_second_step_started = asyncio.Event()
        self.child_cancel_seen = asyncio.Event()
        self.release_child_cancel = asyncio.Event()
        self.child_fail_on_cancel = False

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        first_part = request.messages[0].content[0]
        first_text = first_part.text if isinstance(first_part, TextPart) else ""
        if first_text == "parent work" and len(request.messages) == 1:
            yield ModelStreamEvent.tool_call(
                id="call_bg_worker",
                name="subagent",
                arguments={"agent": "worker", "task": "background child task"},
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        if first_text == "background child task":
            self.child_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.child_cancel_seen.set()
                await self.release_child_cancel.wait()
                raise
            return
        if first_text == "parent work" and request.messages[-1].role == "tool":
            self.parent_second_step_started.set()
            await asyncio.Event().wait()
            return
        yield ModelStreamEvent.text_delta("parent resumed")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _build_app(store: Any, provider: ModelProvider) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[UserInputTool()],
        context_policy=CheckpointCompactionContextPolicy(
            max_user_turns=1,
            compact_after_messages=100,
        ),
    )
    return app


def _build_subagent_app(
    store: Any,
    provider: ModelProvider,
    *,
    runtime_hooks: list[RuntimeHook] | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        runtime_hooks=runtime_hooks,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="parent", model="fake-model"),
        tools=[
            SubagentTool(
                app,
                agents={
                    "worker": SubagentSpec(
                        agent_name="worker",
                        mode=SubagentExecutionMode.BACKGROUND,
                    )
                },
            ),
            SubagentResultTool(store),
        ],
        context_policy=CheckpointCompactionContextPolicy(
            max_user_turns=1,
            compact_after_messages=100,
        ),
    )
    app.register_agent(AgentSpec(name="worker", model="fake-model"))
    return app


async def _drain_stream(stream: AsyncIterator[Event]) -> list[Event]:
    return [event async for event in stream]


async def _prepare_two_turns_and_pause(app: CayuApp, session_id: str) -> None:
    await _drain_stream(
        app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "turn one")],
            )
        )
    )
    await _drain_stream(
        app.resume(
            ResumeRequest(
                session_id=session_id,
                messages=[Message.text("user", "turn two")],
            )
        )
    )
    await _drain_stream(
        app.resume(
            ResumeRequest(
                session_id=session_id,
                messages=[Message.text("user", "turn three")],
            )
        )
    )


async def _open_store_pair(
    store_kind: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> tuple[Any, Any, Any]:
    """Return ``(store_a, store_b, close_fn)`` representing two processes sharing one store."""
    if store_kind == "memory":
        shared = InMemorySessionStore()

        async def close_memory() -> None:
            return None

        return shared, shared, close_memory
    if store_kind == "sqlite":
        db_path = tmp_path / "cascade_wait.sqlite"
        store_a = SQLiteSessionStore(db_path, schema_mode=SchemaMode.CREATE)
        store_b = SQLiteSessionStore(db_path, schema_mode=SchemaMode.CREATE)

        async def close_sqlite() -> None:
            await store_b.close()
            await store_a.close()

        return store_a, store_b, close_sqlite
    if store_kind == "postgres":
        dsn = request.getfixturevalue("postgres_dsn")
        store_a = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        store_b = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)

        async def close_postgres() -> None:
            await store_b.close()
            await store_a.close()

        return store_a, store_b, close_postgres
    raise AssertionError(f"Unsupported store kind: {store_kind}")


@pytest.mark.parametrize(
    "operation",
    ["resume", "fork", "rollover", "snapshot", "compact", "close"],
)
def test_continuation_waits_for_in_flight_interruption_cascade(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        app = _build_app(store, provider)
        session_id = f"sess_wait_{operation}"

        gate_list_sessions = False
        cascade_entered = asyncio.Event()
        release_cascade = asyncio.Event()
        original_list_sessions = store.list_sessions

        async def gated_list_sessions(query: Any = None) -> Any:
            if gate_list_sessions and query is not None and query.parent_session_id is not None:
                cascade_entered.set()
                await release_cascade.wait()
            return await original_list_sessions(query)

        monkeypatch.setattr(store, "list_sessions", gated_list_sessions)
        marker_spy = AsyncMock(wraps=store.load_interruption_cascade_marker)
        monkeypatch.setattr(store, "load_interruption_cascade_marker", marker_spy)
        try:
            await _prepare_two_turns_and_pause(app, session_id)
            gate_list_sessions = True
            interrupt_events = await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            assert any(event.type is EventType.SESSION_INTERRUPTED for event in interrupt_events)
            await asyncio.wait_for(cascade_entered.wait(), timeout=5.0)
            marker_spy.reset_mock()

            async def release_soon() -> None:
                await asyncio.sleep(0.05)
                nonlocal gate_list_sessions
                gate_list_sessions = False
                release_cascade.set()

            releaser = asyncio.create_task(release_soon())
            try:
                if operation == "resume":
                    events = await _drain_stream(
                        app.resume(
                            ResumeRequest(
                                session_id=session_id,
                                messages=[Message.text("user", "continue")],
                            )
                        )
                    )
                    assert any(event.type is EventType.SESSION_COMPLETED for event in events)
                elif operation == "fork":
                    events = await _drain_stream(
                        app.fork_session(
                            ForkSessionRequest(
                                source_session_id=session_id,
                                session_id=f"{session_id}_child",
                            )
                        )
                    )
                    assert any(event.type is EventType.SESSION_FORKED for event in events)
                elif operation == "rollover":
                    rollover = await app.roll_over_session(session_id, seed="carry forward")
                    assert rollover.source_session_id == session_id
                elif operation == "snapshot":
                    snapshot = await app.snapshot_fork_source(session_id)
                    assert snapshot.source_session_id == session_id
                elif operation == "compact":
                    loaded = await store.load(session_id)
                    assert loaded is not None
                    cursor = (await store.load_transcript_snapshot(session_id)).cursor
                    events = await _drain_stream(
                        app.compact_session(
                            CompactSessionRequest(
                                session_id=session_id,
                                idempotency_key="compact-after-stop",
                                expected_run_epoch=loaded.run_epoch,
                                expected_transcript_cursor=cursor,
                            )
                        )
                    )
                    assert any(
                        event.type is EventType.CONTEXT_COMPACTION_COMPLETED for event in events
                    )
                elif operation == "close":
                    await app.close_session(session_id, reason="done")
                    closed = await store.load(session_id)
                    assert closed is not None
                    assert closed.status is SessionStatus.FAILED
                # Same-process wait uses the in-memory asyncio.Event and reads the
                # marker only once after the local cascade finishes (no store polling).
                assert marker_spy.await_count == 1
            finally:
                gate_list_sessions = False
                release_cascade.set()
                await releaser
        finally:
            gate_list_sessions = False
            release_cascade.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["resume", "fork", "rollover", "close"])
def test_active_background_subagent_cascade_waits_then_succeeds(operation: str) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ParentWithBackgroundChildProvider()
        app = _build_subagent_app(store, provider)
        session_id = f"sess_bg_subagent_{operation}"
        try:
            run_task = asyncio.create_task(
                _drain_stream(
                    app.run(
                        RunRequest(
                            agent_name="parent",
                            session_id=session_id,
                            messages=[Message.text("user", "parent work")],
                        )
                    )
                )
            )
            await asyncio.wait_for(provider.child_started.wait(), timeout=5.0)
            await asyncio.wait_for(provider.parent_second_step_started.wait(), timeout=5.0)

            interrupt_events = await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            assert any(event.type is EventType.SESSION_INTERRUPTED for event in interrupt_events)
            await asyncio.wait_for(run_task, timeout=5.0)
            await asyncio.wait_for(provider.child_cancel_seen.wait(), timeout=5.0)

            async def finish_child_soon() -> None:
                await asyncio.sleep(0.05)
                provider.release_child_cancel.set()

            releaser = asyncio.create_task(finish_child_soon())
            try:
                if operation == "resume":
                    resumed = await _drain_stream(
                        app.resume(
                            ResumeRequest(
                                session_id=session_id,
                                messages=[Message.text("user", "follow up")],
                            )
                        )
                    )
                    assert any(event.type is EventType.SESSION_COMPLETED for event in resumed)
                elif operation == "fork":
                    forked = await _drain_stream(
                        app.fork_session(
                            ForkSessionRequest(
                                source_session_id=session_id,
                                session_id=f"{session_id}_child",
                            )
                        )
                    )
                    assert any(event.type is EventType.SESSION_FORKED for event in forked)
                elif operation == "rollover":
                    # After waiting for the cascade to stop the background child,
                    # rollover sees the stopped (interrupted) child instead of
                    # refusing with incomplete cascade or still-running child.
                    with pytest.raises(ValueError, match="is interrupted"):
                        await app.roll_over_session(session_id, seed="handoff summary")
                    await app.close_session(session_id, reason="close before rollover")
                    rollover = await app.roll_over_session(session_id, seed="handoff summary")
                    assert rollover.source_session_id == session_id
                elif operation == "close":
                    await app.close_session(session_id, reason="close parent and stopped child")
                    closed = await store.load(session_id)
                    assert closed is not None
                    assert closed.status is SessionStatus.FAILED
            finally:
                provider.release_child_cancel.set()
                await releaser
        finally:
            provider.release_child_cancel.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_active_work_signalled_schedules_cascade_before_finalization_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="block")
        app = _build_app(store, provider)
        session_id = "sess_active_signalled_schedule"
        clear_entered = asyncio.Event()
        release_clear = asyncio.Event()

        original_clear = app._session_finalization.clear_pending_session_interrupt

        async def gated_clear(*args: Any, **kwargs: Any) -> Any:
            result = await original_clear(*args, **kwargs)
            clear_entered.set()
            await release_clear.wait()
            return result

        monkeypatch.setattr(
            app._session_finalization, "clear_pending_session_interrupt", gated_clear
        )
        try:
            await _drain_stream(
                app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "turn one")],
                    )
                )
            )
            await _drain_stream(
                app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "turn two")],
                    )
                )
            )

            run_task = asyncio.create_task(
                _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "turn three")],
                        )
                    )
                )
            )
            await asyncio.wait_for(provider.third_turn_started.wait(), timeout=5.0)

            interrupt_events = await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            assert any(event.type is EventType.SESSION_INTERRUPTED for event in interrupt_events)
            await asyncio.wait_for(clear_entered.wait(), timeout=5.0)

            forked = await asyncio.wait_for(
                _drain_stream(
                    app.fork_session(
                        ForkSessionRequest(
                            source_session_id=session_id,
                            session_id=f"{session_id}_fork",
                        )
                    )
                ),
                timeout=5.0,
            )
            assert any(event.type is EventType.SESSION_FORKED for event in forked)

            release_clear.set()
            await asyncio.wait_for(run_task, timeout=5.0)
        finally:
            release_clear.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_failed_cascade_refuses_immediately_and_retry_unblocks_all_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        app = _build_app(store, provider)
        session_id = "sess_failed_then_retry"

        fail_listing = False
        original_list_sessions = store.list_sessions

        async def flaky_list_sessions(query: Any = None) -> Any:
            if fail_listing and query is not None and query.parent_session_id is not None:
                raise RuntimeError("listing unavailable")
            return await original_list_sessions(query)

        monkeypatch.setattr(store, "list_sessions", flaky_list_sessions)
        try:
            await _prepare_two_turns_and_pause(app, session_id)
            fail_listing = True
            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            await app.drain_background_interruptions()
            assert (
                await app._background_interruption_coordinator.cascade_status(session_id)
                == "failed"
            )

            # Every continuation boundary refuses immediately without waiting.
            with pytest.raises(
                SessionInterruptionCascadePending,
                match="incomplete background interruption cascade",
            ) as resume_exc:
                await _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "continue")],
                        )
                    )
                )
            assert isinstance(resume_exc.value, RuntimeError)

            with pytest.raises(ForkRefused) as fork_exc:
                await _drain_stream(
                    app.fork_session(
                        ForkSessionRequest(
                            source_session_id=session_id,
                            session_id=f"{session_id}_fork_fail",
                        )
                    )
                )
            assert fork_exc.value.reason is ForkRefusalReason.SOURCE_NEEDS_RECOVERY

            with pytest.raises(ForkRefused) as rollover_exc:
                await app.roll_over_session(session_id, seed="carry")
            assert rollover_exc.value.reason is ForkRefusalReason.SOURCE_NEEDS_RECOVERY

            with pytest.raises(ForkRefused) as snapshot_exc:
                await app.snapshot_fork_source(session_id)
            assert snapshot_exc.value.reason is ForkRefusalReason.SOURCE_NEEDS_RECOVERY

            loaded = await store.load(session_id)
            assert loaded is not None
            cursor = (await store.load_transcript_snapshot(session_id)).cursor
            with pytest.raises(
                SessionInterruptionCascadePending,
                match="incomplete background interruption cascade",
            ):
                await _drain_stream(
                    app.compact_session(
                        CompactSessionRequest(
                            session_id=session_id,
                            idempotency_key="compact-failed",
                            expected_run_epoch=loaded.run_epoch,
                            expected_transcript_cursor=cursor,
                        )
                    )
                )

            with pytest.raises(
                SessionStatusConflict,
                match="incomplete background interruption cascade",
            ):
                await app.close_session(session_id, reason="close failed cascade")
            still_interrupted = await store.load(session_id)
            assert still_interrupted is not None
            assert still_interrupted.status is SessionStatus.INTERRUPTED

            # Fix the underlying cause, retry via interrupt_session, and immediately
            # roll over without calling drain_background_interruptions. Because the
            # retry emits SESSION_INTERRUPTION_CASCADE_COMPLETED, rollover must
            # re-read the latest event sequence after waiting so SourceEnding succeeds.
            fail_listing = False
            retry_events = await _drain_stream(
                app.interrupt_session(
                    InterruptSessionRequest(session_id=session_id, reason="retry")
                )
            )
            assert any(
                event.type is EventType.SESSION_INTERRUPTION_CASCADE_RETRY_REQUESTED
                for event in retry_events
            )
            rollover = await app.roll_over_session(session_id, seed="carry after retry")
            assert rollover.source_session_id == session_id
        finally:
            fail_listing = False
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_execution_deadline_and_cancellation_during_cascade_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        app = _build_app(store, provider)
        session_id = "sess_deadline_wait"

        gate_list_sessions = False
        cascade_entered = asyncio.Event()
        release_cascade = asyncio.Event()
        original_list_sessions = store.list_sessions

        async def gated_list_sessions(query: Any = None) -> Any:
            if gate_list_sessions and query is not None and query.parent_session_id is not None:
                cascade_entered.set()
                await release_cascade.wait()
            return await original_list_sessions(query)

        monkeypatch.setattr(store, "list_sessions", gated_list_sessions)
        try:
            await _prepare_two_turns_and_pause(app, session_id)
            gate_list_sessions = True
            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            await asyncio.wait_for(cascade_entered.wait(), timeout=5.0)
            coordinator = app._background_interruption_coordinator

            # Short deadline expires on every boundary without cancelling cascade.
            with pytest.raises(ExecutionDeadlineExceeded):
                await _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "timeout")],
                            execution_deadline=ExecutionDeadline.after(0.05),
                        )
                    )
                )
            with pytest.raises(ExecutionDeadlineExceeded):
                async with execution_deadline_scope(ExecutionDeadline.after(0.05)):
                    await _drain_stream(
                        app.fork_session(
                            ForkSessionRequest(
                                source_session_id=session_id,
                                session_id=f"{session_id}_fork_timeout",
                            )
                        )
                    )
            with pytest.raises(ExecutionDeadlineExceeded):
                async with execution_deadline_scope(ExecutionDeadline.after(0.05)):
                    await app.roll_over_session(session_id, seed="timeout")
            with pytest.raises(ExecutionDeadlineExceeded):
                async with execution_deadline_scope(ExecutionDeadline.after(0.05)):
                    await app.snapshot_fork_source(session_id)
            with pytest.raises(ExecutionDeadlineExceeded):
                async with execution_deadline_scope(ExecutionDeadline.after(0.05)):
                    await app.close_session(session_id, reason="timeout")

            # Explicit cancellation of a waiting caller leaves cascade intact and
            # does not leak waiter registrations.
            waiting_task = asyncio.create_task(
                _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "cancelled caller")],
                        )
                    )
                )
            )
            await asyncio.sleep(0.03)
            waiting_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting_task

            assert coordinator.is_pending(session_id)
            assert not coordinator._waiters

            # Release the cascade and verify a resume replacing an expired deadline
            # waits against the replacement deadline rather than the expired stored one.
            gate_list_sessions = False
            release_cascade.set()
            await app.drain_background_interruptions()
            resumed = await _drain_stream(
                app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "finally")],
                        execution_deadline=ExecutionDeadline.after(5.0),
                    )
                )
            )
            assert any(event.type is EventType.SESSION_COMPLETED for event in resumed)
        finally:
            gate_list_sessions = False
            release_cascade.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_resume_replacement_deadline_overrides_expired_stored_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        app = _build_app(store, provider)
        session_id = "sess_expired_deadline_replace"

        gate_list_sessions = False
        cascade_entered = asyncio.Event()
        release_cascade = asyncio.Event()
        original_list_sessions = store.list_sessions

        async def gated_list_sessions(query: Any = None) -> Any:
            if gate_list_sessions and query is not None and query.parent_session_id is not None:
                cascade_entered.set()
                await release_cascade.wait()
            return await original_list_sessions(query)

        monkeypatch.setattr(store, "list_sessions", gated_list_sessions)
        try:
            await _drain_stream(
                app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "turn one")],
                        execution_deadline=ExecutionDeadline.after(60.0),
                    )
                )
            )
            await _drain_stream(
                app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "turn two")],
                    )
                )
            )
            await _drain_stream(
                app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "turn three")],
                    )
                )
            )
            # Expire the stored execution deadline in the session record before stopping.
            loaded = await store.load(session_id)
            assert loaded is not None
            expired = ExecutionDeadline(
                expires_at=datetime.now(UTC) - timedelta(seconds=10),
                source="test",
                scope="session",
            )
            store._sessions[session_id] = loaded.model_copy(
                update={
                    "metadata": {
                        **loaded.metadata,
                        "cayu:execution_deadline": expired.model_dump(mode="json"),
                    }
                }
            )

            gate_list_sessions = True
            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            await asyncio.wait_for(cascade_entered.wait(), timeout=5.0)

            async def release_soon() -> None:
                await asyncio.sleep(0.05)
                nonlocal gate_list_sessions
                gate_list_sessions = False
                release_cascade.set()

            releaser = asyncio.create_task(release_soon())
            try:
                resumed = await _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "with fresh deadline")],
                            execution_deadline=ExecutionDeadline.after(60.0),
                        )
                    )
                )
                assert any(event.type is EventType.SESSION_COMPLETED for event in resumed)
            finally:
                gate_list_sessions = False
                release_cascade.set()
                await releaser
        finally:
            gate_list_sessions = False
            release_cascade.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_self_deadlock_guard_refuses_continuation_from_child_interrupt_hook() -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        session_id = "sess_self_deadlock_parent"
        child_id = "sess_self_deadlock_child"
        hook_outcomes: dict[str, str] = {}
        interrupt_done = asyncio.Event()
        app_ref: list[CayuApp] = []

        class _ReenterParentHook(RuntimeHook):
            async def after_session_interrupted(self, context: RuntimeHookContext) -> None:
                if context.session.id != child_id:
                    return
                await asyncio.wait_for(interrupt_done.wait(), timeout=5.0)
                app = app_ref[0]
                try:
                    await _drain_stream(
                        app.resume(
                            ResumeRequest(
                                session_id=session_id,
                                messages=[Message.text("user", "reenter parent")],
                            )
                        )
                    )
                except SessionInterruptionCascadePending:
                    hook_outcomes["resume"] = "refused"
                try:
                    await _drain_stream(
                        app.fork_session(
                            ForkSessionRequest(
                                source_session_id=session_id,
                                session_id=f"{session_id}_reenter_fork",
                            )
                        )
                    )
                except ForkRefused as exc:
                    hook_outcomes["fork"] = exc.reason.value
                try:
                    await app.roll_over_session(session_id, seed="reenter rollover")
                except ForkRefused as exc:
                    hook_outcomes["rollover"] = exc.reason.value
                try:
                    await app.close_session(session_id, reason="reenter close")
                except SessionStatusConflict:
                    hook_outcomes["close"] = "refused"

        app = CayuApp(
            session_store=store,
            enable_logging=False,
            runtime_hooks=[_ReenterParentHook()],
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[UserInputTool()],
            context_policy=CheckpointCompactionContextPolicy(
                max_user_turns=1,
                compact_after_messages=100,
            ),
        )
        app_ref.append(app)
        try:
            await _prepare_two_turns_and_pause(app, session_id)
            # Create a PENDING background child so the parent's cascade interrupts
            # it directly inside the cascade worker task (where
            # background_cascade_interruption_active() is True).
            await store.create(
                RunRequest(
                    agent_name="assistant",
                    session_id=child_id,
                    parent_session_id=session_id,
                    messages=[Message.text("user", "pending child")],
                    metadata={"subagent": {"mode": "background"}},
                ),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            interrupt_done.set()
            drained = await app.drain_background_interruptions(timeout_s=5.0)
            assert drained is True
            assert hook_outcomes == {
                "resume": "refused",
                "fork": ForkRefusalReason.SOURCE_OPERATION_IN_PROGRESS.value,
                "rollover": ForkRefusalReason.SOURCE_OPERATION_IN_PROGRESS.value,
                "close": "refused",
            }
        finally:
            interrupt_done.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


@pytest.mark.store_semantics
@pytest.mark.parametrize("store_kind", ["memory", "sqlite", "postgres"])
def test_cross_process_cascade_wait_retry_and_crash_interleavings(
    store_kind: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store_a, store_b, close_stores = await _open_store_pair(store_kind, tmp_path, request)
        provider_a = _ThreeTurnPauseProvider(mode="user_input")
        provider_b = _ReplyOnlyProvider()
        app_a = _build_app(store_a, provider_a)
        app_b = _build_app(store_b, provider_b)

        try:
            # 1. Cross-process live cascade: app_a holds the cascade while app_b
            # calls resume, fork_session, and roll_over_session.
            session_id = f"sess_xproc_live_{store_kind}"
            gate_a = False
            entered_a = asyncio.Event()
            release_a = asyncio.Event()
            original_list_a = store_a.list_sessions

            async def gated_list_a(query: Any = None) -> Any:
                if gate_a and query is not None and query.parent_session_id is not None:
                    entered_a.set()
                    await release_a.wait()
                return await original_list_a(query)

            monkeypatch.setattr(store_a, "list_sessions", gated_list_a)

            await _prepare_two_turns_and_pause(app_a, session_id)
            gate_a = True
            await _drain_stream(
                app_a.interrupt_session(
                    InterruptSessionRequest(session_id=session_id, reason="stop")
                )
            )
            await asyncio.wait_for(entered_a.wait(), timeout=5.0)

            async def release_a_soon() -> None:
                await asyncio.sleep(0.05)
                nonlocal gate_a
                gate_a = False
                release_a.set()

            releaser = asyncio.create_task(release_a_soon())
            try:
                forked = await asyncio.wait_for(
                    _drain_stream(
                        app_b.fork_session(
                            ForkSessionRequest(
                                source_session_id=session_id,
                                session_id=f"{session_id}_b_fork",
                            )
                        )
                    ),
                    timeout=30.0,
                )
                assert any(event.type is EventType.SESSION_FORKED for event in forked)
            finally:
                gate_a = False
                release_a.set()
                await releaser
            await app_a.drain_background_interruptions()

            # 2. Cross-process retry of a previously failed cascade (failure_recorded=True
            # PLUS an active remote claim_id): app_b must wait rather than prematurely
            # treating failure_recorded=True as failed, then succeed once app_a clears it.
            retry_session_id = f"sess_xproc_retry_{store_kind}"
            provider_a_retry = _ThreeTurnPauseProvider(mode="user_input")
            app_a_retry = _build_app(store_a, provider_a_retry)
            await _prepare_two_turns_and_pause(app_a_retry, retry_session_id)
            await _drain_stream(
                app_a_retry.interrupt_session(
                    InterruptSessionRequest(session_id=retry_session_id, reason="stop")
                )
            )
            await app_a_retry.drain_background_interruptions()

            now = datetime.now(UTC)
            retry_marker = {
                "attempt_id": "retry-attempt",
                "interrupt_payload": {"interruption_type": "operator_requested"},
                "created_at": (now - timedelta(seconds=60)).isoformat(),
                "generation": 2,
                "failure_recorded": True,
                "claim_id": "remote-worker-retry-claim",
                "claim_expires_at": (now + timedelta(seconds=20)).isoformat(),
            }

            def write_retry_marker(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = dict(retry_marker)
                return updated

            await store_a.transform_checkpoint(retry_session_id, write_retry_marker)

            async def clear_retry_soon() -> None:
                await asyncio.sleep(0.05)

                def clear_marker(
                    _session: Any,
                    checkpoint: dict[str, Any] | None,
                ) -> dict[str, Any]:
                    updated = dict(checkpoint or {})
                    updated.pop("pending_interruption_cascade", None)
                    return updated

                await store_a.transform_checkpoint(retry_session_id, clear_marker)

            clearer = asyncio.create_task(clear_retry_soon())
            try:
                resumed = await asyncio.wait_for(
                    _drain_stream(
                        app_b.resume(
                            ResumeRequest(
                                session_id=retry_session_id,
                                messages=[Message.text("user", "after remote retry")],
                            )
                        )
                    ),
                    timeout=30.0,
                )
                assert any(event.type is EventType.SESSION_COMPLETED for event in resumed)
            finally:
                await clearer

            # 3. Cross-process remote failure: app_a transitions an active remote claim
            # to failure_recorded=True (no claim_id); app_b wakes up and refuses promptly.
            fail_session_id = f"sess_xproc_fail_{store_kind}"
            provider_a_fail = _ThreeTurnPauseProvider(mode="user_input")
            app_a_fail = _build_app(store_a, provider_a_fail)
            await _prepare_two_turns_and_pause(app_a_fail, fail_session_id)
            await _drain_stream(
                app_a_fail.interrupt_session(
                    InterruptSessionRequest(session_id=fail_session_id, reason="stop")
                )
            )
            await app_a_fail.drain_background_interruptions()

            now = datetime.now(UTC)

            def write_active_remote_claim(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = {
                    "attempt_id": "remote-fail-attempt",
                    "interrupt_payload": {"interruption_type": "operator_requested"},
                    "created_at": now.isoformat(),
                    "generation": 1,
                    "claim_id": "remote-claim",
                    "claim_expires_at": (now + timedelta(seconds=20)).isoformat(),
                }
                return updated

            await store_a.transform_checkpoint(fail_session_id, write_active_remote_claim)

            async def fail_remote_soon() -> None:
                await asyncio.sleep(0.05)

                def record_failure(
                    _session: Any,
                    checkpoint: dict[str, Any] | None,
                ) -> dict[str, Any]:
                    updated = dict(checkpoint or {})
                    updated["pending_interruption_cascade"] = {
                        "attempt_id": "remote-fail-attempt",
                        "interrupt_payload": {"interruption_type": "operator_requested"},
                        "created_at": now.isoformat(),
                        "generation": 1,
                        "failure_recorded": True,
                    }
                    return updated

                await store_a.transform_checkpoint(fail_session_id, record_failure)

            failer = asyncio.create_task(fail_remote_soon())
            try:
                with pytest.raises(SessionInterruptionCascadePending):
                    await asyncio.wait_for(
                        _drain_stream(
                            app_b.resume(
                                ResumeRequest(
                                    session_id=fail_session_id,
                                    messages=[Message.text("user", "see remote failure")],
                                )
                            )
                        ),
                        timeout=30.0,
                    )
            finally:
                await failer

            # 4. Crash-between-writes A (process killed after session.interrupted before
            # claiming cascade): unclaimed marker near end of 30s admission grace.
            # Short deadline raises ExecutionDeadlineExceeded without stealing the marker;
            # once grace expires, app_b observes "failed" and refuses cleanly.
            crash_unclaimed_id = f"sess_crash_unclaimed_{store_kind}"
            provider_a_crash = _ThreeTurnPauseProvider(mode="user_input")
            app_a_crash = _build_app(store_a, provider_a_crash)
            await _prepare_two_turns_and_pause(app_a_crash, crash_unclaimed_id)
            await _drain_stream(
                app_a_crash.interrupt_session(
                    InterruptSessionRequest(session_id=crash_unclaimed_id, reason="stop")
                )
            )
            await app_a_crash.drain_background_interruptions()

            # Write an unclaimed marker that expires in ~0.2s of real store time.
            unclaimed_created_at = datetime.now(UTC) - timedelta(seconds=29.8)

            def write_unclaimed_orphan(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = {
                    "attempt_id": "orphaned-unclaimed",
                    "interrupt_payload": {"interruption_type": "operator_requested"},
                    "created_at": unclaimed_created_at.isoformat(),
                }
                return updated

            await store_a.transform_checkpoint(crash_unclaimed_id, write_unclaimed_orphan)

            with pytest.raises(ExecutionDeadlineExceeded):
                await _drain_stream(
                    app_b.resume(
                        ResumeRequest(
                            session_id=crash_unclaimed_id,
                            messages=[Message.text("user", "short deadline")],
                            execution_deadline=ExecutionDeadline.after(0.05),
                        )
                    )
                )
            # Confirm app_b stayed strictly observational (did not claim or steal marker).
            marker_after_timeout = await store_b.load_interruption_cascade_marker(
                crash_unclaimed_id
            )
            assert marker_after_timeout is not None
            assert marker_after_timeout.get("claim_id") is None

            # Without a shorter deadline, app_b waits for the remaining ~0.15s grace
            # expiry and then refuses cleanly as failed.
            with pytest.raises(ForkRefused) as orphan_fork_exc:
                await asyncio.wait_for(
                    app_b.roll_over_session(crash_unclaimed_id, seed="orphan rollover"),
                    timeout=30.0,
                )
            assert orphan_fork_exc.value.reason is ForkRefusalReason.SOURCE_NEEDS_RECOVERY

            # 5. Crash-between-writes B (worker killed mid-cascade while holding lease):
            # lease expires in ~0.15s; app_b waits for expiry and then refuses cleanly.
            lease_expires_at = datetime.now(UTC) + timedelta(seconds=0.15)

            def write_crashed_lease(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = {
                    "attempt_id": "crashed-lease",
                    "interrupt_payload": {"interruption_type": "operator_requested"},
                    "created_at": (datetime.now(UTC) - timedelta(seconds=5)).isoformat(),
                    "generation": 1,
                    "claim_id": "dead-worker-claim",
                    "claim_expires_at": lease_expires_at.isoformat(),
                }
                return updated

            await store_a.transform_checkpoint(crash_unclaimed_id, write_crashed_lease)
            with pytest.raises(SessionInterruptionCascadePending):
                await asyncio.wait_for(
                    _drain_stream(
                        app_b.resume(
                            ResumeRequest(
                                session_id=crash_unclaimed_id,
                                messages=[Message.text("user", "after crashed lease")],
                            )
                        )
                    ),
                    timeout=5.0,
                )

            # 6. Close + rollover sequence: close_session refuses while failed cascade
            # remains (never wedging as FAILED), then succeeds after retry clears marker,
            # and roll_over_session succeeds on the closed session.
            with pytest.raises(
                SessionStatusConflict,
                match="incomplete background interruption cascade",
            ):
                await app_b.close_session(crash_unclaimed_id, reason="close while failed")
            still_interrupted = await store_b.load(crash_unclaimed_id)
            assert still_interrupted is not None
            assert still_interrupted.status is SessionStatus.INTERRUPTED

            await _drain_stream(
                app_b.interrupt_session(
                    InterruptSessionRequest(session_id=crash_unclaimed_id, reason="retry")
                )
            )
            await app_b.close_session(crash_unclaimed_id, reason="close after retry")
            closed = await store_b.load(crash_unclaimed_id)
            assert closed is not None
            assert closed.status is SessionStatus.FAILED
            rolled = await app_b.roll_over_session(crash_unclaimed_id, seed="closed rollover")
            assert rolled.source_session_id == crash_unclaimed_id
        finally:
            await app_a.drain_background_interruptions()
            await app_b.drain_background_interruptions()
            await close_stores()

    asyncio.run(run())


def test_cascade_event_sink_reentering_parent_refuses_without_deadlocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        session_id = "sess_sink_reentrant_parent"
        sink_outcomes: dict[str, dict[str, str]] = {}
        interrupt_done = asyncio.Event()
        app_ref: list[CayuApp] = []

        class _ReenteringCascadeSink(EventSink):
            async def emit(self, event: Event) -> None:
                if event.session_id != session_id:
                    return
                if event.type is EventType.SESSION_INTERRUPTION_CASCADE_FAILED:
                    bucket = "failed_event"
                elif event.type is EventType.SESSION_INTERRUPTION_CASCADE_COMPLETED:
                    bucket = "completed_event"
                else:
                    return
                await asyncio.wait_for(interrupt_done.wait(), timeout=5.0)
                app = app_ref[0]
                recorded: dict[str, str] = {}
                try:
                    await app.snapshot_fork_source(session_id)
                except ForkRefused as exc:
                    recorded["snapshot"] = exc.reason.value
                try:
                    await _drain_stream(
                        app.resume(
                            ResumeRequest(
                                session_id=session_id,
                                messages=[Message.text("user", "reenter from sink")],
                            )
                        )
                    )
                except SessionInterruptionCascadePending:
                    recorded["resume"] = "refused"
                try:
                    await _drain_stream(
                        app.fork_session(
                            ForkSessionRequest(
                                source_session_id=session_id,
                                session_id=f"{session_id}_{bucket}_fork",
                            )
                        )
                    )
                except ForkRefused as exc:
                    recorded["fork"] = exc.reason.value
                sink_outcomes[bucket] = recorded

        app = CayuApp(
            session_store=store,
            enable_logging=False,
            event_sinks=[_ReenteringCascadeSink()],
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[UserInputTool()],
            context_policy=CheckpointCompactionContextPolicy(
                max_user_turns=1,
                compact_after_messages=100,
            ),
        )
        app_ref.append(app)

        fail_listing = False
        original_list_sessions = store.list_sessions

        async def flaky_list_sessions(query: Any = None) -> Any:
            if fail_listing and query is not None and query.parent_session_id is not None:
                raise RuntimeError("listing failed")
            return await original_list_sessions(query)

        monkeypatch.setattr(store, "list_sessions", flaky_list_sessions)
        try:
            await _prepare_two_turns_and_pause(app, session_id)
            fail_listing = True
            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            interrupt_done.set()
            assert await app.drain_background_interruptions(timeout_s=5.0) is True
            assert sink_outcomes["failed_event"] == {
                "snapshot": ForkRefusalReason.SOURCE_OPERATION_IN_PROGRESS.value,
                "resume": "refused",
                "fork": ForkRefusalReason.SOURCE_OPERATION_IN_PROGRESS.value,
            }

            fail_listing = False
            await _drain_stream(
                app.interrupt_session(
                    InterruptSessionRequest(session_id=session_id, reason="retry")
                )
            )
            assert await app.drain_background_interruptions(timeout_s=5.0) is True
            assert sink_outcomes["completed_event"] == {
                "snapshot": ForkRefusalReason.SOURCE_OPERATION_IN_PROGRESS.value,
                "resume": "refused",
                "fork": ForkRefusalReason.SOURCE_OPERATION_IN_PROGRESS.value,
            }
        finally:
            fail_listing = False
            interrupt_done.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_deadline_bounds_blocked_cascade_store_reads_in_snapshot_fork_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        app = _build_app(store, provider)
        session_id = "sess_deadline_store_read"

        try:
            await _prepare_two_turns_and_pause(app, session_id)
            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            await app.drain_background_interruptions()

            now = datetime.now(UTC)

            def write_remote_claim(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = {
                    "attempt_id": "remote-active-attempt",
                    "interrupt_payload": {"interruption_type": "operator_requested"},
                    "created_at": now.isoformat(),
                    "generation": 1,
                    "claim_id": "remote-owner-claim",
                    "claim_expires_at": (now + timedelta(seconds=20)).isoformat(),
                }
                return updated

            await store.transform_checkpoint(session_id, write_remote_claim)

            # Give the session a short stored deadline with no enclosing
            # execution_deadline_scope: snapshot_fork_source must cancel a
            # stalled load_interruption_cascade_marker read at that deadline.
            loaded = await store.load(session_id)
            assert loaded is not None
            short_stored = ExecutionDeadline.after(0.08)
            store._sessions[session_id] = loaded.model_copy(
                update={
                    "metadata": {
                        **loaded.metadata,
                        "cayu:execution_deadline": short_stored.model_dump(mode="json"),
                    }
                }
            )

            read_cancelled = asyncio.Event()

            async def stalled_marker_read(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    read_cancelled.set()
                    raise
                return None

            monkeypatch.setattr(store, "load_interruption_cascade_marker", stalled_marker_read)
            with pytest.raises(ExecutionDeadlineExceeded):
                await asyncio.wait_for(app.snapshot_fork_source(session_id), timeout=2.0)
            assert read_cancelled.is_set()

            # Even if a read completes just past the deadline and returns a
            # cleared marker (None), wait_for_pending_interruption_cascade must
            # still raise ExecutionDeadlineExceeded instead of returning "none".
            slow_deadline = ExecutionDeadline.after(0.05)

            async def late_cleared_read(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
                await asyncio.sleep(0.08)
                return None

            monkeypatch.setattr(store, "load_interruption_cascade_marker", late_cleared_read)
            with pytest.raises(ExecutionDeadlineExceeded):
                await asyncio.wait_for(
                    app._background_interruption_coordinator.wait_for_pending_interruption_cascade(
                        session_id,
                        deadline=slow_deadline,
                    ),
                    timeout=2.0,
                )

            # Stalled transform_checkpoint_with_store_time is also bounded by deadline.
            original_marker = store.load_interruption_cascade_marker
            monkeypatch.undo()
            transform_cancelled = asyncio.Event()

            async def stalled_transform(*_args: Any, **_kwargs: Any) -> None:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    transform_cancelled.set()
                    raise

            monkeypatch.setattr(store, "transform_checkpoint_with_store_time", stalled_transform)
            with pytest.raises(ExecutionDeadlineExceeded):
                await asyncio.wait_for(
                    app._background_interruption_coordinator.wait_for_pending_interruption_cascade(
                        session_id,
                        deadline=ExecutionDeadline.after(0.05),
                    ),
                    timeout=2.0,
                )
            assert transform_cancelled.is_set()
            _ = original_marker
        finally:
            await app.drain_background_interruptions()

    asyncio.run(run())


@pytest.mark.parametrize("ordering", ["finalization_first", "interrupt_first"])
def test_live_interrupt_fast_cascade_failure_is_not_retried_without_explicit_retry(
    monkeypatch: pytest.MonkeyPatch,
    ordering: str,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="block")
        app = _build_app(store, provider)
        session_id = f"sess_no_implicit_retry_{ordering}"

        list_calls = 0
        first_failure_recorded = asyncio.Event()
        release_second_scheduler = asyncio.Event()
        original_list_sessions = store.list_sessions

        async def fail_first_list_only(query: Any = None) -> Any:
            nonlocal list_calls
            if query is not None and query.parent_session_id == session_id:
                list_calls += 1
                if list_calls == 1:
                    raise RuntimeError("transient listing failure on first attempt")
            return await original_list_sessions(query)

        original_mark_failed = (
            app._background_interruption_coordinator.mark_pending_interruption_cascade_failed
        )

        async def observe_mark_failed(*args: Any, **kwargs: Any) -> bool:
            recorded = await original_mark_failed(*args, **kwargs)
            if recorded:
                first_failure_recorded.set()
            return recorded

        monkeypatch.setattr(store, "list_sessions", fail_first_list_only)
        monkeypatch.setattr(
            app._background_interruption_coordinator,
            "mark_pending_interruption_cascade_failed",
            observe_mark_failed,
        )

        if ordering == "finalization_first":
            original_wait_active = app._session_control.wait_for_active_interrupted_event

            async def delayed_wait_active(*args: Any, **kwargs: Any) -> Event | None:
                event = await original_wait_active(*args, **kwargs)
                await asyncio.wait_for(first_failure_recorded.wait(), timeout=5.0)
                await app.drain_background_interruptions(timeout_s=5.0)
                return event

            monkeypatch.setattr(
                app._session_control,
                "wait_for_active_interrupted_event",
                delayed_wait_active,
            )
        else:
            original_clear = app._session_finalization.clear_pending_session_interrupt

            async def delayed_clear(*args: Any, **kwargs: Any) -> Any:
                result = await original_clear(*args, **kwargs)
                await asyncio.wait_for(release_second_scheduler.wait(), timeout=5.0)
                return result

            monkeypatch.setattr(
                app._session_finalization,
                "clear_pending_session_interrupt",
                delayed_clear,
            )

        try:
            await _drain_stream(
                app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "turn one")],
                    )
                )
            )
            await _drain_stream(
                app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "turn two")],
                    )
                )
            )
            run_task = asyncio.create_task(
                _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "turn three")],
                        )
                    )
                )
            )
            await asyncio.wait_for(provider.third_turn_started.wait(), timeout=5.0)

            interrupt_events = await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            assert any(event.type is EventType.SESSION_INTERRUPTED for event in interrupt_events)

            if ordering == "interrupt_first":
                await asyncio.wait_for(first_failure_recorded.wait(), timeout=5.0)
                await app.drain_background_interruptions(timeout_s=5.0)
                release_second_scheduler.set()

            await asyncio.wait_for(run_task, timeout=5.0)
            await app.drain_background_interruptions(timeout_s=5.0)

            # First-attempt scheduling must NEVER silently start generation 2
            # after generation 1 failed, regardless of which site ran second.
            assert list_calls == 1
            assert await app._background_interruption_coordinator.cascade_status(session_id) == (
                "failed"
            )
            events = await store.query_events()
            assert not any(
                record.event.type is EventType.SESSION_INTERRUPTION_CASCADE_COMPLETED
                for record in events
            )
            with pytest.raises(SessionInterruptionCascadePending):
                await _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "blocked until explicit retry")],
                        )
                    )
                )

            # An explicit retry via interrupt_session runs generation 2 and unblocks resume.
            retry_events = await _drain_stream(
                app.interrupt_session(
                    InterruptSessionRequest(session_id=session_id, reason="explicit retry")
                )
            )
            assert any(
                event.type is EventType.SESSION_INTERRUPTION_CASCADE_RETRY_REQUESTED
                for event in retry_events
            )
            resumed = await _drain_stream(
                app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "continue after explicit retry")],
                    )
                )
            )
            assert list_calls == 2
            assert any(event.type is EventType.SESSION_COMPLETED for event in resumed)
            events_after_retry = await store.query_events()
            assert any(
                record.event.type is EventType.SESSION_INTERRUPTION_CASCADE_COMPLETED
                for record in events_after_retry
            )
        finally:
            release_second_scheduler.set()
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_delayed_first_claim_ack_reclaims_unstarted_generation_without_retrying_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cayu.runtime._interruption_coordinator as coordinator_module

    async def run() -> None:
        monkeypatch.setattr(coordinator_module, "_BACKGROUND_INTERRUPTION_LEASE_SECONDS", 0.08)
        monkeypatch.setattr(
            coordinator_module, "_BACKGROUND_INTERRUPTION_HEARTBEAT_RETRY_SECONDS", 0.02
        )
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        app = _build_app(store, provider)
        session_id = "sess_delayed_first_claim_parent"
        child_id = "sess_delayed_first_claim_child"
        coordinator = app._background_interruption_coordinator

        original_claim = coordinator.claim_pending_interruption_cascade
        claim_calls = 0
        delayed_ack_happened = asyncio.Event()

        async def delayed_first_claim(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
            nonlocal claim_calls
            claim_calls += 1
            if claim_calls == 1:
                # Simulate slow request + slow ack across the lease window so
                # generation 1 commits in the store, acknowledges after the
                # local lease budget expires, and may still be unexpired on the
                # first deferred re-check before expiring and being reclaimed.
                await asyncio.sleep(0.06)
            marker = await original_claim(*args, **kwargs)
            if claim_calls == 1 and marker is not None:
                await asyncio.sleep(0.04)
                delayed_ack_happened.set()
            return marker

        monkeypatch.setattr(coordinator, "claim_pending_interruption_cascade", delayed_first_claim)
        try:
            await _prepare_two_turns_and_pause(app, session_id)
            await store.create(
                RunRequest(
                    agent_name="assistant",
                    session_id=child_id,
                    parent_session_id=session_id,
                    messages=[Message.text("user", "pending child")],
                    metadata={"subagent": {"mode": "background"}},
                ),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )

            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            await asyncio.wait_for(delayed_ack_happened.wait(), timeout=5.0)

            # Wait for the deferred task to reclaim the expired unstarted
            # generation 1, interrupt the background child, and clear the marker.
            loop = asyncio.get_running_loop()
            deadline_at = loop.time() + 5.0
            while loop.time() < deadline_at:
                marker = await coordinator.load_pending_interruption_cascade(session_id)
                if marker is None:
                    break
                await asyncio.sleep(0.01)
            assert await coordinator.load_pending_interruption_cascade(session_id) is None
            assert claim_calls >= 2
            child = await store.load(child_id)
            assert child is not None
            assert child.status is SessionStatus.INTERRUPTED

            resumed = await asyncio.wait_for(
                _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "after delayed claim recovery")],
                        )
                    )
                ),
                timeout=5.0,
            )
            assert any(event.type is EventType.SESSION_COMPLETED for event in resumed)

            # Verify a recorded failure is STILL never claimed when
            # allow_failed_retry=False, even with a matching reclaim tuple,
            # and a newer generation is never claimed by a stale reclaim tuple.
            failed_session_id = "sess_delayed_claim_never_retries_failure"
            await store.create(
                RunRequest(
                    agent_name="assistant",
                    session_id=failed_session_id,
                    messages=[Message.text("user", "failed cascade parent")],
                ),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            await store.update_status(failed_session_id, SessionStatus.INTERRUPTED)

            now = datetime.now(UTC)
            failed_claim_tuple = ("failed-attempt", 1, "expired-claim")

            def write_failed_marker(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = {
                    "attempt_id": failed_claim_tuple[0],
                    "interrupt_payload": {"interruption_type": "operator_requested"},
                    "created_at": (now - timedelta(seconds=5)).isoformat(),
                    "generation": failed_claim_tuple[1],
                    "failure_recorded": True,
                    "claim_id": failed_claim_tuple[2],
                    "claim_expires_at": (now - timedelta(seconds=1)).isoformat(),
                }
                return updated

            await store.transform_checkpoint(failed_session_id, write_failed_marker)
            reclaimed = await original_claim(
                failed_session_id,
                {"interruption_type": "operator_requested"},
                create_if_missing=False,
                allow_failed_retry=False,
                reclaim_unstarted_claim=failed_claim_tuple,
            )
            assert reclaimed is None

            def write_newer_generation_marker(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = {
                    "attempt_id": failed_claim_tuple[0],
                    "interrupt_payload": {"interruption_type": "operator_requested"},
                    "created_at": (now - timedelta(seconds=5)).isoformat(),
                    "generation": 2,
                    "failure_recorded": False,
                    "claim_id": "newer-claim",
                    "claim_expires_at": (now - timedelta(seconds=1)).isoformat(),
                }
                return updated

            await store.transform_checkpoint(failed_session_id, write_newer_generation_marker)
            reclaimed_newer = await original_claim(
                failed_session_id,
                {"interruption_type": "operator_requested"},
                create_if_missing=False,
                allow_failed_retry=False,
                reclaim_unstarted_claim=failed_claim_tuple,
            )
            assert reclaimed_newer is None
        finally:
            await app.drain_background_interruptions()

    asyncio.run(run())


def test_store_timeout_error_propagates_without_turning_into_deadline_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _ThreeTurnPauseProvider(mode="user_input")
        app = _build_app(store, provider)
        session_id = "sess_store_timeout_propagates"
        coordinator = app._background_interruption_coordinator

        try:
            await _prepare_two_turns_and_pause(app, session_id)
            await _drain_stream(
                app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="stop"))
            )
            await app.drain_background_interruptions()

            now = datetime.now(UTC)

            def write_remote_claim(
                _session: Any,
                checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                updated = dict(checkpoint or {})
                updated["pending_interruption_cascade"] = {
                    "attempt_id": "remote-timeout-attempt",
                    "interrupt_payload": {"interruption_type": "operator_requested"},
                    "created_at": now.isoformat(),
                    "generation": 1,
                    "claim_id": "remote-owner",
                    "claim_expires_at": (now + timedelta(seconds=20)).isoformat(),
                }
                return updated

            await store.transform_checkpoint(session_id, write_remote_claim)

            async def failing_marker_read(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
                raise TimeoutError("transient store marker read timeout")

            monkeypatch.setattr(store, "load_interruption_cascade_marker", failing_marker_read)

            for deadline in (None, ExecutionDeadline(), ExecutionDeadline.after(60.0)):
                with pytest.raises(
                    TimeoutError, match="transient store marker read timeout"
                ) as exc:
                    await coordinator.wait_for_pending_interruption_cascade(
                        session_id,
                        deadline=deadline,
                    )
                assert not isinstance(exc.value, ExecutionDeadlineExceeded)

            with pytest.raises(TimeoutError, match="transient store marker read timeout") as exc:
                await _drain_stream(
                    app.resume(
                        ResumeRequest(
                            session_id=session_id,
                            messages=[Message.text("user", "resume during store timeout")],
                        )
                    )
                )
            assert not isinstance(exc.value, ExecutionDeadlineExceeded)

            # Also verify TimeoutError from transform_checkpoint_with_store_time propagates.
            monkeypatch.undo()

            async def failing_transform(*_args: Any, **_kwargs: Any) -> None:
                raise TimeoutError("transient store lock timeout")

            monkeypatch.setattr(store, "transform_checkpoint_with_store_time", failing_transform)

            for deadline in (None, ExecutionDeadline(), ExecutionDeadline.after(60.0)):
                with pytest.raises(TimeoutError, match="transient store lock timeout") as exc:
                    await coordinator.wait_for_pending_interruption_cascade(
                        session_id,
                        deadline=deadline,
                    )
                assert not isinstance(exc.value, ExecutionDeadlineExceeded)
        finally:
            await app.drain_background_interruptions()

    asyncio.run(run())
