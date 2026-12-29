"""Cost guards and streaming approval handoff tests for orphaned-session recovery."""

from __future__ import annotations

import asyncio
import contextlib
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import cayu._validation as validation
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.orphaned_sessions import run_orphaned_session_reconciliation
from cayu.sessions import IncompleteSessionRecoveryRequest, PendingActionQuery
from cayu.sessions.execution import _ExecutionOwner
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import ToolContext, ToolEffect


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=name,
        behavior_version="1",
        implementation_version="1",
    )


class _PayTool(Tool):
    spec = ToolSpec(
        name="pay",
        effect=ToolEffect.IDEMPOTENT,
        max_terminal_payload_bytes=4096,
        input_schema={
            "type": "object",
            "properties": {"amount": {"type": "integer"}},
            "required": ["amount"],
        },
        execution_profile_identity=_identity("pay"),
    )

    def __init__(self, on_run: Any = None) -> None:
        self._on_run = on_run
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        self.calls.append((ctx.session_id, dict(args)))
        if self._on_run is not None:
            await self._on_run(ctx.session_id, dict(args))
        return ToolResult(content=f"paid {args['amount']}")


class _ApprovalProvider(ScriptedModelProvider):
    execution_profile_identity = _identity("scripted")

    def __init__(self) -> None:
        super().__init__([])

    async def stream(self, request: Any) -> Any:
        has_tool_result = any(message.role == "tool" for message in request.messages)
        if not has_tool_result:
            yield ModelStreamEvent.tool_call(id="call-1", name="pay", arguments={"amount": 1})
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
        else:
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _ProcessDied(Exception):
    pass


def _make_app(store: Any, *, clock: Any = None, tool: _PayTool | None = None) -> CayuApp:
    kwargs: dict[str, Any] = {"session_store": store, "enable_logging": False}
    if clock is not None:
        kwargs["clock"] = clock
    app = CayuApp(**kwargs)
    app.register_provider(_ApprovalProvider(), default=True)
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model"),
        tools=[tool if tool is not None else _PayTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )
    return app


def _open_store(backend: str, request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return SQLiteSessionStore(tmp_path / "sessions.sqlite")
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    return PostgresSessionStore(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
    )


async def _crash_decided_approval_sqlite(
    db_path: Path, session_id: str, *, decided_at: datetime | None = None
) -> None:
    clock = (lambda: decided_at) if decided_at is not None else (lambda: datetime.now(UTC))
    store = SQLiteSessionStore(db_path)
    app = _make_app(store, clock=clock)
    async for _ in app.run(
        RunRequest(
            session_id=session_id,
            agent_name="worker",
            messages=[Message.text("user", "pay")],
        )
    ):
        pass
    page = await store.query_pending_actions(PendingActionQuery(session_id=session_id))
    assert len(page.actions) == 1
    action = page.actions[0]
    assert action.approval_id is not None
    assert action.round_id is not None
    assert action.tool_call_id is not None
    req = ToolApprovalRequest(
        session_id=session_id,
        approval_id=action.approval_id,
        tool_round_id=action.round_id,
        tool_call_id=action.tool_call_id,
        decision=ToolApprovalDecision.APPROVE,
    )
    orig_append = store.append_event

    async def cut_append(sid: str, event: Any, *args: Any, **kwargs: Any) -> Any:
        result = await orig_append(sid, event, *args, **kwargs)
        if sid == session_id and event.type is EventType.SESSION_RESUMED:
            await store.close()
            raise _ProcessDied()
        return result

    store.append_event = cut_append  # type: ignore[method-assign]
    with contextlib.suppress(Exception):
        async for _ in app.resolve_tool_approval(req):
            pass


async def _crash_decided_approval_on_store(
    backend: str,
    store_factory: Any,
    session_id: str,
    *,
    expire: bool = True,
    decided_at: datetime | None = None,
) -> None:
    """Create a session that crashed mid-approval right after SESSION_RESUMED."""

    if backend == "sqlite":
        db_path = store_factory()
        await _crash_decided_approval_sqlite(db_path, session_id, decided_at=decided_at)
        if expire:
            store = SQLiteSessionStore(db_path)
            await _expire_owners(store, backend, [session_id])
            await store.close()
        return

    store = store_factory()
    clock = (lambda: decided_at) if decided_at is not None else (lambda: datetime.now(UTC))
    app = _make_app(store, clock=clock)
    async for _ in app.run(
        RunRequest(
            session_id=session_id,
            agent_name="worker",
            messages=[Message.text("user", "pay")],
        )
    ):
        pass
    page = await store.query_pending_actions(PendingActionQuery(session_id=session_id))
    action = page.actions[0]
    assert action.approval_id is not None
    assert action.round_id is not None
    assert action.tool_call_id is not None
    req = ToolApprovalRequest(
        session_id=session_id,
        approval_id=action.approval_id,
        tool_round_id=action.round_id,
        tool_call_id=action.tool_call_id,
        decision=ToolApprovalDecision.APPROVE,
    )
    if backend == "postgres":
        orig_append = store.append_event

        async def cut_pg_append(sid: str, event: Any, *args: Any, **kwargs: Any) -> Any:
            result = await orig_append(sid, event, *args, **kwargs)
            if sid == session_id and event.type is EventType.SESSION_RESUMED:
                await store.close()
                raise _ProcessDied()
            return result

        store.append_event = cut_pg_append  # type: ignore[method-assign]
        with contextlib.suppress(Exception):
            async for _ in app.resolve_tool_approval(req):
                pass
        if expire:
            fresh = store_factory()
            await _expire_owners(fresh, backend, [session_id])
            await fresh.close()
        return

    # Memory backend: snapshot all mutable store containers right after SESSION_RESUMED so
    # cleanup in the dying app cannot erase the in-flight state.
    from copy import deepcopy

    snapshot: dict[str, Any] = {}
    orig_append = store.append_event

    async def snap_append(sid: str, event: Any, *args: Any, **kwargs: Any) -> Any:
        result = await orig_append(sid, event, *args, **kwargs)
        if sid == session_id and event.type is EventType.SESSION_RESUMED:
            for attr, value in store.__dict__.items():
                if isinstance(value, (dict, list, set)):
                    snapshot[attr] = deepcopy(value)
            raise _ProcessDied()
        return result

    store.append_event = snap_append  # type: ignore[method-assign]
    with contextlib.suppress(Exception):
        async for _ in app.resolve_tool_approval(req):
            pass
    store.append_event = orig_append  # type: ignore[method-assign]
    await app.aclose()
    assert snapshot, "Expected SESSION_RESUMED before crash"
    for attr, value in snapshot.items():
        setattr(store, attr, value)
    if expire:
        await _expire_owners(store, backend, [session_id])


async def _expire_owners(store: Any, backend: str, session_ids: list[str]) -> None:
    past = datetime.now(UTC) - timedelta(hours=2)
    if backend == "sqlite":

        def update_sqlite(connection: Any) -> None:
            for sid in session_ids:
                rows = connection.execute(
                    "SELECT owner_json FROM cayu_session_execution_owners WHERE session_id = ?",
                    (sid,),
                ).fetchall()
                for (stored,) in rows:
                    owner = _ExecutionOwner.model_validate_json(stored).model_copy(
                        update={
                            "owner_id": "lost-worker",
                            "process_identity": None,
                            "released": False,
                            "lease_expires_at": past,
                        }
                    )
                    connection.execute(
                        "UPDATE cayu_session_execution_owners SET owner_json = ? WHERE session_id = ?",
                        (owner.model_dump_json(), sid),
                    )
                connection.execute(
                    "UPDATE cayu_sessions SET updated_at = ? WHERE id = ?",
                    (past.isoformat(), sid),
                )
            connection.commit()

        await store._run_write(update_sqlite)
    elif backend == "postgres":
        async with store._ready_connection() as connection, connection.cursor() as cur:
            for sid in session_ids:
                await cur.execute(
                    "SELECT owner_json FROM cayu_session_execution_owners WHERE session_id = %s",
                    (sid,),
                )
                for (stored,) in await cur.fetchall():
                    if isinstance(stored, dict):
                        owner_model = _ExecutionOwner.model_validate(stored)
                    else:
                        raw = stored if isinstance(stored, str) else stored.decode("utf-8")
                        owner_model = _ExecutionOwner.model_validate_json(raw)
                    owner = owner_model.model_copy(
                        update={
                            "owner_id": "lost-worker",
                            "process_identity": None,
                            "released": False,
                            "lease_expires_at": past,
                        }
                    )
                    await cur.execute(
                        "UPDATE cayu_session_execution_owners SET owner_json = %s WHERE session_id = %s",
                        (owner.model_dump_json(), sid),
                    )
                await cur.execute(
                    "UPDATE cayu_sessions SET updated_at = %s WHERE id = %s",
                    (past, sid),
                )
            await connection.commit()
    else:
        for sid in session_ids:
            owner = store._execution_owners.get(sid)
            if owner is not None:
                store._execution_owners[sid] = owner.model_copy(
                    update={
                        "owner_id": "lost-worker",
                        "process_identity": None,
                        "released": False,
                        "lease_expires_at": past,
                    }
                )
            session = store._sessions[sid]
            store._sessions[sid] = session.model_copy(update={"updated_at": past})


def test_sqlite_recovery_bounds_full_checkpoint_loads_and_reads(tmp_path: Path) -> None:
    """Recovering a crashed decided-approval session stays within tight read and walk bounds."""

    async def scenario() -> None:
        db_path = tmp_path / "recovery.sqlite"
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-0")
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-1")

        store = SQLiteSessionStore(db_path)
        app = _make_app(store, clock=lambda: datetime.now(UTC))
        counts: Counter[str] = Counter()

        import inspect

        orig_rr = store._run_read

        async def counting_read(fn: Any) -> Any:
            counts["sqlite_read"] += 1
            for frame in inspect.stack()[1:12]:
                if frame.filename.endswith("sqlite.py"):
                    if frame.function in {
                        "load_checkpoint",
                        "load_checkpoint_fields",
                        "load",
                        "query_events",
                    }:
                        counts[frame.function] += 1
                    break
            return await orig_rr(fn)

        store._run_read = counting_read  # type: ignore[method-assign]
        orig_walk = validation._walk_bounded_durable_json

        def counting_walk(*args: Any, **kwargs: Any) -> Any:
            counts["walk_json"] += 1
            return orig_walk(*args, **kwargs)

        validation._walk_bounded_durable_json = counting_walk  # type: ignore[assignment]
        try:
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        finally:
            validation._walk_bounded_durable_json = orig_walk  # type: ignore[assignment]
            await app.aclose()
            await store.close()

        assert len(results) == 2
        assert len(app._session_abandonment.decided_approvals) == 2
        # Two sessions: full load_checkpoint stays <= 20 (<= 10/session, down from 27/session).
        assert counts["load_checkpoint"] <= 20, dict(counts)
        # Narrow field reads replace full ledger joins.
        assert counts["load_checkpoint_fields"] >= 22, dict(counts)
        # Total SQLite reads for 2 sessions stay well below baseline (193 -> <= 172).
        assert counts["sqlite_read"] <= 172, dict(counts)
        # Query events drop below baseline (44 -> <= 36).
        assert counts["query_events"] <= 36, dict(counts)
        # Bounded JSON walks stay below baseline (2276 -> <= 2250).
        assert counts["walk_json"] <= 2250, dict(counts)

    asyncio.run(scenario())


def test_reconcile_streams_recovered_decided_approval_before_later_sessions_finish(
    tmp_path: Path,
) -> None:
    """First recovered session's decided approval begins finishing before the second session recovers."""

    async def scenario() -> None:
        db_path = tmp_path / "stream.sqlite"
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-0")
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-1")

        s0_started = asyncio.Event()
        release_s1 = asyncio.Event()
        s1_entered = asyncio.Event()

        async def on_pay(session_id: str, _args: dict[str, Any]) -> None:
            if session_id == "s-0":
                s0_started.set()

        store = SQLiteSessionStore(db_path)
        tool = _PayTool(on_run=on_pay)
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)

        orig_recover = app._session_recovery.recover_incomplete_session

        async def slow_second_session(request: Any, **kwargs: Any) -> Any:
            if request.session_id == "s-1":
                s1_entered.set()
                await release_s1.wait()
            return await orig_recover(request, **kwargs)

        app._session_recovery.recover_incomplete_session = slow_second_session  # type: ignore[method-assign]

        stop = asyncio.Event()
        loop_task = asyncio.create_task(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=60.0, inactive_for_seconds=0
            )
        )
        try:
            await asyncio.wait_for(s1_entered.wait(), timeout=15.0)
            # s-0 must start executing its approved tool WHILE s-1 is still blocked in recovery!
            await asyncio.wait_for(s0_started.wait(), timeout=8.0)
            release_s1.set()
            stop.set()
            await asyncio.wait_for(loop_task, timeout=30.0)
        finally:
            release_s1.set()
            stop.set()
            if not loop_task.done():
                loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await loop_task
            await app.aclose()
            await store.close()

        assert sorted(sid for sid, _ in tool.calls) == ["s-0", "s-1"]

    asyncio.run(scenario())


def test_pass_two_delivers_newly_recovered_approval_without_waiting_another_interval(
    tmp_path: Path,
) -> None:
    """After pass 1, a newly crashed approval recovered on pass 2 finishes in that same pass."""

    async def scenario() -> None:
        db_path = tmp_path / "pass2.sqlite"
        store = SQLiteSessionStore(db_path)
        paid = asyncio.Event()

        async def on_pay(session_id: str, _args: dict[str, Any]) -> None:
            if session_id == "late-crash":
                paid.set()

        tool = _PayTool(on_run=on_pay)
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)

        pass_count = 0
        pass1_done = asyncio.Event()
        allow_pass2 = asyncio.Event()
        pass3_gate = asyncio.Event()
        orig_reconcile = app.reconcile_orphaned_sessions

        async def gated_reconcile(*, inactive_for_seconds: int = 3600) -> Any:
            nonlocal pass_count
            if pass_count == 1:
                await allow_pass2.wait()
            elif pass_count >= 2:
                await pass3_gate.wait()
                return ()
            pass_count += 1
            result = await orig_reconcile(inactive_for_seconds=inactive_for_seconds)
            if pass_count == 1:
                pass1_done.set()
            return result

        app.reconcile_orphaned_sessions = gated_reconcile  # type: ignore[method-assign]
        stop = asyncio.Event()
        loop_task = asyncio.create_task(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=0.05, inactive_for_seconds=3600
            )
        )
        try:
            await asyncio.wait_for(pass1_done.wait(), timeout=15.0)
            await _crash_decided_approval_on_store("sqlite", lambda: db_path, "late-crash")
            allow_pass2.set()
            await asyncio.wait_for(paid.wait(), timeout=8.0)
            assert pass_count == 2, f"Expected pass 2 delivery, took {pass_count} passes"
            stop.set()
            pass3_gate.set()
            await asyncio.wait_for(loop_task, timeout=15.0)
        finally:
            allow_pass2.set()
            pass3_gate.set()
            stop.set()
            if not loop_task.done():
                loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await loop_task
            await app.aclose()
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_startup_read_only_launches_interrupted_approvals_and_never_races_running(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """Startup read starts already-INTERRUPTED approvals without racing still-RUNNING ones."""

    async def scenario() -> None:
        mem_store = InMemorySessionStore() if backend == "memory" else None
        db_path = tmp_path / "sessions.sqlite"
        pg_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

        def store_factory() -> Any:
            if backend == "memory":
                return mem_store
            if backend == "sqlite":
                return db_path
            from cayu.storage import PostgresSessionStore
            from cayu.storage.migrations import SchemaMode

            return PostgresSessionStore(pg_dsn, schema_mode=SchemaMode.CREATE)

        # Create s-ready (already recovered to INTERRUPTED) and s-running (still RUNNING crashed).
        await _crash_decided_approval_on_store(backend, store_factory, "s-ready")
        await _crash_decided_approval_on_store(backend, store_factory, "s-running")

        prep_store = _open_store(backend, request, tmp_path) if backend != "memory" else mem_store
        prep_app = _make_app(prep_store, clock=lambda: datetime.now(UTC))
        await prep_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="s-ready", inactive_for_seconds=0)
        )
        await prep_app.aclose()
        if backend != "memory":
            await prep_store.close()

        ready_started = asyncio.Event()
        running_started = asyncio.Event()
        allow_reconcile = asyncio.Event()
        reconcile_entered = asyncio.Event()

        async def on_pay(session_id: str, _args: dict[str, Any]) -> None:
            if session_id == "s-ready":
                ready_started.set()
            elif session_id == "s-running":
                running_started.set()

        store = _open_store(backend, request, tmp_path) if backend != "memory" else mem_store
        tool = _PayTool(on_run=on_pay)
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)

        orig_reconcile = app.reconcile_orphaned_sessions
        finish_attempts: list[str] = []
        orig_finish = app._finish_stored_approval

        def track_finish(session_id: str, approval_id: str) -> Any:
            finish_attempts.append(session_id)
            return orig_finish(session_id, approval_id)

        app._finish_stored_approval = track_finish  # type: ignore[method-assign]

        async def held_reconcile(*, inactive_for_seconds: int = 3600) -> Any:
            reconcile_entered.set()
            await allow_reconcile.wait()
            return await orig_reconcile(inactive_for_seconds=inactive_for_seconds)

        app.reconcile_orphaned_sessions = held_reconcile  # type: ignore[method-assign]

        stop = asyncio.Event()
        loop_task = asyncio.create_task(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=60.0, inactive_for_seconds=0
            )
        )
        try:
            # While reconcile_orphaned_sessions is still blocked, s-ready MUST finish immediately,
            # and s-running MUST NOT have been attempted yet (no race with recovery!).
            await asyncio.wait_for(reconcile_entered.wait(), timeout=15.0)
            await asyncio.wait_for(ready_started.wait(), timeout=8.0)
            assert "s-running" not in finish_attempts
            # Now let reconcile_orphaned_sessions recover s-running; it streams to finisher at once.
            allow_reconcile.set()
            await asyncio.wait_for(running_started.wait(), timeout=15.0)
            stop.set()
            await asyncio.wait_for(loop_task, timeout=30.0)
        finally:
            allow_reconcile.set()
            stop.set()
            if not loop_task.done():
                loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await loop_task
            await app.aclose()
            if backend != "memory":
                await store.close()

        assert sorted(sid for sid, _ in tool.calls) == ["s-ready", "s-running"]
        assert finish_attempts.count("s-ready") == 1
        assert finish_attempts.count("s-running") == 1

    asyncio.run(scenario())


def test_bounded_access_falls_back_from_load_checkpoint_fields_during_recovery(
    tmp_path: Path,
) -> None:
    """When scoped access bounds apply, narrow checkpoint reads fall back to load_checkpoint."""

    async def scenario() -> None:
        from cayu.sessions import _page_reads as page_reads
        from cayu.sessions._access_rules import _query_bounds
        from cayu.sessions.checkpoints import ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY

        db_path = tmp_path / "bounded.sqlite"
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-0")
        store = SQLiteSessionStore(db_path)

        async def refuse_fields(_session_ids: Any, _keys: Any) -> Any:
            raise NotImplementedError("bounded surface forbids batch field reads")

        store.load_checkpoint_fields = refuse_fields  # type: ignore[method-assign]

        token = _query_bounds.set(object())  # type: ignore[arg-type]
        try:
            fields = await page_reads.load_checkpoint_fields_or_full(
                store, "s-0", (ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,)
            )
            assert fields is not None
            assert ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY in fields
        finally:
            _query_bounds.reset(token)
            await store.close()

    asyncio.run(scenario())


def test_reconcile_orphaned_invokes_on_decided_approval_callback_immediately(
    tmp_path: Path,
) -> None:
    """Direct on_decided_approval callback fires per session before the next session recovers."""

    async def scenario() -> None:
        db_path = tmp_path / "cb.sqlite"
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-0")
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-1")

        store = SQLiteSessionStore(db_path)
        app = _make_app(store, clock=lambda: datetime.now(UTC))
        events: list[str] = []

        orig_recover = app._session_recovery.recover_incomplete_session

        async def record_recover(request: Any, **kwargs: Any) -> Any:
            events.append(f"recover:{request.session_id}")
            return await orig_recover(request, **kwargs)

        app._session_recovery.recover_incomplete_session = record_recover  # type: ignore[method-assign]

        results = await app._session_abandonment.reconcile_orphaned(
            inactive_for_seconds=0,
            on_decided_approval=lambda decided: events.append(f"decided:{decided.session_id}"),
        )
        await app.aclose()
        await store.close()

        assert len(results) == 2
        assert events == [
            "recover:s-0",
            "decided:s-0",
            "recover:s-1",
            "decided:s-1",
        ]

    asyncio.run(scenario())


def test_load_checkpoint_fields_or_full_falls_back_on_not_implemented_error(
    tmp_path: Path,
) -> None:
    """Custom stores raising NotImplementedError from load_checkpoint_fields fall back safely."""

    async def scenario() -> None:
        from cayu.sessions import _page_reads as page_reads
        from cayu.sessions.checkpoints import ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY

        db_path = tmp_path / "fallback.sqlite"
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-0")
        store = SQLiteSessionStore(db_path)

        async def refuse_fields(_session_ids: Any, _keys: Any) -> Any:
            raise NotImplementedError("store does not support narrow field reads")

        store.load_checkpoint_fields = refuse_fields  # type: ignore[method-assign]
        try:
            fields = await page_reads.load_checkpoint_fields_or_full(
                store, "s-0", (ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,)
            )
            assert fields is not None
            assert ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY in fields
        finally:
            await store.close()

    asyncio.run(scenario())


def test_reconcile_model_completion_boundary_reloads_checkpoint_after_active_stage_abandoned(
    tmp_path: Path,
) -> None:
    """Clearing an active stage invalidates initial_checkpoint so fresh checkpoint state is read."""

    async def scenario() -> None:
        db_path = tmp_path / "boundary.sqlite"
        store1 = SQLiteSessionStore(db_path)
        app1 = _make_app(store1, clock=lambda: datetime.now(UTC))
        orig_prepare = store1.prepare_model_completion_stage

        async def cut_after_prepare(*args: Any, **kwargs: Any) -> Any:
            await orig_prepare(*args, **kwargs)
            await store1.close()
            raise _ProcessDied()

        store1.prepare_model_completion_stage = cut_after_prepare  # type: ignore[method-assign]
        with contextlib.suppress(Exception):
            async for _ in app1.run(
                RunRequest(
                    session_id="s-stage",
                    agent_name="worker",
                    messages=[Message.text("user", "pay")],
                )
            ):
                pass

        store = SQLiteSessionStore(db_path)
        app = _make_app(store, clock=lambda: datetime.now(UTC))
        session = await store.load("s-stage")
        assert session is not None
        assert await store.load_active_model_completion_stage("s-stage") is not None

        stale_checkpoint = {"checkpoint_schema_version": 12, "stale_marker": True}
        boundary = await app._model_completion_recovery.reconcile_model_completion_boundary(
            session,
            initial_checkpoint=stale_checkpoint,
            initial_checkpoint_loaded=True,
        )
        await app.aclose()
        await store.close()

        assert boundary.state == "prepared_abandoned"
        assert boundary.checkpoint_loaded is True
        assert boundary.checkpoint is not None
        assert "stale_marker" not in boundary.checkpoint

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_startup_read_skips_interrupted_decided_approval_with_pending_session_interrupt(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """Startup read_store(only_interrupted=True) does not launch unfinished interrupted repairs."""

    async def scenario() -> None:
        from cayu.runtime._interruption_coordinator import (
            _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
        )
        from cayu.runtime._stored_approval_finisher import StoredApprovalFinisher

        mem_store = InMemorySessionStore() if backend == "memory" else None
        db_path = tmp_path / "pending_interrupt.sqlite"
        pg_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

        def store_factory() -> Any:
            if backend == "memory":
                return mem_store
            if backend == "sqlite":
                return db_path
            from cayu.storage import PostgresSessionStore
            from cayu.storage.migrations import SchemaMode

            return PostgresSessionStore(pg_dsn, schema_mode=SchemaMode.CREATE)

        await _crash_decided_approval_on_store(backend, store_factory, "s-repair")
        store = (
            mem_store
            if backend == "memory"
            else SQLiteSessionStore(db_path)
            if backend == "sqlite"
            else store_factory()
        )
        app = _make_app(store, clock=lambda: datetime.now(UTC))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="s-repair", inactive_for_seconds=0)
        )
        # Re-insert a pending_session_interrupt marker simulating a crash before repair finished.
        marker = {
            "reason": "orphaned_session_reconciled",
            "metadata": {},
            "interruption_type": "tool_approval_required",
            "recovered": True,
            "interruption_request_id": "req-unfinished-1",
        }
        await store.transform_checkpoint(
            "s-repair",
            lambda _s, cp: {**(cp or {}), _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY: marker},
        )

        finisher = StoredApprovalFinisher(app)
        offered: list[str] = []
        orig_offer = finisher.offer

        def capture_offer(found: Any) -> None:
            items = list(found)
            offered.extend(item.session_id for item in items)
            orig_offer(items)

        finisher.offer = capture_offer  # type: ignore[method-assign]
        await finisher.read_store(only_interrupted=True)
        await finisher.settle()

        # Must NOT have been offered while pending_session_interrupt is still present!
        assert offered == []
        # Full list_decided_approvals still reports it with has_pending_interrupt=True,
        # and automatic StoredApproval.require_finishable defers it with SessionExecutionInProgress.
        listed = await store.list_decided_approvals()
        assert len(listed) == 1
        assert listed[0].session_id == "s-repair"
        assert listed[0].has_pending_interrupt is True

        # Offering directly (as a custom store without has_pending_interrupt might) must defer
        # via SessionExecutionInProgress and discard from _tried rather than permanently refusing.
        finisher.offer(listed)
        await finisher.settle()
        key = (listed[0].session_id, listed[0].run_epoch, listed[0].approval_id)
        assert key not in finisher._tried

        await app.aclose()
        if backend == "postgres":
            async with store._ready_connection() as connection, connection.cursor() as cur:
                await cur.execute("DELETE FROM cayu_sessions WHERE id = %s", ("s-repair",))
                await connection.commit()
        if backend != "memory":
            await store.close()

    asyncio.run(scenario())


def test_callback_error_and_malformed_intent_never_abort_reconcile_sweep(
    tmp_path: Path,
) -> None:
    """An exception in on_decided_approval or malformed intent must not abort remaining sessions."""

    async def scenario() -> None:
        from cayu.sessions._pending_approval_reader import APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY

        db_path = tmp_path / "isolate.sqlite"
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-0")
        await _crash_decided_approval_on_store("sqlite", lambda: db_path, "s-1")

        store = SQLiteSessionStore(db_path)
        app = _make_app(store, clock=lambda: datetime.now(UTC))

        def explode(_decided: Any) -> None:
            raise RuntimeError("callback boom")

        results = await app._session_abandonment.reconcile_orphaned(
            inactive_for_seconds=0,
            on_decided_approval=explode,
        )
        assert [result.session_id for result in results] == ["s-0", "s-1"]
        assert len(app._session_abandonment.decided_approvals) == 2

        # Also verify a malformed intent missing approval_id after recovery does not abort the sweep.
        orig_load = app._session_abandonment._session_store.load_checkpoint_fields

        async def malformed_intent(session_ids: Any, keys: Any) -> dict[str, dict[str, Any]]:
            result = await orig_load(session_ids, keys)
            if "s-0" in result and APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY in result["s-0"]:
                result = {
                    **result,
                    "s-0": {
                        **result["s-0"],
                        APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY: {"decision": "approve"},
                    },
                }
            return result

        app._session_abandonment._session_store.load_checkpoint_fields = malformed_intent  # type: ignore[method-assign]
        await app._session_abandonment._offer_recovered_decided_approval(
            await store.load("s-0"),  # type: ignore[arg-type]
            results[0],
            explode,
        )
        await app.aclose()
        await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_streaming_preserves_oldest_first_order_across_running_and_interrupted(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """Older RUNNING decision starts before newer INTERRUPTED one and before unrelated crashes."""

    async def scenario() -> None:
        from copy import deepcopy

        mem_store = InMemorySessionStore() if backend == "memory" else None
        db_path = tmp_path / "oldest_first.sqlite"
        pg_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

        def store_factory() -> Any:
            if backend == "memory":
                return mem_store
            if backend == "sqlite":
                return db_path
            from cayu.storage import PostgresSessionStore
            from cayu.storage.migrations import SchemaMode

            return PostgresSessionStore(pg_dsn, schema_mode=SchemaMode.CREATE)

        # Create an unrelated crashed RUNNING session first (earliest created_at, no decision).
        setup_store = (
            mem_store
            if backend == "memory"
            else SQLiteSessionStore(db_path)
            if backend == "sqlite"
            else store_factory()
        )
        setup_app = _make_app(setup_store, clock=lambda: datetime.now(UTC))
        orig_prepare = setup_store.prepare_model_completion_stage
        mem_snap: dict[str, Any] = {}

        async def cut_unrelated(*args: Any, **kwargs: Any) -> Any:
            await orig_prepare(*args, **kwargs)
            if backend == "memory":
                for attr, val in setup_store.__dict__.items():
                    if isinstance(val, (dict, list, set)):
                        mem_snap[attr] = deepcopy(val)
            else:
                await setup_store.close()
            raise _ProcessDied()

        setup_store.prepare_model_completion_stage = cut_unrelated  # type: ignore[method-assign]
        with contextlib.suppress(Exception):
            async for _ in setup_app.run(
                RunRequest(
                    session_id="s-unrelated",
                    agent_name="worker",
                    messages=[Message.text("user", "pay")],
                )
            ):
                pass
        if backend == "memory":
            setup_store.prepare_model_completion_stage = orig_prepare  # type: ignore[method-assign]
            await setup_app.aclose()
            for attr, val in mem_snap.items():
                setattr(setup_store, attr, val)
            await _expire_owners(setup_store, backend, ["s-unrelated"])
        else:
            exp_store = SQLiteSessionStore(db_path) if backend == "sqlite" else store_factory()
            await _expire_owners(exp_store, backend, ["s-unrelated"])
            await exp_store.close()

        # s-older has an OLDER decision and is still RUNNING; s-newer is NEWER and INTERRUPTED.
        base_time = datetime.now(UTC)
        await _crash_decided_approval_on_store(
            backend, store_factory, "s-older", decided_at=base_time - timedelta(minutes=10)
        )
        await _crash_decided_approval_on_store(
            backend, store_factory, "s-newer", decided_at=base_time - timedelta(minutes=5)
        )

        prep_store = (
            mem_store
            if backend == "memory"
            else SQLiteSessionStore(db_path)
            if backend == "sqlite"
            else store_factory()
        )
        prep_app = _make_app(prep_store, clock=lambda: datetime.now(UTC))
        await prep_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="s-newer", inactive_for_seconds=0)
        )
        await prep_app.aclose()
        if backend != "memory":
            await prep_store.close()

        start_order: list[str] = []
        both_started = asyncio.Event()
        unrelated_entered = asyncio.Event()
        release_unrelated = asyncio.Event()

        async def on_pay(session_id: str, _args: dict[str, Any]) -> None:
            if session_id in {"s-older", "s-newer"} and session_id not in start_order:
                start_order.append(session_id)
                if len(start_order) == 2:
                    both_started.set()

        store = (
            mem_store
            if backend == "memory"
            else SQLiteSessionStore(db_path)
            if backend == "sqlite"
            else store_factory()
        )
        tool = _PayTool(on_run=on_pay)
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)

        finish_order: list[str] = []
        orig_finish = app._finish_stored_approval

        def record_finish(session_id: str, approval_id: str) -> Any:
            finish_order.append(session_id)
            return orig_finish(session_id, approval_id)

        app._finish_stored_approval = record_finish  # type: ignore[method-assign]

        orig_recover = app._session_recovery.recover_incomplete_session

        async def hold_unrelated(req: Any, **kwargs: Any) -> Any:
            if req.session_id == "s-unrelated":
                unrelated_entered.set()
                await release_unrelated.wait()
            return await orig_recover(req, **kwargs)

        app._session_recovery.recover_incomplete_session = hold_unrelated  # type: ignore[method-assign]

        stop = asyncio.Event()
        loop_task = asyncio.create_task(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=60.0, inactive_for_seconds=0
            )
        )
        try:
            # Both s-older and s-newer start in oldest-first order BEFORE s-unrelated finishes!
            await asyncio.wait_for(unrelated_entered.wait(), timeout=15.0)
            await asyncio.wait_for(both_started.wait(), timeout=15.0)
            seen = [sid for sid in finish_order if sid in {"s-older", "s-newer"}]
            assert seen == ["s-older", "s-newer"], finish_order
            release_unrelated.set()
            stop.set()
            await asyncio.wait_for(loop_task, timeout=30.0)
        finally:
            release_unrelated.set()
            stop.set()
            if not loop_task.done():
                loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await loop_task
            await app.aclose()
            if backend == "postgres":
                async with store._ready_connection() as connection, connection.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM cayu_sessions WHERE id = ANY(%s)",
                        (["s-unrelated", "s-older", "s-newer"],),
                    )
                    await connection.commit()
            if backend != "memory":
                await store.close()

    asyncio.run(scenario())


def test_deferred_streamed_decision_is_not_retried_again_in_same_pass(tmp_path: Path) -> None:
    """A streamed decision that defers mid-pass is not retried at the end of the same pass."""

    async def scenario() -> None:
        from cayu.sessions.records import SessionStatus
        from cayu.sessions.recovery import SessionExecutionInProgress

        db_path = tmp_path / "no_same_pass_retry.sqlite"
        base_time = datetime.now(UTC)
        await _crash_decided_approval_on_store(
            "sqlite", lambda: db_path, "s-0", decided_at=base_time - timedelta(minutes=2)
        )
        await _crash_decided_approval_on_store(
            "sqlite", lambda: db_path, "s-1", decided_at=base_time - timedelta(minutes=1)
        )

        store = SQLiteSessionStore(db_path)
        tool = _PayTool()
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)

        s0_attempts = 0
        s0_deferred = asyncio.Event()
        allow_s1 = asyncio.Event()
        orig_finish = app._finish_stored_approval

        def flaky_finish(session_id: str, approval_id: str) -> Any:
            nonlocal s0_attempts
            if session_id == "s-0":
                s0_attempts += 1
                if s0_attempts == 1:

                    async def defer_once() -> Any:
                        s0_deferred.set()
                        raise SessionExecutionInProgress("s-0", SessionStatus.INTERRUPTED)
                        yield  # pragma: no cover

                    return defer_once()
            return orig_finish(session_id, approval_id)

        app._finish_stored_approval = flaky_finish  # type: ignore[method-assign]

        orig_recover = app._session_recovery.recover_incomplete_session

        async def wait_for_defer(req: Any, **kwargs: Any) -> Any:
            if req.session_id == "s-1":
                await asyncio.wait_for(s0_deferred.wait(), timeout=15.0)
                await allow_s1.wait()
            return await orig_recover(req, **kwargs)

        app._session_recovery.recover_incomplete_session = wait_for_defer  # type: ignore[method-assign]

        passes = 0
        pass1_done = asyncio.Event()
        orig_reconcile = app.reconcile_orphaned_sessions

        async def count_passes(*, inactive_for_seconds: int = 3600) -> Any:
            nonlocal passes
            passes += 1
            res = await orig_reconcile(inactive_for_seconds=inactive_for_seconds)
            if passes == 1:
                pass1_done.set()
            elif passes == 2:
                stop.set()
            return res

        app.reconcile_orphaned_sessions = count_passes  # type: ignore[method-assign]
        allow_s1.set()

        stop = asyncio.Event()
        loop_task = asyncio.create_task(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=0.05, inactive_for_seconds=0
            )
        )
        try:
            await asyncio.wait_for(pass1_done.wait(), timeout=15.0)
            # Let the end-of-pass-1 flush run before pass 2 starts.
            await asyncio.sleep(0.01)
            assert s0_attempts == 1, f"Expected 1 attempt on pass 1, got {s0_attempts}"
            await asyncio.wait_for(loop_task, timeout=30.0)
            assert s0_attempts == 2, f"Expected retry on pass 2, got {s0_attempts}"
        finally:
            allow_s1.set()
            stop.set()
            if not loop_task.done():
                loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await loop_task
            await app.aclose()
            await store.close()

        assert sorted(sid for sid, _ in tool.calls) == ["s-0", "s-1"]

    asyncio.run(scenario())


def test_naive_pause_resolved_at_and_flush_failure_never_kill_reconciliation_loop(
    tmp_path: Path,
) -> None:
    """Naive timestamps sort safely with aware ones, and flush errors never stop the loop."""

    async def scenario() -> None:
        from cayu.sessions._decided_approvals import DecidedApproval, decided_approvals
        from cayu.sessions._pending_approval_reader import APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY
        from cayu.sessions.records import SessionStatus

        naive = DecidedApproval(
            session_id="a",
            run_epoch=1,
            agent_name="worker",
            approval_id="ap-a",
            decided_at=datetime(2026, 4, 1, 10, 0, 0),
        )
        aware = DecidedApproval(
            session_id="b",
            run_epoch=1,
            agent_name="worker",
            approval_id="ap-b",
            decided_at=datetime(2026, 4, 1, 11, 0, 0, tzinfo=UTC),
        )
        assert sorted([aware, naive]) == [naive, aware]
        parsed = decided_approvals(
            [
                ("s-naive", 1, "worker", "ap-1", "2026-04-01T10:00:00", "interrupted", 0),
                ("s-aware", 1, "worker", "ap-2", "2026-04-01T11:00:00+00:00", "interrupted", 0),
                ("s-bad-at", 1, "worker", "ap-3", "not-a-timestamp", "interrupted", 0),
                ("s-no-id", 1, "worker", None, "2026-04-01T12:00:00+00:00", "interrupted", 0),
            ]
        )
        assert [item.session_id for item in parsed] == ["s-bad-at", "s-naive", "s-aware"]
        assert parsed[0].decided_at is None
        assert parsed[1].decided_at == datetime(2026, 4, 1, 10, 0, 0, tzinfo=UTC)

        # End-to-end: two interrupted sessions, one with a naive pause_resolved_at and one aware.
        db_path = tmp_path / "naive_ts.sqlite"
        base_time = datetime.now(UTC)
        await _crash_decided_approval_on_store(
            "sqlite", lambda: db_path, "s-naive-older", decided_at=base_time - timedelta(minutes=10)
        )
        await _crash_decided_approval_on_store(
            "sqlite", lambda: db_path, "s-aware-newer", decided_at=base_time - timedelta(minutes=5)
        )
        prep_store = SQLiteSessionStore(db_path)
        prep_app = _make_app(prep_store, clock=lambda: datetime.now(UTC))
        for sid in ("s-naive-older", "s-aware-newer"):
            await prep_app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=sid, inactive_for_seconds=0)
            )
        await prep_store.transform_checkpoint(
            "s-naive-older",
            lambda _s, cp: {
                **(cp or {}),
                APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY: {
                    **(cp or {})[APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY],
                    "pause_resolved_at": (base_time - timedelta(minutes=10))
                    .replace(tzinfo=None)
                    .isoformat(),
                },
            },
        )
        await prep_app.aclose()
        await prep_store.close()

        store = SQLiteSessionStore(db_path)
        tool = _PayTool()
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)
        finish_order: list[str] = []
        orig_finish = app._finish_stored_approval

        def track_finish(session_id: str, approval_id: str) -> Any:
            finish_order.append(session_id)
            return orig_finish(session_id, approval_id)

        app._finish_stored_approval = track_finish  # type: ignore[method-assign]

        passes = 0
        orig_reconcile = app.reconcile_orphaned_sessions

        async def two_passes(*, inactive_for_seconds: int = 3600) -> Any:
            nonlocal passes
            passes += 1
            res = await orig_reconcile(inactive_for_seconds=inactive_for_seconds)
            if passes == 1:
                # Inject a broken object into decided_approvals to verify flush_remaining isolates
                # unexpected errors without killing the loop before pass 2.
                app._session_abandonment.decided_approvals.append(object())  # type: ignore[arg-type]
            elif passes == 2:
                stop.set()
            return res

        app.reconcile_orphaned_sessions = two_passes  # type: ignore[method-assign]

        stop = asyncio.Event()
        await asyncio.wait_for(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=0.02, inactive_for_seconds=0
            ),
            timeout=30.0,
        )
        await app.aclose()
        valid = await store.load("s-aware-newer")
        assert valid is not None and valid.status is SessionStatus.COMPLETED
        malformed = await store.load("s-naive-older")
        assert malformed is not None and malformed.status is SessionStatus.INTERRUPTED
        await store.close()

        assert passes == 2
        assert finish_order == ["s-naive-older", "s-aware-newer"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_pass_two_preserves_global_oldest_first_without_rescanning_store(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """Pass 2+ never repeats list_decided_approvals and starts recovered approvals oldest-first."""

    async def scenario() -> None:
        from copy import deepcopy

        from cayu.sessions.records import SessionStatus

        mem_store = InMemorySessionStore() if backend == "memory" else None
        db_path = tmp_path / "pass2_order.sqlite"
        pg_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

        def store_factory() -> Any:
            if backend == "memory":
                return mem_store
            if backend == "sqlite":
                return db_path
            from cayu.storage import PostgresSessionStore
            from cayu.storage.migrations import SchemaMode

            return PostgresSessionStore(pg_dsn, schema_mode=SchemaMode.CREATE)

        store = (
            mem_store
            if backend == "memory"
            else SQLiteSessionStore(db_path)
            if backend == "sqlite"
            else store_factory()
        )
        finish_order: list[str] = []
        pass1_done = asyncio.Event()
        allow_pass2 = asyncio.Event()
        seen_ids = {"s-p2-oldest", "s-interrupting-mid", "s-p1-newest"}

        tool = _PayTool()
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)
        orig_finish = app._finish_stored_approval

        def record_finish(session_id: str, approval_id: str) -> Any:
            if session_id in seen_ids:
                finish_order.append(session_id)
            return orig_finish(session_id, approval_id)

        app._finish_stored_approval = record_finish  # type: ignore[method-assign]

        list_decided_calls = 0
        orig_list_decided = store.list_decided_approvals

        async def count_list_decided() -> Any:
            nonlocal list_decided_calls
            list_decided_calls += 1
            return await orig_list_decided()

        store.list_decided_approvals = count_list_decided  # type: ignore[method-assign]

        # Force pagination at page size 1 so s-p1-newest is on page 1 and s-p2-oldest on page 2.
        orig_list = store.list_sessions

        async def single_item_pages(query: Any = None) -> Any:
            if query is not None and query.status is SessionStatus.RUNNING:
                query = query.model_copy(update={"limit": 1})
            return await orig_list(query)

        store.list_sessions = single_item_pages  # type: ignore[method-assign]

        passes = 0
        orig_reconcile = app.reconcile_orphaned_sessions

        async def gated_reconcile(*, inactive_for_seconds: int = 3600) -> Any:
            nonlocal passes
            passes += 1
            if passes == 2:
                await allow_pass2.wait()
            res = await orig_reconcile(inactive_for_seconds=inactive_for_seconds)
            if passes == 1:
                pass1_done.set()
            elif passes == 2:
                stop.set()
            return res

        app.reconcile_orphaned_sessions = gated_reconcile  # type: ignore[method-assign]

        stop = asyncio.Event()
        loop_task = asyncio.create_task(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=0.05, inactive_for_seconds=0
            )
        )
        all_sessions = ["s-live", "s-p1-newest", "s-interrupting-mid", "s-p2-oldest"]
        try:
            # Wait for Pass 1 to finish idle (store_read is now True after 1 startup scan).
            await asyncio.wait_for(pass1_done.wait(), timeout=15.0)
            assert list_decided_calls == 1

            # Create an unrelated live RUNNING session (owner still alive) to ensure Pass 2+
            # does not repeat the startup-only global decided-approval scan even when active
            # sessions exist.
            setup_store = (
                mem_store
                if backend == "memory"
                else SQLiteSessionStore(db_path)
                if backend == "sqlite"
                else store_factory()
            )
            setup_app = _make_app(setup_store, clock=lambda: datetime.now(UTC))
            orig_prepare = setup_store.prepare_model_completion_stage
            mem_snap: dict[str, Any] = {}

            async def cut_live(*args: Any, **kwargs: Any) -> Any:
                await orig_prepare(*args, **kwargs)
                if backend == "memory":
                    for attr, val in setup_store.__dict__.items():
                        if isinstance(val, (dict, list, set)):
                            mem_snap[attr] = deepcopy(val)
                else:
                    await setup_store.close()
                raise _ProcessDied()

            setup_store.prepare_model_completion_stage = cut_live  # type: ignore[method-assign]
            with contextlib.suppress(Exception):
                async for _ in setup_app.run(
                    RunRequest(
                        session_id="s-live",
                        agent_name="worker",
                        messages=[Message.text("user", "pay")],
                    )
                ):
                    pass
            if backend == "memory":
                setup_store.prepare_model_completion_stage = orig_prepare  # type: ignore[method-assign]
                await setup_app.aclose()
                for attr, val in mem_snap.items():
                    setattr(setup_store, attr, val)

            # Create three crashed decided approvals in REVERSE order of decided_at:
            # 1) s-p1-newest: RUNNING on page 1, decided LATEST (t - 2m)
            # 2) s-interrupting-mid: INTERRUPTING, decided MIDDLE (t - 10m)
            # 3) s-p2-oldest: RUNNING on page 2, decided EARLIEST (t - 15m)
            base_time = datetime.now(UTC)
            await _crash_decided_approval_on_store(
                backend, store_factory, "s-p1-newest", decided_at=base_time - timedelta(minutes=2)
            )
            await _crash_decided_approval_on_store(
                backend,
                store_factory,
                "s-interrupting-mid",
                decided_at=base_time - timedelta(minutes=10),
            )
            await _crash_decided_approval_on_store(
                backend, store_factory, "s-p2-oldest", decided_at=base_time - timedelta(minutes=15)
            )
            # Transition s-interrupting-mid to INTERRUPTING (as a process lost mid-shutdown) so it
            # sits in the second status scan.
            from cayu.runtime._interruption_coordinator import (
                _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
            )

            mid_store = (
                mem_store
                if backend == "memory"
                else SQLiteSessionStore(db_path)
                if backend == "sqlite"
                else store_factory()
            )
            mid_session = await mid_store.load("s-interrupting-mid")
            assert mid_session is not None
            await mid_store.transform_checkpoint(
                "s-interrupting-mid",
                lambda _s, cp: {
                    **(cp or {}),
                    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY: {
                        "reason": "application_shutdown",
                        "metadata": {},
                        "interruption_type": "tool_approval_required",
                        "recovered": True,
                        "interruption_request_id": "req-mid-shutdown",
                    },
                },
            )
            await mid_store.transition_status(
                "s-interrupting-mid",
                from_statuses={SessionStatus.RUNNING},
                to_status=SessionStatus.INTERRUPTING,
            )
            await _expire_owners(mid_store, backend, ["s-interrupting-mid"])
            if backend != "memory":
                await mid_store.close()

            # Release Pass 2: list_decided_approvals must NOT be called again, and all three
            # recovered approvals must finish on Pass 2 in strict global oldest-first order.
            allow_pass2.set()
            await asyncio.wait_for(loop_task, timeout=30.0)
            assert passes == 2
            assert list_decided_calls == 1
            assert finish_order == [
                "s-p2-oldest",
                "s-interrupting-mid",
                "s-p1-newest",
            ], finish_order
            assert sorted(sid for sid, _ in tool.calls) == [
                "s-interrupting-mid",
                "s-p1-newest",
                "s-p2-oldest",
            ]
        finally:
            allow_pass2.set()
            stop.set()
            if not loop_task.done():
                loop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await loop_task
            await app.aclose()
            if backend == "postgres":
                async with store._ready_connection() as connection, connection.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM cayu_sessions WHERE id = ANY(%s)",
                        (all_sessions,),
                    )
                    await connection.commit()
            if backend != "memory":
                await store.close()

    asyncio.run(scenario())


def test_fallback_and_mid_sweep_decisions_preserve_oldest_first_without_out_of_order_streaming(
    tmp_path: Path,
) -> None:
    """When list_decided_approvals fails or misses a decision, end-of-pass sorts oldest-first."""

    async def scenario() -> None:
        db_path = tmp_path / "fallback_order.sqlite"
        base_time = datetime.now(UTC)
        # s-newer is created first (appears first in CREATED_AT_ASC scan) but decided LATER.
        await _crash_decided_approval_on_store(
            "sqlite", lambda: db_path, "s-newer", decided_at=base_time - timedelta(minutes=2)
        )
        # s-older is created second (appears second in scan) but decided EARLIER.
        await _crash_decided_approval_on_store(
            "sqlite", lambda: db_path, "s-older", decided_at=base_time - timedelta(minutes=10)
        )

        store = SQLiteSessionStore(db_path)
        tool = _PayTool()
        app = _make_app(store, clock=lambda: datetime.now(UTC), tool=tool)

        # Simulate a transient failure in list_decided_approvals on Pass 1 so no global snapshot
        # can be established before the sweep.
        orig_list_decided = store.list_decided_approvals
        list_calls = 0

        async def fail_once() -> Any:
            nonlocal list_calls
            list_calls += 1
            if list_calls == 1:
                raise RuntimeError("transient index read error")
            return await orig_list_decided()

        store.list_decided_approvals = fail_once  # type: ignore[method-assign]

        finish_order: list[str] = []
        orig_finish = app._finish_stored_approval

        def record_finish(session_id: str, approval_id: str) -> Any:
            finish_order.append(session_id)
            return orig_finish(session_id, approval_id)

        app._finish_stored_approval = record_finish  # type: ignore[method-assign]

        orig_recover = app._session_recovery.recover_incomplete_session
        started_during_s_older_recovery: list[str] = []

        async def observe_recover(req: Any, **kwargs: Any) -> Any:
            if req.session_id == "s-older":
                started_during_s_older_recovery.extend(finish_order)
            return await orig_recover(req, **kwargs)

        app._session_recovery.recover_incomplete_session = observe_recover  # type: ignore[method-assign]

        stop = asyncio.Event()
        orig_reconcile = app.reconcile_orphaned_sessions

        async def stop_after_one(*, inactive_for_seconds: int = 3600) -> Any:
            res = await orig_reconcile(inactive_for_seconds=inactive_for_seconds)
            stop.set()
            return res

        app.reconcile_orphaned_sessions = stop_after_one  # type: ignore[method-assign]

        await asyncio.wait_for(
            run_orphaned_session_reconciliation(
                app, stop, interval_seconds=60.0, inactive_for_seconds=0
            ),
            timeout=30.0,
        )
        await app.aclose()
        await store.close()

        # s-newer must NOT have started while s-older was still recovering; both finish in strict
        # oldest-first order at end-of-pass.
        assert started_during_s_older_recovery == []
        assert finish_order == ["s-older", "s-newer"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_pending_allocation_names_loads_receipts_and_initial_transcript_pending(
    backend: str, tmp_path: Path
) -> None:
    """pending_allocation_names(session) without a checkpoint sees receipts before first turn."""

    async def scenario() -> None:
        from uuid import uuid4

        from cayu.environments.factory import (
            EnvironmentAllocationIntent,
            EnvironmentFactoryOperation,
        )
        from cayu.runtime._environment_allocation import (
            ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
            EnvironmentAllocationReceipt,
        )
        from cayu.sessions._checkpoint_publication import INITIAL_TRANSCRIPT_PENDING_CHECKPOINT_KEY
        from cayu.sessions.checkpoints import (
            CHECKPOINT_SCHEMA_VERSION_KEY,
            CURRENT_CHECKPOINT_SCHEMA_VERSION,
        )

        store: Any = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "receipts.sqlite")
        )
        app = _make_app(store, clock=lambda: datetime.now(UTC))
        try:
            async for _ in app.run(
                RunRequest(
                    session_id="s-receipt",
                    agent_name="worker",
                    messages=[Message.text("user", "pay")],
                )
            ):
                pass
            receipt = EnvironmentAllocationReceipt(
                intent=EnvironmentAllocationIntent(
                    allocation_id=f"ealloc_{uuid4().hex}",
                    provider="example-provider",
                    adapter_generation="1",
                    session_id="s-receipt",
                    environment_name="sandbox-a",
                    requested_operation=EnvironmentFactoryOperation.CREATE,
                ),
                reconnect_metadata={"handle": "box-1"},
            )
            checkpoint = {
                CHECKPOINT_SCHEMA_VERSION_KEY: CURRENT_CHECKPOINT_SCHEMA_VERSION,
                INITIAL_TRANSCRIPT_PENDING_CHECKPOINT_KEY: {
                    "version": 1,
                    "interaction_id": "int-setup-1",
                },
                ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY: {
                    "sandbox-a": receipt.to_payload(),
                },
            }
            await store.transform_checkpoint("s-receipt", lambda _s, _cp: checkpoint)

            loaded = await store.load("s-receipt")
            assert loaded is not None
            session_with_env = loaded.model_copy(update={"environment_name": "sandbox-a"})
            # Narrow load when checkpoint is not passed must still return sandbox-a.
            assert await app._environment_lifecycle.pending_allocation_names(session_with_env) == (
                "sandbox-a",
            )
            # Passing the already-loaded checkpoint must return the same result without extra reads.
            assert await app._session_abandonment._environments_to_clean_up(
                session_with_env, checkpoint
            ) == {"sandbox-a"}
        finally:
            await app.aclose()
            if backend != "memory":
                await store.close()

    asyncio.run(scenario())
