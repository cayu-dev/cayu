"""Sweeps finish a close killed right before releasing a session's run."""

from __future__ import annotations

import asyncio
import contextvars
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _reset_postgres_data,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.runtime.runtime_environment_support import RecordingEnvironmentFactory
from tests.runtime.runtime_provider_support import VersionedFakeProvider

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    RunRequest,
    SessionStatus,
)
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    IncompleteSessionRecoveryAction,
    InMemorySessionStore,
)
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import INTERACTION_LIFECYCLE_EVENT_TYPES
from cayu.storage.migrations import SchemaMode
from cayu.storage.postgres import PostgresSessionStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tools.user_input import UserInputTool

__all__ = ["conformance_postgres_dsn", "session_store_case"]
pytestmark = pytest.mark.store_semantics

_SWEEPS = (
    "reconcile_orphaned",
    "recover_abandoned",
    "recover_abandoned_terminal_tasks",
)

_TARGET_CUT_METHODS = frozenset(
    {
        "claim_persisted_event_side_effect",
        "mark_persisted_event_side_effect_delivered",
        "release_session_invocation",
    }
)

_SURROUNDING_CUT_METHODS = frozenset(
    {
        "settle_session_invocation",
        "publish_interaction_transition",
        "claim_persisted_event_side_effect",
        "mark_persisted_event_side_effect_delivered",
        "release_session_invocation",
    }
)

_WRITE_METHODS = (
    "transition_status",
    "transition_status_and_checkpoint",
    "update_status",
    "checkpoint",
    "transform_checkpoint",
    "transform_checkpoint_with_store_time",
    "reserve_stalled_run_recovery",
    "fence_stalled_run",
    "fence_run_and_transform_checkpoint",
    "release_run_fence",
    "publish_checkpoint_and_events",
    "publish_checkpoint_and_events_with_store_time",
    "publish_session_operation",
    "publish_session_operation_guarded",
    "publish_session_operation_guarded_with_store_time",
    "publish_interaction_transition",
    "settle_session_invocation",
    "release_session_invocation",
    "append_event",
    "append_events",
    "append_event_and_claim_side_effect",
    "claim_persisted_event_side_effect",
    "claim_first_persisted_event_side_effect",
    "mark_persisted_event_side_effect_delivered",
    "mark_persisted_event_side_effect_failed",
    "defer_persisted_event_side_effect",
    "renew_persisted_event_side_effect",
    "retire_failed_first_event_delivery",
)


class _ProcessKilled(BaseException):
    """Simulates a hard process kill before a durable store write."""


class _MutableClock:
    def __init__(self, initial: datetime | None = None) -> None:
        self.now = initial or datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now = self.now + delta


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=name,
        behavior_version="1",
        implementation_version="1",
    )


class _ReconnectFactory(RecordingEnvironmentFactory):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("tests:cut-close-sweep:factory")


def _extract_session_id(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    session_id = kwargs.get("session_id")
    if isinstance(session_id, str):
        return session_id
    if args:
        first = args[0]
        if isinstance(first, str):
            return first
        candidate = getattr(first, "session_id", None)
        if isinstance(candidate, str):
            return candidate
    return None


def _make_intercepted_method(method_name: str) -> Callable[..., Any]:
    async def intercepted(self: Any, *args: Any, **kwargs: Any) -> Any:
        hook = getattr(self, "_write_cut_hook", None)
        if hook is not None:
            hook(method_name, _extract_session_id(args, kwargs))
        return await getattr(super(_CuttableStoreMixin, self), method_name)(*args, **kwargs)

    intercepted.__name__ = method_name
    return intercepted


class _CuttableStoreMixin:
    invocation_lifecycle_command_version = 1
    _write_cut_hook: Callable[[str, str | None], None] | None = None


for _write_method_name in _WRITE_METHODS:
    setattr(_CuttableStoreMixin, _write_method_name, _make_intercepted_method(_write_method_name))


class _CuttableInMemorySessionStore(_CuttableStoreMixin, InMemorySessionStore):
    invocation_lifecycle_command_version = 1


class _CuttableSQLiteSessionStore(_CuttableStoreMixin, SQLiteSessionStore):
    invocation_lifecycle_command_version = 1


class _CuttablePostgresSessionStore(_CuttableStoreMixin, PostgresSessionStore):
    invocation_lifecycle_command_version = 1


@contextmanager
def _intercept_store_writes(
    store: _CuttableStoreMixin,
    *,
    trace: list[tuple[int, str, str | None]] | None = None,
    kill_at: int | None = None,
):
    """Intercept durable store writes to trace or hard-kill before a specific write index."""

    state = {"count": 0, "killed": False}

    def hook(method_name: str, session_id: str | None) -> None:
        if state["killed"]:
            raise _ProcessKilled(f"Process already killed before {method_name}")
        index = state["count"]
        state["count"] = index + 1
        if trace is not None:
            trace.append((index, method_name, session_id))
        if kill_at is not None and index == kill_at:
            state["killed"] = True
            raise _ProcessKilled(f"Killed before write {index}: {method_name}({session_id})")

    store._write_cut_hook = hook
    try:
        yield
    finally:
        store._write_cut_hook = None


def _ask_user_events(call_id: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(
            id=call_id,
            name="ask_user",
            arguments={"question": "Proceed?"},
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _make_app(
    store: Any,
    *,
    clock: Callable[[], datetime],
    with_task_store: bool = True,
    register_agent: bool = True,
    register_environment: bool = False,
    provider_events: list[ModelStreamEvent] | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore() if with_task_store else None,
        clock=clock,
        enable_logging=False,
    )
    if provider_events is not None or register_agent:
        app.register_provider(
            VersionedFakeProvider(
                provider_events or [ModelStreamEvent.completed({"finish_reason": "stop"})]
            ),
            default=True,
        )
    if register_environment:
        spec = EnvironmentSpec(
            name="remote-box",
            execution_profile_identity=_identity("tests:cut-close-sweep:environment"),
        )
        app.register_environment_factory(
            spec,
            _ReconnectFactory(Environment(spec), reconnect_metadata={"workspace": "example"}),
            default=True,
        )
    if register_agent:
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[UserInputTool()],
        )
    return app


@asynccontextmanager
async def _store_pair(case: tuple[str, Any, str | None], *, clock: Callable[[], datetime]):
    store_kind, tmp_path, postgres_dsn = case
    opened: list[Any] = []
    sqlite_path = tmp_path / f"cut-close-{uuid.uuid4().hex}.sqlite"

    async def open_handle() -> Any:
        if store_kind == "memory":
            if not opened:
                opened.append(_CuttableInMemorySessionStore(ownership_clock=clock))
            return opened[0]
        if store_kind == "sqlite":
            store = _CuttableSQLiteSessionStore(sqlite_path, ownership_clock=clock)
            opened.append(store)
            return store
        assert postgres_dsn is not None
        store = _CuttablePostgresSessionStore(
            postgres_dsn,
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.VALIDATE,
            clock=clock,
        )
        opened.append(store)
        return store

    if store_kind == "postgres":
        assert postgres_dsn is not None
        await _reset_postgres_data(postgres_dsn)

    try:
        initial = await open_handle()
        yield initial, open_handle
    finally:
        for store in opened:
            await _close_store(store)


async def _expire_leased_side_effects(
    case: tuple[str, Any, str | None],
    store: Any,
    clock: _MutableClock,
) -> None:
    store_kind, _, postgres_dsn = case
    if store_kind == "postgres":
        assert postgres_dsn is not None
        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE cayu_persisted_event_side_effects "
                    "SET lease_expires_at = clock_timestamp() - interval '1 second' "
                    "WHERE status = 'leased'"
                )
            await conn.commit()
    elif store_kind == "sqlite":
        assert isinstance(store, SQLiteSessionStore)
        expired_iso = (clock.now - timedelta(seconds=1)).isoformat()

        def expire(connection: Any) -> None:
            with connection:
                connection.execute(
                    "UPDATE cayu_persisted_event_side_effects "
                    "SET lease_expires_at = ? "
                    "WHERE status = 'leased'",
                    (expired_iso,),
                )

        await store._run_write(expire)


async def _drain(stream: Any) -> None:
    async for _event in stream:
        pass


async def _pause_hierarchy(
    store: Any,
    *,
    clock: Callable[[], datetime],
    parent_id: str,
    child_id: str | None = None,
    register_environment: bool = False,
) -> list[str]:
    parent_app = _make_app(
        store,
        clock=clock,
        register_environment=register_environment,
        provider_events=_ask_user_events("ask-parent"),
    )
    await _run_in_fresh_context(
        _drain(
            parent_app.run(
                RunRequest(
                    session_id=parent_id,
                    agent_name="assistant",
                    messages=[Message.text("user", "Start parent.")],
                )
            )
        )
    )
    parent = await store.load(parent_id)
    assert parent is not None and parent.status is SessionStatus.INTERRUPTED
    session_ids = [parent_id]
    if child_id is not None:
        child_app = _make_app(
            store,
            clock=clock,
            register_environment=register_environment,
            provider_events=_ask_user_events("ask-child"),
        )
        await _run_in_fresh_context(
            _drain(
                child_app.run(
                    RunRequest(
                        session_id=child_id,
                        parent_session_id=parent_id,
                        agent_name="assistant",
                        messages=[Message.text("user", "Start child.")],
                    )
                )
            )
        )
        child = await store.load(child_id)
        assert child is not None and child.status is SessionStatus.INTERRUPTED
        session_ids.append(child_id)
    return session_ids


async def _record_close_trace(
    case: tuple[str, Any, str | None],
    *,
    with_child: bool = True,
    register_environment: bool = False,
) -> list[tuple[int, str, str | None]]:
    clock = _MutableClock()
    trace: list[tuple[int, str, str | None]] = []
    tag = uuid.uuid4().hex[:8]
    parent_id = f"parent-{tag}"
    child_id = f"child-{tag}" if with_child else None
    async with _store_pair(case, clock=clock) as (store, open_handle):
        await _pause_hierarchy(
            store,
            clock=clock,
            parent_id=parent_id,
            child_id=child_id,
            register_environment=register_environment,
        )
        closer_store = await open_handle()
        closer_app = _make_app(
            closer_store,
            clock=clock,
            register_environment=register_environment,
        )
        with _intercept_store_writes(closer_store, trace=trace):
            await _run_in_fresh_context(closer_app.close_session(parent_id, reason="Done."))
    role_map = {parent_id: "parent"}
    if child_id is not None:
        role_map[child_id] = "child"
    return [
        (idx, name, role_map.get(sid, sid) if sid is not None else None) for idx, name, sid in trace
    ]


async def _run_in_fresh_context(coro: Any) -> Any:
    """Run a coroutine in an isolated contextvars.Context so run fences never leak across cuts."""

    task = asyncio.create_task(coro, context=contextvars.Context())
    return await task


async def _run_cut_close(
    app: CayuApp,
    store: _CuttableStoreMixin,
    *,
    session_id: str,
    kill_at: int,
) -> None:
    async def close_until_kill() -> None:
        with _intercept_store_writes(store, kill_at=kill_at):
            await app.close_session(session_id, reason="Done.")

    with pytest.raises(_ProcessKilled):
        await _run_in_fresh_context(close_until_kill())


async def _run_sweep(app: CayuApp, sweep: str) -> list[Any]:
    async def invoke() -> list[Any]:
        if sweep == "reconcile_orphaned":
            return list(await app.reconcile_orphaned_sessions(inactive_for_seconds=0))
        if sweep == "recover_abandoned":
            return list(await app.recover_abandoned_sessions(inactive_for_seconds=0))
        if sweep == "recover_abandoned_terminal_tasks":
            return list(
                await app.recover_abandoned_sessions(
                    inactive_for_seconds=0,
                    abandon_sessions_of_terminal_tasks=True,
                )
            )
        raise AssertionError(f"Unknown sweep: {sweep}")

    return list(await _run_in_fresh_context(invoke()))


async def _assert_session_settled_and_released(store: Any, session_id: str) -> None:
    session = await store.load(session_id)
    assert session is not None
    assert session.status is SessionStatus.FAILED, (
        f"{session_id} status={session.status!r}, expected FAILED"
    )
    checkpoint = await store.load_checkpoint(session_id)
    profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    assert profile is not None
    assert active_invocation_execution_profile_is_released(
        profile,
        session_id=session.id,
        run_epoch=session.run_epoch,
    ), (
        f"{session_id} invocation still unreleased: "
        f"session.run_epoch={session.run_epoch}, profile.run_epoch={profile.run_epoch}"
    )
    events = await store.load_events(session_id)
    failed_events = [event for event in events if event.type is EventType.SESSION_FAILED]
    assert len(failed_events) == 1, (
        f"{session_id} expected 1 SESSION_FAILED, got {len(failed_events)}"
    )
    [latest_interaction] = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    ) or [None]
    assert latest_interaction is not None
    assert latest_interaction.event.type is EventType.INTERACTION_FAILED, (
        f"{session_id} latest interaction={latest_interaction.event.type!r}"
    )


def _select_cut_points(
    trace: list[tuple[int, str, str | None]],
    *,
    methods: frozenset[str],
    sessions: set[str],
) -> list[tuple[int, str, str]]:
    """Select the final occurrence of each target method per session (the interaction settlement tail)."""

    selected: list[tuple[int, str, str]] = []
    for session_id in sorted(sessions):
        release_indices = [
            idx
            for idx, name, sid in trace
            if name == "release_session_invocation" and sid == session_id
        ]
        assert release_indices, f"No release_session_invocation recorded for {session_id}"
        release_idx = release_indices[-1]
        # Take the interaction settlement writes leading up to and including the final release.
        by_method: dict[str, int] = {}
        for idx, name, sid in trace:
            if idx <= release_idx and sid == session_id and name in methods:
                by_method[name] = idx
        for name in sorted(by_method, key=by_method.__getitem__):
            selected.append((by_method[name], name, session_id))
    selected.sort(key=lambda item: item[0])
    return selected


@pytest.mark.parametrize("sweep", _SWEEPS)
def test_sweep_releases_cut_close_across_backends(session_store_case, sweep) -> None:
    """Every sweep releases a parent or child run left unreleased when close_session dies."""

    async def scenario() -> None:
        trace = await _record_close_trace(session_store_case, with_child=True)
        cuts = _select_cut_points(
            trace,
            methods=_TARGET_CUT_METHODS,
            sessions={"child", "parent"},
        )
        assert len(cuts) == 6, f"Expected 6 stuck cut points, found: {cuts}"

        for cut_idx, method_name, target_session in cuts:
            clock = _MutableClock()
            tag = uuid.uuid4().hex[:8]
            parent_id, child_id = f"parent-{tag}", f"child-{tag}"
            async with _store_pair(session_store_case, clock=clock) as (
                store,
                open_handle,
            ):
                await _pause_hierarchy(
                    store,
                    clock=clock,
                    parent_id=parent_id,
                    child_id=child_id,
                )
                closer_store = await open_handle()
                closer_app = _make_app(closer_store, clock=clock)
                await _run_cut_close(
                    closer_app, closer_store, session_id=parent_id, kill_at=cut_idx
                )

                # Advance past claim and lease windows.
                clock.advance(timedelta(hours=1))
                sweeper_store = await open_handle()
                sweeper_app = _make_app(sweeper_store, clock=clock)

                first_results = await _run_sweep(sweeper_app, sweep)
                assert first_results, (
                    f"{sweep} returned [] on cut {cut_idx} ({method_name} on {target_session})"
                )

                await _assert_session_settled_and_released(sweeper_store, child_id)
                await _assert_session_settled_and_released(sweeper_store, parent_id)

                second_results = await _run_sweep(sweeper_app, sweep)
                assert second_results == [], (
                    f"Second {sweep} pass was not empty on cut {cut_idx} "
                    f"({method_name} on {target_session}): {second_results}"
                )

                if sweep == "reconcile_orphaned" and target_session == "child":
                    # reconcile_orphaned finishes both sessions' evidence & run release;
                    # a subsequent recover_abandoned clears parent's remaining open_below marker.
                    await _run_sweep(sweeper_app, "recover_abandoned")
                    assert await _run_sweep(sweeper_app, "recover_abandoned") == []

                await _expire_leased_side_effects(session_store_case, sweeper_store, clock)
                await sweeper_app.recover_persisted_event_side_effects()
                await sweeper_app.delete_session(child_id)
                await sweeper_app.delete_session(parent_id)

    asyncio.run(scenario())


@pytest.mark.parametrize("sweep", _SWEEPS)
@pytest.mark.parametrize("with_child", [True, False])
def test_sweep_releases_writes_around_release_on_hierarchy_and_standalone(
    tmp_path, sweep, with_child
) -> None:
    """Stopping before each write around release_session_invocation converges cleanly."""

    case = ("sqlite", tmp_path, None)

    async def scenario() -> None:
        sessions = {"parent", "child"} if with_child else {"parent"}
        trace = await _record_close_trace(case, with_child=with_child)
        cuts = _select_cut_points(trace, methods=_SURROUNDING_CUT_METHODS, sessions=sessions)
        assert cuts

        for cut_idx, method_name, target_session in cuts:
            clock = _MutableClock()
            tag = uuid.uuid4().hex[:8]
            parent_id = f"parent-{tag}"
            child_id = f"child-{tag}" if with_child else None
            async with _store_pair(case, clock=clock) as (store, open_handle):
                session_ids = await _pause_hierarchy(
                    store,
                    clock=clock,
                    parent_id=parent_id,
                    child_id=child_id,
                )
                closer_store = await open_handle()
                closer_app = _make_app(closer_store, clock=clock)
                await _run_cut_close(
                    closer_app, closer_store, session_id=parent_id, kill_at=cut_idx
                )

                clock.advance(timedelta(hours=1))
                sweeper_store = await open_handle()
                sweeper_app = _make_app(sweeper_store, clock=clock)

                first_results = await _run_sweep(sweeper_app, sweep)
                assert first_results, (
                    f"{sweep} returned [] on cut {cut_idx} ({method_name} on {target_session})"
                )
                for sid in session_ids:
                    await _assert_session_settled_and_released(sweeper_store, sid)

                second_results = await _run_sweep(sweeper_app, sweep)
                assert second_results == [], (
                    f"Second {sweep} pass was not empty on cut {cut_idx} "
                    f"({method_name} on {target_session}): {second_results}"
                )

                await _expire_leased_side_effects(case, sweeper_store, clock)
                await sweeper_app.recover_persisted_event_side_effects()
                if child_id is not None:
                    await sweeper_app.delete_session(child_id)
                await sweeper_app.delete_session(parent_id)

    asyncio.run(scenario())


@pytest.mark.parametrize("sweep", _SWEEPS)
def test_sweep_releases_cut_close_without_registered_agent_or_environment(tmp_path, sweep) -> None:
    """A sweeping app lacking both the agent and environment still releases the cut run in one pass."""

    case = ("sqlite", tmp_path, None)

    async def scenario() -> None:
        trace = await _record_close_trace(case, with_child=True, register_environment=True)
        cuts = _select_cut_points(
            trace,
            methods=frozenset({"release_session_invocation"}),
            sessions={"child"},
        )
        assert len(cuts) == 1
        cut_idx = cuts[0][0]

        clock = _MutableClock()
        tag = uuid.uuid4().hex[:8]
        parent_id, child_id = f"parent-{tag}", f"child-{tag}"
        async with _store_pair(case, clock=clock) as (store, open_handle):
            await _pause_hierarchy(
                store,
                clock=clock,
                parent_id=parent_id,
                child_id=child_id,
                register_environment=True,
            )
            closer_store = await open_handle()
            closer_app = _make_app(
                closer_store,
                clock=clock,
                register_environment=True,
            )
            await _run_cut_close(closer_app, closer_store, session_id=parent_id, kill_at=cut_idx)

            clock.advance(timedelta(hours=1))
            sweeper_store = await open_handle()
            sweeper_app = _make_app(
                sweeper_store,
                clock=clock,
                register_agent=False,
                register_environment=False,
            )

            first_results = await _run_sweep(sweeper_app, sweep)
            assert first_results
            await _assert_session_settled_and_released(sweeper_store, child_id)
            await _assert_session_settled_and_released(sweeper_store, parent_id)

            second_results = await _run_sweep(sweeper_app, sweep)
            assert second_results == []

    asyncio.run(scenario())


@pytest.mark.parametrize("sweep", _SWEEPS)
def test_sweep_skips_cut_close_while_recovery_claim_is_live(tmp_path, sweep) -> None:
    """While another recovery holds an unexpired claim on the failed session, sweeps skip it."""

    case = ("sqlite", tmp_path, None)

    async def scenario() -> None:
        trace = await _record_close_trace(case, with_child=False)
        # Cut right after fence_run_and_transform_checkpoint succeeds, when both
        # incomplete_session_recovery_claim is active and active_invocation_execution_profile
        # is bound at the live claim's run_epoch.
        fence_indices = [
            idx
            for idx, name, sid in trace
            if name == "fence_run_and_transform_checkpoint" and sid == "parent"
        ]
        assert fence_indices
        cut_idx = fence_indices[0] + 1

        clock = _MutableClock()
        parent_id = f"parent-{uuid.uuid4().hex[:8]}"
        async with _store_pair(case, clock=clock) as (store, open_handle):
            await _pause_hierarchy(
                store,
                clock=clock,
                parent_id=parent_id,
                child_id=None,
            )
            closer_store = await open_handle()
            closer_app = _make_app(closer_store, clock=clock)
            await _run_cut_close(closer_app, closer_store, session_id=parent_id, kill_at=cut_idx)

            sweeper_store = await open_handle()
            sweeper_app = _make_app(sweeper_store, clock=clock)
            cut_checkpoint = await sweeper_store.load_checkpoint(parent_id)
            assert cut_checkpoint is not None
            assert "incomplete_session_recovery_claim" in cut_checkpoint

            # Clock has not advanced: claim is still live.
            live_results = await _run_sweep(sweeper_app, sweep)
            assert live_results
            assert any(
                IncompleteSessionRecoveryAction.SKIPPED_ACTIVE in res.actions
                for res in live_results
            ), f"Expected SKIPPED_ACTIVE while claim is live, got: {live_results}"
            checkpoint = await sweeper_store.load_checkpoint(parent_id)
            session = await sweeper_store.load(parent_id)
            assert session is not None
            profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
            assert profile is not None
            assert not active_invocation_execution_profile_is_released(
                profile, session_id=session.id, run_epoch=session.run_epoch
            )

            # Once the claim expires, the sweep finishes and releases the run.
            clock.advance(timedelta(hours=1))
            after_results = await _run_sweep(sweeper_app, sweep)
            assert after_results
            await _assert_session_settled_and_released(sweeper_store, parent_id)
            assert await _run_sweep(sweeper_app, sweep) == []

    asyncio.run(scenario())


@pytest.mark.parametrize("cut", ["before_settlement", "before_claim_release"])
@pytest.mark.parametrize("with_environment", [True, False])
def test_recover_abandoned_with_terminal_tasks_finishes_cut_abandoned_model_call(
    tmp_path, monkeypatch, cut, with_environment
) -> None:
    """recover_abandoned_sessions(abandon_sessions_of_terminal_tasks=True) finishes an
    abandoned-in-model-call session cut before settlement or claim release and converges."""

    from tests.runtime.test_orphaned_session_reconciliation import (
        _application,
        _budget,
        _failure,
        _lost_model_call,
        _model_orphan,
        _orphan,
        _require_abandoned_model_call,
        _slot,
        _stores,
    )

    db_path = tmp_path / "cayu.db"
    database_url = f"sqlite:///{db_path}"
    _model_orphan(tmp_path, database_url)

    stage_holder: dict[str, Any] = {}

    async def prepare_stage() -> None:
        stores = _stores(database_url, db_path)
        try:
            stage_holder["stage"] = await _lost_model_call(stores.session_store)
        finally:
            await stores.close()

    asyncio.run(prepare_stage())

    if cut == "before_claim_release":
        _orphan(db_path, "scan", database_url=database_url, entry="_run_abandoner")

    async def scenario() -> None:
        stores = _stores(database_url, db_path)
        store = stores.session_store
        try:
            if cut == "before_settlement":
                without = _application(store, budget_policy=_budget())

                async def stopped(_session_id: str) -> None:
                    raise RuntimeError("stopped before the model call settled")

                monkeypatch.setattr(
                    without._session_recovery, "settle_released_open_interaction", stopped
                )
                await without.reconcile_orphaned_sessions(inactive_for_seconds=0)
                await without.aclose()
            else:
                await asyncio.sleep(1.5)

            assert (await store.load("scan")).status is SessionStatus.FAILED
            assert await store.load_active_model_completion_stage("scan") is not None

            sweeper = _application(
                store,
                environment=_slot() if with_environment else None,
                task_store=InMemoryTaskStore(),
                budget_policy=_budget(),
            )
            try:
                first = await sweeper.recover_abandoned_sessions(
                    inactive_for_seconds=0,
                    abandon_sessions_of_terminal_tasks=True,
                )
                assert first
                assert all(
                    IncompleteSessionRecoveryAction.FAILED not in res.actions for res in first
                ), [res.message for res in first]
                await _require_abandoned_model_call(
                    stores, stage_holder["stage"], await _failure(store, "scan")
                )
                await _assert_session_settled_and_released(store, "scan")

                second = await sweeper.recover_abandoned_sessions(
                    inactive_for_seconds=0,
                    abandon_sessions_of_terminal_tasks=True,
                )
                assert second == (), second
            finally:
                await sweeper.aclose()
        finally:
            await stores.close()

    asyncio.run(scenario())
