"""Abandoning a session without its environment finishes in one call after a cut recovery."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.environments.test_sandbox_discard_steps import _after_each_commit
from tests.runtime.runtime_provider_support import VersionedFakeProvider

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    EnvironmentSpec,
)
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    EventOrder,
    EventQuery,
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    InMemorySessionStore,
)
from cayu.sessions.interactions import INTERACTION_LIFECYCLE_EVENT_TYPES
from cayu.sessions.records import SessionStatusConflict
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteSessionStore

CLAIM = "incomplete_session_recovery_claim"
ENVIRONMENT_NAME = "isolated-workspace"
SESSION_ID = "cut-short-abandon"
REASON = "No longer needed."
UNFINISHED = {"pending_session_interrupt", "session_run_operation"}
ENDINGS = {EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED}
_STORE_READ_PREFIXES = (
    "load",
    "list",
    "query",
    "count",
    "get",
    "has",
    "inspect",
    "find",
    "read",
    "check",
    "close",
    "aclose",
)


class _ProcessKilled(BaseException):
    """Simulated sudden process loss that prevents any further store writes."""


class _ExternalWorkTool(Tool):
    spec = ToolSpec(
        name="deliver",
        description="Run an external action.",
        input_schema={"type": "object"},
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=1024,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:cut-short-abandon-deliver",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
        del ctx, args
        self.started.set()
        await asyncio.Event().wait()
        return ToolResult(content="unreachable")


_ENVIRONMENT_IDENTITY = ExecutionProfileBehaviorIdentity(
    name="tests:cut-short-abandon-env",
    behavior_version="1",
    implementation_version="1",
)


def _environment_spec(name: str = ENVIRONMENT_NAME) -> EnvironmentSpec:
    return EnvironmentSpec(name=name, execution_profile_identity=_ENVIRONMENT_IDENTITY)


class _TrackedEnvironmentFactory(EnvironmentFactory):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:cut-short-abandon-factory",
        behavior_version="1",
        implementation_version="1",
    )

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        return EnvironmentFactoryResult(
            environment=Environment(_environment_spec(request.environment_name))
        )


def _build_app(
    store: Any,
    *events: ModelStreamEvent,
    tool: Tool | None = None,
    register_environment: bool = True,
    register_agent: bool = True,
    clock: Any = None,
) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False, clock=clock)
    provider = VersionedFakeProvider(list(events))
    provider.name = "fake"
    app.register_provider(provider, default=True)
    active_tool = tool or _ExternalWorkTool()
    if register_environment:
        app.register_environment_factory(
            _environment_spec(ENVIRONMENT_NAME),
            _TrackedEnvironmentFactory(),
        )
    if register_agent:
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[active_tool],
        )
    return app


def _copy_sqlite(source: Any, target: Any) -> Any:
    with (
        contextlib.closing(sqlite3.connect(source)) as current,
        contextlib.closing(sqlite3.connect(target)) as copied,
    ):
        current.backup(copied)
    return target


def _sqlite_at(path: Any, hours: int = 0, *, minutes: int = 0) -> SQLiteSessionStore:
    return SQLiteSessionStore(
        path,
        ownership_clock=lambda: datetime.now(UTC) + timedelta(hours=hours, minutes=minutes),
    )


async def _drain(stream: Any) -> None:
    async for _event in stream:
        pass


async def _ending_events(store: Any, session_id: str = SESSION_ID) -> list[EventType]:
    return [event.type for event in await store.load_events(session_id) if event.type in ENDINGS]


async def _latest_interaction_type(store: Any, session_id: str = SESSION_ID) -> EventType | None:
    records = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return records[0].event.type if records else None


async def _wait_until_tool_starts(turn: asyncio.Task[None], tool: _ExternalWorkTool) -> None:
    started_wait = asyncio.create_task(tool.started.wait())
    try:
        done, _ = await asyncio.wait(
            {turn, started_wait},
            timeout=30,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if turn in done:
            turn.result()
            raise AssertionError("Turn exited before the external tool started.")
        if started_wait not in done:
            raise TimeoutError("Timed out waiting for the external tool to start.")
    finally:
        started_wait.cancel()
        await asyncio.gather(started_wait, return_exceptions=True)


async def _cut_short_sqlite_copies(tmp_path: Any, *, later_turn: bool) -> list[Any]:
    """Capture the SQLite database after each distinct recovery commit."""

    running, lost = tmp_path / "running.db", tmp_path / "lost.db"
    store = SQLiteSessionStore(running)
    tool = _ExternalWorkTool()
    first = RunRequest(
        agent_name="assistant",
        session_id=SESSION_ID,
        environment_name=ENVIRONMENT_NAME,
        messages=[Message.text("user", "Start.")],
    )
    if later_turn:
        app = _build_app(
            store,
            ModelStreamEvent.text_delta("Ready."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        await _drain(app.run(first))
        await app.aclose()
    app = _build_app(
        store,
        ModelStreamEvent.tool_call(id="call_deliver", name="deliver", arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        tool=tool,
    )
    again = ResumeRequest(session_id=SESSION_ID, messages=[Message.text("user", "Deliver.")])
    turn = asyncio.create_task(_drain(app.resume(again) if later_turn else app.run(first)))
    await _wait_until_tool_starts(turn, tool)
    _copy_sqlite(running, lost)
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)
    await app.aclose()
    await store.close()

    taken: list[Any] = []
    seen: list[Any] = []
    store = _sqlite_at(lost, 1)

    async def note() -> None:
        loaded = await store.load(SESSION_ID)
        assert loaded is not None
        owner = (await store._inspect_session_execution_owner(SESSION_ID)).state
        held = sorted((await store.load_checkpoint(SESSION_ID)) or {})
        state = (loaded.status, owner == "unknown", held, await _ending_events(store))
        if state not in seen:
            seen.append(state)
            taken.append(_copy_sqlite(lost, tmp_path / f"after-{len(taken) + 1}.db"))

    app = _build_app(store, register_environment=True)
    with _after_each_commit(store, lost, note):
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=SESSION_ID, inactive_for_seconds=0)
        )
    await app.aclose()
    await store.close()
    return taken


def _install_write_kill_switch(
    store: Any,
    *,
    trigger_on: Any | None = None,
) -> tuple[contextlib.ExitStack, dict[str, bool]]:
    """Intercept store mutations so simulated process loss stops all later writes."""

    state = {"killed": False, "checking": False}
    stack = contextlib.ExitStack()
    patch = stack.enter_context(pytest.MonkeyPatch.context())
    store_cls = type(store)

    def _is_write_method(name: str) -> bool:
        if name.startswith("_"):
            return False
        return not name.startswith(_STORE_READ_PREFIXES)

    def _wrap(method_name: str, original: Any) -> Any:
        async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            if self is store and not state["checking"]:
                if state["killed"]:
                    raise _ProcessKilled(f"Blocked write after kill: {method_name}")
                if trigger_on is not None:
                    state["checking"] = True
                    try:
                        should_cut = await trigger_on(method_name, args, kwargs)
                    finally:
                        state["checking"] = False
                    if should_cut:
                        state["killed"] = True
                        raise _ProcessKilled(f"Cut before write: {method_name}")
            return await original(self, *args, **kwargs)

        return wrapped

    for name, member in inspect.getmembers(store_cls, inspect.iscoroutinefunction):
        if _is_write_method(name):
            patch.setattr(store_cls, name, _wrap(name, member))
    return stack, state


async def _prepare_cut_recovery_on_store(
    *,
    backend: str,
    tmp_path: Any,
    request: pytest.FixtureRequest,
    cut_stage: str,
    later_turn: bool = False,
    clock_box: list[datetime] | None = None,
) -> tuple[Any, list[datetime], Any]:
    """Produce a cut-short recovery state on memory, sqlite, or postgres.

    Returns ``(store, clock_box, reopen_fn)`` where ``clock_box[0]`` controls the
    store clock and ``reopen_fn()`` returns a fresh store handle at the current clock.
    """

    clock_box = clock_box if clock_box is not None else [datetime.now(UTC)]
    clock = lambda: clock_box[0]  # noqa: E731
    db_path = tmp_path / f"{backend}-{cut_stage}-{later_turn}.db"
    dsn: str | None = None

    if backend == "memory":
        memory_store = InMemorySessionStore(ownership_clock=clock)

        def open_store() -> Any:
            return memory_store

    elif backend == "sqlite":

        def open_store() -> Any:
            return SQLiteSessionStore(db_path, ownership_clock=clock)

    elif backend == "postgres":
        from cayu.storage.postgres import PostgresSessionStore

        dsn = request.getfixturevalue("postgres_test_dsn")

        def open_store() -> Any:
            return PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE, clock=clock)

    else:
        raise ValueError(f"Unsupported backend: {backend}")

    # Phase 1: run until external tool blocks, then simulate sudden process loss.
    store1 = open_store()
    first = RunRequest(
        agent_name="assistant",
        session_id=SESSION_ID,
        environment_name=ENVIRONMENT_NAME,
        messages=[Message.text("user", "Start.")],
    )
    if later_turn:
        intro_app = _build_app(
            store1,
            ModelStreamEvent.text_delta("Ready."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        await asyncio.create_task(_drain(intro_app.run(first)))
        await intro_app.aclose()

    tool = _ExternalWorkTool()
    app1 = _build_app(
        store1,
        ModelStreamEvent.tool_call(id="call_deliver", name="deliver", arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        tool=tool,
    )
    again = ResumeRequest(session_id=SESSION_ID, messages=[Message.text("user", "Deliver.")])

    with contextlib.ExitStack() as stack:
        kill_stack, kill_state = _install_write_kill_switch(store1)
        stack.enter_context(kill_stack)
        turn = asyncio.create_task(_drain(app1.resume(again) if later_turn else app1.run(first)))
        await _wait_until_tool_starts(turn, tool)
        kill_state["killed"] = True
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        with contextlib.suppress(_ProcessKilled):
            await app1.aclose()
    if backend != "memory":
        await store1.close()

    # Phase 2: advance clock by 1 hour and run recovery with environment registered,
    # cutting the process at the requested stage while the recovery claim is still stored.
    clock_box[0] = clock_box[0] + timedelta(hours=1)
    store2 = open_store()
    app2 = _build_app(store2, register_environment=True, clock=clock)

    async def _should_cut(method_name: str, _args: Any, _kwargs: Any) -> bool:
        loaded = await store2.load(SESSION_ID)
        if loaded is None or loaded.status is not SessionStatus.INTERRUPTED:
            return False
        checkpoint = (await store2.load_checkpoint(SESSION_ID)) or {}
        if CLAIM not in checkpoint:
            return False
        if cut_stage == "claim_and_pending_interrupt":
            # Stop right after INTERRUPTED + pending_session_interrupt are durable.
            return "pending_session_interrupt" in checkpoint
        if cut_stage == "claim_only":
            # Stop once session.interrupted is published and pending_session_interrupt is
            # cleared, right before the claim itself is released.
            return (
                "pending_session_interrupt" not in checkpoint
                and EventType.SESSION_INTERRUPTED in await _ending_events(store2)
            )
        raise ValueError(f"Unknown cut stage: {cut_stage}")

    with contextlib.ExitStack() as stack:
        kill_stack, _ = _install_write_kill_switch(store2, trigger_on=_should_cut)
        stack.enter_context(kill_stack)

        async def _run_recovery() -> None:
            await app2.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=SESSION_ID, inactive_for_seconds=0)
            )

        with pytest.raises(_ProcessKilled):
            await asyncio.create_task(_run_recovery())
        with contextlib.suppress(_ProcessKilled):
            await app2.aclose()
    if backend != "memory":
        await store2.close()

    # Verify the cut left the exact state expected.
    check_store = open_store()
    loaded = await check_store.load(SESSION_ID)
    checkpoint = (await check_store.load_checkpoint(SESSION_ID)) or {}
    assert loaded is not None and loaded.status is SessionStatus.INTERRUPTED
    assert CLAIM in checkpoint
    if cut_stage == "claim_and_pending_interrupt":
        assert "pending_session_interrupt" in checkpoint
    elif cut_stage == "claim_only":
        assert "pending_session_interrupt" not in checkpoint
        assert EventType.SESSION_INTERRUPTED in await _ending_events(check_store)
    return check_store, clock_box, open_store


@pytest.mark.parametrize("later_turn", [False, True], ids=["first-turn", "later-turn"])
@pytest.mark.parametrize(
    "inactive_for_seconds", [300, 0], ids=["default-inactive", "zero-inactive"]
)
def test_abandon_without_environment_finishes_every_cut_recovery_copy_in_one_call(
    tmp_path: Any,
    later_turn: bool,
    inactive_for_seconds: int,
) -> None:
    async def scenario() -> None:
        met: list[tuple[frozenset[str], bool]] = []
        for path in await _cut_short_sqlite_copies(tmp_path, later_turn=later_turn):
            store = _sqlite_at(path, 2)
            loaded = await store.load(SESSION_ID)
            assert loaded is not None
            if loaded.status is not SessionStatus.INTERRUPTED:
                await store.close()
                continue
            held = set((await store.load_checkpoint(SESSION_ID)) or {})
            met.append((frozenset(held & UNFINISHED), CLAIM in held))

            app = _build_app(store, register_environment=False)
            result = await app.abandon_session(
                SESSION_ID,
                reason=REASON,
                inactive_for_seconds=inactive_for_seconds,
            )
            assert result.status is SessionStatus.FAILED
            assert IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT in result.actions
            assert IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE in result.actions

            after = await store.load(SESSION_ID)
            assert after is not None and after.status is SessionStatus.FAILED
            after_checkpoint = (await store.load_checkpoint(SESSION_ID)) or {}
            assert not UNFINISHED.intersection(after_checkpoint)
            assert CLAIM not in after_checkpoint
            assert await _ending_events(store) == [
                EventType.SESSION_INTERRUPTED,
                EventType.SESSION_FAILED,
            ]
            assert await _latest_interaction_type(store) is EventType.INTERACTION_FAILED

            # A second call is idempotent and adds no duplicate events.
            second = await app.abandon_session(
                SESSION_ID,
                reason=REASON,
                inactive_for_seconds=inactive_for_seconds,
            )
            assert second.status is SessionStatus.FAILED
            assert second.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert await _ending_events(store) == [
                EventType.SESSION_INTERRUPTED,
                EventType.SESSION_FAILED,
            ]
            await app.aclose()
            await store.close()

        expected_states = (
            [
                (frozenset({"pending_session_interrupt", "session_run_operation"}), True),
                (frozenset({"pending_session_interrupt"}), True),
                (frozenset(), True),
                (frozenset(), False),
            ]
            if later_turn
            else [
                (frozenset({"pending_session_interrupt"}), True),
                (frozenset(), True),
                (frozenset(), False),
            ]
        )
        for expected in expected_states:
            assert expected in met, f"Expected cut state {expected} not seen in {met}"

    asyncio.run(scenario())


def test_abandon_without_environment_respects_unexpired_recovery_claim(tmp_path: Any) -> None:
    async def scenario() -> None:
        checked = 0
        for path in await _cut_short_sqlite_copies(tmp_path, later_turn=True):
            # Clock is at +1h + 3m: execution owner lease has lapsed, while the
            # 5-minute recovery claim is still unexpired.
            store = _sqlite_at(path, 1, minutes=3)
            before = await store.load(SESSION_ID)
            checkpoint = (await store.load_checkpoint(SESSION_ID)) or {}
            if (
                before is not None
                and before.status is SessionStatus.INTERRUPTED
                and CLAIM in checkpoint
            ):
                checked += 1
                app = _build_app(store, register_environment=False)
                result = await app.abandon_session(
                    SESSION_ID,
                    reason=REASON,
                    inactive_for_seconds=0,
                )
                assert result.status is SessionStatus.INTERRUPTED
                assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
                assert await store.load(SESSION_ID) == before
                await app.aclose()
            await store.close()
        assert checked >= 2

    asyncio.run(scenario())


def test_direct_recover_incomplete_session_without_environment_repairs_cut_copies(
    tmp_path: Any,
) -> None:
    async def scenario() -> None:
        checked = 0
        for path in await _cut_short_sqlite_copies(tmp_path, later_turn=True):
            store = _sqlite_at(path, 2)
            before = await store.load(SESSION_ID)
            checkpoint = (await store.load_checkpoint(SESSION_ID)) or {}
            if (
                before is not None
                and before.status is SessionStatus.INTERRUPTED
                and CLAIM in checkpoint
            ):
                checked += 1
                app = _build_app(store, register_environment=False)
                result = await app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(
                        session_id=SESSION_ID,
                        inactive_for_seconds=0,
                    )
                )
                assert result.status is SessionStatus.INTERRUPTED
                assert IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE in result.actions
                after = await store.load(SESSION_ID)
                assert after is not None and after.status is SessionStatus.INTERRUPTED
                after_checkpoint = (await store.load_checkpoint(SESSION_ID)) or {}
                assert CLAIM not in after_checkpoint
                assert not UNFINISHED.intersection(after_checkpoint)
                assert await _ending_events(store) == [EventType.SESSION_INTERRUPTED]
                await app.aclose()
            await store.close()
        assert checked >= 2

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize(
    "cut_stage",
    ["claim_and_pending_interrupt", "claim_only"],
    ids=["claim-and-marker", "claim-only"],
)
def test_abandon_without_environment_after_cut_recovery_across_backends(
    backend: str,
    cut_stage: str,
    tmp_path: Any,
    request: pytest.FixtureRequest,
) -> None:
    async def scenario() -> None:
        clock_override = [datetime.now(UTC)]
        with pytest.MonkeyPatch.context() as pg_patch:
            if backend == "postgres":
                from cayu.storage import _postgres_locked_reads as pg_locked_reads

                pg_patch.setattr(
                    pg_locked_reads,
                    "decode_store_now",
                    lambda _row: clock_override[0],
                )
            store, clock_box, open_store = await _prepare_cut_recovery_on_store(
                backend=backend,
                tmp_path=tmp_path,
                request=request,
                cut_stage=cut_stage,
                later_turn=True,
                clock_box=clock_override,
            )
            if backend != "memory":
                await store.close()

            # Advance clock another hour so the lost recovery's claim has expired.
            clock_box[0] = clock_box[0] + timedelta(hours=1)
            abandon_store = open_store()
            app = _build_app(abandon_store, register_environment=False, clock=lambda: clock_box[0])
            try:
                result = await asyncio.create_task(
                    app.abandon_session(
                        SESSION_ID,
                        reason=REASON,
                        inactive_for_seconds=300,
                    )
                )
                assert result.status is SessionStatus.FAILED
                assert IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT in result.actions
                assert IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE in result.actions

                loaded = await abandon_store.load(SESSION_ID)
                assert loaded is not None and loaded.status is SessionStatus.FAILED
                assert await _ending_events(abandon_store) == [
                    EventType.SESSION_INTERRUPTED,
                    EventType.SESSION_FAILED,
                ]
                assert await _latest_interaction_type(abandon_store) is EventType.INTERACTION_FAILED

                second = await asyncio.create_task(
                    app.abandon_session(
                        SESSION_ID,
                        reason=REASON,
                        inactive_for_seconds=300,
                    )
                )
                assert second.status is SessionStatus.FAILED
                assert second.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
                assert await _ending_events(abandon_store) == [
                    EventType.SESSION_INTERRUPTED,
                    EventType.SESSION_FAILED,
                ]
            finally:
                await app.aclose()
                if backend != "memory":
                    await abandon_store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("crash_after", ["pass1", "pass2"])
def test_abandon_without_environment_recovers_after_crash_between_passes(
    tmp_path: Any,
    crash_after: str,
) -> None:
    async def scenario() -> None:
        copies = await _cut_short_sqlite_copies(tmp_path, later_turn=False)
        target_path = None
        for path in copies:
            store = _sqlite_at(path, 2)
            loaded = await store.load(SESSION_ID)
            held = (await store.load_checkpoint(SESSION_ID)) or {}
            await store.close()
            if (
                loaded is not None
                and loaded.status is SessionStatus.INTERRUPTED
                and CLAIM in held
                and "pending_session_interrupt" in held
            ):
                target_path = path
                break
        assert target_path is not None

        # Simulate a process crash between pass 1 / pass 2 or between pass 2 / pass 3.
        store1 = _sqlite_at(target_path, 2)
        app1 = _build_app(store1, register_environment=False)
        original_abandon_without_env = app1._session_abandonment._abandon_without_environment
        original_recover = app1._session_recovery.recover_incomplete_session
        recover_calls = 0

        async def _crash_before_pass2(*args: Any, **kwargs: Any) -> Any:
            raise _ProcessKilled("Crash after pass 1 repair_owned")

        async def _crash_before_pass3(*args: Any, **kwargs: Any) -> Any:
            nonlocal recover_calls
            recover_calls += 1
            if recover_calls >= 2:
                raise _ProcessKilled("Crash after pass 2 abandon_without_environment")
            return await original_recover(*args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            if crash_after == "pass1":
                patch.setattr(
                    app1._session_abandonment,
                    "_abandon_without_environment",
                    _crash_before_pass2,
                )
            else:
                patch.setattr(
                    app1._session_abandonment,
                    "_abandon_without_environment",
                    original_abandon_without_env,
                )
                patch.setattr(
                    app1._session_recovery,
                    "recover_incomplete_session",
                    _crash_before_pass3,
                )
            with pytest.raises(_ProcessKilled):
                await app1.abandon_session(SESSION_ID, reason=REASON, inactive_for_seconds=300)
        await app1.aclose()
        await store1.close()

        # Verify intermediate durable state, then repeat abandon_session on a fresh app.
        store2 = _sqlite_at(target_path, 2)
        mid = await store2.load(SESSION_ID)
        assert mid is not None
        if crash_after == "pass1":
            assert mid.status is SessionStatus.INTERRUPTED
            assert CLAIM not in ((await store2.load_checkpoint(SESSION_ID)) or {})
            assert await _ending_events(store2) == [EventType.SESSION_INTERRUPTED]
        else:
            assert mid.status is SessionStatus.FAILED
            assert "abandoned_session" in ((await store2.load_checkpoint(SESSION_ID)) or {})
            assert await _ending_events(store2) == [EventType.SESSION_INTERRUPTED]

        app2 = _build_app(store2, register_environment=False)
        result = await app2.abandon_session(SESSION_ID, reason=REASON, inactive_for_seconds=0)
        assert result.status is SessionStatus.FAILED
        assert await _ending_events(store2) == [
            EventType.SESSION_INTERRUPTED,
            EventType.SESSION_FAILED,
        ]
        assert await _latest_interaction_type(store2) is EventType.INTERACTION_FAILED

        second = await app2.abandon_session(SESSION_ID, reason=REASON, inactive_for_seconds=0)
        assert second.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
        await app2.aclose()
        await store2.close()

    asyncio.run(scenario())


def test_abandon_without_environment_raises_conflict_if_session_changes_after_pass1(
    tmp_path: Any,
) -> None:
    async def scenario() -> None:
        copies = await _cut_short_sqlite_copies(tmp_path, later_turn=False)
        target_path = None
        for path in copies:
            store = _sqlite_at(path, 2)
            loaded = await store.load(SESSION_ID)
            held = (await store.load_checkpoint(SESSION_ID)) or {}
            await store.close()
            if (
                loaded is not None
                and loaded.status is SessionStatus.INTERRUPTED
                and CLAIM in held
                and "pending_session_interrupt" in held
            ):
                target_path = path
                break
        assert target_path is not None

        store = _sqlite_at(target_path, 2)
        app = _build_app(store, register_environment=False)
        original_recover = app._session_recovery.recover_incomplete_session

        async def _intervene_after_pass1(*args: Any, **kwargs: Any) -> Any:
            result = await original_recover(*args, **kwargs)
            # Simulate an intervening peer recovery running right after pass 1,
            # keeping status INTERRUPTED while advancing run_epoch beyond session.run_epoch + 2.
            current = await store.load(SESSION_ID)
            assert current is not None
            peer_app = _build_app(store, register_environment=True)
            try:
                await peer_app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(
                        session_id=SESSION_ID,
                        inactive_for_seconds=0,
                    )
                )
            finally:
                await peer_app.aclose()
            after = await store.load(SESSION_ID)
            assert after is not None
            assert after.status is SessionStatus.INTERRUPTED
            assert after.run_epoch > current.run_epoch
            return result

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                app._session_recovery,
                "recover_incomplete_session",
                _intervene_after_pass1,
            )
            with pytest.raises(
                SessionStatusConflict, match="Session changed before it was abandoned"
            ):
                await app.abandon_session(SESSION_ID, reason=REASON, inactive_for_seconds=300)

        await app.aclose()
        await store.close()

    asyncio.run(scenario())


def test_abandon_without_agent_or_environment_repairs_then_skips_unregistered_agent(
    tmp_path: Any,
) -> None:
    async def scenario() -> None:
        copies = await _cut_short_sqlite_copies(tmp_path, later_turn=False)
        target_path = None
        for path in copies:
            store = _sqlite_at(path, 2)
            loaded = await store.load(SESSION_ID)
            held = (await store.load_checkpoint(SESSION_ID)) or {}
            await store.close()
            if (
                loaded is not None
                and loaded.status is SessionStatus.INTERRUPTED
                and CLAIM in held
                and "pending_session_interrupt" in held
            ):
                target_path = path
                break
        assert target_path is not None

        store = _sqlite_at(target_path, 2)
        app = _build_app(store, register_environment=False, register_agent=False)
        first = await app.abandon_session(SESSION_ID, reason=REASON, inactive_for_seconds=300)
        assert first.status is SessionStatus.INTERRUPTED
        assert IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE in first.actions
        assert await _ending_events(store) == [EventType.SESSION_INTERRUPTED]

        second = await app.abandon_session(SESSION_ID, reason=REASON, inactive_for_seconds=0)
        assert second.status is SessionStatus.INTERRUPTED
        assert second.actions == (IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,)
        await app.aclose()
        await store.close()

    asyncio.run(scenario())
