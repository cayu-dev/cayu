"""A sweep reads a failed session again only when it changed, and misses nothing that is owed."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import shutil
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.late_copy_back_support import Worker
from tests.core.test_close_below_finished_children import _below, _cleaned
from tests.core.test_close_leaves_forks_alone import MESSAGES, _in_world, _World
from tests.core.test_delete_a_session_that_waits_on_a_subagent import _below as _subagent_of
from tests.core.test_delete_a_session_that_waits_on_a_subagent import _waits
from tests.core.test_files_of_a_lost_run import LOST, _files, _lose, _owes, equip
from tests.core.test_files_of_a_lost_run import tasks as lost_run_tasks  # noqa: F401
from tests.core.test_late_copy_back import workers as workers
from tests.core.test_session_execution_presence import _stores
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.runtime.test_orphaned_session_reconciliation import (
    _profile_app,
    _profile_tool,
    _ProfileClock,
    _RecoverableSlot,
    _request,
    _slot,
    _tool_call_events,
    _WorkerDied,
)

from cayu import EventType, RunRequest, SessionStatus
from cayu.environments import Environment
from cayu.runtime import _failed_session_debts, _session_abandonment
from cayu.sessions import InMemorySessionStore
from cayu.sessions.queries import SessionQuery
from cayu.storage.sqlite import SQLiteSessionStore

BACKENDS = ["memory", "sqlite", "postgres"]
RULES = _failed_session_debts.FAILED_SESSION_RULES


async def _fails(world, session_id):
    world.model.steps = ["raise"]
    stream = world.model.stream

    async def down(request):
        raise RuntimeError("The provider is down.")
        yield

    world.model.stream = down
    try:
        request = RunRequest(agent_name="writer", session_id=session_id, messages=MESSAGES)
        _ = [event async for event in world.app.run(request)]
    finally:
        world.model.stream = stream
    assert await world.status(session_id) is SessionStatus.FAILED


class _Reads:
    """Counts what the sweeps read."""

    def __init__(self, world, monkeypatch):
        self.world, self.calls = world, Counter()
        for name in ("load", "load_checkpoint", "load_checkpoints", "query_events"):
            real = getattr(world.store, name)

            def counted(name, real):
                @functools.wraps(real)
                async def read(*args, **kwargs):
                    self.calls[name] += 1
                    return await real(*args, **kwargs)

                return read

            monkeypatch.setattr(world.store, name, counted(name, real))

    async def of(self, sweep):
        self.calls.clear()
        await sweep(self.world)
        return sum(self.calls.values())


async def _reconciles(world):
    return await world.app.reconcile_orphaned_sessions(inactive_for_seconds=0)


async def _recovers(world):
    return await world.app.recover_abandoned_sessions(inactive_for_seconds=0)


async def _recovers_of_terminal_tasks(world):
    return await world.app.recover_abandoned_sessions(
        inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=True
    )


SWEEPS = [_reconciles, _recovers, _recovers_of_terminal_tasks]


async def _listed(store, *, rules=RULES):
    page = await store._look_at_failed_sessions(SessionQuery(), rules=rules)
    return page.stamps


@pytest.mark.parametrize("sweep", SWEEPS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_sweep_reads_what_owes_nothing_once(
    backend, sweep, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        await _fails(world, "source")
        await _below(world, "child", None, "ask_user", status=SessionStatus.INTERRUPTED)
        await world.app.close_session("child", reason="No longer needed.")
        reads = _Reads(world, monkeypatch)
        assert await reads.of(sweep) > 0
        for again in SWEEPS:
            assert await reads.of(again) == 0
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


async def _writes_checkpoint(store):
    await store.transform_checkpoint("source", lambda _, checkpoint: {**checkpoint, "job": 1})


async def _execute(store, *statements):
    """As any program that shares the database would, whatever version of Cayu it has."""

    if isinstance(store, SQLiteSessionStore):
        for statement in statements:
            store._connection.execute(statement)
        store._connection.commit()
        return
    async with store._connection() as connection, connection.cursor() as cursor:
        for statement in statements:
            await cursor.execute(statement)
        await connection.commit()


async def _changes_status(store):
    if isinstance(store, InMemorySessionStore):
        for before, after in (
            (SessionStatus.FAILED, SessionStatus.RUNNING),
            (SessionStatus.RUNNING, SessionStatus.FAILED),
        ):
            await store.transition_status("source", from_statuses={before}, to_status=after)
        return
    await _execute(
        store,
        "UPDATE cayu_sessions SET status = 'running' WHERE id = 'source'",
        "UPDATE cayu_sessions SET status = 'failed' WHERE id = 'source'",
    )


async def _moves_epoch(store):
    if isinstance(store, InMemorySessionStore):
        pytest.skip("Nothing but a run moves it there.")
    await _execute(
        store,
        "UPDATE cayu_sessions SET run_epoch = run_epoch + 1 WHERE id = 'source'",
        "UPDATE cayu_sessions SET run_epoch = run_epoch - 1 WHERE id = 'source'",
    )


@pytest.mark.parametrize("change", [_writes_checkpoint, _changes_status, _moves_epoch])
@pytest.mark.parametrize("when", ["before the look", "during the look", "after the look"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_changed_session_is_looked_at_again(backend, when, change, request, sqlite_resources):
    async def scenario(world):
        store = world.store
        await _fails(world, "source")
        assert set(await _listed(store)) == {"source"}
        if when == "before the look":
            await change(store)
        stamps = await _listed(store)
        assert stamps == await _listed(store), "an unchanged session keeps its stamp"
        if when == "during the look":
            await change(store)
        before = await store.load("source")
        await store._settle_failed_session_looks(stamps, rules=RULES)
        assert await store.load("source") == before
        assert set(await _listed(store)) == ({"source"} if when == "during the look" else set())
        if when == "after the look":
            await change(store)
            [stamp] = (await _listed(store)).values()
            assert stamp not in stamps.values()
        if backend == "postgres":
            await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.parametrize("backend", BACKENDS)
def test_new_rules_look_at_every_session_again(backend, request, sqlite_resources):
    async def scenario(world):
        await _fails(world, "source")
        await world.store._settle_failed_session_looks(await _listed(world.store), rules=RULES)
        assert not await _listed(world.store)
        stamps = await _listed(world.store, rules=RULES + 1)
        await world.store._settle_failed_session_looks(stamps, rules=RULES + 1)
        assert not await _listed(world.store, rules=RULES + 1)
        assert not await _listed(world.store)
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_old_stamped_session_stays_listed_until_settled(backend, request, sqlite_resources):
    async def scenario(world):
        await _fails(world, "source")
        stamps = await _listed(world.store)
        assert set(stamps) == {"source"}
        await _age_session(world.store, "source", days=10)
        assert await _listed(world.store) == stamps
        await world.store._settle_failed_session_looks(stamps, rules=RULES)
        assert not await _listed(world.store)
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.parametrize("stamped", [False, True])
def test_a_session_that_is_being_written_gets_no_stamp(stamped, request, sqlite_resources):
    """Its writer can't see a stamp that is set beside it, so it couldn't clear it."""

    async def scenario(world):
        await _fails(world, "source")
        if stamped:
            assert set(await _listed(world.store)) == {"source"}
        async with world.store._connection() as writer, writer.cursor() as cursor:
            await cursor.execute("SELECT 1 FROM cayu_sessions WHERE id = 'source' FOR UPDATE")
            await cursor.execute(
                "UPDATE cayu_checkpoints SET state = state || '{}' WHERE session_id = 'source'"
            )
            page = await asyncio.wait_for(
                world.store._look_at_failed_sessions(SessionQuery(), rules=RULES), 30
            )
            assert [session.id for session in page.sessions] == ["source"]
            assert page.stamps == {}
            await writer.commit()
        assert set(await _listed(world.store)) == {"source"}
        await _cleaned(world)

    _in_world(scenario, "postgres", request, sqlite_resources)


def test_a_look_holds_no_lock_when_it_returns(request, sqlite_resources):
    """What finishes the session next locks it on another connection."""

    async def scenario(world):
        await _fails(world, "source")
        for _ in range(2):
            assert set(await _listed(world.store)) == {"source"}
            async with world.store._connection() as other, other.cursor() as cursor:
                await cursor.execute(
                    "SELECT 1 FROM cayu_sessions WHERE id = 'source' FOR UPDATE NOWAIT"
                )
                await other.rollback()
        await _cleaned(world)

    _in_world(scenario, "postgres", request, sqlite_resources)


def test_two_looks_at_once_both_leave_the_session_to_be_settled(request, sqlite_resources):
    async def scenario(world):
        await _fails(world, "source")
        for _ in range(20):
            looks = await asyncio.gather(*(_listed(world.store) for _ in range(4)))
            # One that met the other's lock leaves the session out of its stamps.
            assert {stamp for stamps in looks for stamp in stamps.values()} == {
                (await _listed(world.store))["source"]
            }
        await world.store._settle_failed_session_looks(await _listed(world.store), rules=RULES)
        assert not await _listed(world.store)
        await _cleaned(world)

    _in_world(scenario, "postgres", request, sqlite_resources)


@pytest.mark.parametrize("stamped", [(), ("source",), ("source", "other")])
def test_a_sweep_does_not_wait_for_who_changes_a_session(
    stamped, monkeypatch, request, sqlite_resources
):
    """Whether none, one or all of the page have the stamp of an earlier look."""

    async def scenario(world):
        abandonment = world.app._session_abandonment

        async def stops(*_arguments, **_options):
            raise ConnectionError("The process is gone.")

        for name in ("source", "other"):
            await world.source(name)
            await _below(world, f"{name}-child", name, "ask_user", status=SessionStatus.INTERRUPTED)
            with monkeypatch.context() as stopping:
                stopping.setattr(abandonment, "_close_below", stops)
                with pytest.raises(ConnectionError):
                    await world.app.close_session(name, reason="No longer needed.")
        assert set(await _listed(world.store)) == {"source", "other"}
        for name in {"source", "other"} - set(stamped):
            await _execute(
                world.store, f"UPDATE cayu_sessions SET failure_look = 0 WHERE id = '{name}'"
            )
        async with world.store._connection() as writer, writer.cursor() as cursor:
            await cursor.execute(
                "SELECT id FROM cayu_sessions WHERE status = 'failed' AND failure_look < 0"
            )
            assert {row[0] for row in await cursor.fetchall()} == set(stamped)
            await cursor.execute("SELECT 1 FROM cayu_sessions WHERE id = 'source' FOR UPDATE")
            for sweep in (_reconciles, _recovers):
                swept = asyncio.create_task(sweep(world))
                done, _ = await asyncio.wait({swept}, timeout=60)
                if not done:
                    # Before the test fails: the sweep can't even be cancelled until then.
                    await writer.rollback()
                await swept
                assert done, "The sweep waited for the session's writer."
            assert await world.status("other-child") is SessionStatus.FAILED
            assert await world.status("source-child") is SessionStatus.INTERRUPTED
            await writer.rollback()
        assert "source" in await _listed(world.store)
        await _recovers(world)
        assert await world.status("source-child") is SessionStatus.FAILED
        await _recovers(world)
        assert not await _listed(world.store)
        for name in ("source-child", "source", "other-child", "other"):
            await world.store.delete_session(name)

    _in_world(scenario, "postgres", request, sqlite_resources)


def test_a_checkpoint_write_leaves_the_row_of_a_running_session_alone(request, sqlite_resources):
    async def scenario(world):
        store = world.store
        await _fails(world, "source")

        async def version():
            async with store._connection() as connection, connection.cursor() as cursor:
                await cursor.execute(
                    "SELECT xmin::text, ctid::text FROM cayu_sessions WHERE id = 'source'"
                )
                return await cursor.fetchone()

        async def written():
            before = await version()
            async with store._connection() as connection, connection.cursor() as cursor:
                await cursor.execute(
                    "UPDATE cayu_checkpoints SET state = state || '{}' WHERE session_id = 'source'"
                )
                await connection.commit()
            return before != await version()

        assert not await written()
        await _listed(store)
        assert await written()
        assert not await written()
        await _cleaned(world)

    _in_world(scenario, "postgres", request, sqlite_resources)


def test_held_calls_that_are_not_withdrawn_are_owed_without_a_close(request, sqlite_resources):
    async def scenario(world):
        await _fails(world, "source")
        await world.store.transform_checkpoint(
            "source", lambda _, checkpoint: {**checkpoint, "held_tool_calls_taken": ["call"]}
        )
        session = await world.store.load("source")
        checkpoint = await world.store.load_checkpoint("source")
        assert "abandoned_session" not in checkpoint
        assert _failed_session_debts.owes_by_checkpoint(session, checkpoint) is True
        del checkpoint["held_tool_calls_taken"]
        assert _failed_session_debts.owes_by_checkpoint(session, checkpoint) is False

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize(
    ("after_stop", "reach", "owed"),
    [
        (True, {}, True),
        (True, {"reattaches": True}, True),
        # Nothing is owed, but its history has to say so.
        (True, {"reattaches": False}, None),
        (False, {"reattaches": True}, False),
    ],
)
def test_files_of_a_lost_run_are_owed_without_a_close(
    after_stop, reach, owed, request, sqlite_resources
):
    unsaved = {
        "version": 1,
        "environment_name": "sync",
        "binding_generation_id": "generation",
        "bind_id": "bind",
        "operation_key": "operation",
        "owed_after_stop": after_stop,
        **reach,
    }

    async def scenario(world):
        await _fails(world, "source")
        session = await world.store.load("source")
        assert _failed_session_debts.owes_by_checkpoint(session, {"unsaved_bind": unsaved}) is owed

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("sweep", [_reconciles, _recovers])
def test_a_sweep_that_cannot_reach_the_files_leaves_them_to_one_that_can(
    workers, sweep, monkeypatch
):
    """Nothing in the session changes between the two."""

    async def scenario():
        await _lose(workers, "model").close()
        with monkeypatch.context() as patch:
            patch.setattr(Worker, "register_sandbox", lambda self: None)
            elsewhere = equip(workers(), "model")
        async with asyncio.timeout(60):
            while (
                await elsewhere.store._inspect_session_execution_owner(elsewhere.session_id)
            ).state != "owner_lost":
                await asyncio.sleep(0.1)
        await elsewhere.app.close_session(elsewhere.session_id, reason="No longer needed.")
        for _ in range(2):
            await sweep(elsewhere)
        checkpoint = await elsewhere.store.load_checkpoint(elsewhere.session_id)
        assert {"abandoned_session", "unsaved_bind"} <= checkpoint.keys()
        assert "pending_completion_finalization" not in checkpoint
        assert _files(elsewhere) == {"kept.txt": "kept"}
        await elsewhere.close()

        worker = equip(workers(), "model")
        await _recovers(worker)
        assert _files(worker) == LOST
        assert not await _owes(worker)
        await worker.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


def test_a_store_without_looks_lists_as_before(monkeypatch, request, sqlite_resources):
    async def declines(self, query, **_):
        return None

    async def scenario(world):
        monkeypatch.setattr(InMemorySessionStore, "_look_at_failed_sessions", declines)
        await _fails(world, "source")
        reads = _Reads(world, monkeypatch)
        for sweep in SWEEPS:
            assert await reads.of(sweep) == await reads.of(sweep) > 0

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("sweep", SWEEPS)
def test_a_checkpoint_that_cannot_be_read_hides_no_other(
    sweep, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        for name in ("source", "other"):
            await _fails(world, name)
        store = world.app._session_abandonment._session_store
        one, several = store.load_checkpoint, store.load_checkpoints

        async def load_checkpoint(session_id):
            if session_id == "source":
                raise ValueError("unreadable")
            return await one(session_id)

        async def load_checkpoints(session_ids):
            if "source" in session_ids:
                raise ValueError("unreadable")
            return await several(session_ids)

        monkeypatch.setattr(store, "load_checkpoint", load_checkpoint, raising=False)
        monkeypatch.setattr(store, "load_checkpoints", load_checkpoints, raising=False)
        await sweep(world)
        assert set(await _listed(world.store)) == {"source"}

    _in_world(scenario, "memory", request, sqlite_resources)


def test_a_session_whose_subagent_is_open_is_looked_at_until_that_ends(
    monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        source = await _waits(world, "subagent", "ask_user")
        subagent = await _subagent_of(world, source)
        abandonment = world.app._session_abandonment

        async def stops(*_arguments, **_options):
            raise ConnectionError("The process is gone.")

        with monkeypatch.context() as stopping:
            stopping.setattr(abandonment, "_close_below", stops)
            with pytest.raises(ConnectionError):
                await world.app.close_session(source, reason="No longer needed.")
        assert await world.status(source) is SessionStatus.FAILED
        assert await world.status(subagent) is SessionStatus.INTERRUPTED
        # As one that names nothing below it, because its close was of an earlier version.
        with monkeypatch.context() as earlier:
            earlier.setattr(_session_abandonment, "_owed_below", lambda _record: [])
            await _recovers(world)
            assert source in await _listed(world.store)
        await _recovers(world)
        await _recovers(world)
        types = [event.type for event in await world.store.load_events(source)]
        assert types.count(EventType.TOOL_CALL_FAILED) == 1
        await _recovers(world)
        assert not await _listed(world.store)

    _in_world(scenario, "memory", request, sqlite_resources)


_READS = (
    "load",
    "list",
    "query",
    "get",
    "supports",
    "count",
    "close",
    "inspect",
    "require",
    "read",
)


class _Killed(Exception):
    pass


def _dies_before_write(store_type, number, patch):
    """Let such a store make that many writes and then no more; returns their count."""

    writes = Counter()

    def write(real):
        @functools.wraps(real)
        async def guarded(*args, **kwargs):
            if writes["all"] >= number:
                raise _Killed
            writes["all"] += 1
            return await real(*args, **kwargs)

        return guarded

    for name in dir(store_type):
        real = inspect.getattr_static(store_type, name)
        if inspect.iscoroutinefunction(real) and not name.startswith(("_", *_READS)):
            patch.setattr(store_type, name, write(real))
    return writes


def _copied(store):
    """A store with the same records, as another process would open it."""

    copied = InMemorySessionStore()
    records = {name: value for name, value in vars(store).items() if name != "_session_usage_cache"}
    vars(copied).update(copy.deepcopy(records))
    return copied


@pytest.mark.parametrize("part", range(4))
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_close_killed_before_any_write_is_finished_by_the_sweep(
    backend, part, monkeypatch, tmp_path
):
    """Only the closed session says so: no sweep looks for it through what is open below."""

    async def before():
        store = InMemorySessionStore()
        if backend == "sqlite":
            store = SQLiteSessionStore(tmp_path / "opened.sqlite")
        world = _World(store)
        await world.source()
        await _below(world, "child", "source", "answer")
        for name, parent in (("low", "child"), ("middle", "source")):
            await _below(world, name, parent, "ask_user", status=SessionStatus.INTERRUPTED)
        await world.app.aclose()
        if backend == "sqlite":
            await store.close()
        return store

    async def killed_before(number):
        database = tmp_path / f"{number}.sqlite"
        if backend == "sqlite":
            shutil.copy(tmp_path / "opened.sqlite", database)
            world = _World(SQLiteSessionStore(database))
        else:
            world = _World(_copied(opened))
        with monkeypatch.context() as patch:
            writes = _dies_before_write(type(world.store), number, patch)
            with contextlib.suppress(Exception):
                await world.app.close_session("source", reason="No longer needed.")
            # Nothing of the process outlives it, or it goes on saying that it's there.
            left = asyncio.all_tasks() - {asyncio.current_task()}
            for task in left:
                task.cancel()
            await asyncio.gather(*left, return_exceptions=True)
        ended = await world.status("source") is SessionStatus.FAILED
        if backend == "sqlite":
            await world.store.close()
            world.store = SQLiteSessionStore(database)
        after = _World(world.store)
        await (_recovers if number % 2 else _reconciles)(after)
        # What the process had claimed when it died is left alone until the claim lapses.
        world.store._ownership_clock = lambda: datetime.now(UTC) + timedelta(hours=1)
        for _ in range(2):
            await _recovers(after)
        for name in ("source", "low", "middle"):
            status = SessionStatus.FAILED if ended else SessionStatus.INTERRUPTED
            assert await after.status(name) is status, (number, name)
            types = [event.type for event in await world.store.load_events(name)]
            assert types.count(EventType.SESSION_FAILED) == ended, (number, name)
        assert await after.status("child") is SessionStatus.COMPLETED
        await _recovers(after)
        for name in await _listed(world.store):
            # Its recovery had published all of it and died before it let go.
            session = await world.store.load(name)
            checkpoint = await world.store.load_checkpoint(name)
            assert _failed_session_debts.owes_by_checkpoint(session, checkpoint), (number, name)
        await after.app.aclose()
        if backend == "sqlite":
            await world.store.close()
        return ended, writes["all"] < number

    opened = asyncio.run(before())
    kills = []
    # Until the close makes fewer writes than that. The parts share them out between them.
    while not kills or not kills[-1][1]:
        # Each in a loop of its own: a killed process leaves nothing in the next one's context.
        kills.append(asyncio.run(killed_before(part + 4 * len(kills))))
    assert sum(ended for ended, _ in kills) > 1
    assert kills[0][0] is (part > 0)


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_sweep_that_is_stopped_goes_on_where_it_was(
    backend, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        names = [f"failed-{number}" for number in range(3)]
        for name in names:
            await _fails(world, name)
        store = world.app._session_abandonment._session_store
        look = store._look_at_failed_sessions
        pages = []

        async def one_at_a_time(query, **options):
            if len(pages) == 2:
                raise ConnectionError("The process is gone.")
            page = await look(query.model_copy(update={"limit": 1}), **options)
            pages.extend(page.sessions)
            return page

        with monkeypatch.context() as stopping:
            stopping.setattr(store, "_look_at_failed_sessions", one_at_a_time, raising=False)
            with pytest.raises(ConnectionError):
                await _reconciles(world)
        assert set(await _listed(world.store)) == set(names) - {session.id for session in pages}
        for name in names:
            await world.store.delete_session(name)

    _in_world(scenario, backend, request, sqlite_resources)


async def _expire_owner(store, session_id):
    if isinstance(store, (InMemorySessionStore, SQLiteSessionStore)):
        store._ownership_clock = lambda: datetime.now(UTC) + timedelta(hours=1)
        return
    await _execute(
        store,
        "UPDATE cayu_session_execution_owners SET owner_json = "
        "jsonb_set(owner_json, '{lease_expires_at}', '\"2020-01-01T00:00:00+00:00\"') "
        f"WHERE session_id = '{session_id}'",
    )


async def _age_session(store, session_id, *, days):
    old_at = datetime.now(UTC) - timedelta(days=days)
    if isinstance(store, InMemorySessionStore):
        session = store._sessions[session_id]
        store._sessions[session_id] = session.model_copy(update={"updated_at": old_at})
        return
    await _execute(
        store,
        f"UPDATE cayu_sessions SET updated_at = '{old_at.isoformat()}' WHERE id = '{session_id}'",
    )


def _allocation_app(store, clock, factory):
    return _profile_app(
        store,
        clock=clock,
        tool=_profile_tool(identity=None, crash=False),
        provider=VersionedFakeProvider(_tool_call_events()),
        environment=factory,
    )


async def _count_store_reads(store, monkeypatch, sweep):
    """Count reads on ``store`` during ``sweep`` without turning it into a custom store."""

    reads, store_type = Counter(), type(store)

    def counted(name, real):
        @functools.wraps(real)
        async def read(*arguments, **options):
            reads[name] += 1
            return await real(*arguments, **options)

        return read

    with monkeypatch.context() as patch:
        for name in ("load", "load_checkpoint", "load_checkpoints", "query_events"):
            patch.setattr(store_type, name, counted(name, getattr(store_type, name)))
        await sweep()
    return sum(reads.values())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_sandbox_allocation_older_than_seven_days_is_reaped(
    backend, monkeypatch, request, sqlite_resources
):
    """A lost run's pending allocation is still reaped after a week, then idle sweeps read none."""

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, _):
            clock = _ProfileClock(datetime.now(UTC))
            environment = Environment(_slot().environment.spec)
            dying = _RecoverableSlot(environment, die=True)
            slot = _RecoverableSlot(environment)
            writer = _allocation_app(store, clock, dying)
            elsewhere = _allocation_app(store, clock, None)
            here = _allocation_app(store, clock, slot)
            try:
                with pytest.raises(_WorkerDied):
                    async for _ in writer.run(_request("source")):
                        pass
                await _expire_owner(store, "source")

                # A process without the environment abandons the session and stamps the look.
                for _ in range(2):
                    await elsewhere.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert (await store.load("source")).status is SessionStatus.FAILED
                assert slot.reaped == []

                # More than a week passes before a process with the environment sweeps.
                await _age_session(store, "source", days=10)
                assert (
                    await _count_store_reads(
                        store,
                        monkeypatch,
                        lambda: elsewhere.reconcile_orphaned_sessions(inactive_for_seconds=0),
                    )
                    == 0
                )

                await here.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert len(slot.reaped) == 1

                # The next sweep settles the session; later sweeps read nothing.
                await here.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert (
                    await _count_store_reads(
                        store,
                        monkeypatch,
                        lambda: here.reconcile_orphaned_sessions(inactive_for_seconds=0),
                    )
                    == 0
                )
                assert (
                    await _count_store_reads(
                        store,
                        monkeypatch,
                        lambda: elsewhere.reconcile_orphaned_sessions(inactive_for_seconds=0),
                    )
                    == 0
                )
                assert not await _listed(store)
            finally:
                for app in (writer, elsewhere, here):
                    await app.aclose()
                if backend == "postgres" and await store.load("source") is not None:
                    await store.delete_session("source")

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_idle_sweep_reads_zero_old_settled_failed_sessions(
    backend, monkeypatch, request, sqlite_resources
):
    """Many settled failed sessions older than a week cost zero reads on idle passes."""

    async def scenario(world):
        names = [f"old-failed-{number}" for number in range(6)]
        try:
            for name in names:
                await _fails(world, name)
                await _age_session(world.store, name, days=10)
            reads = _Reads(world, monkeypatch)
            assert await reads.of(_reconciles) > 0
            assert not await _listed(world.store)
            assert await reads.of(_reconciles) == 0
        finally:
            for name in names:
                if await world.store.load(name) is not None:
                    await world.store.delete_session(name)

    _in_world(scenario, backend, request, sqlite_resources)


def test_custom_store_without_looks_keeps_seven_day_cutoff(monkeypatch, request, sqlite_resources):
    """A store that keeps no failure-look marks still stops at the seven-day cutoff."""

    async def declines(self, query, **_):
        return None

    async def scenario():
        async with _stores("memory", request, sqlite_resources) as (store, _):
            monkeypatch.setattr(InMemorySessionStore, "_look_at_failed_sessions", declines)
            clock = _ProfileClock(datetime.now(UTC))
            environment = Environment(_slot().environment.spec)
            dying = _RecoverableSlot(environment, die=True)
            slot = _RecoverableSlot(environment)
            writer = _allocation_app(store, clock, dying)
            elsewhere = _allocation_app(store, clock, None)
            here = _allocation_app(store, clock, slot)
            try:
                for session_id in ("old-owed", "recent-owed"):
                    with pytest.raises(_WorkerDied):
                        async for _ in writer.run(_request(session_id)):
                            pass
                    await _expire_owner(store, session_id)
                await elsewhere.reconcile_orphaned_sessions(inactive_for_seconds=0)
                await _age_session(store, "old-owed", days=10)

                loaded_checkpoints: list[str] = []
                real_load_checkpoint = InMemorySessionStore.load_checkpoint

                async def tracked_load_checkpoint(self, session_id):
                    loaded_checkpoints.append(session_id)
                    return await real_load_checkpoint(self, session_id)

                with monkeypatch.context() as patch:
                    patch.setattr(InMemorySessionStore, "load_checkpoint", tracked_load_checkpoint)
                    await here.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert len(slot.reaped) == 1
                assert "recent-owed" in loaded_checkpoints
                assert "old-owed" not in loaded_checkpoints
            finally:
                for app in (writer, elsewhere, here):
                    await app.aclose()

    asyncio.run(scenario())


def _clone_memory_store(store: InMemorySessionStore) -> InMemorySessionStore:
    """Copy in-memory store records as a freshly started process would see them."""

    copied = InMemorySessionStore(ownership_clock=store._ownership_clock)
    skip = {"_lock", "_ownership_clock", "_session_usage_cache"}
    records = {name: value for name, value in vars(store).items() if name not in skip}
    vars(copied).update(copy.deepcopy(records))
    return copied


@pytest.mark.parametrize("crash_point", ["after_stamp_before_reap", "after_reap_before_settle"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_old_owed_failed_session_survives_crash_between_writes(
    backend, crash_point, monkeypatch, tmp_path
):
    """A crash after stamping or after reaping still finishes and settles an old owed session."""

    async def scenario():
        clock = _ProfileClock(datetime.now(UTC))
        environment = Environment(_slot().environment.spec)
        database = tmp_path / f"{crash_point}.sqlite"
        store = (
            InMemorySessionStore(ownership_clock=clock)
            if backend == "memory"
            else SQLiteSessionStore(database, ownership_clock=clock)
        )
        dying = _RecoverableSlot(environment, die=True)
        slot = _RecoverableSlot(environment)

        async def reopen(current_store):
            if backend == "sqlite":
                await current_store.close()
                return SQLiteSessionStore(database, ownership_clock=clock)
            return _clone_memory_store(current_store)

        writer = _allocation_app(store, clock, dying)
        elsewhere = _allocation_app(store, clock, None)
        try:
            with pytest.raises(_WorkerDied):
                async for _ in writer.run(_request("source")):
                    pass
            clock.advance(600)
            for _ in range(2):
                await elsewhere.reconcile_orphaned_sessions(inactive_for_seconds=0)
            await _age_session(store, "source", days=10)
        finally:
            await writer.aclose()
            await elsewhere.aclose()

        store = await reopen(store)
        crashing = _allocation_app(store, clock, slot)
        try:
            if crash_point == "after_stamp_before_reap":

                async def dies(*_args, **_kwargs):
                    raise _WorkerDied

                with monkeypatch.context() as patch:
                    patch.setattr(crashing._session_abandonment, "_finish", dies)
                    with pytest.raises(_WorkerDied):
                        await crashing.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert slot.reaped == []
            else:
                await crashing.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert len(slot.reaped) == 1

                async def dies_settling(self, *_args, **_kwargs):
                    raise _WorkerDied

                with monkeypatch.context() as patch:
                    patch.setattr(type(store), "_settle_failed_session_looks", dies_settling)
                    with pytest.raises(_WorkerDied):
                        await crashing.reconcile_orphaned_sessions(inactive_for_seconds=0)
        finally:
            await crashing.aclose()

        store = await reopen(store)
        assert set(await _listed(store)) == {"source"}
        recovered = _allocation_app(store, clock, slot)
        try:
            await recovered.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert len(slot.reaped) == 1
            if crash_point == "after_stamp_before_reap":
                await recovered.reconcile_orphaned_sessions(inactive_for_seconds=0)

            assert (
                await _count_store_reads(
                    store,
                    monkeypatch,
                    lambda: recovered.reconcile_orphaned_sessions(inactive_for_seconds=0),
                )
                == 0
            )
            assert not await _listed(store)
        finally:
            await recovered.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
