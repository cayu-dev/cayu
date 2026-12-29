"""A sweep that can't reach a session's environment leaves its cleanup to one that can."""

from __future__ import annotations

import asyncio
import functools
import inspect
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.runtime.test_orphaned_session_reconciliation import (
    _ENVIRONMENT,
    _profile_app,
    _profile_tool,
    _ProfileClock,
    _RecoverableSlot,
    _request,
    _slot,
    _tool_call_events,
    _WorkerDied,
)
from tests.runtime.test_orphaned_session_reconciliation import database_url as database_url

from cayu import EventType, SessionStatus
from cayu.environments import Environment
from cayu.runtime._failed_session_debts import FAILED_SESSION_RULES
from cayu.sessions import EventQuery
from cayu.sessions.queries import SessionQuery
from cayu.storage import PostgresSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteSessionStore

SWEEPS = ("reconcile_orphaned_sessions", "recover_abandoned_sessions")
SQLITE = pytest.mark.parametrize("database_url", ["sqlite"], indirect=True)


class _Slot(_RecoverableSlot):
    away = False

    async def reap_allocation(self, request, allocation):
        if self.away:
            raise ConnectionError("The provider is away.")
        await super().reap_allocation(request, allocation)


class _World:
    """A run whose worker died while it made its sandbox, and two applications that sweep."""

    def __init__(self, url, path):
        self.clock = _ProfileClock(datetime.now(UTC))
        self.store = (
            PostgresSessionStore(url, schema_mode=SchemaMode.VALIDATE)
            if url.startswith("postgres")
            else SQLiteSessionStore(path, ownership_clock=self.clock)
        )
        environment = Environment(_slot().environment.spec)
        self.dying = _RecoverableSlot(environment, die=True)
        self.slot = _Slot(environment)
        self.here, self.elsewhere = self.application(self.slot), self.application(None)

    def application(self, factory):
        return _profile_app(
            self.store,
            clock=self.clock,
            tool=_profile_tool(identity=None, crash=False),
            provider=VersionedFakeProvider(_tool_call_events()),
            environment=factory,
        )

    async def lose_a_run(self):
        with pytest.raises(_WorkerDied):
            async for _ in self.application(self.dying).run(_request("source")):
                pass
        self.clock.advance(600)
        if isinstance(self.store, PostgresSessionStore):
            # Its clock is the database's.
            async with self.store._connection() as connection, connection.cursor() as cursor:
                await cursor.execute(
                    "UPDATE cayu_session_execution_owners SET owner_json = "
                    "jsonb_set(owner_json, '{lease_expires_at}', '\"2020-01-01T00:00:00+00:00\"')"
                )
                await connection.commit()

    def changes(self):
        """What the triggers do for any write of the session."""

        self.store._connection.execute("UPDATE cayu_sessions SET failure_look = 0")
        self.store._connection.commit()

    async def listed(self):
        page = await self.store._look_at_failed_sessions(SessionQuery(), rules=FAILED_SESSION_RULES)
        return [session.id for session in page.sessions]


def _in_world(url, tmp_path, scenario):
    async def run():
        world = _World(url, tmp_path / "sessions.sqlite")
        try:
            await world.lose_a_run()
            await scenario(world)
        finally:
            await world.store.close()

    asyncio.run(run())


async def _sweeps(application):
    for sweep in SWEEPS:
        await getattr(application, sweep)(inactive_for_seconds=0)


@pytest.mark.parametrize("before", ["nothing", "its worker dies", "the provider is away"])
def test_a_sandbox_is_removed_by_the_sweep_that_can(tmp_path, monkeypatch, database_url, before):
    async def scenario(world):
        if before == "its worker dies":

            async def dies(*_arguments, **_options):
                raise _WorkerDied

            with monkeypatch.context() as patch:
                patch.setattr(world.here._session_abandonment, "_finish", dies)
                with pytest.raises(_WorkerDied):
                    await world.here.reconcile_orphaned_sessions(inactive_for_seconds=0)
        elif before == "the provider is away":
            world.slot.away = True
            await _sweeps(world.here)
            world.slot.away = False
        for _ in range(2):
            await _sweeps(world.elsewhere)
        assert (await world.store.load("source")).status is SessionStatus.FAILED
        assert world.slot.reaped == []

        await _sweeps(world.here)
        assert len(world.slot.reaped) == 1
        await _sweeps(world.elsewhere)
        await _sweeps(world.here)
        assert not await world.listed()

    _in_world(database_url, tmp_path, scenario)


@SQLITE
def test_an_idle_pass_does_not_read_what_waits_elsewhere(tmp_path, monkeypatch, database_url):
    async def scenario(world):
        for _ in range(2):
            await _sweeps(world.elsewhere)
        reads, store_type = Counter(), type(world.store)

        def counted(name, real):
            async def read(*arguments, **options):
                reads[name] += 1
                return await real(*arguments, **options)

            return read

        with monkeypatch.context() as patch:
            for name in ("load", "load_checkpoint", "load_checkpoints", "query_events"):
                patch.setattr(store_type, name, counted(name, getattr(store_type, name)))
            await _sweeps(world.elsewhere)
            assert not reads
            assert await world.listed() == ["source"]
            # A change is looked at again.
            world.changes()
            await _sweeps(world.elsewhere)
            assert reads
        # So is a session whose environment has been registered since.
        world.elsewhere.register_environment_factory(world.slot.environment.spec, world.slot)
        await _sweeps(world.elsewhere)
        assert len(world.slot.reaped) == 1

    _in_world(database_url, tmp_path, scenario)


@SQLITE
@pytest.mark.parametrize(
    ("debt", "answer"),
    [
        ("pending_allocation_names", ("another-environment",)),
        ("has_unsettled_progress", True),
        ("prepare_terminal_binding_finalization", object()),
        ("prepare_terminal_binding_finalization", RuntimeError("It can't be read.")),
    ],
)
def test_a_cleanup_that_nobody_here_can_rule_out_is_not_settled(
    tmp_path, monkeypatch, database_url, debt, answer
):
    async def scenario(world):
        for _ in range(2):
            await _sweeps(world.here)
        assert not await world.listed()
        world.changes()

        async def answers(*_arguments, **_options):
            if isinstance(answer, Exception):
                raise answer
            return answer

        with monkeypatch.context() as patch:
            patch.setattr(world.elsewhere._environment_lifecycle, debt, answers)
            for _ in range(2):
                await _sweeps(world.elsewhere)
                assert await world.listed() == ["source"]

    _in_world(database_url, tmp_path, scenario)


OUT_OF_REACH = {
    "version": 1,
    "environment_name": _ENVIRONMENT,
    "binding_generation_id": "generation",
    "bind_id": "bind",
    "operation_key": "operation",
    "owed_after_stop": True,
    "reattaches": False,
}


async def _told(world):
    told = await world.store.query_events(
        EventQuery(session_id="source", event_type=EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED)
    )
    return [record.event.payload["error_type"] for record in told]


async def _loses_files_out_of_reach(world):
    """The recovery that failed the run was lost before it said so."""

    await _sweeps(world.here)
    await world.store.transform_checkpoint(
        "source", lambda _, checkpoint: {**checkpoint, "unsaved_bind": OUT_OF_REACH}
    )


@SQLITE
def test_files_out_of_reach_are_told_before_a_look_settles_the_session(tmp_path, database_url):
    async def scenario(world):
        await _loses_files_out_of_reach(world)
        for _ in range(3):
            await world.here.recover_abandoned_sessions(inactive_for_seconds=0)
        assert await _told(world) == ["WorkspaceOutOfReach"]
        assert not await world.listed()

    _in_world(database_url, tmp_path, scenario)


@SQLITE
def test_a_sweep_only_reads_a_session_from_before_its_window(tmp_path, monkeypatch, database_url):
    """It reads it once, and leaves what is owed to the sweep without a window."""

    async def scenario(world):
        await _loses_files_out_of_reach(world)
        long_ago = (datetime.now(UTC) - timedelta(days=30)).isoformat()
        world.store._connection.execute("UPDATE cayu_sessions SET updated_at = ?", (long_ago,))
        world.changes()
        calls, store_type = Counter(), type(world.store)

        def counted(name, real):
            @functools.wraps(real)
            async def call(*arguments, **options):
                calls[name] += 1
                return await real(*arguments, **options)

            return call

        with monkeypatch.context() as patch:
            for name in dir(store_type):
                real = inspect.getattr_static(store_type, name)
                if inspect.iscoroutinefunction(real) and not name.startswith("_"):
                    patch.setattr(store_type, name, counted(name, real))
            await world.here.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert calls["load_checkpoints"]
            assert all(name.startswith(("load", "list", "query", "read")) for name in calls), calls
            calls.clear()
            await world.here.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert not {name for name in calls if name.startswith(("load", "query"))}
        assert not await _told(world)
        assert await world.listed() == ["source"]

        for _ in range(2):
            await world.here.recover_abandoned_sessions(inactive_for_seconds=0)
        assert await _told(world) == ["WorkspaceOutOfReach"]
        assert not await world.listed()

    _in_world(database_url, tmp_path, scenario)


@SQLITE
def test_only_what_needs_an_environment_waits_for_it(tmp_path, database_url):
    marker = {
        "version": 1,
        "outcome": "failed",
        "task_id": None,
        "environment_name": _ENVIRONMENT,
        "binding_generation_id": "generation",
        "bind_id": "bind",
        "execution_profile_fingerprint": "a" * 64,
        "binding_state": {},
    }
    cases = [
        ({}, (False, False)),
        ({"pending_completion_finalization": marker}, (True, True)),
        # Only its task is still to be told.
        (
            {"pending_completion_finalization": {**marker, "copy_back_ended": "saved"}},
            (True, False),
        ),
        (
            {"pending_completion_finalization": marker, "held_tool_calls_taken": ["call"]},
            (True, False),
        ),
    ]

    async def scenario(world):
        await _sweeps(world.elsewhere)
        session = await world.store.load("source")
        for checkpoint, (owes, waits) in cases:
            look = await world.elsewhere._session_abandonment._look(
                session, checkpoint, finishes=True
            )
            assert look == (owes, frozenset({_ENVIRONMENT} if waits else ())), checkpoint

    _in_world(database_url, tmp_path, scenario)
