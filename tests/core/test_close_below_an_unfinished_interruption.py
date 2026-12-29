"""A close, and sessions below it whose interruption a recovery left unfinished."""

from __future__ import annotations

import asyncio
import functools
import inspect
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_close_and_what_moves_below import _ends_with_its_process, _Stopped
from tests.core.test_close_leaves_forks_alone import IDENTITY, MESSAGES, _World

from cayu import EventType, RunRequest, SessionStatus
from cayu.sessions import IncompleteSessionRecoveryRequest, SessionStatusConflict
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.storage import PostgresSessionStore, SQLiteSessionStore, _postgres_locked_reads
from cayu.storage.migrations import SchemaMode
from cayu.tools.base import Tool, ToolEffect, ToolSpec

BACKENDS = ["sqlite", "postgres"]
NAMES = ("low", "child", "other", "source")
MARKER, CLAIM = "pending_session_interrupt", "incomplete_session_recovery_claim"
ENDINGS = {EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED}
_WRITES = ("append", "apply", "claim", "fence", "publish", "release", "reserve", "settle")
_WRITES += ("transform", "transition", "update", "_claim_session", "_renew_session")
_WRITES += ("_release_session",)


class _Dies(Tool):
    spec = ToolSpec(
        name="dies",
        description="The process ends while it calls this tool.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        execution_profile_identity=IDENTITY,
    )

    def __init__(self, process):
        self.process = process

    async def run(self, ctx, args):
        self.process.gone = True
        raise _Stopped


class _Process:
    """One process of several on a database. Once it is gone, it writes nothing."""

    def __init__(self, store, clock):
        self.store, self.gone, self.goes_after = store, False, None
        self.world = _World(store, _Dies(self), clock=clock)

    async def recovers(self, name, *, until):
        """Recover a session, and be gone once ``until`` says so of its checkpoint."""

        async def reached():
            session = await self.store.load(name)
            return until(session.status, await self.store.load_checkpoint(name))

        await self.store.load(name)  # Its connections aren't part of what ends with it.
        self.goes_after = reached
        assert await _ends_with_its_process(
            self.world.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=name, inactive_for_seconds=0)
            )
        )


def _ends_with(processes, method, within):
    """A store's write, for a process that may be gone before or right after it."""

    @functools.wraps(method)
    async def call(store, *args, **options):
        process = next((one for one in processes if one.store is store), None)
        if process is None or within.get():
            return await method(store, *args, **options)
        if process.gone:
            raise _Stopped
        token = within.set(True)
        try:
            result = await method(store, *args, **options)
            if process.goes_after is not None and await process.goes_after():
                process.gone = True
        finally:
            within.reset(token)
        if process.gone:
            raise _Stopped
        return result

    return call


@asynccontextmanager
async def _database(backend, request, tmp_path, monkeypatch):
    """Opens processes on one database, whose clock is some hours on by then."""

    opened, within = [], ContextVar("within", default=False)
    kind = SQLiteSessionStore if backend == "sqlite" else PostgresSessionStore
    for name, method in inspect.getmembers(kind, inspect.iscoroutinefunction):
        if name.startswith(_WRITES):
            monkeypatch.setattr(kind, name, _ends_with(opened, method, within))

    ahead = timedelta(0)
    store_now = _postgres_locked_reads.decode_store_now
    monkeypatch.setattr(
        _postgres_locked_reads, "decode_store_now", lambda row: store_now(row) + ahead
    )

    def clock():
        return datetime.now(UTC) + ahead

    def process(hours=0):
        nonlocal ahead
        ahead = timedelta(hours=hours)
        if backend == "sqlite":
            store = SQLiteSessionStore(tmp_path / "sessions.db", ownership_clock=clock)
        else:
            dsn = request.getfixturevalue("postgres_dsn")
            store = PostgresSessionStore(dsn, min_size=2, max_size=2, schema_mode=SchemaMode.CREATE)
        opened.append(_Process(store, clock))
        return opened[-1]

    try:
        yield process
        if backend == "postgres":  # The tests on a server share its tables.
            store = process(4).store
            for name in NAMES:
                if await store.load(name) is not None:
                    await store.delete_session(name)
    finally:
        for one in opened:
            one.gone = False
            one.goes_after = None
            with suppress(_Stopped):  # What ended it is raised once more.
                await one.world.app.aclose()
            await one.store.close()


async def _grown(process, *, below_a_finished):
    """A source with an open child and one, maybe lower, that a recovery left half interrupted.

    That recovery's process went one hour on, so its claim is still held then, and not later.
    """

    first = process()
    await first.world.source()
    await first.world.source("other", parent="source")
    parent = "source"
    if below_a_finished:
        first.world.model.steps = ["answer"]
        request = RunRequest(
            agent_name="writer", session_id="child", parent_session_id="source", messages=MESSAGES
        )
        _ = [event async for event in first.world.app.run(request)]
        parent = "child"
    await first.world.source("low", parent=parent)
    assert await _ends_with_its_process(first.world.resume("low", "dies"))
    await process(1).recovers(
        "low", until=lambda status, held: status is SessionStatus.INTERRUPTED and MARKER in held
    )


async def _stored(store):
    return [
        (await store.load(name), await store.load_checkpoint(name), await store.load_events(name))
        for name in ("source", "other", "low")
    ]


async def _ends(store):
    return [event.type for event in await store.load_events("low") if event.type in ENDINGS][-2:]


async def _closes(process):
    return await process.world.app.close_session("source", reason="No longer needed.")


async def _all_closed(store):
    for name in ("source", "other", "low"):
        assert (await store.load(name)).status is SessionStatus.FAILED
    assert await _ends(store) == [EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED]
    record = (await store.load_checkpoint("source"))["abandoned_session"]
    assert record["open_below"] == []


WHERE = pytest.mark.parametrize("below_a_finished", [False, True], ids=["child", "below finished"])


@pytest.mark.parametrize("backend", BACKENDS)
@WHERE
def test_a_close_is_refused_before_anything_is_closed(
    backend, below_a_finished, request, tmp_path, monkeypatch
):
    async def scenario():
        async with _database(backend, request, tmp_path, monkeypatch) as process:
            await _grown(process, below_a_finished=below_a_finished)
            soon = process(1)
            before = await _stored(soon.store)
            with pytest.raises(SessionStatusConflict, match="^Session 'low', .* isn't finished"):
                await _closes(soon)
            assert await _stored(soon.store) == before
            later = process(2)
            await _closes(later)
            await _all_closed(later.store)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@WHERE
def test_a_close_says_what_stays_open_when_somebody_takes_it_after_the_checks(
    backend, below_a_finished, request, tmp_path, monkeypatch
):
    """The others are closed, and the record still owes this one."""

    async def scenario():
        async with _database(backend, request, tmp_path, monkeypatch) as process:
            await _grown(process, below_a_finished=below_a_finished)
            closer, other = process(2), process(2)
            abandonment = closer.world.app._session_abandonment
            close_below = abandonment._close_below
            was = (await other.store.load_checkpoint("low"))[CLAIM]

            async def taken_first(*args, **options):
                await other.recovers("low", until=lambda _status, held: held.get(CLAIM) != was)
                return await close_below(*args, **options)

            with monkeypatch.context() as taking:
                taking.setattr(abandonment, "_close_below", taken_first)
                with pytest.raises(
                    SessionStatusConflict,
                    match=r"^The session is closed, .* except for 1\. Session 'low' .*repeat",
                ):
                    await _closes(closer)
            store = closer.store
            for name in ("source", "other"):
                assert (await store.load(name)).status is SessionStatus.FAILED
            assert (await store.load("low")).status is SessionStatus.INTERRUPTED
            record = (await store.load_checkpoint("source"))["abandoned_session"]
            assert "low" in [one["session_id"] for one in record["open_below"]]
            # It still is, for who repeats the close and for the sweep.
            with pytest.raises(SessionStatusConflict, match="^The session is closed, .*'low'"):
                await _closes(closer)
            swept = await closer.world.app.recover_abandoned_sessions(inactive_for_seconds=0)
            [found] = [one for one in swept if one.session_id == "source"]
            assert found.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            later = process(3)
            await _closes(later)
            await _all_closed(later.store)

    asyncio.run(scenario())
