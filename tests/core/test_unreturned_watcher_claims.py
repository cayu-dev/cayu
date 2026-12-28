"""A watcher claim that was committed but never returned spends no attempt."""

import asyncio
import os
import socket
from datetime import timedelta
from uuid import uuid4

import psycopg
import pytest

from cayu.applications import CayuApp
from cayu.events import Event
from cayu.observability.watchers import (
    EventWatcher,
    EventWatcherClaim,
    EventWatcherDeliveryStatus,
    EventWatcherState,
)
from cayu.runtime._event_watcher_delivery import EventWatcherSupervisor
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import EventRecord, SessionIdentity
from cayu.sessions.requests import RunRequest
from cayu.storage import (
    PostgresEventWatcherStore,
    SQLiteEventWatcherStore,
    open_application_stores,
)
from cayu.storage import event_watchers_postgres as events_module
from cayu.storage.migrations import SchemaMode

RECORD = EventRecord(
    sequence=1, event=Event(id="event-1", type="custom.wake", session_id="watched")
)


class _HeldClaim:
    """Holds the store's next claim after its COMMIT, until the claim is cancelled."""

    def __init__(self, monkeypatch, store) -> None:
        self.committed = asyncio.Event()
        claiming = False
        commit = psycopg.AsyncConnection.commit
        upsert = store._upsert_watcher_state

        async def upserted(cur, state):
            nonlocal claiming
            await upsert(cur, state)
            claiming = state.pending_claim_id is not None and not self.committed.is_set()

        async def committed(connection):
            nonlocal claiming
            await commit(connection)
            if claiming:
                claiming = False
                self.committed.set()
                await asyncio.Event().wait()

        monkeypatch.setattr(store, "_upsert_watcher_state", upserted)
        monkeypatch.setattr(psycopg.AsyncConnection, "commit", committed)


@pytest.fixture
def run_with_stores(request):
    """Run a check with two workers' stores and the name of a watcher only it uses."""

    def run(check) -> None:
        dsn = request.getfixturevalue("postgres_dsn")

        async def scenario() -> None:
            stores = [
                PostgresEventWatcherStore(dsn, schema_mode=SchemaMode.CREATE) for _ in range(2)
            ]
            try:
                for store in stores:
                    await store.list_watchers()
                await check(*stores, f"watcher-{uuid4().hex}")
            finally:
                for store in stores:
                    await store.close()

        asyncio.run(scenario())

    return run


def _claim(store, name, *, max_attempts=3):
    return store.claim_event(
        watcher_name=name, record=RECORD, lease_seconds=300, max_attempts=max_attempts
    )


def _delivery(state: EventWatcherState) -> EventWatcherState:
    """What a claim changes and a give-back has to restore."""

    return state.model_copy(update={"updated_at": None, "queries": None})


async def _fail_once(store, name) -> None:
    await store.mark_failure(await _claim(store, name), error="first failure", max_attempts=3)


async def _app(store) -> CayuApp:
    sessions = InMemorySessionStore()
    await sessions.create(
        RunRequest(agent_name="test", session_id="watched", messages=[]),
        identity=SessionIdentity(provider_name="fake", model="fake"),
    )
    await sessions.append_event("watched", RECORD.event)
    return CayuApp(session_store=sessions, event_watcher_store=store, enable_logging=False)


async def _until(condition) -> None:
    async with asyncio.timeout(30):
        while not await condition():
            await asyncio.sleep(0.02)


@pytest.mark.parametrize("ending", ["cancelled", "limit"])
@pytest.mark.parametrize("failed_before", [False, True], ids=["first", "retry"])
def test_an_event_whose_claim_was_lost_is_still_delivered(
    ending, failed_before, monkeypatch, run_with_stores
) -> None:
    async def check(store, peer, name) -> None:
        attempts = []

        async def handler(context) -> None:
            attempts.append(context.attempt)
            if failed_before and len(attempts) == 1:
                raise ValueError("first failure")

        # No attempt is left over: one that counted by mistake loses the event.
        watcher = EventWatcher(
            name=name, query=EventQuery(), handler=handler, max_attempts=2 if failed_before else 1
        )
        app, other = await _app(store), await _app(peer)
        if failed_before:
            await app.run_event_watchers([watcher])
        before = await peer.load_state(name)
        with monkeypatch.context() as patch:
            held = _HeldClaim(patch, store)
            wait = asyncio.wait

            async def wait_for_store(tasks, *, timeout=None, **kwargs):
                """The limit for a store call passes once the claim has committed."""

                if timeout != 30.0:
                    return await wait(tasks, timeout=timeout, **kwargs)
                passed = asyncio.create_task(held.committed.wait())
                try:
                    done, pending = await wait(
                        {*tasks, passed}, timeout=30, return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    passed.cancel()
                return done - {passed}, pending - {passed}

            if ending == "limit":
                patch.setattr(asyncio, "wait", wait_for_store)
            running = asyncio.create_task(app.run_event_watchers([watcher]))
            await asyncio.wait_for(held.committed.wait(), timeout=30)
            if ending == "cancelled":
                assert (await peer.load_state(name)).pending_attempt == before.pending_attempt + 1
                running.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await running
            else:
                [result] = await asyncio.wait_for(running, timeout=30)
                assert "TimeoutError" in result.error or "deadline" in result.error
            assert await app.drain_event_watchers(timeout_s=30)
        assert _delivery(await peer.load_state(name)) == _delivery(before)
        [result] = await other.run_event_watchers([watcher])
        assert [d.status for d in result.deliveries] == [EventWatcherDeliveryStatus.SUCCEEDED]
        assert attempts == ([1, 2] if failed_before else [1])

    run_with_stores(check)


@pytest.mark.parametrize("ending", ["committed", "rolled-back"])
@pytest.mark.parametrize("failed_before", [False, True], ids=["new-watcher", "retry"])
def test_a_claim_still_committing_when_its_connection_drops_is_given_back(
    failed_before, ending, monkeypatch, request, run_with_stores
) -> None:
    """PostgreSQL has the COMMIT, and holds it, when the claiming worker loses the connection."""

    lock = uuid4().int % 2**62
    trigger = f"hold_{uuid4().hex}"

    async def check(store, peer, name) -> None:
        if failed_before:
            await _fail_once(peer, name)
        before = await peer.load_state(name)
        dsn = request.getfixturevalue("postgres_dsn")
        async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as holder:
            # A deferred constraint trigger runs inside COMMIT.
            await holder.execute(
                f"CREATE FUNCTION {trigger}() RETURNS trigger LANGUAGE plpgsql AS "
                f"$$ BEGIN PERFORM pg_advisory_xact_lock({lock}); RETURN NULL; END $$"
            )
            await holder.execute(
                f"CREATE CONSTRAINT TRIGGER {trigger} AFTER INSERT OR UPDATE "
                "ON cayu_event_watcher_state DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
                f"WHEN (NEW.delivery_status = 'leased' AND NEW.watcher_name = '{name}') "
                f"EXECUTE FUNCTION {trigger}()"
            )
            committing = []
            commit = psycopg.AsyncConnection.commit

            async def recorded(connection):
                committing.append(connection)
                await commit(connection)

            async def held_backend() -> int | None:
                row = await (
                    await holder.execute(
                        "SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                        "AND ((classid::bigint << 32) | objid::bigint) = %s",
                        (lock,),
                    )
                ).fetchone()
                return None if row is None else row[0]

            async def gone() -> bool:
                row = await holder.execute(
                    "SELECT 1 FROM pg_stat_activity WHERE pid = %s", (backend,)
                )
                return await row.fetchone() is None

            async def given_back() -> bool:
                return not store._give_backs._tasks

            try:
                await holder.execute("SELECT pg_advisory_lock(%s)", (lock,))
                with monkeypatch.context() as patch:
                    patch.setattr(psycopg.AsyncConnection, "commit", recorded)
                    claiming = asyncio.create_task(_claim(store, name))
                    await _until(held_backend)
                    backend = await held_backend()
                    with socket.socket(fileno=os.dup(committing[-1].fileno())) as wire:
                        wire.shutdown(socket.SHUT_RDWR)
                    # The caller leaves while the server still holds the COMMIT.
                    with pytest.raises(psycopg.OperationalError):
                        await asyncio.wait_for(claiming, timeout=30)
                assert await held_backend() == backend
                assert not await given_back()
                if ending == "rolled-back":
                    await holder.execute("SELECT pg_terminate_backend(%s)", (backend,))
                    await _until(gone)
                await holder.execute("SELECT pg_advisory_unlock(%s)", (lock,))
                await _until(given_back)
                assert _delivery(await peer.load_state(name)) == _delivery(before)
                listed = name in [state.watcher_name for state in await peer.list_watchers()]
                assert listed == (failed_before or ending == "committed")
                claim = await _claim(peer, name)
                assert claim.attempt == (2 if failed_before else 1)
            finally:
                await holder.execute("SELECT pg_advisory_unlock_all()")
                await holder.execute(f"DROP FUNCTION {trigger} CASCADE")

    run_with_stores(check)


@pytest.mark.parametrize("since", ["claimed", "forgotten"])
def test_a_give_back_after_the_lease_changes_nothing_another_worker_did(
    since, monkeypatch, run_with_stores
) -> None:
    async def check(store, peer, name) -> None:
        late = timedelta()
        database_now = PostgresEventWatcherStore._watcher_database_now

        async def now(cur):
            return await database_now(cur) + late

        for each in (store, peer):
            monkeypatch.setattr(each, "_watcher_database_now", now)
        held = _HeldClaim(monkeypatch, store)
        claiming = asyncio.create_task(_claim(store, name))
        await asyncio.wait_for(held.committed.wait(), timeout=30)
        assert await _claim(peer, name) is None
        late = timedelta(seconds=301)
        if since == "forgotten":
            assert await peer.forget_watcher(name)
        else:
            newer = await _claim(peer, name)
            assert isinstance(newer, EventWatcherClaim) and newer.attempt == 2
        left = [state for state in await peer.list_watchers() if state.watcher_name == name]
        claiming.cancel()
        with pytest.raises(asyncio.CancelledError):
            await claiming
        assert not store._give_backs._tasks
        assert left == [s for s in await peer.list_watchers() if s.watcher_name == name]
        if since == "claimed":
            delivered = await peer.mark_success(newer)
            assert delivered.status is EventWatcherDeliveryStatus.SUCCEEDED

    run_with_stores(check)


def test_a_store_that_closes_first_gives_back_a_cancelled_claim(
    monkeypatch, run_with_stores
) -> None:
    async def check(store, peer, name) -> None:
        held = _HeldClaim(monkeypatch, store)
        claiming = asyncio.create_task(_claim(store, name, max_attempts=1))
        await asyncio.wait_for(held.committed.wait(), timeout=30)
        claiming.cancel()
        # The claim has not seen its cancellation yet when the store begins to close.
        await asyncio.wait_for(store.close(), timeout=30)
        assert claiming.done()
        assert (await _claim(peer, name, max_attempts=1)).attempt == 1

    run_with_stores(check)


def test_closing_twice_at_once_waits_for_the_same_give_back(monkeypatch, run_with_stores) -> None:
    async def check(store, peer, name) -> None:
        held = _HeldClaim(monkeypatch, store)
        claiming = asyncio.create_task(_claim(store, name, max_attempts=1))
        await asyncio.wait_for(held.committed.wait(), timeout=30)
        claiming.cancel()
        await asyncio.wait_for(asyncio.gather(store.close(), store.close()), timeout=30)
        assert claiming.done()
        assert (await _claim(peer, name, max_attempts=1)).attempt == 1

    run_with_stores(check)


def test_stores_that_share_a_pool_give_back_before_it_closes(
    tmp_path, monkeypatch, request, run_with_stores
) -> None:
    async def check(_store, peer, name) -> None:
        stores = open_application_stores(
            request.getfixturevalue("postgres_url"), sqlite_path=tmp_path / "unused.sqlite"
        )
        store = stores.event_watcher_store
        await store.list_watchers()
        held = _HeldClaim(monkeypatch, store)
        claiming = asyncio.create_task(_claim(store, name, max_attempts=1))
        await asyncio.wait_for(held.committed.wait(), timeout=30)
        claiming.cancel()
        await asyncio.wait_for(stores.close(), timeout=30)
        assert claiming.done()
        assert (await _claim(peer, name, max_attempts=1)).attempt == 1

    run_with_stores(check)


def test_closing_ends_when_the_database_does_not_answer(monkeypatch, run_with_stores) -> None:
    async def check(store, peer, name) -> None:
        held = _HeldClaim(monkeypatch, store)
        answer = asyncio.Event()
        commit = psycopg.AsyncConnection.commit

        async def unanswered(connection):
            try:
                await commit(connection)
            except asyncio.CancelledError:
                await answer.wait()  # As psycopg waits for a cancelled statement.
                raise

        monkeypatch.setattr(psycopg.AsyncConnection, "commit", unanswered)
        monkeypatch.setattr(store._pool, "timeout", 0.2)
        claiming = asyncio.create_task(_claim(store, name))
        await asyncio.wait_for(held.committed.wait(), timeout=30)
        claiming.cancel()
        await asyncio.wait_for(store.close(), timeout=30)
        assert not claiming.done()
        answer.set()
        with pytest.raises(asyncio.CancelledError):
            await claiming
        assert (await peer.load_state(name)).pending_attempt == 1

    run_with_stores(check)


def test_closing_the_store_ends_a_give_back_that_still_waits(request, run_with_stores) -> None:
    async def check(store, peer, name) -> None:
        before = await store.load_state(name)
        claim = await _claim(store, name)
        async with await psycopg.AsyncConnection.connect(
            request.getfixturevalue("postgres_dsn")
        ) as holder:
            await holder.execute(
                "SELECT 1 FROM cayu_event_watcher_state WHERE watcher_name = %s FOR UPDATE",
                (name,),
            )
            lost = events_module._CommittingClaim(before=before, claim=claim)
            await asyncio.wait_for(store._give_back_unreturned_claim(lost), timeout=30)
            assert store._give_backs._tasks
            await asyncio.wait_for(store.close(), timeout=30)
            assert not store._give_backs._tasks
        assert (await peer.load_state(name)).pending_claim_id == claim.claim_id

    run_with_stores(check)


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("moment", ["as-it-returns", "before-the-handler"])
def test_a_returned_claim_counts_when_the_caller_is_cancelled_before_its_handler(
    backend, moment, tmp_path, monkeypatch, request
) -> None:
    async def scenario() -> None:
        store = (
            SQLiteEventWatcherStore(tmp_path / "watchers.sqlite")
            if backend == "sqlite"
            else PostgresEventWatcherStore(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
        )
        name = f"returned-{uuid4().hex}"
        calls = []
        watcher = EventWatcher(name=name, query=EventQuery(), handler=calls.append)
        app = await _app(store)
        claim_event = store.claim_event
        run = EventWatcherSupervisor.run

        async def returned(**kwargs):
            claim = await claim_event(**kwargs)
            running.cancel()
            return claim

        async def handed_over(supervisor, **kwargs):
            running.cancel()
            return await run(supervisor, **kwargs)

        try:
            if moment == "as-it-returns":
                monkeypatch.setattr(store, "claim_event", returned)
            else:
                monkeypatch.setattr(EventWatcherSupervisor, "run", handed_over)
            running = asyncio.create_task(app.run_event_watchers([watcher]))
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(running), timeout=30)
            await app.drain_event_watchers(timeout_s=30)
            state = await store.load_state(name)
            assert state.delivery_status is EventWatcherDeliveryStatus.LEASED
            assert state.pending_attempt == 1
            assert calls == []
        finally:
            await store.close()

    asyncio.run(scenario())
