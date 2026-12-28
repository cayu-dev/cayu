"""A delivery claim that commits after its caller stopped waiting is given back."""

import asyncio
import os
import socket
from uuid import uuid4

import psycopg
import pytest

import cayu.runtime._event_writer as event_writer_module
from cayu.budgets.base import InMemoryBudgetStore
from cayu.events import Event
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.sessions.event_delivery import PersistedEventSideEffectStatus
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest
from cayu.storage import _postgres_event_delivery as delivery_ops
from cayu.storage.migrations import SchemaMode
from cayu.storage.postgres import PostgresSessionStore
from cayu.storage.sqlite import SQLiteSessionStore


class _LateCommit:
    """Holds the next claim after its transaction has committed, until it is cancelled."""

    def __init__(self, monkeypatch, backend, store) -> None:
        self.committed = asyncio.Event()
        self._armed = backend == "sqlite"
        if backend == "sqlite":
            run_write = store._run_write

            async def committed_write(*args, **kwargs):
                result = await run_write(*args, **kwargs)
                await self._hold()
                return result

            monkeypatch.setattr(store, "_run_write", committed_write)
            return
        lease = delivery_ops._lease_claimable_delivery
        commit = psycopg.AsyncConnection.commit

        async def leased(*args, **kwargs):
            # Reads commit too; only the first claim's commit is held.
            claim = await lease(*args, **kwargs)
            self._armed = not self.committed.is_set()
            return claim

        async def committed(connection):
            await commit(connection)
            await self._hold()

        monkeypatch.setattr(delivery_ops, "_lease_claimable_delivery", leased)
        monkeypatch.setattr(psycopg.AsyncConnection, "commit", committed)

    async def _hold(self) -> None:
        if self._armed:
            self._armed = False
            self.committed.set()
            await asyncio.Event().wait()


async def _with_pending_delivery(backend, tmp_path, request, check) -> None:
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None
    session_id = f"late-claim-{uuid4().hex}"
    event = Event(type="custom.wake", session_id=session_id)

    def new_store():
        if backend == "sqlite":
            return SQLiteSessionStore(tmp_path / "late-claim.sqlite")
        return PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)

    stores = [new_store(), new_store()]
    try:
        await stores[0].create(
            RunRequest(session_id=session_id, agent_name="test", messages=[]),
            identity=SessionIdentity(provider_name="fake", model="fake"),
        )
        await stores[0].append_event(session_id, event)
        await stores[1].load(session_id)
        await check(stores, {"session_id": session_id, "event_id": event.id})
    finally:
        for store in stores:
            await store.close()


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("first", [False, True], ids=["any-attempt", "first-attempt"])
def test_a_cancelled_claim_that_committed_is_pending_again(
    backend, first, tmp_path, monkeypatch, request
) -> None:
    async def check(stores, wake) -> None:
        store, peer = stores
        pending = await store.get_persisted_event_side_effect_delivery(**wake)
        late = _LateCommit(monkeypatch, backend, store)
        claiming = asyncio.create_task(
            store.claim_first_persisted_event_side_effect(pending)
            if first
            else store.claim_persisted_event_side_effect(**wake)
        )
        await asyncio.wait_for(late.committed.wait(), timeout=30)
        leased = await peer.get_persisted_event_side_effect_delivery(**wake)
        assert leased.status is PersistedEventSideEffectStatus.LEASED
        claiming.cancel()
        with pytest.raises(asyncio.CancelledError):
            await claiming
        returned = await peer.get_persisted_event_side_effect_delivery(**wake)
        assert returned.status is PersistedEventSideEffectStatus.PENDING
        assert (returned.attempts, returned.claim_id) == (0, None)
        assert (await peer.claim_persisted_event_side_effect(**wake)).attempt == 1

    asyncio.run(_with_pending_delivery(backend, tmp_path, request, check))


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_wake_both_recoveries_missed_is_delivered_once_by_the_next(
    backend, tmp_path, monkeypatch, request
) -> None:
    async def check(stores, wake) -> None:
        writers = [
            RuntimeEventWriter(
                session_store=store, budget_store=InMemoryBudgetStore(), event_sinks=[]
            )
            for store in stores
        ]
        # The first recovery's limit for its claim passes when the test says so.
        limits = []
        timeout = asyncio.timeout

        def recorded(delay):
            limit = timeout(delay)
            if delay == 3600:
                limits.append(limit)
            return limit

        monkeypatch.setattr(asyncio, "timeout", recorded)
        monkeypatch.setattr(
            event_writer_module, "_PERSISTED_SIDE_EFFECT_RECOVERY_CLAIM_TIMEOUT_SECONDS", 3600
        )
        late = _LateCommit(monkeypatch, backend, stores[0])
        slow = asyncio.create_task(writers[0].recover_persisted_side_effects())
        await asyncio.wait_for(late.committed.wait(), timeout=30)
        assert await writers[1].recover_persisted_side_effects() == []
        limits[0].reschedule(asyncio.get_running_loop().time())
        assert await asyncio.wait_for(slow, timeout=30) == []
        delivered = [await writer.recover_persisted_side_effects() for writer in writers]
        assert [len(events) for events in delivered] == [1, 0]
        record = await stores[1].get_persisted_event_side_effect_delivery(**wake)
        assert record.status is PersistedEventSideEffectStatus.DELIVERED

    asyncio.run(_with_pending_delivery(backend, tmp_path, request, check))


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("appended", [False, True], ids=["claim", "append"])
def test_a_store_that_closes_first_gives_back_a_cancelled_claim(
    backend, appended, tmp_path, monkeypatch, request
) -> None:
    async def check(stores, wake) -> None:
        store, peer = stores
        late = _LateCommit(monkeypatch, backend, store)
        event = Event(type="custom.wake", session_id=wake["session_id"])
        claiming = asyncio.create_task(
            store.append_event_and_claim_side_effect(event.session_id, event)
            if appended
            else store.claim_persisted_event_side_effect(**wake)
        )
        await asyncio.wait_for(late.committed.wait(), timeout=30)
        claiming.cancel()
        # The claim has not seen its cancellation yet when the store begins to close.
        await asyncio.wait_for(store.close(), timeout=30)
        assert claiming.done()
        if appended:
            wake = {**wake, "event_id": event.id}
        returned = await peer.get_persisted_event_side_effect_delivery(**wake)
        assert (returned.status, returned.attempts) == (PersistedEventSideEffectStatus.PENDING, 0)

    asyncio.run(_with_pending_delivery(backend, tmp_path, request, check))


async def _until(condition) -> None:
    async with asyncio.timeout(30):
        while not await condition():
            await asyncio.sleep(0.02)


@pytest.mark.parametrize("ending", ["committed", "rolled-back"])
@pytest.mark.parametrize("claimed_by", ["any-attempt", "first-attempt", "append"])
def test_a_claim_still_committing_when_its_connection_drops_is_pending_again(
    claimed_by, ending, tmp_path, monkeypatch, request, caplog
) -> None:
    """PostgreSQL has the COMMIT, and holds it, when the claiming store loses the connection."""

    lock = uuid4().int % 2**62
    trigger = f"hold_{uuid4().hex}"

    async def check(stores, wake) -> None:
        store, peer = stores
        appended = Event(type="custom.wake", session_id=wake["session_id"])
        pending = await store.get_persisted_event_side_effect_delivery(**wake)
        dsn = request.getfixturevalue("postgres_dsn")
        async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as holder:
            # A deferred constraint trigger runs inside COMMIT.
            await holder.execute(
                f"CREATE FUNCTION {trigger}() RETURNS trigger LANGUAGE plpgsql AS "
                f"$$ BEGIN PERFORM pg_advisory_xact_lock({lock}); RETURN NULL; END $$"
            )
            await holder.execute(
                f"CREATE CONSTRAINT TRIGGER {trigger} AFTER UPDATE "
                "ON cayu_persisted_event_side_effects DEFERRABLE INITIALLY DEFERRED "
                f"FOR EACH ROW WHEN (NEW.status = 'leased') EXECUTE FUNCTION {trigger}()"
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

            try:
                await holder.execute("SELECT pg_advisory_lock(%s)", (lock,))
                with monkeypatch.context() as patch:
                    patch.setattr(psycopg.AsyncConnection, "commit", recorded)
                    claiming = asyncio.create_task(
                        store.append_event_and_claim_side_effect(wake["session_id"], appended)
                        if claimed_by == "append"
                        else store.claim_first_persisted_event_side_effect(pending)
                        if claimed_by == "first-attempt"
                        else store.claim_persisted_event_side_effect(**wake)
                    )
                    await _until(held_backend)
                    backend = await held_backend()
                    with socket.socket(fileno=os.dup(committing[-1].fileno())) as wire:
                        wire.shutdown(socket.SHUT_RDWR)
                    # The caller leaves while the server still holds the COMMIT.
                    with pytest.raises(psycopg.OperationalError):
                        await asyncio.wait_for(claiming, timeout=30)
                assert await held_backend() == backend
                assert await peer.get_persisted_event_side_effect_delivery(**wake) == pending
                if ending == "rolled-back":
                    await holder.execute("SELECT pg_terminate_backend(%s)", (backend,))
                    await _until(lambda: _is_gone(holder, backend))
                await holder.execute("SELECT pg_advisory_unlock(%s)", (lock,))

                async def given_back() -> bool:
                    return not store._give_backs._tasks

                await _until(given_back)
                assert "Could not give back" not in caplog.text
                if claimed_by == "append":
                    wake = {**wake, "event_id": appended.id}
                    if ending == "rolled-back":
                        assert await peer.get_persisted_event_side_effect_delivery(**wake) is None
                        return
                returned = await peer.get_persisted_event_side_effect_delivery(**wake)
                assert returned.status is PersistedEventSideEffectStatus.PENDING
                assert (returned.attempts, returned.claim_id) == (0, None)
                # Only a claim that was committed had anything to give back.
                if claimed_by != "append":
                    assert (returned.updated_at == pending.updated_at) == (ending == "rolled-back")
                assert (await peer.claim_persisted_event_side_effect(**wake)).attempt == 1
            finally:
                await holder.execute("SELECT pg_advisory_unlock_all()")
                await holder.execute(f"DROP FUNCTION {trigger} CASCADE")

    asyncio.run(_with_pending_delivery("postgres", tmp_path, request, check))


async def _is_gone(connection, backend) -> bool:
    row = await connection.execute("SELECT 1 FROM pg_stat_activity WHERE pid = %s", (backend,))
    return await row.fetchone() is None


def test_closing_the_store_ends_a_give_back_that_still_waits(
    tmp_path, monkeypatch, request
) -> None:
    async def check(stores, wake) -> None:
        store, peer = stores
        claim = await store.claim_persisted_event_side_effect(**wake)
        dsn = request.getfixturevalue("postgres_dsn")
        async with await psycopg.AsyncConnection.connect(dsn) as holder:
            await holder.execute(
                "SELECT 1 FROM cayu_persisted_event_side_effects "
                "WHERE session_id = %s AND event_id = %s FOR UPDATE",
                (wake["session_id"], wake["event_id"]),
            )
            await asyncio.wait_for(store._give_back_unreturned_claim(claim), timeout=30)
            assert store._give_backs._tasks
            await asyncio.wait_for(store.close(), timeout=30)
            assert not store._give_backs._tasks
        leased = await peer.get_persisted_event_side_effect_delivery(**wake)
        assert leased.claim_id == claim.claim_id

    asyncio.run(_with_pending_delivery("postgres", tmp_path, request, check))
