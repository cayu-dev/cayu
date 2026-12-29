"""Shared roots must stay fenced through disconnects and stale directory reads."""

import asyncio
import threading

import pytest

from cayu.artifacts import ArtifactStoreUnavailableError, LocalArtifactStore
from cayu.artifacts.locking import PostgresArtifactLock


def test_shared_root_requires_a_stable_id(tmp_path):
    with pytest.raises(ValueError, match="store_id"):
        LocalArtifactStore(tmp_path, shared_lock=PostgresArtifactLock("example"))


def test_distinct_connections_order_claims_and_publication(postgres_dsn, tmp_path, monkeypatch):
    from cayu.artifacts import local

    lock = PostgresArtifactLock(postgres_dsn)
    lock.initialize()
    a = LocalArtifactStore(tmp_path, store_id="shared", shared_lock=lock)
    b = LocalArtifactStore(
        tmp_path, store_id="shared", shared_lock=PostgresArtifactLock(postgres_dsn)
    )
    entered = threading.Event()
    release = threading.Event()
    original = local._write_generated_artifact

    def pause(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        return original(*args, **kwargs)

    monkeypatch.setattr(local, "_write_generated_artifact", pause)

    async def run():
        upload = asyncio.create_task(a.put_bytes(b"test", filename="test", session_id="s"))
        assert await asyncio.to_thread(entered.wait, 10)
        claim = asyncio.create_task(
            b.claim_session_closure("s", "a" * 64, max_records=10, max_bytes=100000)
        )
        try:
            await asyncio.sleep(0.1)
            assert not claim.done()
        finally:
            release.set()
        item = await upload
        closed = await claim
        assert [record.artifact_id for record in closed.artifacts] == [item.id]
        with pytest.raises(ValueError, match="fenced"):
            await a.put_bytes(b"late", filename="late", session_id="s")
        await a.pin(item.id, owner="reader")
        assert await b.has_retention_pins(item.id)
        await a.release_pin(item.id, owner="reader")
        await b.delete_session_closure_artifact(closed, item.id)
        assert not (await a.list(session_id="s")).artifacts

    asyncio.run(run())


def test_disconnect_keeps_a_durable_owner_until_inspection(postgres_dsn, monkeypatch):
    a = PostgresArtifactLock(postgres_dsn)
    b = PostgresArtifactLock(postgres_dsn)
    a.initialize()
    connection = a._connect()
    monkeypatch.setattr(a, "_connect", lambda: connection)

    def inventory():
        return "first"

    with pytest.raises(Exception, match="closed"), a.hold("interrupted", inventory):
        connection.close()
        with (
            pytest.raises(ArtifactStoreUnavailableError, match="unresolved"),
            b.hold("interrupted", inventory),
        ):
            pytest.fail("Lost transaction reopened an active writer.")
    b.reconcile("interrupted", inventory, writers_stopped=True)
    with b.hold("interrupted", inventory):
        pass
    with (
        pytest.raises(ArtifactStoreUnavailableError, match="stale"),
        b.hold("interrupted", lambda: "old listing"),
    ):
        pytest.fail("A stale listing cannot authorize closure.")


def test_a_waiter_during_the_initial_scan_waits_for_publication(postgres_dsn):
    from concurrent.futures import ThreadPoolExecutor

    owner = PostgresArtifactLock(postgres_dsn)
    owner.initialize()
    scanned = threading.Event()
    resume = threading.Event()

    def scan():
        scanned.set()
        assert resume.wait(15)
        return "snapshot"

    def write():
        with owner.hold("inventory", scan):
            pass

    def wait():
        with PostgresArtifactLock(postgres_dsn).hold("inventory", lambda: "snapshot"):
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(write)
        assert scanned.wait(10)
        second = pool.submit(wait)
        try:
            with pytest.raises(TimeoutError):
                second.result(timeout=0.2)
        finally:
            resume.set()
        first.result()
        second.result()


def test_pending_deletion_is_part_of_the_inventory(tmp_path):
    store = LocalArtifactStore(tmp_path)
    empty = store.ownership_fingerprint()
    (tmp_path / ".cayu-closure-delete-stage").mkdir()
    assert store.ownership_fingerprint() != empty


def test_refusal_before_publication_leaves_no_write(postgres_dsn, tmp_path):
    from cayu.artifacts import ArtifactWriteSettlementStatus, artifact_write_settlements

    lock = PostgresArtifactLock(postgres_dsn)
    lock.initialize()
    store = LocalArtifactStore(tmp_path, store_id="refused", shared_lock=lock)
    with lock.hold(store.id, lambda: "newer"):
        pass
    with pytest.raises(ArtifactStoreUnavailableError, match="stale") as refused:
        asyncio.run(store.put_bytes(b"hello", filename="file", session_id="session"))
    [receipt] = artifact_write_settlements(refused.value)
    assert receipt.status is ArtifactWriteSettlementStatus.ABSENT
    assert not list(tmp_path.iterdir())
