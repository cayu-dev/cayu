"""Store parity tests for durable kept external-agent runs across Memory, SQLite, and Postgres."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.store import SessionStore
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage import migrations as schema_migrations
from cayu.storage._kept_external_run_schema import (
    KEPT_EXTERNAL_RUNS_REVISION,
    StoredKeptExternalRun,
)
from cayu.storage.migrations import SchemaMode


def _sample_run(
    session_id: str = "sess-kept-1",
    instance_id: str = "inst-1",
    *,
    backend: str = "docker",
    epoch: int = 0,
    owner_token: str | None = "owner-tok-1",
    created_at: datetime | None = None,
) -> StoredKeptExternalRun:
    now = created_at or datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    return StoredKeptExternalRun(
        session_id=session_id,
        instance_id=instance_id,
        backend=backend,
        locator={"container_id": "abc123def456", "keeper_dir": "/run/cayu-keeper"},
        record={
            "protocol": "claude-stream-json",
            "nonce": "11" * 32,
            "mac_key": "22" * 32,
            "checks": {"model": "aa" * 32},
            "deadline": {"expires_at": (now + timedelta(minutes=10)).isoformat()},
            "budget_limits": [],
        },
        controller_epoch=epoch,
        owner_token=owner_token,
        created_at=now,
        expires_at=now + timedelta(minutes=10),
    )


async def _exercise_store_parity(store: SessionStore) -> None:
    # Verify non-UTC offset timestamps normalize cleanly to UTC across every store.
    pacific = timezone(timedelta(hours=-7))
    run1 = _sample_run("sess-1", "inst-1", created_at=datetime(2026, 6, 1, 5, 0, 0, tzinfo=pacific))
    run2 = _sample_run(
        "sess-2",
        "inst-2",
        backend="brokered_sandbox",
        created_at=datetime(2026, 6, 1, 12, 1, 0, tzinfo=UTC),
    )

    # repr must never leak mac_key or nonce.
    rendered = repr(run1)
    assert "22" * 32 not in rendered
    assert "11" * 32 not in rendered

    assert await store.load_kept_external_run("sess-1") is None
    assert await store.list_kept_external_runs() == []

    await store.save_kept_external_run(run1)
    await store.save_kept_external_run(run2)

    # Duplicate save for same session_id is rejected cleanly.
    with pytest.raises(ValueError, match="already exists"):
        await store.save_kept_external_run(run1)

    loaded = await store.load_kept_external_run("sess-1")
    assert loaded is not None
    assert loaded.session_id == "sess-1"
    assert loaded.instance_id == "inst-1"
    assert loaded.backend == "docker"
    assert loaded.locator == run1.locator
    assert loaded.record == run1.record
    assert loaded.controller_epoch == 0
    assert loaded.owner_token == "owner-tok-1"
    assert loaded.created_at.tzinfo == UTC
    assert loaded.expires_at.tzinfo == UTC
    assert loaded.created_at == datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

    listed = await store.list_kept_external_runs()
    assert [item.session_id for item in listed] == ["sess-1", "sess-2"]

    # Atomic CAS fencing: only one concurrent claimant can win 0 -> 1.
    results = await asyncio.gather(
        store.claim_kept_external_run(
            "sess-1",
            instance_id="inst-1",
            expected_epoch=0,
            new_epoch=1,
            owner_token="controller-a",
        ),
        store.claim_kept_external_run(
            "sess-1",
            instance_id="inst-1",
            expected_epoch=0,
            new_epoch=1,
            owner_token="controller-b",
        ),
    )
    winners = [item for item in results if item is not None]
    assert len(winners) == 1
    winner = winners[0]
    assert winner.controller_epoch == 1
    assert winner.owner_token in {"controller-a", "controller-b"}

    # Stale epoch and wrong instance_id fail CAS.
    assert (
        await store.claim_kept_external_run(
            "sess-1",
            instance_id="inst-1",
            expected_epoch=0,
            new_epoch=2,
            owner_token="stale",
        )
        is None
    )
    assert (
        await store.claim_kept_external_run(
            "sess-1",
            instance_id="wrong-inst",
            expected_epoch=1,
            new_epoch=2,
            owner_token="wrong",
        )
        is None
    )

    # Non-monotonic epoch rejected.
    with pytest.raises(ValueError, match="strictly greater"):
        await store.claim_kept_external_run(
            "sess-1",
            instance_id="inst-1",
            expected_epoch=1,
            new_epoch=1,
            owner_token="non-mono",
        )

    # Locator update is epoch-fenced.
    assert not await store.update_kept_external_run_locator(
        "sess-1",
        instance_id="inst-1",
        expected_epoch=0,
        locator={"container_id": "stale"},
    )
    assert await store.update_kept_external_run_locator(
        "sess-1",
        instance_id="inst-1",
        expected_epoch=1,
        locator={"container_id": "abc123def456", "keeper_dir": "/run/cayu-keeper", "updated": True},
    )
    reloaded = await store.load_kept_external_run("sess-1")
    assert reloaded is not None and reloaded.locator["updated"] is True

    # Delete guards by instance_id when supplied.
    assert not await store.delete_kept_external_run("sess-1", instance_id="wrong-inst")
    assert await store.delete_kept_external_run("sess-1", instance_id="inst-1")
    assert not await store.delete_kept_external_run("sess-1", instance_id="inst-1")
    assert await store.load_kept_external_run("sess-1") is None
    assert await store.delete_kept_external_run("sess-2")
    assert await store.list_kept_external_runs() == []


def test_kept_external_runs_memory_store_parity() -> None:
    store = InMemorySessionStore()
    asyncio.run(_exercise_store_parity(store))


def test_kept_external_runs_sqlite_store_parity(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        try:
            await _exercise_store_parity(store)
        finally:
            await store.close()

    asyncio.run(scenario())


def test_kept_external_runs_postgres_store_parity(postgres_dsn: str) -> None:
    async def scenario() -> None:
        store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await _exercise_store_parity(store)
        finally:
            await store.close()

    asyncio.run(scenario())


def test_kept_external_runs_revision_metadata() -> None:
    rev = schema_migrations.revision(KEPT_EXTERNAL_RUNS_REVISION)
    assert rev.revision == 194
    assert rev.kind is schema_migrations.RevisionKind.ADDITIVE
    assert rev.compatible_from == 161
