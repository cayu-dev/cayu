"""PostgreSQL publication uses explicit capabilities and native transactions."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from tests.core._native_model_stage_support import seed
from tests.core._native_publication_support import (
    assert_imports,
    bind,
    exercise_checkpoint_publication,
    exercise_publication,
    exercise_stage_promotion,
    postgres_publication,
    preparation,
)


def test_postgres_publication_imports_without_adapters_or_driver():
    assert_imports("postgres")


async def _publish(store):
    from cayu.events import Event, EventType
    from cayu.sessions._runtime_publication import runtime_publication_event_reference

    session = await seed(store)
    prepared = preparation(session)
    started = Event(
        type=EventType.MODEL_STARTED,
        session_id=session.id,
        interaction_id=prepared.request.interaction_id,
    )
    await store.append_event(session.id, started)
    request = prepared.request.model_copy(
        update={"referenced_events": (runtime_publication_event_reference(started),)}
    )
    result = await store.publish_runtime_publication(session.id, request=request)
    assert not result.replayed
    return request, prepared.storage_key, result.receipt


def test_postgres_read_only_receipt_uses_one_snapshot(postgres_dsn):
    import psycopg

    from cayu.sessions._checkpoint_mutations import SessionRuntimePublicationConflict
    from cayu.storage import _postgres_publication as publication
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore

    async def run():
        writer = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            request, key, receipt = await _publish(writer)
        finally:
            await writer.close()

        session_id = receipt.session_id
        reader = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE, read_only=True)
        load = reader.load_runtime_publication_receipt
        validate = publication.validate_material

        async def change_reference(cur, receipt, **options):
            # Commit between the operation read and the first material read.
            async with await psycopg.AsyncConnection.connect(postgres_dsn) as other:
                changed = await other.execute(
                    "UPDATE cayu_events SET payload = %s::jsonb, "
                    "event = jsonb_set(event, '{payload}', %s::jsonb) "
                    "WHERE session_id = %s AND event_id = %s",
                    (
                        '{"changed":true}',
                        '{"changed":true}',
                        session_id,
                        request.referenced_events[0].event_id,
                    ),
                )
                assert changed.rowcount == 1
            await validate(cur, receipt, **options)

        try:
            assert await load(session_id, request.publication_id) == receipt
            assert await load(session_id, "missing") is None
            with pytest.raises(KeyError, match="Session not found"):
                await load("missing", request.publication_id)
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                async with reader._connection() as conn:
                    await conn.execute("DELETE FROM cayu_sessions WHERE FALSE")
            with patch.object(publication, "validate_material", change_reference):
                assert await load(session_id, request.publication_id) == receipt
            with pytest.raises(SessionRuntimePublicationConflict, match="referenced event content"):
                await load(session_id, request.publication_id)
            async with await psycopg.AsyncConnection.connect(postgres_dsn) as other:
                await other.execute(
                    "UPDATE cayu_session_operations SET record = '{}'::jsonb "
                    "WHERE session_id = %s AND idempotency_key = %s",
                    (session_id, key),
                )
            with pytest.raises(SessionRuntimePublicationConflict, match="malformed or conflicts"):
                await load(session_id, request.publication_id)
        finally:
            await reader.close()

    asyncio.run(asyncio.wait_for(run(), timeout=60))


def test_postgres_writable_receipt_keeps_share_locks(postgres_dsn):
    import psycopg

    from cayu.storage import _postgres_publication as publication
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore

    async def run():
        store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            request, key, receipt = await _publish(store)
            validate = publication.validate_material

            async def check_locks(cur, receipt, **options):
                await validate(cur, receipt, **options)
                # Each NOWAIT runs in its own transaction, before the loader returns.
                async with await psycopg.AsyncConnection.connect(
                    postgres_dsn, autocommit=True
                ) as other:
                    with pytest.raises(psycopg.errors.LockNotAvailable):
                        await other.execute(
                            "SELECT 1 FROM cayu_session_operations WHERE session_id = %s "
                            "AND idempotency_key = %s FOR UPDATE NOWAIT",
                            (receipt.session_id, key),
                        )
                    for event_id in (request.events[0].id, request.referenced_events[0].event_id):
                        with pytest.raises(psycopg.errors.LockNotAvailable):
                            await other.execute(
                                "SELECT 1 FROM cayu_events WHERE session_id = %s "
                                "AND event_id = %s FOR UPDATE NOWAIT",
                                (receipt.session_id, event_id),
                            )

            with patch.object(publication, "validate_material", side_effect=check_locks) as checked:
                loaded = await store.load_runtime_publication_receipt(
                    receipt.session_id, request.publication_id
                )
                assert loaded == receipt
                checked.assert_awaited_once()
            replay = await store.publish_runtime_publication(receipt.session_id, request=request)
            assert replay.replayed and replay.receipt == receipt
        finally:
            await store.close()

    asyncio.run(asyncio.wait_for(run(), timeout=60))


def test_postgres_stage_promotion_composes_real_publication(postgres_dsn):
    async def run():
        async with postgres_publication(postgres_dsn, RuntimeError) as (
            owner,
            caps,
            session,
            _,
            clean,
            snapshot,
        ):
            await exercise_stage_promotion(owner, caps, session, clean, snapshot)

    asyncio.run(run())


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_postgres_publication_composes_and_rolls_back_failed_writes(postgres_dsn, error):
    async def run():
        async with postgres_publication(postgres_dsn, error) as parts:
            await exercise_publication(*parts)

    asyncio.run(run())


def test_postgres_publication_cancellation_rolls_back_transaction(postgres_dsn):
    async def run():
        async with postgres_publication(postgres_dsn, RuntimeError) as (
            owner,
            caps,
            session,
            fault,
            clean,
            snapshot,
        ):
            prepared = preparation(session)
            publish = bind(owner, "publish_runtime", caps)
            before = await snapshot()
            fault.enabled, fault.block = True, True
            task = asyncio.create_task(publish(prepared))
            try:
                await asyncio.wait_for(fault.started.wait(), 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
            finally:
                fault.release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            clean()
            fault.enabled = False
            assert await snapshot() == before
            assert not (await publish(prepared)).replayed

    asyncio.run(run())


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_postgres_checkpoint_publication_composes_and_rolls_back_commit_guard(postgres_dsn, error):
    async def run():
        async with postgres_publication(postgres_dsn, error) as (
            owner,
            caps,
            session,
            _,
            clean,
            snapshot,
        ):
            await exercise_checkpoint_publication(owner, caps, session, error, clean, snapshot)

    asyncio.run(run())
