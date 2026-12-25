"""Text stored beside an operation record commits, reads and goes away with it."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest
from pydantic import ValidationError
from tests.core.external_content_support import overwrite_bodies
from tests.core.postgres_contention_support import drop_cayu_tables
from tests.core.session_closure_conformance import create_closure_session
from tests.core.test_targeted_tool_grants import _codec

from cayu.sessions._external_content import (
    MAX_EXTERNAL_CONTENT_BYTES,
    ExternalContent,
    ExternalContentConflict,
    ExternalContentRef,
    ExternalContentUnavailable,
    _operation_owner,
    operation_content_key,
)
from cayu.sessions._operation_records import SessionOperationPublication
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage import _external_content_sql as external_content_sql
from cayu.storage import _sqlite_connection as sqlite_connection
from cayu.storage import _sqlite_support as sqlite_support
from cayu.storage import migrations as schema
from cayu.storage._external_content_schema import EXTERNAL_CONTENT_REVISION

KEY = "long-result"
BODY = '{"text":"' + "naïve — é" * 40_000 + '"}'


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def open_store(request, tmp_path):
    if request.param == "memory":
        store = InMemorySessionStore(public_authority_alias_codec=_codec())
        return lambda: store
    if request.param == "sqlite":
        return lambda: SQLiteSessionStore(
            tmp_path / "contents.sqlite", public_authority_alias_codec=_codec()
        )
    dsn = request.getfixturevalue("postgres_dsn")
    asyncio.run(drop_cayu_tables(dsn))
    return lambda: PostgresSessionStore(
        dsn, schema_mode=schema.SchemaMode.CREATE, public_authority_alias_codec=_codec()
    )


async def _close(store):
    if hasattr(store, "close"):
        await store.close()


async def _publish(store, session_id, body, *, key=KEY, guard=None):
    ref = ExternalContentRef.of(body)

    def transform(_session, checkpoint, _record):
        return SessionOperationPublication(
            checkpoint=checkpoint or {},
            operation_records={key: {"content": ref.model_dump(mode="json")}},
            operation_contents={key: body},
        )

    if guard is None:
        await store.publish_session_operation(
            session_id, idempotency_key=key, operation_transform=transform, events=[]
        )
    else:
        await store.publish_session_operation_guarded(
            session_id,
            idempotency_key=key,
            operation_transform=transform,
            commit_guard=guard,
            events=[],
        )
    return ref


def _load(store, session_id, ref, *, key=KEY):
    return store.load_external_content(
        "session_operation", operation_content_key(session_id, key), ref
    )


def test_body_commits_with_its_record_and_survives_a_restart(open_store):
    async def scenario():
        store = open_store()
        try:
            assert store.external_content_version == 1
            for session_id in ("one", "two"):
                await create_closure_session(store, session_id)
            ref = await _publish(store, "one", BODY)
            other = await _publish(store, "two", BODY + " ")
            assert ref.byte_length == len(BODY.encode()) > 64 * 1024
            # The same body again is a replay, also when two writers race.
            await asyncio.gather(*(_publish(store, "one", BODY) for _ in range(4)))
        finally:
            await _close(store)
        store = open_store()
        try:
            assert await store.load_session_operation("one", KEY) == {
                "content": ref.model_dump(mode="json")
            }
            assert await _load(store, "one", ref) == BODY
            assert await _load(store, "two", other) == BODY + " "
        finally:
            await _close(store)

    asyncio.run(scenario())


def test_another_body_for_the_same_record_commits_nothing(open_store):
    async def scenario():
        store = open_store()
        try:
            await create_closure_session(store, "one")
            ref = await _publish(store, "one", BODY)
            with pytest.raises(ExternalContentConflict):
                await _publish(store, "one", "other")
            assert await store.load_session_operation("one", KEY) == {
                "content": ref.model_dump(mode="json")
            }
            assert await _load(store, "one", ref) == BODY
        finally:
            await _close(store)

    asyncio.run(scenario())


def test_refused_commit_leaves_neither_record_nor_body(open_store):
    async def scenario():
        store = open_store()

        def refuse():
            raise PermissionError("revoked before commit")

        try:
            await create_closure_session(store, "one")
            with pytest.raises(PermissionError):
                await _publish(store, "one", BODY, guard=refuse)
            assert await store.load_session_operation("one", KEY) is None
            with pytest.raises(ExternalContentUnavailable):
                await _load(store, "one", ExternalContentRef.of(BODY))
        finally:
            await _close(store)

    asyncio.run(scenario())


@pytest.mark.parametrize("damage", [None, "", BODY[:-1], BODY.replace("n", "N", 1)])
def test_missing_or_changed_body_is_refused_whole(open_store, damage):
    async def scenario():
        store = open_store()
        try:
            await create_closure_session(store, "one")
            ref = await _publish(store, "one", BODY)
            assert await overwrite_bodies(store, damage) == 1
            with pytest.raises(ExternalContentUnavailable) as caught:
                await _load(store, "one", ref)
            assert BODY[:20] not in str(caught.value)
        finally:
            await _close(store)

    asyncio.run(scenario())


def test_deleting_a_session_exports_then_erases_its_bodies_only(open_store):
    async def scenario():
        store = open_store()
        try:
            for session_id in ("one", "two"):
                await create_closure_session(store, session_id)
            ref = await _publish(store, "one", BODY)
            await _publish(store, "two", BODY)
            bounds = {"max_records": 100, "max_bytes": 4 * 1024 * 1024}
            inventory = await store.load_session_closure_records("one", **bounds)
            assert inventory["records"]["external_contents"] == [
                {
                    "owner_kind": "session_operation",
                    "owner_key": operation_content_key("one", KEY),
                    "body": BODY,
                }
            ]
            assert inventory["record_bytes"]["external_contents"] > ref.byte_length
            with pytest.raises(ValueError):
                await store.load_session_closure_records("one", max_records=100, max_bytes=65536)
            await store.delete_session("one")
            with pytest.raises(ExternalContentUnavailable):
                await _load(store, "one", ref)
            assert await _load(store, "two", ref) == BODY
            # A new session under the old ID starts without the old text.
            await create_closure_session(store, "one")
            inventory = await store.load_session_closure_records("one", **bounds)
            assert inventory["counts"]["external_contents"] == 0
        finally:
            await _close(store)

    asyncio.run(scenario())


def test_an_export_body_needs_the_private_export_read_scope(open_store):
    from cayu.collaboration._session_export_store import OPERATION_PREFIX, read_scope
    from cayu.collaboration.exports import SessionExportConflict

    async def scenario():
        store = open_store()
        try:
            await create_closure_session(store, "one")
            key, ref = OPERATION_PREFIX + "a" * 64, ExternalContentRef.of(BODY)
            with pytest.raises(SessionExportConflict):
                await _load(store, "one", ref, key=key)
            with read_scope("two"), pytest.raises(SessionExportConflict):
                await _load(store, "one", ref, key=key)
            with read_scope("one"), pytest.raises(ExternalContentUnavailable):
                await _load(store, "one", ref, key=key)
        finally:
            await _close(store)

    asyncio.run(scenario())


async def _put(store, content):
    if isinstance(store, InMemorySessionStore):
        async with store._lock:
            store._external_contents.put((content,))
    elif isinstance(store, SQLiteSessionStore):

        def write(connection):
            with connection:
                external_content_sql.sqlite_put(connection, (content,))

        await store._run_write(write)
    else:
        async with store._ready_connection() as conn, conn.cursor() as cur:
            await external_content_sql.postgres_put(cur, (content,))
            await conn.commit()


def test_a_repeated_write_cannot_move_a_body_to_another_session(open_store):
    async def scenario():
        store = open_store()
        try:
            for session_id in ("one", "two"):
                await create_closure_session(store, session_id)
            body = ExternalContent(
                owner_kind="peer_content", owner_key="append", session_id=None, body=BODY
            )
            # A body without a session can be given one, once; naming none changes nothing.
            for session_id in (None, "one", "one", None):
                await _put(store, body.model_copy(update={"session_id": session_id}))
            with pytest.raises(ExternalContentConflict):
                await _put(store, body.model_copy(update={"session_id": "two"}))
            await store.delete_session("two")
            assert await store.load_external_content("peer_content", "append", body.ref) == BODY
            await store.delete_session("one")
            with pytest.raises(ExternalContentUnavailable):
                await store.load_external_content("peer_content", "append", body.ref)
        finally:
            await _close(store)

    asyncio.run(scenario())


def test_no_two_records_share_a_content_key():
    pairs = [
        (session, operation)
        for session in ("a", "a/b", "1:a", "1:a/b", "3:a/b", "é", "/")
        for operation in ("a", "b", "b/c", "a/b", "1:a/b", "/", "é/é")
    ]
    keys = {operation_content_key(*pair) for pair in pairs}
    assert len(keys) == len(pairs)
    # Each key also names exactly the pair it was made from.
    assert [_operation_owner(operation_content_key(*pair)) for pair in pairs] == pairs
    for malformed in ("a/b", "2:a/b", "01:a/b", "1:a", "1:a/", "\u0661:a/b"):
        with pytest.raises(ValueError, match="exact operation owner"):
            _operation_owner(malformed)


def test_content_values_are_bounded_and_belong_to_a_record():
    def content(body):
        return ExternalContent(owner_kind="peer_content", owner_key="k", session_id=None, body=body)

    assert content("x" * MAX_EXTERNAL_CONTENT_BYTES).ref.byte_length == MAX_EXTERNAL_CONTENT_BYTES
    for body in ("", "a\x00b", "\ud800", "é" * (MAX_EXTERNAL_CONTENT_BYTES // 2) + "x"):
        with pytest.raises(ValueError):
            content(body)
    assert "secret text" not in repr(content("secret text"))
    with pytest.raises(ValidationError, match="requires its operation record"):
        SessionOperationPublication(checkpoint={}, operation_contents={"missing": "body"})


def test_migration_adds_the_table_and_keeps_the_rollback_floor(tmp_path):
    path = tmp_path / "older.sqlite"
    revisions = schema.REVISIONS
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            schema,
            "REVISIONS",
            tuple(item for item in revisions if item.revision < EXTERNAL_CONTENT_REVISION),
        )
        connection = sqlite_connection.connect(path)
        try:
            sqlite_support.reconcile_schema(
                connection, schema.SchemaMode.CREATE, app_min_supported=1
            )
        finally:
            connection.close()

    def tables():
        with sqlite3.connect(path) as plain:
            return {row[0] for row in plain.execute("SELECT name FROM sqlite_master")}

    assert "cayu_external_contents" not in tables()
    asyncio.run(_close(SQLiteSessionStore(path, schema_mode=schema.SchemaMode.MIGRATE)))
    assert "cayu_external_contents" in tables()
    added = schema.revision(EXTERNAL_CONTENT_REVISION)
    assert added.kind is schema.RevisionKind.ADDITIVE
    assert added.compatible_from <= schema.ROLLBACK_REVISION
