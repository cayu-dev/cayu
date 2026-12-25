"""Callers tell a temporary refusal from a lasting one by type or field, not by its words."""

import asyncio
import sqlite3
from contextlib import asynccontextmanager

import pytest
from tests.core.test_collaboration_request_foundation import public_setup
from tests.core.test_participant_identity import create
from tests.core.test_session_exports import CONTEXT as EXPORT_CONTEXT
from tests.core.test_session_exports import Policy, Projector, backend, harness

from cayu.collaboration import (
    CollaborationStoreBusy,
    SessionExportAccessContext,
    SessionExportCapacityExceeded,
    SessionExportConflict,
    SessionExportContended,
    SessionExportStoreBusy,
    SessionExportUnavailable,
)
from cayu.collaboration._diagnostics import is_store_contention
from cayu.messages import Message, TextPart
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteSessionStore
from cayu.storage.collaboration_sqlite import SQLiteCollaborationStore

pytestmark = pytest.mark.anyio
backend = backend


@pytest.fixture
def anyio_backend():
    return "asyncio"


class SharedPolicy(Policy):
    """Two principals may export; entry waits until both hold their authority."""

    def __init__(self):
        super().__init__()
        self.waiting = 0
        self.both = asyncio.Event()

    @asynccontextmanager
    async def acquire(self, context, **kwargs):
        async with super().acquire(EXPORT_CONTEXT, **kwargs) as authorization:
            pass
        self.waiting += 1
        if self.waiting == 2:
            self.both.set()
        await asyncio.wait_for(self.both.wait(), 10)
        yield authorization.model_copy(update={"principal": context.principal})


async def test_callers_with_different_access_initialize_one_namespace(backend):
    async with harness(backend) as case:
        app, store, _, _ = case.app(policy=SharedPolicy())
        await case.create(store)
        first, second = await asyncio.gather(
            app.initialize_session_exports(case.session_id, context=EXPORT_CONTEXT),
            app.initialize_session_exports(
                case.session_id, context=SessionExportAccessContext(principal="bob")
            ),
        )
        assert first == second


async def test_export_that_keeps_losing_to_other_exports_is_retryable(backend, monkeypatch):
    async with harness(backend) as case:
        app, store, _, projector = case.app()
        other, *_ = case.app()
        await case.create(store)
        wanted = await case.request(app, "wanted")
        coordinator = app._session_export_coordinator
        publish = coordinator.publish
        races = 0

        async def lose_the_race(*args, **kwargs):
            nonlocal races
            races += 1
            await other.export_session(
                await case.request(other, f"rival-{races}"), context=EXPORT_CONTEXT
            )
            await publish(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(coordinator, "publish", lose_the_race)
            with pytest.raises(SessionExportContended):
                await app.export_session(wanted, context=EXPORT_CONTEXT)
        assert races == 4 and projector.calls == 1
        receipt = await app.export_session(wanted, context=EXPORT_CONTEXT)
        assert receipt.expected.intent.request == wanted


async def test_changed_export_source_is_not_reported_as_retryable(backend, monkeypatch):
    async with harness(backend) as case:
        app, store, _, _ = case.app()
        await case.create(store)
        request = await case.request(app)
        coordinator = app._session_export_coordinator
        publish = coordinator.publish

        async def altered(*args, **kwargs):
            *before, source = args
            changed = source[0].model_copy(update={"message": Message.text("user", "other")})
            await publish(*before, (changed,), **kwargs)

        monkeypatch.setattr(coordinator, "publish", altered)
        with pytest.raises(SessionExportConflict) as raised:
            await app.export_session(request, context=EXPORT_CONTEXT)
        assert type(raised.value) is SessionExportConflict


async def test_export_capacity_names_the_limit(backend):
    class Oversized(Projector):
        def project(self, source):
            return {"text": "x" * (128 * 1024 + 1)}

    async with harness(backend) as case:
        app, store, _, _ = case.app(projectors=(Oversized(),))
        await case.create(store)
        with pytest.raises(SessionExportCapacityExceeded) as raised:
            await app.export_session(await case.request(app), context=EXPORT_CONTEXT)
        assert raised.value.reason == "projection_too_large"
        await store.update_status(case.session_id, SessionStatus.RUNNING)
        await store.append_transcript_messages(
            case.session_id,
            [Message(role="user", content=(TextPart(text="x" * (128 * 1024 + 1)),))],
        )
        large = (await case.request(app, "large")).model_copy(update={"source_indices": (1,)})
        with pytest.raises(SessionExportCapacityExceeded) as raised:
            await app.export_session(large, context=EXPORT_CONTEXT)
        assert raised.value.reason == "source_too_large"


@asynccontextmanager
async def locked(path, *stores):
    """Hold SQLite's write lock from another connection, without the usual five-second wait."""
    for store in stores:
        store._connection.execute("PRAGMA busy_timeout = 0")
    rival = sqlite3.connect(path, isolation_level=None)
    try:
        rival.execute("BEGIN IMMEDIATE")
        yield
        rival.execute("ROLLBACK")
    finally:
        rival.close()


async def test_locked_database_is_retryable_from_every_entrance(tmp_path):
    path = tmp_path / "shared.sqlite"
    sessions, collaboration = SQLiteSessionStore(path), SQLiteCollaborationStore(path)
    try:
        app, resolver, values = await public_setup(collaboration, session_store=sessions)
        async with locked(path, collaboration):
            with pytest.raises(CollaborationStoreBusy) as raised:
                await app.accept_collaboration_request(values[4], context=resolver.context)
            assert str(path) not in str(raised.value)
            with pytest.raises(CollaborationStoreBusy):
                await create(app, values[1], "busy")
        await app.accept_collaboration_request(values[4], context=resolver.context)
        await create(app, values[1], "busy")
        await app.drain_collaboration_requests()
    finally:
        await collaboration.close()
        await sessions.close()


async def test_locked_session_store_is_retryable_for_exports(tmp_path):
    path = tmp_path / "exports.sqlite"
    async with harness(("sqlite", lambda store_type=None: SQLiteSessionStore(path))) as case:
        app, store, _, _ = case.app()
        await case.create(store)
        request = await case.request(app)
        async with locked(path, store):
            with pytest.raises(SessionExportStoreBusy) as raised:
                await app.export_session(request, context=EXPORT_CONTEXT)
        assert isinstance(raised.value, SessionExportUnavailable)
        assert isinstance(raised.value, CollaborationStoreBusy)
        await app.export_session(request, context=EXPORT_CONTEXT)


def test_only_lock_contention_counts_as_a_busy_store():
    class PostgresError(Exception):
        sqlstate = "40001"

    PostgresError.__module__ = "psycopg.errors"
    lookalike = type("Lookalike", (Exception,), {"sqlstate": "40001"})
    assert is_store_contention(PostgresError())
    assert not is_store_contention(lookalike())
    assert not is_store_contention(sqlite3.OperationalError("database is locked"))
    full = sqlite3.OperationalError("database or disk is full")
    full.sqlite_errorcode = sqlite3.SQLITE_FULL
    assert not is_store_contention(full)
