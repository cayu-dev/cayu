"""How long a collaboration operation and a session export are waited for."""

import asyncio
import sqlite3
import threading
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from types import SimpleNamespace

import pytest
from tests.core import test_participant_identity as identity
from tests.core import test_session_exports as exports
from tests.core.test_clarification_registration import UnusedResolver

from cayu import CayuApp
from cayu.collaboration._contracts import CollaborationContractError, ExactMatch
from cayu.collaboration._host_continuations import HostContinuationOwner
from cayu.collaboration._host_waits import HostWaitOwner
from cayu.collaboration.exports import SessionExportUnavailable
from cayu.collaboration.memory import InMemoryCollaborationStore
from cayu.collaboration.participants import (
    CollaborationUnavailable,
    ParticipantCreate,
)
from cayu.collaboration.request_access import RequestRegistration
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import SQLiteSessionStore
from cayu.storage.collaboration_postgres import PostgresCollaborationStore
from cayu.storage.collaboration_sqlite import SQLiteCollaborationStore
from cayu.storage.migrations import SchemaMode

stores = identity.stores
backend = exports.backend
SHORT = 0.2
INVALID = [0, -1, 3600.1, float("inf"), float("nan"), True, "10", None]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def collaboration(**settings):
    return replace(identity.registration(), **settings)


def request_registration():
    return RequestRegistration(mandates=UnusedResolver(), max_ttl_ms=60_000)


def session_backend(tmp_path):
    def factory(_store_type=None):
        return SQLiteSessionStore(
            tmp_path / "exports.sqlite", public_authority_alias_codec=exports._codec()
        )

    return "sqlite", factory


def hold_writes(store, monkeypatch):
    """Keep the store's next write open, after it ran, until released."""
    entered, release = asyncio.Event(), asyncio.Event()
    original = store._transaction

    @asynccontextmanager
    async def held(scope, *, write):
        async with original(scope, write=write) as tx:
            yield tx
            if write:
                entered.set()
                await release.wait()

    monkeypatch.setattr(store, "_transaction", held)
    return entered, release


def dump(path):
    with sqlite3.connect(path) as connection:
        return list(connection.iterdump())


async def initialize(application):
    """A short setting can end the wait for a slow first connection; join it again."""
    for _ in range(100):
        with suppress(CollaborationUnavailable):
            return await application.initialize_collaboration()
    raise AssertionError("Collaboration never initialized")


def lengthen(store, reg):
    """Another application with a longer setting, for work after the short wait."""
    return identity.app(store, replace(reg, observation_timeout_s=30))


async def hold_create(store, application, monkeypatch, key="held"):
    initialized = await initialize(application)
    entered, release = hold_writes(store, monkeypatch)
    request = ParticipantCreate(
        operation=initialized.operation(key), configuration=identity.configuration()
    )
    caller = asyncio.create_task(application.create_participant(request, context=identity.CONTEXT))
    await asyncio.wait_for(entered.wait(), 5)
    return request, caller, release


@pytest.mark.anyio
async def test_short_store_timeout_keeps_the_operation_and_reads_its_outcome_back(
    stores, monkeypatch
):
    store = stores()
    reg = collaboration(observation_timeout_s=SHORT)
    application = identity.app(store, reg)
    request, caller, release = await hold_create(store, application, monkeypatch)
    try:
        with pytest.raises(CollaborationUnavailable):
            await asyncio.wait_for(caller, 5)
        assert len(store._owners.pending) == 1
        # The write still runs, so draining without a timeout has the same bound.
        with pytest.raises(CollaborationUnavailable, match="draining"):
            await asyncio.wait_for(application.drain_collaboration_requests(), 5)
    finally:
        release.set()
        await asyncio.gather(caller, *store._owners.pending, return_exceptions=True)
    await application.drain_collaboration_requests()
    application = lengthen(store, reg)
    await application.initialize_collaboration()
    receipt = await application.create_participant(request, context=identity.CONTEXT)
    assert receipt.event.sequence == 2
    found = await application.lookup_participant_operation(
        receipt.expected, context=identity.CONTEXT
    )
    assert isinstance(found, ExactMatch) and found.receipt == receipt


@pytest.mark.anyio
async def test_longer_store_timeout_waits_for_a_slow_operation(stores, monkeypatch):
    store = stores()
    application = identity.app(store, collaboration(observation_timeout_s=30))
    assert store._owners.observation_timeout == 30
    # The same delay ends the wait of the test above.
    _, caller, release = await hold_create(store, application, monkeypatch)
    try:
        await asyncio.sleep(2 * SHORT)
        assert not caller.done()
    finally:
        release.set()
    assert (await caller).event.sequence == 2


@pytest.mark.anyio
async def test_creating_the_schema_is_not_timed_as_an_operation(postgres_test_dsn, monkeypatch):
    store = PostgresCollaborationStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
    application = identity.app(store, collaboration(observation_timeout_s=SHORT))
    entered, release = asyncio.Event(), asyncio.Event()
    create_schema = store._reconcile_schema

    async def slow():
        entered.set()
        await release.wait()
        await create_schema()

    monkeypatch.setattr(store, "_reconcile_schema", slow)
    try:
        abandoned = asyncio.create_task(application.initialize_collaboration())
        await entered.wait()
        abandoned.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abandoned
        # It goes on for the next caller, who joins it and waits past the setting.
        caller = asyncio.create_task(application.initialize_collaboration())
        await asyncio.sleep(2 * SHORT)
        assert not caller.done()
        # The initialization itself is timed, so give it time once the schema is there.
        store._owners.observation_timeout = 30
        release.set()
        initialized = await caller
        assert await application.initialize_collaboration() == initialized
    finally:
        release.set()
        await store.close()


@pytest.mark.anyio
async def test_store_close_waits_as_long_as_the_setting(stores, monkeypatch):
    store = stores()
    reg = collaboration(observation_timeout_s=SHORT)
    application = identity.app(store, reg)
    _, caller, release = await hold_create(store, application, monkeypatch)
    try:
        with pytest.raises(CollaborationUnavailable):
            await asyncio.wait_for(store.close(), 5)
    finally:
        release.set()
        await asyncio.gather(caller, *store._owners.pending, return_exceptions=True)
        lengthen(store, reg)


@pytest.mark.parametrize("requests", [False, True])
@pytest.mark.anyio
async def test_shutdown_reports_a_pending_store_write_and_keeps_a_shared_store_open(
    stores, monkeypatch, requests
):
    store = stores()
    reg = collaboration(observation_timeout_s=SHORT)
    settings = {"collaboration_requests": request_registration()} if requests else {}
    closing, other = identity.app(store, reg, **settings), identity.app(store, reg)
    initialized = await initialize(other)
    _, caller, release = await hold_create(store, closing, monkeypatch)
    try:
        with pytest.raises(CollaborationUnavailable):
            await asyncio.wait_for(caller, 5)
        assert closing._shutdown_late_work()["collaboration_requests"] == "late_work"
        outcome = await closing.aclose(timeout_s=0.5)
        steps = {step.subsystem: step for step in outcome.steps}
        assert steps["collaboration_requests"].status != "settled"
    finally:
        release.set()
        await asyncio.gather(caller, *store._owners.pending, return_exceptions=True)
        lengthen(store, reg)
    assert (await closing.aclose(timeout_s=10)).settled
    assert closing._request_coordinator.owners.closed
    # Only the closed application stopped; the other one still writes and is not sealed.
    assert not store._owners.closed
    assert not other._request_coordinator.owners.closed
    await identity.create(other, initialized, "after-close")


@pytest.mark.anyio
async def test_application_without_collaboration_drains_and_closes():
    application = CayuApp(enable_logging=False)
    assert application._request_coordinator.owners.observation_timeout == 10
    await application.drain_collaboration_requests()
    assert (await application.aclose(timeout_s=10)).settled


@pytest.mark.parametrize("requests", [False, True])
@pytest.mark.parametrize("settings, expected", [({}, 10), ({"observation_timeout_s": 45}, 45)])
@pytest.mark.anyio
async def test_store_timeout_reaches_the_owners_that_work_on_the_store(
    settings, expected, requests
):
    store = InMemoryCollaborationStore()
    reg = collaboration(**settings)
    application = identity.app(
        store,
        reg,
        session_store=InMemorySessionStore(),
        collaboration_requests=request_registration() if requests else None,
    )
    initialized = await application.initialize_collaboration()
    assert store._owners.observation_timeout == expected
    assert application._request_coordinator.owners.observation_timeout == expected
    ticket = SimpleNamespace(owner=initialized.owner)
    waits = HostWaitOwner(application)._receiver(SimpleNamespace(delivery_ticket=ticket))
    continuations = HostContinuationOwner(application)._receiver(
        SimpleNamespace(
            ticket=ticket,
            preparation=SimpleNamespace(
                registration=SimpleNamespace(child=SimpleNamespace(destination=initialized.owner))
            ),
        )
    )
    receiver = application.collaboration_wait_latch_receiver()
    assert receiver._owners is application._request_coordinator.owners
    assert waits.owners.observation_timeout == expected
    assert continuations.owners.observation_timeout == expected
    # An export has its own setting.
    assert application._session_export_coordinator.owners.observation_timeout == 10


@pytest.mark.parametrize("order", [(2, 30), (30, 2)])
def test_applications_sharing_a_store_use_the_longest_store_timeout(order):
    store = InMemoryCollaborationStore()
    applications = []
    for seconds in order:
        reg = collaboration(observation_timeout_s=seconds)
        applications.append(identity.app(store, reg, collaboration_requests=request_registration()))
    assert store._owners.observation_timeout == 30
    # Each application's own requests keep its own setting.
    assert (
        tuple(app._request_coordinator.owners.observation_timeout for app in applications) == order
    )


@pytest.mark.parametrize("value", INVALID)
def test_invalid_store_timeout_is_refused_before_the_store_changes(value):
    store = InMemoryCollaborationStore()
    with pytest.raises(ValueError, match="Observation timeout"):
        identity.app(store, collaboration(observation_timeout_s=value))
    assert store._owners.observation_timeout == 10


@pytest.mark.parametrize("failure", ["requests", "exports"])
def test_failed_application_build_leaves_the_shared_store_timeout(tmp_path, failure):
    store = InMemoryCollaborationStore()
    identity.app(store, collaboration(observation_timeout_s=2))
    longer = collaboration(observation_timeout_s=300)
    if failure == "requests":
        invalid = replace(request_registration(), max_ttl_ms=0)
        with pytest.raises(CollaborationContractError):
            identity.app(store, longer, collaboration_requests=invalid)
    else:
        with pytest.raises(ValueError, match="Observation timeout"):
            exports.Harness(session_backend(tmp_path)[1]).app(
                observation_timeout_s=0, collaboration=longer, collaboration_store=store
            )
    assert store._owners.observation_timeout == 2


@pytest.mark.anyio
async def test_restart_with_another_store_timeout_keeps_every_stored_byte(tmp_path):
    path = tmp_path / "collaboration.sqlite"
    reg = collaboration()
    store = SQLiteCollaborationStore(path)
    application = identity.app(store, reg)
    initialized = await application.initialize_collaboration()
    request, receipt = await identity.create(application, initialized)
    await store.close()
    stored = dump(path)

    for seconds in (0.5, 300):
        store = SQLiteCollaborationStore(path)
        restarted = identity.app(store, replace(reg, observation_timeout_s=seconds))
        try:
            assert await restarted.initialize_collaboration() == initialized
            assert await restarted.create_participant(request, context=identity.CONTEXT) == receipt
        finally:
            await store.close()
        assert dump(path) == stored


def test_short_export_timeout_keeps_the_export_and_reads_its_outcome_back(backend):
    async def run():
        async with exports.harness(backend) as case:
            patient, store, _, _ = case.app()
            await case.create(store)
            req = await case.request(patient)
            app, _, _, projector = case.app(observation_timeout_s=SHORT)
            projector.release = threading.Event()
            with pytest.raises(SessionExportUnavailable):
                await asyncio.wait_for(app.export_session(req, context=exports.CONTEXT), 5)
            pending = tuple(app._session_export_coordinator.owners.pending)
            assert len(pending) == 1
            with pytest.raises(CollaborationUnavailable, match="draining"):
                await asyncio.wait_for(app.drain_session_exports(), 5)
            projector.release.set()
            await asyncio.gather(*pending)
            found = await patient.lookup_session_export(req, context=exports.CONTEXT)
            assert found.status == "match"
            assert projector.calls == 1
            assert len(await exports.published(store, case.session_id)) == 1

    asyncio.run(run())


def test_longer_export_timeout_waits_for_a_slow_export(backend):
    async def run():
        async with exports.harness(backend) as case:
            app, store, _, projector = case.app(observation_timeout_s=30)
            assert app._session_export_coordinator.owners.observation_timeout == 30
            await case.create(store)
            req = await case.request(app)
            projector.release = threading.Event()
            caller = asyncio.create_task(app.export_session(req, context=exports.CONTEXT))
            assert await asyncio.to_thread(projector.entered.wait, 5)
            await asyncio.sleep(2 * SHORT)
            assert not caller.done()
            projector.release.set()
            assert (await caller).expected.intent.request == req

    asyncio.run(run())


@pytest.mark.parametrize("value", INVALID)
def test_invalid_export_timeout_is_refused(tmp_path, value):
    with pytest.raises(ValueError, match="Observation timeout"):
        exports.Harness(session_backend(tmp_path)[1]).app(observation_timeout_s=value)


def test_restart_with_another_export_timeout_keeps_every_stored_byte(tmp_path):
    async def run():
        backend = session_backend(tmp_path)
        async with exports.harness(backend) as case:
            app, store, _, _ = case.app()
            await case.create(store)
            req = await case.request(app)
            receipt = await app.export_session(req, context=exports.CONTEXT)
        stored = dump(tmp_path / "exports.sqlite")
        for seconds in (0.5, 300):
            async with exports.harness(backend) as case:
                app, *_ = case.app(observation_timeout_s=seconds)
                assert await app.export_session(req, context=exports.CONTEXT) == receipt
            assert dump(tmp_path / "exports.sqlite") == stored

    asyncio.run(run())
