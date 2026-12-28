"""A session deleted while a worker starts its dispatch fails that dispatch, not the worker."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
from base64 import urlsafe_b64encode

import pytest
from pydantic import SecretStr
from tests.core import test_dispatch_closed_session as closed_session
from tests.core.test_dispatch import _dispatch_request
from tests.core.test_held_dispatches import _count

from cayu._resource_access_errors import ResourceAccessDenied
from cayu.runtime.public_authority import (
    PublicAuthorityAliasCodec,
    PublicAuthorityAliasKeyring,
    PublicSessionAliasNotFound,
)
from cayu.sessions import InMemorySessionStore
from cayu.storage import (
    PostgresSessionStore,
    PostgresTaskStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.storage.migrations import SchemaMode
from cayu.tasks import DispatchStatus, InMemoryTaskStore, TaskStatus, TaskStoreDispatcher
from cayu.tasks import _execution_settlement as ownership
from cayu.tasks._execution_settlement import has_task_execution_settlement_pending
from cayu.tasks._group_maintenance import TaskGroupMaintenance

unique = closed_session.unique
world = closed_session.world
every_store = pytest.mark.parametrize("backend", closed_session.BACKENDS)


@pytest.fixture(autouse=True)
def patient(monkeypatch) -> None:
    """A step alone gives up on a store that is slow, here because the machine is busy."""

    monkeypatch.setattr(ownership, "_OBSERVATION_TIMEOUT_SECONDS", 30)


async def _submit(world, session_id, name):
    return await world.app.dispatch(_dispatch_request(session_id, name))


async def _state(world, handle):
    task = await world.task(handle)
    return task.status, task.error


def _once_read(monkeypatch, world, session_id, happens):
    """``happens`` once, after a worker read the session and before it starts the run."""

    coordinator = world.app._queued_dispatch_coordinator
    execute, load, starting = coordinator.execute, coordinator._load_terminal_event, []

    def starts(envelope):
        if envelope.request.session_id == session_id:
            starting.append(envelope)
        return execute(envelope)

    async def reads(**kwargs):
        found = await load(**kwargs)
        if starting:
            starting.clear()
            await happens()
        return found

    monkeypatch.setattr(coordinator, "execute", starts)
    monkeypatch.setattr(coordinator, "_load_terminal_event", reads)


async def _work_until_done(world, handle):
    """One worker, which has to live until this dispatch is through."""

    stop = asyncio.Event()
    worker = asyncio.create_task(
        world.dispatcher.run_worker(world.app, worker_id="worker", stop=stop, poll_interval_s=0.01)
    )
    try:
        async with asyncio.timeout(60):
            while not worker.done() and (await world.task(handle)).status in {
                TaskStatus.PENDING,
                TaskStatus.CLAIMED,
            }:
                await asyncio.sleep(0.02)
    finally:
        stop.set()
        await worker


@every_store
def test_the_dispatch_fails_and_the_worker_goes_on(backend, world, unique, monkeypatch) -> None:
    async def scenario(world):
        gone, other = unique("gone"), unique("other")
        await world.run(gone, "hello")
        await world.run(other, "hello")
        first = await _submit(world, gone, unique("first"))
        second = await _submit(world, other, unique("second"))

        async def delete():
            assert await world.app.delete_session(gone, finished_only=False)

        _once_read(monkeypatch, world, gone, delete)
        await _work_until_done(world, second)
        assert (await world.task(second)).status is TaskStatus.COMPLETED
        failed = await world.task(first)
        assert failed.status is TaskStatus.FAILED
        assert failed.error["error"] == "Queued dispatch target session no longer exists."

    world(scenario, backend)


def _codec(*names):
    """Accepts aliases of these keys, and signs new ones with the last."""

    def key(name):
        return SecretStr(urlsafe_b64encode(name.encode().ljust(32, b"0")).decode().rstrip("="))

    return PublicAuthorityAliasCodec(
        PublicAuthorityAliasKeyring(
            active_key_id=names[-1], keys={name: key(name) for name in names}
        )
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("when", ["before the claim", "while it starts"])
def test_an_alias_that_names_no_session_fails_the_dispatch_and_not_the_worker(
    when, backend, sqlite_resources, unique, monkeypatch
) -> None:
    codec = _codec("key")

    async def main():
        async with sqlite_resources as resources:
            if backend == "memory":
                stores = (
                    InMemorySessionStore(public_authority_alias_codec=codec),
                    InMemoryTaskStore(),
                )
            else:
                path = resources.path("alias.sqlite")
                stores = (
                    SQLiteSessionStore(path, public_authority_alias_codec=codec),
                    SQLiteTaskStore(path),
                )
                for store in stores:
                    resources.own(store)
            world = closed_session._World(*stores)
            gone, other = unique("gone"), unique("other")
            await world.run(gone, "hello")
            await world.run(other, "hello")
            (alias,) = codec.aliases(gone, field_name="session_id")
            first = await _submit(world, alias, unique("first"))
            behind = await _submit(world, alias, unique("behind"))
            second = await _submit(world, other, unique("second"))

            async def delete():
                assert await world.app.delete_session(gone, finished_only=False)
                # Only the in-memory store forgets the alias by itself.
                resolve = stores[0].resolve_public_authority_alias

                async def forgotten(value, **scope):
                    return None if value == alias else await resolve(value, **scope)

                monkeypatch.setattr(stores[0], "resolve_public_authority_alias", forgotten)

            if when == "before the claim":
                await delete()
            else:
                _once_read(monkeypatch, world, alias, delete)
            await _work_until_done(world, second)
            await _work_until_done(world, behind)
            assert (await world.task(second)).status is TaskStatus.COMPLETED
            for handle in (first, behind):
                failed = await world.task(handle)
                assert failed.status is TaskStatus.FAILED
                assert "registered under the public alias" in failed.error["error"]

    asyncio.run(asyncio.wait_for(main(), 120))


class _Reopened:
    """One database and queue, whose session store is opened again with other alias keys."""

    def __init__(self, request, resources, unique, backend) -> None:
        self.resources, self.queue, self.backend = resources, unique("queue"), backend
        self.opened = []
        if backend == "memory":
            self.sessions, self.tasks = InMemorySessionStore(), InMemoryTaskStore()
        elif backend == "sqlite":
            self.path = resources.path("alias.sqlite")
            self.tasks = resources.own(SQLiteTaskStore(self.path))
        else:
            self.dsn = request.getfixturevalue("postgres_test_dsn")
            self.tasks = self._own(PostgresTaskStore(self.dsn, **_POOL))

    def _own(self, store):
        self.opened.append(store)
        return store

    async def close(self) -> None:
        for store in self.opened:
            await store.close()

    def world(self, *keys, dispatcher=None):
        codec = _codec(*keys)
        if self.backend == "memory":
            # It lives in one process, so its keys are changed in place.
            sessions = self.sessions
            sessions._public_authority_alias_codec = codec
        elif self.backend == "sqlite":
            sessions = self.resources.own(
                SQLiteSessionStore(self.path, public_authority_alias_codec=codec)
            )
        else:
            sessions = self._own(
                PostgresSessionStore(self.dsn, public_authority_alias_codec=codec, **_POOL)
            )
        world = closed_session._World(sessions, self.tasks)
        world.dispatcher = world.app.dispatcher = dispatcher or TaskStoreDispatcher(
            self.tasks, task_type=self.queue
        )
        return world


_POOL = {"min_size": 1, "max_size": 2, "schema_mode": SchemaMode.CREATE}


@pytest.fixture
def reopened(request, sqlite_resources, unique):
    def run(backend, scenario):
        async def main():
            async with sqlite_resources as resources:
                stores = _Reopened(request, resources, unique, backend)
                try:
                    await scenario(stores)
                finally:
                    await stores.close()

        asyncio.run(asyncio.wait_for(main(), 180))

    return run


def _count_all(monkeypatch, store):
    """Count every call of the store's public methods that may read or write something."""

    names = [
        name
        for name in dir(type(store))
        if not name.startswith("_") and inspect.iscoroutinefunction(getattr(type(store), name))
    ]
    return _count(monkeypatch, store, names)


@every_store
@pytest.mark.parametrize("comes_back", ["in a new process", "in this one"])
def test_a_dispatch_of_a_retired_key_waits_until_the_key_is_accepted(
    comes_back, backend, reopened, unique, monkeypatch, caplog
) -> None:
    async def scenario(stores):
        world, session, other = stores.world("old"), unique("session"), unique("other")
        await world.run(session, "hello")
        await world.run(other, "hello")
        (alias,) = _codec("old").aliases(session, field_name="session_id")
        first = await _submit(world, alias, unique("first"))
        behind = await _submit(world, alias, unique("behind"))

        retired = stores.world("new")
        passes = await _submit(retired, other, unique("passes"))
        assert (await retired.step()).metadata["requeued"] is True
        assert (await retired.step()).dispatch_id == passes.dispatch_id
        waiting = await retired.task(first)
        assert (waiting.status, waiting.error) == (TaskStatus.PENDING, None)
        assert "The key 'old' of its session's public alias" in waiting.status_reason

        # The look after a finished dispatch also looks for receipts, once.
        assert await retired.step() is None
        with monkeypatch.context() as counting:
            asked = _count_all(counting, retired.sessions)
            claimed = _count_all(counting, retired.tasks)
            # Task groups are looked for once a second, however many looks fall into it.
            maintenance = TaskGroupMaintenance.for_store(retired.tasks)
            counting.setattr(maintenance, "next_scan_at", math.inf)
            for _ in range(5):
                assert await retired.step() is None
            # An idle look asks the queue, and nothing of the sessions.
            assert asked == []
            assert set(claimed) == {"claim_task"}
        assert sum(first.metadata["queue_task_id"] in r.getMessage() for r in caplog.records) == 1

        dispatcher = retired.dispatcher if comes_back == "in this one" else None
        accepted = stores.world("old", "new", dispatcher=dispatcher)
        for handle in (first, behind):
            assert (await accepted.step()).dispatch_id == handle.dispatch_id
            assert await _state(accepted, handle) == (TaskStatus.COMPLETED, None)

    with caplog.at_level(logging.WARNING, logger="cayu"):
        reopened(backend, scenario)


@every_store
def test_a_dispatch_of_a_retired_key_can_be_cancelled(backend, reopened, unique) -> None:
    async def scenario(stores):
        world, session = stores.world("old"), unique("session")
        await world.run(session, "hello")
        (alias,) = _codec("old").aliases(session, field_name="session_id")
        first = await _submit(world, alias, unique("first"))
        retired = stores.world("new")
        behind = await _submit(retired, session, unique("behind"))
        await retired.step()
        assert await retired.step() is None
        await stores.tasks.cancel_task(first.metadata["queue_task_id"])
        assert (await retired.step()).dispatch_id == behind.dispatch_id
        assert await _state(retired, behind) == (TaskStatus.COMPLETED, None)

    reopened(backend, scenario)


def test_sending_it_again_says_that_the_alias_is_not_found(reopened, unique) -> None:
    async def scenario(stores):
        world, session = stores.world("old"), unique("session")
        await world.run(session, "hello")
        (alias,) = _codec("old").aliases(session, field_name="session_id")
        name = unique("first")
        first = await _submit(world, alias, name)
        retired = stores.world("new")
        for _ in range(2):
            with pytest.raises(PublicSessionAliasNotFound):
                await _submit(retired, alias, name)
            await retired.step()
        assert await _state(retired, first) == (TaskStatus.PENDING, None)

    reopened("memory", scenario)


def test_a_queue_that_passes_over_nothing_still_never_fails_it(
    reopened, unique, monkeypatch
) -> None:
    async def scenario(stores):
        world, session = stores.world("old"), unique("session")
        await world.run(session, "hello")
        (alias,) = _codec("old").aliases(session, field_name="session_id")
        first = await _submit(world, alias, unique("first"))
        retired = stores.world("new")
        monkeypatch.setattr(retired.dispatcher._held, "_store_passes_over", False)
        for _ in range(2):
            assert (await retired.step()).metadata["requeued"] is True
            assert await _state(retired, first) == (TaskStatus.PENDING, None)

    reopened("memory", scenario)


@every_store
@pytest.mark.parametrize("alias_is", ["of a retired key", "not registered"])
def test_a_run_that_ended_settles_its_dispatch_whatever_the_alias_says(
    alias_is, backend, reopened, unique, monkeypatch
) -> None:
    async def scenario(stores):
        world, session = stores.world("old"), unique("session")
        await world.run(session, "hello")
        (alias,) = _codec("old").aliases(session, field_name="session_id")
        handle = await _submit(world, alias, unique("first"))

        async def before_it_is_stored(_runtime, task, worker_id, request, *_, **owned):
            await world.dispatcher._release_drained_dispatch_claim(
                task=task,
                worker_id=worker_id,
                lease_authority=owned["lease_authority"],
                failure=RuntimeError("the worker ended here"),
            )
            return world.dispatcher._handle(
                request,
                DispatchStatus.SUBMITTED,
                queue_task_id=task.id,
                envelope=owned["envelope"],
                requeued=True,
            )

        monkeypatch.setattr(world.dispatcher, "_terminalize", before_it_is_stored)
        await world.step()
        assert await _state(world, handle) == (TaskStatus.PENDING, None)
        assert len(await world.sessions.list_queued_dispatch_terminal_receipts()) == 1

        later = stores.world("new" if alias_is == "of a retired key" else "old")
        if alias_is == "not registered":

            async def forgotten(*_args, **_scope):
                return None

            monkeypatch.setattr(later.sessions, "resolve_public_authority_alias", forgotten)
        await later.step()
        assert await _state(later, handle) == (TaskStatus.COMPLETED, None)
        assert await later.sessions.list_queued_dispatch_terminal_receipts() == []
        assert len(later.provider.answered) == 0
        assert await later.app.delete_session(session, finished_only=False)

    reopened(backend, scenario)


@every_store
@pytest.mark.parametrize(
    "answer",
    [
        ConnectionError("the store did not answer"),
        ResourceAccessDenied(),
    ],
    ids=["no answer", "no access"],
)
def test_a_lookup_that_does_not_find_out_is_no_proof(
    answer, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        handle = await _submit(world, session, unique("first"))
        coordinator = world.app._queued_dispatch_coordinator

        async def unknown(_envelope):
            raise answer

        async def fail():
            monkeypatch.setattr(coordinator, "settlement_state", unknown)
            raise RuntimeError("the run did not start")

        _once_read(monkeypatch, world, session, fail)
        with pytest.raises(RuntimeError, match="the run did not start") as raised:
            await world.step()
        assert has_task_execution_settlement_pending(raised.value)
        assert await _state(world, handle) == (TaskStatus.CLAIMED, None)

    world(scenario, backend)


@every_store
def test_a_session_that_this_caller_may_not_see_is_not_taken_for_a_deleted_one(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        handle = await _submit(world, session, unique("first"))

        async def hidden(*_args):
            raise ResourceAccessDenied()

        with monkeypatch.context() as access:

            async def fail():
                access.setattr("cayu.resource_access.current_data_bounds", hidden)
                with pytest.raises(ResourceAccessDenied):
                    await world.sessions.load(session)
                raise RuntimeError("the run did not start")

            _once_read(access, world, session, fail)
            with pytest.raises(RuntimeError, match="the run did not start"):
                await world.step()
        assert await _state(world, handle) == (TaskStatus.CLAIMED, None)

    world(scenario, backend)
