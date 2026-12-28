"""One dispatcher serves several applications: what one can't start, another one may."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import weakref

import pytest
from tests.core import test_held_dispatches as held
from tests.core.test_dispatch_deleted_session import _codec
from tests.core.test_mcp import _fake_tool_definitions, _fake_toolset

from cayu import AgentSpec, CayuApp
from cayu.budgets import BudgetLimit, BudgetPolicy, default_price_book
from cayu.sessions._model_failover import ModelTarget
from cayu.tasks import TaskStatus, TaskStoreDispatcher
from cayu.tools.exposure import ToolCapabilityCeiling

unique, world, patient = held.unique, held.world, held.patient
every_store = held.every_store
RARE = ModelTarget(provider_name="rare", model="rare")


class _Rare(held._Gone):
    def __init__(self) -> None:
        super().__init__()
        self.name = "rare"


def _application(world, *, without=()):
    """An application as the sender's, but for what it is made without."""

    app = CayuApp(
        session_store=world.sessions,
        task_store=world.tasks,
        enable_logging=False,
    )
    app.register_provider(world.other, default=True)
    app.register_agent(AgentSpec(name="other", model="scripted-model", provider_name="other"))
    for kind in ("agent", "provider", "environment"):
        if kind not in without:
            _register(world, app, kind)
    if "other budget" in without:
        limit = BudgetLimit(scope="app", max_estimated_cost=1, pricing=default_price_book())
        app.budget_policy = BudgetPolicy(limits=(limit,))
    return app


def _register(world, app, kind):
    if kind == "agent":
        app.register_agent(
            AgentSpec(name="root", model="scripted-model"),
            tools=world.tools,
            tool_policy=held.closed_session._AskBeforePosting(),
        )
    elif kind == "provider":
        app.register_provider(world.provider)
    else:
        app.register_environment(world.box)


async def _step(world, app):
    return await world.dispatcher.process_next(app, worker_id="worker")


async def _asked(world, handle):
    """How often it was claimed and put back: each of the two raises the generation."""

    return (await world.task(handle)).claim_generation // 2


@every_store
@pytest.mark.parametrize("order", ["ab", "ba"])
def test_each_application_of_a_dispatcher_takes_what_fits_it(order, backend, world, unique) -> None:
    async def scenario(world):
        sessions = {name: unique(name) for name in "ab"}
        for session in sessions.values():
            await world.run(session, "hello")
        world.app.register_provider(held._Gone())
        world.app.register_provider(_Rare())
        apps = {name: held._process(world)[0] for name in "ab"}
        apps["a"].register_provider(held._Gone())
        apps["b"].register_provider(_Rare())
        targets = {"a": held.GONE, "b": RARE}
        # The first one in the queue is for the application that asks last.
        sent = {
            name: await held._submit(world, sessions[name], unique(name), target=targets[name])
            for name in reversed(order)
        }
        first, last = order
        left = await _step(world, apps[first])
        assert left.dispatch_id == sent[last].dispatch_id
        assert left.metadata["requeued"] is True
        assert (await _step(world, apps[last])).dispatch_id == sent[last].dispatch_id
        assert await held._status(world, sent[last]) is TaskStatus.COMPLETED
        assert (await _step(world, apps[first])).dispatch_id == sent[first].dispatch_id
        for app in apps.values():
            assert await _step(world, app) is None
        for handle in sent.values():
            assert await held._status(world, handle) is TaskStatus.COMPLETED

    world(scenario, backend)


@every_store
def test_applications_that_take_turns_each_look_into_every_queue(backend, world, unique) -> None:
    async def scenario(world):
        gone, free = unique("gone"), unique("free")
        for session in (gone, free):
            await world.run(session, "hello")
        world.app.register_provider(held._Gone())
        # A dispatch that names its tools is in a queue of its own, which is read first.
        named = ToolCapabilityCeiling(tool_names=tuple(tool.spec.name for tool in world.tools))
        handles = [
            await held._submit(
                world, gone, unique("g"), target=held.GONE, tool_capability_ceiling=named
            ),
            await held._submit(world, free, unique("f")),
        ]
        queues = [(await world.task(handle)).type for handle in handles]
        assert queues == list(world.dispatcher._claim_task_types())[-2:]
        lacks, fits = held._process(world)[0], held._process(world)[0]
        fits.register_provider(held._Gone())
        assert (await _step(world, lacks)).metadata["requeued"] is True
        assert (await _step(world, fits)).dispatch_id == handles[0].dispatch_id
        assert await held._status(world, handles[0]) is TaskStatus.COMPLETED

    world(scenario, backend)


@every_store
def test_workers_of_two_applications_ask_once_each_until_one_fits(backend, world, unique) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        world.app.register_provider(held._Gone())
        first = await held._submit(world, session, unique("first"), target=held.GONE)
        before = await _asked(world, first)
        apps = [held._process(world)[0] for _ in range(2)]
        stop = asyncio.Event()
        workers = [
            asyncio.create_task(
                world.dispatcher.run_worker(app, worker_id=f"w{n}", stop=stop, poll_interval_s=0.01)
            )
            for n, app in enumerate(apps)
        ]
        try:
            while await _asked(world, first) < before + 2:
                await asyncio.sleep(0.01)
            # They go on looking meanwhile.
            await asyncio.sleep(0.2)
            assert await _asked(world, first) == before + 2
            assert await held._status(world, first) is TaskStatus.PENDING
            # Only the second one fits now, whichever of them looks next.
            apps[1].register_provider(held._Gone())
            while await held._status(world, first) is not TaskStatus.COMPLETED:
                await asyncio.sleep(0.01)
        finally:
            stop.set()
            await asyncio.gather(*workers)

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside another application"])
@pytest.mark.parametrize("kind", ["agent", "provider", "environment", "other budget"])
def test_what_is_registered_later_lets_it_start(
    kind, beside, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello", environment_name="box")
        first = await held._submit(world, session, unique("first"))
        second = await held._submit(world, session, unique("second"))
        app = _application(world, without=(kind,))
        others = [_application(world, without=(kind,))] if beside else []
        for each in (app, *others):
            assert (await _step(world, each)).metadata["requeued"] is True
        asked = await _asked(world, first)
        reads = held._count(
            monkeypatch, world.sessions, ["load", "load_sessions", "load_checkpoint"]
        )
        for _ in range(3):
            for each in (app, *others):
                assert await _step(world, each) is None
        # Nothing changed, so it isn't asked for, and no session is read.
        assert await _asked(world, first) == asked
        assert reads == []
        if kind == "other budget":
            app.budget_policy = None
        else:
            _register(world, app, kind)
        for other in others:
            assert await _step(world, other) is None
        for handle in (first, second):
            assert (await _step(world, app)).dispatch_id == handle.dispatch_id
            assert await held._status(world, handle) is TaskStatus.COMPLETED

    world(scenario, backend)


@every_store
def test_a_tool_that_its_server_adds_later_lets_it_be_asked_for(backend, world, unique) -> None:
    async def scenario(world):
        session, app = unique("session"), held._process(world)[0]
        toolset = _fake_toolset(connection_id="worker")
        app.register_agent(
            AgentSpec(name="served", model="scripted-model"), mcp_toolsets=(toolset,)
        )
        try:
            await world.run(session, "hello")
            world.app.register_provider(held._Gone())
            first = await held._submit(world, session, unique("first"), target=held.GONE)
            await _step(world, app)
            asked = await _asked(world, first)
            await app.refresh_mcp_toolset(toolset)
            assert await _step(world, app) is None
            assert await _asked(world, first) == asked
            toolset.session.definitions = _fake_tool_definitions("echo", "second")
            await app.refresh_mcp_toolset(toolset)
            assert (await _step(world, app)).dispatch_id == first.dispatch_id
            assert await _asked(world, first) == asked + 1
            assert await _step(world, app) is None
        finally:
            await toolset.close()

    world(scenario, backend)


@every_store
def test_what_is_registered_during_the_refusal_is_not_missed(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        world.app.register_provider(held._Gone())
        first = await held._submit(world, session, unique("first"), target=held.GONE)
        app = held._process(world)[0]
        mine = world.dispatcher._held.of(app)
        read = mine.read_unfit

        async def registering(*args):
            app.register_provider(held._Gone())
            return await read(*args)

        monkeypatch.setattr(mine, "read_unfit", registering)
        assert (await _step(world, app)).metadata["requeued"] is True
        assert (await _step(world, app)).dispatch_id == first.dispatch_id
        assert await held._status(world, first) is TaskStatus.COMPLETED

    world(scenario, backend)


def test_a_key_accepted_later_lets_the_same_application_start_it(world, unique) -> None:
    async def scenario(world):
        session = unique("session")
        world.sessions._public_authority_alias_codec = _codec("old")
        await world.run(session, "hello")
        (alias,) = _codec("old").aliases(session, field_name="session_id")
        first = await held._submit(world, alias, unique("first"))
        world.sessions._public_authority_alias_codec = _codec("new")
        apps = [held._process(world)[0] for _ in range(2)]
        for app in apps:
            assert (await _step(world, app)).metadata["requeued"] is True
        asked = await _asked(world, first)
        for app in apps:
            assert await _step(world, app) is None
        assert await _asked(world, first) == asked
        world.sessions._public_authority_alias_codec = _codec("old", "new")
        assert (await _step(world, apps[1])).dispatch_id == first.dispatch_id
        assert await held._status(world, first) is TaskStatus.COMPLETED

    # Only this store can get other keys while it is open.
    world(scenario, "memory")


@every_store
def test_a_busy_session_is_asked_for_once_by_each_application(backend, world, unique) -> None:
    async def scenario(world):
        busy, free = unique("busy"), unique("free")
        await world.run(busy, "hello")
        await world.run(free, "hello")
        apps = [held._process(world)[0] for _ in range(2)]
        async with held._busy(world, busy):
            first = await held._submit(world, busy, unique("first"))
            behind = await held._submit(world, free, unique("behind"))
            before = await _asked(world, first)
            for app in apps:
                assert (await _step(world, app)).dispatch_id == first.dispatch_id
            assert (await _step(world, apps[0])).dispatch_id == behind.dispatch_id
            for app in (*apps, *apps):
                assert await _step(world, app) is None
            assert await _asked(world, first) == before + 2
        assert (await _step(world, apps[1])).dispatch_id == first.dispatch_id
        assert await held._status(world, first) is TaskStatus.COMPLETED

    world(scenario, backend)


def test_what_is_held_goes_with_its_application() -> None:
    dispatcher = TaskStoreDispatcher(held.InMemoryTaskStore())
    app = CayuApp(enable_logging=False)
    mine = dispatcher._held.of(app)
    assert dispatcher._held.of(app) is mine
    assert dispatcher._held.of(CayuApp(enable_logging=False)) is not mine
    gone = weakref.ref(app), weakref.ref(mine)
    with contextlib.suppress(RuntimeError):
        asyncio.run(app.aclose())
    del app, mine
    gc.collect()
    assert [each() for each in gone] == [None, None]
    assert len(dispatcher._held._applications) == 0
