# ruff: noqa: F401, F811 (`world`, `queue_world` and `unique` are fixtures)
"""A rollover decides a source that did not complete: its work goes on in one successor only.

Each way the source can go on is tried just before the write that starts the successor, and
after it. Whatever is first wins, and the work never goes on in both.
"""

from __future__ import annotations

import asyncio
from contextvars import Context

import psycopg
import pytest
from tests.core.test_dispatch_closed_session import _Provider as _QueueProvider
from tests.core.test_dispatch_closed_session import unique
from tests.core.test_dispatch_closed_session import world as queue_world
from tests.core.test_run_once_attempt_states import BACKENDS, world
from tests.core.test_run_once_closed_attempts import (
    MORE,
    _close,
    _dispatch,
    _drain,
    _fork,
    _interrupt,
    _message,
    _model_calls,
    _outside_content,
    _recorded_factory,
    _recover,
    _resume,
    _tried,
)
from tests.core.test_session_rollover_endings import SEED, _policy, _roll_over

from cayu import AgentSpec, EventType, SessionStatus
from cayu.budgets import RunLimits
from cayu.environments import EnvironmentSpec
from cayu.sessions import (
    SessionClosedConflict,
    SessionStore,
    run_once_attempt_id,
)
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    next_session_of,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.rollover import SESSION_ROLLOVER_METADATA_KEY
from cayu.tasks import InMemoryTaskStore, TaskStatus
from cayu.tasks.dispatch import TaskStoreDispatcher
from cayu.tasks.queries import TaskQuery


async def _run_below(world, parent, name, **options) -> str:
    request = world.request(parent_session_id=parent, **options)
    await _drain(world.app.run(request.model_copy(update={"session_id": name})))
    return name


async def _claimed(world):
    """A worker takes a queued resume and runs it."""

    await _dispatch(world)
    assert await world.app.dispatcher.process_next(world.app, worker_id="worker") is not None


async def _untouched(world, name) -> tuple:
    events = await world.store.query_events(EventQuery(session_id=name))
    return await world.store.load(name), await world.store.load_checkpoint(name), events


async def _tree(world, *steps, **app) -> dict[str, str]:
    """A failed source, a completed session below it and another one below that."""

    world.context_policy = _policy()
    world.build("fail", *steps, **app)
    await world.ask(attempts=1)
    child = await _run_below(world, world.name, f"{world.name}-child")
    below = await _run_below(world, child, f"{child}-below")
    assert (await world.store.load(world.name)).status is SessionStatus.FAILED
    return {"source": world.name, "below it": child, "two below it": below}


def _at(world, name):
    """``world`` with ``name`` as the session that the ways of continuing are tried on."""

    class At:
        app, store = world.app, world.store

    At.name = name
    At.request = world.request
    return At


async def _successors(world, source) -> list[str]:
    names = await world.app.session_descendant_ids(source)
    sessions = [await world.store.load(name) for name in names]
    return [each.id for each in sessions if SESSION_ROLLOVER_METADATA_KEY in each.metadata]


# These continue a session, or accept something that only a later run of it would read.
CONTINUES = {_resume, _claimed, _message, _outside_content}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("when", ["in the gap", "after"])
@pytest.mark.parametrize(
    "way",
    [
        _resume,
        _claimed,
        _dispatch,
        _message,
        _outside_content,
        _fork,
        _close,
        _interrupt,
        _recover,
    ],
)
def test_the_work_goes_on_in_one_place(way, when, backend, world) -> None:
    async def scenario(world):
        queue = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(queue)
        await _tree(world, task_store=queue, dispatcher=dispatcher)
        world.app.dispatcher = dispatcher
        calls = await _model_calls(world, world.name)
        create = world.store.create_profiled_fork
        refused = rolled = moved = failure = None

        async def try_and_create(**options):
            nonlocal refused, moved
            world.store.create_profiled_fork = create
            refused = await _tried(way, world)
            moved = await _untouched(world, world.name)
            return await create(**options)

        if when == "in the gap":
            world.store.create_profiled_fork = try_and_create
        try:
            rolled = await _roll_over(world)
        except (ValueError, RuntimeError) as error:
            failure = error
        if when == "after":
            refused = await _tried(way, world)

        held = when == "in the gap" and way in CONTINUES
        successors = await _successors(world, world.name)
        assert successors == ([] if held else [f"{world.name}-next"])
        assert (rolled is None) is held
        if held:
            assert refused is None
            assert "changed while" in str(failure)
            # The source is as whoever came first left it.
            assert await _untouched(world, world.name) == moved
            return
        while await dispatcher.process_next(world.app, worker_id="worker") is not None:
            pass
        assert await _model_calls(world, world.name) == calls
        if way in CONTINUES - {_claimed}:
            assert isinstance(refused, SessionClosedConflict)
            assert successors[0] in str(refused) and "Fork" in str(refused)
        if way in {_dispatch, _claimed}:
            [task] = await queue.list_tasks(TaskQuery())
            assert task.status is TaskStatus.FAILED
            assert successors[0] in task.error["error"]
        if way is _fork:
            assert refused is None and await _model_calls(world, f"{world.name}-fork") > 0

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_successor_and_the_same_call_finds_it(backend, world) -> None:
    async def scenario(world):
        await _tree(world)
        first = await _roll_over(world)
        assert await _roll_over(world) == first
        others = {"name": "another"}, {"seed": "Something else."}, {"metadata": {"a": 1}}
        for other in others:
            with pytest.raises(SessionClosedConflict, match=first.successor_session_id):
                await _roll_over(world, **other)
        with pytest.raises(SessionClosedConflict, match=first.successor_session_id):
            await world.app.roll_over_session(world.name)  # From a summary it hasn't got.
        await world.app.delete_session(first.successor_session_id)
        for other in ({}, *others):
            with pytest.raises(SessionClosedConflict, match=first.successor_session_id):
                await _roll_over(world, **other)
        assert await _successors(world, world.name) == []

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_rollovers_at_once_start_one_successor(backend, world) -> None:
    async def scenario(world):
        await _tree(world)
        results = await asyncio.gather(
            *(_roll_over(world, name) for name in ("one", "two", "one", "three")),
            return_exceptions=True,
        )
        [successor] = await _successors(world, world.name)
        for result in results:
            if isinstance(result, BaseException):
                assert isinstance(result, (SessionClosedConflict, SessionRunFenced)), result
            else:
                assert result.successor_session_id == successor
        checkpoint = await world.store.load_checkpoint(world.name)
        assert next_session_of(checkpoint[ABANDONED_SESSION_CHECKPOINT_KEY]) == successor
        for name in {"one", "two", "three"} - {successor.removeprefix(f"{world.name}-")}:
            with pytest.raises(SessionClosedConflict, match=successor):
                await _roll_over(world, name)

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_rollover_and_a_further_attempt_at_once(backend, world) -> None:
    """Only one of them follows the source, and the other gets its name."""

    async def scenario(world):
        await _tree(world)
        rolled, outcome = await asyncio.gather(
            _roll_over(world), world.ask(attempts=2), return_exceptions=True
        )
        second = run_once_attempt_id(world.name, 2)
        checkpoint = await world.store.load_checkpoint(world.name)
        following = next_session_of(checkpoint[ABANDONED_SESSION_CHECKPOINT_KEY])
        there = [
            name
            for name in (f"{world.name}-next", second)
            if await world.store.load(name) is not None
        ]
        assert there == [following]
        if following == second:
            assert outcome.session_id == second
            assert isinstance(rolled, (SessionClosedConflict, SessionRunFenced)), rolled
            with pytest.raises(SessionClosedConflict, match=second):
                await _roll_over(world)
        else:
            assert rolled.successor_session_id == following
            assert outcome.session_id == world.name
            assert (await world.ask(attempts=2)).session_id == world.name

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_completed_source_is_not_decided(backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        world.build()
        await world.ask(attempts=1)
        child = await _run_below(world, world.name, f"{world.name}-child")
        before = await world.store.load_checkpoint(world.name)
        one, two = await _roll_over(world, "one"), await _roll_over(world, "two")
        assert one.successor_session_id != two.successor_session_id
        assert await world.store.load_checkpoint(world.name) == before
        for name in (world.name, child):
            await _resume(_at(world, name))
            assert (await world.store.load(name)).status is SessionStatus.COMPLETED

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_forks_and_what_is_below_them_go_on(backend, world) -> None:
    async def scenario(world):
        tree = await _tree(world)
        fork = f"{world.name}-fork"
        await _fork(_at(world, world.name))
        below = await _run_below(world, fork, f"{fork}-below")
        copy = f"{tree['below it']}-fork"
        await _fork(_at(world, tree["below it"]))
        successor = (await _roll_over(world)).successor_session_id
        for name in (fork, below, copy, successor):
            await _resume(_at(world, name))
            assert (await world.store.load(name)).status is SessionStatus.COMPLETED
        await _run_below(world, successor, f"{successor}-below")

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ends", ["rolled over", "followed by an attempt", "closed"])
def test_a_finished_session_below_can_be_resumed_by_hand(ends, backend, world) -> None:
    """The same below every session that is closed for good. The successor is still found."""

    async def scenario(world):
        world.context_policy = _policy()
        limits = RunLimits(max_tool_calls=1)
        world.build(*(["post"] * 2 if ends == "closed" else ["fail"]))
        await world.ask(attempts=1, limits=limits)
        world.model.steps.clear()
        child = await _run_below(world, world.name, f"{world.name}-child")
        rolled = None
        if ends == "rolled over":
            rolled = await _roll_over(world)
        elif ends == "closed":
            await world.app.close_session(world.name, reason="Not wanted.")
        else:
            assert (await world.ask(attempts=2)).session_id != world.name
        calls = await _model_calls(world, child)
        await _resume(_at(world, child))
        assert await _model_calls(world, child) == calls + 1
        assert isinstance(await _tried(_resume, world), SessionClosedConflict)
        if rolled is not None:
            assert await _roll_over(world) == rolled

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_interrupted_source_with_a_sandbox_is_closed_first(backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        world.build("post", "post", "answer")
        world.app.register_environment_factory(
            EnvironmentSpec(name="box"), _recorded_factory(), default=True
        )
        await world.ask(attempts=1, limits=RunLimits(max_tool_calls=1))
        before = await _untouched(world, world.name)
        assert before[0].status is SessionStatus.INTERRUPTED
        with pytest.raises(ValueError, match="cayu session close") as refused:
            await _roll_over(world)
        assert world.name in str(refused.value) and "still keeps a sandbox" in str(refused.value)
        assert await _untouched(world, world.name) == before
        await world.app.close_session(world.name, reason="Goes on elsewhere.")
        successor = (await _roll_over(world)).successor_session_id
        # A repeated close, and the sweep that finishes stopped closes, leave it alone.
        await world.app.close_session(world.name, reason="Again.")
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        await _resume(_at(world, successor))

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_closing_a_failed_source_afterwards_only_cleans_up(backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        world.build("fail")
        world.app.register_environment_factory(
            EnvironmentSpec(name="box"), _recorded_factory(), default=True
        )
        await world.ask(attempts=1)
        successor = (await _roll_over(world)).successor_session_id
        record = (await world.store.load_checkpoint(world.name))[ABANDONED_SESSION_CHECKPOINT_KEY]
        for _ in range(2):
            closed = await world.app.close_session(world.name, reason="Not wanted.")
            assert closed.status is SessionStatus.FAILED
        checkpoint = await world.store.load_checkpoint(world.name)
        assert checkpoint[ABANDONED_SESSION_CHECKPOINT_KEY] == record
        await _resume(_at(world, successor))

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_parent_closes_over_a_child_that_was_rolled_over(backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        limits = RunLimits(max_tool_calls=1)
        world.build(*["post"] * 4)
        await world.ask(attempts=1, limits=limits)
        parent = world.name
        world.name = await _run_below(world, parent, f"{parent}-child", limits=limits)
        successor = (await _roll_over(world)).successor_session_id
        before = [await _untouched(world, name) for name in (world.name, successor)]
        await world.app.close_session(parent, reason="Not wanted.")
        assert (await world.store.load(parent)).status is SessionStatus.FAILED
        assert [await _untouched(world, name) for name in (world.name, successor)] == before

    world(scenario, backend)


def test_a_store_that_cannot_end_the_source_only_rolls_over_a_completed_one(world) -> None:
    async def scenario(world):
        await _tree(world)
        type(world.store).supports_fork_source_ending = False
        try:
            with pytest.raises(ValueError, match="only roll over a completed session"):
                await _roll_over(world)
        finally:
            del type(world.store).supports_fork_source_ending
        assert SessionStore.supports_fork_source_ending is False

    world(scenario, "memory")


class _FailsAfterDelegating(_QueueProvider):
    async def stream(self, request):
        if request.messages[-1].role == "tool":
            raise RuntimeError("No answer.")
        async for event in super().stream(request):
            yield event


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_subagent_in_the_queue_holds_the_source_until_it_has_ended(
    backend, queue_world, unique
) -> None:
    async def scenario(world):
        source, provider = unique("source"), _FailsAfterDelegating("failing")
        world.app.register_provider(provider)
        world.app.register_agent(
            AgentSpec(name="failing", model="scripted-model", provider_name="failing"),
            tools=world.tools,
            context_policy=_policy(),
        )
        await world.run(source, "delegate", agent_name="failing")
        assert (await world.sessions.load(source)).status is SessionStatus.FAILED
        [child] = await world.app.session_descendant_ids(source)
        with pytest.raises(ValueError, match=f"{child}', is pending"):
            await world.app.roll_over_session(source, seed=SEED)
        await world.step()
        assert (await world.sessions.load(child)).status is SessionStatus.COMPLETED
        # What is left of the submission is a receipt.
        await world.app.roll_over_session(source, seed=SEED)

    queue_world(scenario, backend)


# PostgreSQL lets a start and a rollover run at the same time: the row that both lock decides.


async def _until_one_waits(dsn) -> None:
    """Return when a connection to this database waits for a lock."""

    async with (
        asyncio.timeout(20),
        await psycopg.AsyncConnection.connect(dsn, autocommit=True) as watcher,
    ):
        while True:
            waiting = await watcher.execute(
                "SELECT 1 FROM pg_stat_activity WHERE datname = current_database() "
                "AND pid <> pg_backend_pid() AND wait_event_type = 'Lock' LIMIT 1"
            )
            if await waiting.fetchone() is not None:
                return
            await asyncio.sleep(0.02)


@pytest.mark.parametrize("way", [_resume, _message])
def test_a_start_that_waited_for_the_rollover_sees_it(way, world, postgres_dsn) -> None:
    async def scenario(world):
        await _tree(world)
        calls = await _model_calls(world, world.name)
        write, started = world.store._upsert_checkpoint, []

        async def write_and_let_it_wait(cur, session_id, *args, **options):
            await write(cur, session_id, *args, **options)
            if session_id == world.name and not started:
                # Another process starts it, so none of this call's context is there.
                started.append(asyncio.create_task(_tried(way, world), context=Context()))
                await _until_one_waits(postgres_dsn)
                assert not started[0].done()

        world.store._upsert_checkpoint = write_and_let_it_wait
        successor = (await _roll_over(world)).successor_session_id
        refused = await started[0]
        assert isinstance(refused, SessionClosedConflict) and successor in str(refused)
        assert await _model_calls(world, world.name) == calls

    world(scenario, "postgres")


@pytest.mark.parametrize("moves", ["run_epoch = run_epoch + 1", "status = 'running'"])
def test_a_rollover_that_waited_for_a_start_sees_it(moves, world, postgres_dsn) -> None:
    async def scenario(world):
        await _tree(world)
        async with await psycopg.AsyncConnection.connect(postgres_dsn) as starting:
            await starting.execute(f"UPDATE cayu_sessions SET {moves} WHERE id = %s", (world.name,))
            rolling = asyncio.create_task(_roll_over(world))
            await _until_one_waits(postgres_dsn)
            await starting.commit()
            with pytest.raises((ValueError, RuntimeError)) as refused:
                await rolling
        assert not isinstance(refused.value, SessionClosedConflict)
        assert await _successors(world, world.name) == []
        checkpoint = await world.store.load_checkpoint(world.name) or {}
        assert ABANDONED_SESSION_CHECKPOINT_KEY not in checkpoint

    world(scenario, "postgres")
