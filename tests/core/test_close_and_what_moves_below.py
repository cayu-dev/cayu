"""A close ends exactly what was open below the session when it began, wherever it stops.

Small trees are closed, the close stops after one of its writes, one session does something,
and the close is repeated. Whatever the tree, the stop and the move: each session that was
open and that nobody took up again is closed, and nothing else has changed.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import itertools
import math
import random
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel
from tests.core.test_close_leaves_forks_alone import IDENTITY, MESSAGES, _World

from cayu import EventType, RunRequest, SessionStatus
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    InMemorySessionStore,
    SessionStatusConflict,
)
from cayu.sessions.base import SessionIdentity
from cayu.sessions.records import Session
from cayu.tools.base import Tool, ToolEffect, ToolSpec

# Each tree gives the parent of each session, by number. The root is 0, and none is deeper
# than three below it or has more than two children.
TREES = [
    (0,),
    (0, 0),
    (0, 1),
    (0, 0, 1),
    (0, 1, 1),
    (0, 1, 2),
]
STATES = ("never ran", "waits", "finished")
# A run whose process is gone, without and with an external call of unknown outcome in it, and
# what recovery makes of the second.
LOST = ("lost", "lost in a call")
ROOTS = ("waits", *LOST)
MOVES = ("nothing", "asks something new", "ends", "gets a child")


class _Stopped(BaseException):
    """The process is gone, so nothing handles it."""


def _cases():
    for tree in TREES:
        for states in itertools.product(STATES, repeat=len(tree)):
            if "finished" in states or len(tree) < 3:
                yield tree, states


def _cases_with_lost_runs():
    """The root's state, and trees of one and two where a run was lost."""

    for tree in TREES[:3]:
        for root in ROOTS:
            for states in itertools.product((*STATES, *LOST, "unknown outcome"), repeat=len(tree)):
                if root != "waits" or not set(states) <= set(STATES):
                    yield root, tree, states


class _Dies(Tool):
    """The process ends while it calls this tool."""

    def __init__(self, name, effect):
        self.spec = ToolSpec(
            name=name,
            description="d",
            input_schema={"type": "object", "properties": {}},
            effect=effect,
            execution_profile_identity=IDENTITY,
        )

    async def run(self, ctx, args):
        _GONE[0] = True
        raise _Stopped


_GONE = [False]


class _Restartable(_World):
    def after_a_restart(self):
        world = _world(self.store, self.app._clock)
        vars(world.app.task_store).update(vars(self.app.task_store))
        return world


def _world(store, clock=None):
    return _Restartable(
        store,
        _Dies("lost", ToolEffect.NONE),
        _Dies("lost_in_a_call", ToolEffect.EXTERNAL),
        clock=clock,
    )


async def _starts(world, name, parent, state):
    request = RunRequest(
        agent_name="writer", session_id=name, parent_session_id=parent, messages=MESSAGES
    )
    if state == "never ran":
        root = await world.store.load("0")
        identity = SessionIdentity(
            provider_name=root.provider_name, model=root.model, runtime_name=root.runtime_name
        )
        await world.store.create(request, identity=identity)
    elif state == "waits":
        await world.source(name, parent=parent)
    else:
        world.model.steps = ["answer"]
        _ = [event async for event in world.app.run(request)]


async def _as_it_is(world, name):
    session = await world.store.load(name)
    return session.status, session.run_epoch, len(await world.store.load_events(name))


_WRITES = (
    "append_",
    "apply_",
    "claim_",
    "fence_",
    "publish_",
    "release_",
    "reserve_",
    "settle_",
    "transform_",
    "transition_",
    "update_",
)


@contextmanager
def _stops_after(writes):
    """End the process right after this many writes to the store, whoever makes them.

    Nothing is written after that, by a handler either, as in a process that is gone.
    """

    count, within = [0], ContextVar("within", default=False)
    ended = {}  # Which write ended which session.
    originals = {
        name: method
        for name, method in vars(InMemorySessionStore).items()
        if name.startswith(_WRITES) and inspect.iscoroutinefunction(method)
    }

    def counted(method):
        @functools.wraps(method)
        async def call(*args, **options):
            if within.get():
                return await method(*args, **options)
            if count[0] >= writes or _GONE[0]:
                raise _Stopped
            token = within.set(True)
            try:
                result = await method(*args, **options)
            finally:
                within.reset(token)
            count[0] += 1
            if isinstance(result, Session) and result.status is SessionStatus.FAILED:
                ended.setdefault(result.id, count[0])
            if count[0] == writes:
                raise _Stopped
            return result

        return call

    try:
        for name, method in originals.items():
            setattr(InMemorySessionStore, name, counted(method))
        yield count, ended
    finally:
        _GONE[0] = False
        for name, method in originals.items():
            setattr(InMemorySessionStore, name, method)


async def _ends_with_its_process(work):
    """Whether the process went before ``work`` was done. All else that it was doing goes too."""

    others = asyncio.all_tasks()
    try:
        # In a task of its own: a process that is gone leaves no context behind.
        await asyncio.create_task(work)
        return False
    except _Stopped:
        left = asyncio.all_tasks() - others
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        return True


async def _loses(world, name, state):
    """Go on with a session until its process is gone, in a call or in none that counts."""

    with _stops_after(math.inf):
        assert await _ends_with_its_process(world.resume(name, state.replace(" ", "_")))
    assert await world.status(name) is SessionStatus.RUNNING


async def _recovers(world, name):
    await world.app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=name, inactive_for_seconds=0)
    )
    assert await world.status(name) is SessionStatus.INTERRUPTED


async def _moves(world, name, move, unknown=False):
    """What somebody does with a session. False if it can't."""

    before = await world.store.load(name)
    if move == "gets a child":
        await _starts(world, "new", name, "waits")
        return True
    if before.status in {SessionStatus.FAILED, SessionStatus.PENDING} or unknown:
        return False
    await world.resume(name, "answer" if move == "ends" else "ask_user")
    return True


class _Tree:
    """A tree that every case starts from again, since growing one with real runs takes long."""

    def __init__(self, world, tree, states, root):
        self.tree, self.states, self.root = tree, states, root
        self.stored = [self._copy(vars(store)) for store in (world.store, world.app.task_store)]

    @staticmethod
    def _copy(stored):
        kept, pending = {}, [stored]
        while pending:  # Records are replaced, never changed, so copies may share them.
            value = pending.pop()
            if isinstance(value, BaseModel):
                kept[id(value)] = value
            elif isinstance(value, dict):
                pending += [*value, *value.values()]
            elif isinstance(value, (list, tuple, set)):
                pending += value
        copied = {}
        for name, value in stored.items():
            with suppress(TypeError):  # A lock, which nobody holds.
                copied[name] = copy.deepcopy(value, kept)
        return copied

    @classmethod
    async def grown(cls, tree, states, root="waits"):
        world = _world(InMemorySessionStore())
        await world.source("0")
        for number, (parent, state) in enumerate(zip(tree, states, strict=True), 1):
            await _starts(world, str(number), str(parent), state if state in STATES else "waits")
        await world.app.aclose()
        self = cls(world, tree, states, root)
        for number, state in enumerate((root, *states)):
            if state in STATES:
                continue
            world = self.fresh()  # Each process loses one run.
            await _loses(
                world, str(number), "lost in a call" if state == "unknown outcome" else state
            )
            self = cls(world, tree, states, root)
            if state == "unknown outcome":
                world = self.fresh()
                await _recovers(world, str(number))
                self = cls(world, tree, states, root)
        return self

    def fresh(self):
        # What a lost run had claimed has expired.
        self.later = timedelta(hours=1 if {self.root, *self.states} - {*STATES} else 0)

        def clock():
            return datetime.now(UTC) + self.later

        store = InMemorySessionStore(ownership_clock=clock)
        world = _world(store, clock)
        for owner, stored in zip((store, world.app.task_store), self.stored, strict=True):
            clocks = {name: value for name, value in vars(owner).items() if "clock" in name}
            vars(owner).update({**self._copy(stored), **clocks})
        return world


async def _check(grown, writes, move, mover, by):
    """One case. False once the close has fewer writes than that."""

    world, tree, states = grown.fresh(), grown.tree, grown.states
    names = [str(number) for number in range(1, len(tree) + 1)]
    was_open = {name for name, state in zip(names, states, strict=True) if state != "finished"}
    close = world.app.close_session
    lost = [name for name, state in zip(names, states, strict=True) if state in LOST]
    if lost:
        # Nobody can say that such a run is over, so it refuses the close, and nothing changes.
        everything = [await _as_it_is(world, name) for name in ("0", *names)]
        with pytest.raises(SessionStatusConflict, match=f"^Session '[{''.join(lost)}]', "):
            await close("0", reason="No longer needed.")
        assert everything == [await _as_it_is(world, name) for name in ("0", *names)]
        return False
    with _stops_after(writes):
        stopped = await _ends_with_its_process(close("0", reason="No longer needed."))
    if not stopped:
        return False
    world = world.after_a_restart()
    close, sweep = world.app.close_session, world.app.recover_abandoned_sessions
    grown.later += timedelta(hours=1)  # What the gone process had claimed has expired.
    moved = move != "nothing" and await _moves(
        world, mover, move, mover != "0" and states[int(mover) - 1] == "unknown outcome"
    )
    left_alone = {name: await _as_it_is(world, name) for name in names if name not in was_open}
    if moved and move == "gets a child":
        left_alone["new"] = await _as_it_is(world, "new")
    elif moved:
        was_open.discard(mover)
        left_alone[mover] = await _as_it_is(world, mover)
    elif move != "nothing":
        return True  # It can't do that, so this is the case in which nobody does anything.
    reason = "No longer needed."
    if await world.status("0") is not SessionStatus.FAILED:
        if by == "the sweep":
            return True  # Nothing was closed, so nothing goes on.
        # The next close is the first one, and finds what is open then.
        reason = "Again."
        for name in [*left_alone]:
            if await world.status(name) is SessionStatus.INTERRUPTED:
                was_open.add(name)
                del left_alone[name]
    if by == "the sweep":
        await sweep(inactive_for_seconds=0)
    else:
        try:
            await close("0", reason="Again.")
        except SessionStatusConflict as refused:
            # The recovery inside the first close had taken the run from its owner and stopped
            # before it was named as the new one. Nothing has ended yet, and any other recovery
            # goes on from there.
            assert reason == "Again." and "interrupt it first" in str(refused)
            await _recovers(world, "0")
            await close("0", reason="Again.")
    case = f"{grown.root} {tree} {states} stopped after {writes}, {mover} {move}, {by}"
    for name in ("0", *sorted(was_open)):
        assert await world.status(name) is SessionStatus.FAILED, f"{name} is open: {case}"
        ends = [
            event.payload["metadata"]["reason"]
            for event in await world.store.load_events(name)
            if event.type is EventType.SESSION_FAILED
        ]
        assert ends == [reason], f"{name} ended as {ends}: {case}"
    for name, before in left_alone.items():
        assert await _as_it_is(world, name) == before, f"{name} has changed: {case}"
    record = (await world.store.load_checkpoint("0"))["abandoned_session"]
    assert not record.get("open_below"), case
    # A further pass finds nothing to do.
    assert not await sweep(inactive_for_seconds=0), case
    return True


_FAILED_ONCE = [
    # A tree, its states, the writes before the stop, what moves, and who goes on.
    ((0,), ("finished",), 3, "asks something new", "1", "the sweep"),
    ((0, 1, 2), ("waits", "finished", "waits"), 1, "asks something new", "3", "a repeated close"),
    ((0, 1, 2), ("waits", "finished", "waits"), 1, "asks something new", "3", "the sweep"),
    ((0, 1), ("waits", "waits"), 1, "ends", "1", "a repeated close"),
]


def _some(count):
    """A sample, the same each time. All of them take hours."""

    chosen, cases = random.Random(0), list(_cases())
    for _ in range(count):
        tree, states = chosen.choice(cases)
        mover, move = chosen.randrange(len(tree)), chosen.choice(MOVES)
        by = chosen.choice(["a repeated close", "the sweep"])
        yield tree, states, chosen.randint(1, 8 * (len(tree) + 1)), move, str(mover + 1), by


@pytest.mark.parametrize(
    "case", [*_FAILED_ONCE, *_some(12)], ids=lambda case: "-".join(map(str, case))
)
def test_what_a_close_found_is_closed_and_nothing_else_changes(case):
    tree, states, *stop_and_move = case

    async def scenario():
        await _check(await _Tree.grown(tree, states), *stop_and_move)

    asyncio.run(scenario())


async def _writes_around_the_end(grown):
    """The write that ends the session, those beside it, and the last one of the close."""

    world = grown.fresh()
    with _stops_after(math.inf) as (count, ended):
        await world.app.close_session("0", reason="No longer needed.")
    return sorted({ended["0"] - 1, ended["0"], ended["0"] + 1, count[0]})


@pytest.mark.parametrize("by", ["a repeated close", "the sweep"])
@pytest.mark.parametrize(
    "states", [("waits",), ("finished", "waits"), ("unknown outcome",)], ids="-".join
)
@pytest.mark.parametrize("root", LOST)
def test_a_lost_run_is_closed_with_what_is_below_it(root, states, by):
    async def scenario():
        grown = await _Tree.grown(tuple(range(len(states))), states, root)
        for writes in await _writes_around_the_end(grown):
            await _check(grown, writes, "nothing", "1", by)

    asyncio.run(scenario())


@pytest.mark.parametrize("state", LOST)
def test_a_lost_run_below_refuses_the_close(state):
    async def scenario():
        await _check(await _Tree.grown((0,), (state,)), 1, "nothing", "1", "a repeated close")

    asyncio.run(scenario())
