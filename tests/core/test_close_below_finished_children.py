"""Closing a session also closes what is open below a child of it that has ended."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_close_leaves_forks_alone import MESSAGES, _as_stored, _in_world

from cayu import Event, EventType, RunRequest, SessionStatus
from cayu.runtime import _session_abandonment
from cayu.sessions import SessionStatusConflict
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.queries import SessionQuery
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)

BACKENDS = ["memory", "sqlite", "postgres"]
NAMES = ("fork", "lowest", "low", "other", "middle", "child", "source")


async def _below(world, session_id, parent, *steps, status=SessionStatus.COMPLETED):
    world.model.steps = list(steps)
    request = RunRequest(
        agent_name="writer", session_id=session_id, parent_session_id=parent, messages=MESSAGES
    )
    _ = [event async for event in world.app.run(request)]
    assert await world.status(session_id) is status


async def _cleaned(world):
    for session_id in NAMES:
        if await world.store.load(session_id) is not None:
            await world.store.delete_session(session_id)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_close_reaches_below_finished_children(backend, request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await _below(world, "middle", "child", "answer")
        await _below(world, "low", "middle", "ask_user", status=SessionStatus.INTERRUPTED)
        await _below(world, "lowest", "low", "ask_user", status=SessionStatus.INTERRUPTED)
        await world.fork("ask_user", source="middle")
        await world.app.close_session("source", reason="No longer needed.")
        for session_id in ("source", "low", "lowest"):
            assert await world.status(session_id) is SessionStatus.FAILED
        for session_id in ("child", "middle"):
            assert await world.status(session_id) is SessionStatus.COMPLETED
        assert await world.status("fork") is SessionStatus.INTERRUPTED
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("state", ["running", "asleep"])
@pytest.mark.parametrize("parent", ["child", "low"], ids=["below a finished one", "an open one"])
def test_one_that_cannot_be_closed_is_named_before_anything_is(
    parent, state, backend, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await _below(world, "low", "child", "ask_user", status=SessionStatus.INTERRUPTED)
        if state == "asleep":
            await _below(world, "lowest", parent, "sleep_until", status=SessionStatus.INTERRUPTED)
        else:
            running = asyncio.create_task(_below(world, "lowest", parent, "wait"))
            await asyncio.wait_for(world.model.entered.wait(), 30)
        with pytest.raises(SessionStatusConflict, match="^Session 'lowest', "):
            await world.app.close_session("source", reason="No longer needed.")
        kept = await delete_sessions(
            world.app, SessionQuery(labels={"job": "source"}), close_reason="Reset"
        )
        assert "'lowest'" in kept.refused[0].reason and kept.closed == ()
        for session_id in ("source", "low"):
            assert await world.status(session_id) is SessionStatus.INTERRUPTED
        if state == "running":
            world.model.go_on.set()
            await running
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.parametrize("backend", BACKENDS)
def test_what_starts_there_after_the_close_goes_on(backend, request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await _below(world, "low", "child", "answer")
        await world.app.close_session("source", reason="No longer needed.")
        await _below(world, "lowest", "child", "ask_user", status=SessionStatus.INTERRUPTED)
        await world.resume("low", "ask_user")
        before = [await _as_stored(world, name) for name in ("low", "lowest")]
        assert before[0][0].status is SessionStatus.INTERRUPTED
        await world.app.close_session("source", reason="Again.")
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert [await _as_stored(world, name) for name in ("low", "lowest")] == before
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


async def _reasons(world, session_id):
    return [
        event.payload["metadata"]["reason"]
        for event in await world.store.load_events(session_id)
        if event.type is EventType.SESSION_FAILED
    ]


@pytest.mark.parametrize("closed_first", [False, True], ids=["finished child", "closed child"])
@pytest.mark.parametrize("by", ["a repeated close", "the sweep"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_close_that_stopped_part_way_is_finished(
    backend, by, closed_first, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        if closed_first:
            await _below(world, "child", "source", "ask_user", status=SessionStatus.INTERRUPTED)
            await world.app.close_session("child", reason="Before.")
        else:
            await _below(world, "child", "source", "answer")
        for name in ("low", "lowest"):
            await _below(world, name, "child", "ask_user", status=SessionStatus.INTERRUPTED)
        recovery = world.app._session_abandonment._incomplete_recovery
        close, closed = recovery.close_waiting_session, []

        async def stops_after_two(session_id, **options):
            if not options.get("check_only"):
                if len(closed) == 2:
                    raise ConnectionError("The process is gone.")
                closed.append(session_id)
            return await close(session_id, **options)

        with monkeypatch.context() as stopping:
            stopping.setattr(recovery, "close_waiting_session", stops_after_two)
            with pytest.raises(ConnectionError):
                await world.app.close_session("source", reason="No longer needed.")
        assert closed == ["source", "low"]
        assert await world.status("lowest") is SessionStatus.INTERRUPTED
        # Started since then, so it isn't part of that close.
        if not closed_first:
            await _below(world, "middle", "child", "ask_user", status=SessionStatus.INTERRUPTED)
        if by == "the sweep":
            await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        else:
            await world.app.close_session("source", reason="Again.")
        for name in ("source", "low", "lowest"):
            assert await world.status(name) is SessionStatus.FAILED
            # The child's own close had finished, so these are nobody else's.
            assert await _reasons(world, name) == ["No longer needed."]
        if not closed_first:
            assert await world.status("middle") is SessionStatus.INTERRUPTED
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


def test_a_session_that_goes_on_keeps_what_is_below(monkeypatch, request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await _below(world, "low", "child", "ask_user", status=SessionStatus.INTERRUPTED)
        recovery = world.app._session_abandonment._incomplete_recovery
        close = recovery.close_waiting_session

        async def answered_meanwhile(session_id, **options):
            if not options.get("check_only"):
                raise SessionStatusConflict("Session changed before it was closed.")
            return await close(session_id, **options)

        monkeypatch.setattr(recovery, "close_waiting_session", answered_meanwhile)
        with pytest.raises(SessionStatusConflict, match="changed before"):
            await world.app.close_session("source", reason="No longer needed.")
        for name in ("source", "low"):
            assert await world.status(name) is SessionStatus.INTERRUPTED

    _in_world(scenario, "memory", request, sqlite_resources)


async def _taken_by(world, who):
    """Delete a session and give its ID to another."""

    await world.store.delete_session("low")
    if who == "a fork":
        await world.source("other")
        await world.fork("ask_user", "low", source="other")
        return
    parent = "child" if who == "a new child" else None
    await _below(world, "low", parent, "ask_user", status=SessionStatus.INTERRUPTED)


@pytest.mark.parametrize("by", ["a repeated close", "the sweep"])
@pytest.mark.parametrize("who", ["an independent session", "a fork", "a new child"])
@pytest.mark.parametrize("finished", [False, True], ids=["stopped close", "finished close"])
def test_a_session_with_the_id_of_a_deleted_one_is_left_alone(
    finished, who, by, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await world.source("low", parent="child")
        if finished:
            await world.app.close_session("source", reason="No longer needed.")
        else:
            await _stop_close_before(world, "low", monkeypatch)
        await _taken_by(world, who)
        await _still_left_alone(world, by)

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("by", ["a repeated close", "the sweep"])
def test_a_session_that_went_on_since_is_left_alone(by, monkeypatch, request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await world.source("low", parent="child")
        await _stop_close_before(world, "low", monkeypatch)
        await world.resume("low", "ask_user")
        await _still_left_alone(world, by)

    _in_world(scenario, "memory", request, sqlite_resources)


async def _stop_close_before(world, stops_at, monkeypatch):
    recovery = world.app._session_abandonment._incomplete_recovery
    close = recovery.close_waiting_session

    async def stops(session_id, **options):
        if session_id == stops_at and not options.get("check_only"):
            raise ConnectionError("The process is gone.")
        return await close(session_id, **options)

    with monkeypatch.context() as stopping:
        stopping.setattr(recovery, "close_waiting_session", stops)
        with pytest.raises(ConnectionError):
            await world.app.close_session("source", reason="No longer needed.")
    assert await world.status("source") is SessionStatus.FAILED
    assert await world.status(stops_at) is SessionStatus.INTERRUPTED


async def _still_left_alone(world, by):
    before = await _as_stored(world, "low")
    if by == "the sweep":
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
    else:
        await world.app.close_session("source", reason="Again.")
    assert await _as_stored(world, "low") == before
    assert before[0].status is SessionStatus.INTERRUPTED
    assert await _reasons(world, "source") == ["No longer needed."]
    assert await _owes(world) == []


async def _low(world, *, claimed):
    """A session below the child. A recovery only claims one that waits for a person."""

    if claimed:
        await _below(world, "low", "child", "ask_user", status=SessionStatus.INTERRUPTED)
    else:
        await world.source("low", parent="child")


async def _claimed(world):
    """A recovery claims ``low``, which moves its run epoch. No turn begins."""

    before = await world.store.load("low")
    request = IncompleteSessionRecoveryRequest(session_id="low", inactive_for_seconds=0)
    await asyncio.create_task(world.app.recover_incomplete_session(request))
    after = await world.store.load("low")
    assert after.run_epoch > before.run_epoch and after.status is SessionStatus.INTERRUPTED


async def _paused_and_not_released(world, monkeypatch):
    """``low`` waits for an answer, and its turn still holds the run. Returns what lets go."""

    store, let_go = type(world.store), asyncio.Event()
    release = store.release_session_invocation

    async def held(self, command):
        if command.session_id == "low":
            await let_go.wait()
        return await release(self, command)

    monkeypatch.setattr(store, "release_session_invocation", held)
    running = asyncio.create_task(world.source("low", parent="child"))
    while (low := await world.store.load("low")) is None or (
        low.status is not SessionStatus.INTERRUPTED
    ):
        await asyncio.sleep(0.01)

    async def lets_go():
        let_go.set()
        await running
        assert (await world.store.load("low")).run_epoch == low.run_epoch + 1

    return lets_go


def test_a_turn_that_is_released_before_the_checks_is_closed(
    monkeypatch, request, sqlite_resources
):
    """Its run epoch moves after the list was read. Not released by the checks, it refuses."""

    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        lets_go = await _paused_and_not_released(world, monkeypatch)
        abandonment = world.app._session_abandonment
        checks = abandonment._require_closable

        with pytest.raises(SessionStatusConflict, match="'low'.*isn't published yet"):
            await world.app.close_session("source", reason="No longer needed.")
        assert await world.status("source") is SessionStatus.INTERRUPTED

        async def lets_go_first(session, *args, **options):
            if session.id == "source":
                await lets_go()
            return await checks(session, *args, **options)

        monkeypatch.setattr(abandonment, "_require_closable", lets_go_first)
        await world.app.close_session("source", reason="No longer needed.")
        for name in ("source", "low"):
            assert await world.status(name) is SessionStatus.FAILED
        assert await _owes(world) == []

    _in_world(scenario, "memory", request, sqlite_resources)


async def _owes(world, name="source"):
    record = (await world.store.load_checkpoint(name))["abandoned_session"]
    return [one["session_id"] for one in record.get("open_below", [])]


@pytest.mark.parametrize("moved_by", ["a person", "a claim"])
@pytest.mark.parametrize(
    "step", ["_close_found", "_require_closable", "close_waiting_session", "_commit"]
)
def test_one_that_moves_between_two_steps_is_judged_again(
    step, moved_by, monkeypatch, request, sqlite_resources
):
    """However late it moves, up to the write that would close it."""

    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await _low(world, claimed=moved_by == "a claim")
        abandonment = world.app._session_abandonment
        recovery = abandonment._incomplete_recovery
        owner = recovery if step in {"close_waiting_session", "_commit"} else abandonment
        name = "_commit_abandonment" if step == "_commit" else step
        original, moved = getattr(owner, name), []

        async def moves_first(first, *args, **options):
            about = args[0]["session_id"] if step == "_close_found" else first
            about = about if type(about) is str else about.id
            below_a_closed_one = await world.status("source") is SessionStatus.FAILED
            if about == "low" and below_a_closed_one and not moved:
                moved.append(step)
                if moved_by == "a person":
                    await asyncio.create_task(world.resume("low", "ask_user"))
                else:
                    await _claimed(world)
            return await original(first, *args, **options)

        monkeypatch.setattr(owner, name, moves_first)
        await world.app.close_session("source", reason="No longer needed.")
        assert moved
        assert await world.status("source") is SessionStatus.FAILED
        goes_on = moved_by == "a person"
        assert await world.status("low") is (
            SessionStatus.INTERRUPTED if goes_on else SessionStatus.FAILED
        )
        assert await _reasons(world, "low") == ([] if goes_on else ["No longer needed."])
        assert await _owes(world) == []

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("then", ["nothing", "a claim", "a start's reconciliation"])
def test_what_a_stopped_close_owes_is_closed_by_the_sweep(
    then, backend, monkeypatch, request, sqlite_resources
):
    """Also once the closed session's own end is complete."""

    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await world.source("other", parent="child")
        await _low(world, claimed=then == "a claim")
        await _stop_close_before(world, "low", monkeypatch)
        assert sorted(await _owes(world)) == ["low", "other"]
        if then == "a claim":
            await _claimed(world)
        elif then != "nothing":
            await world.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert await _reasons(world, "source") == ["No longer needed."]
        assert await world.status("low") is SessionStatus.INTERRUPTED
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        for name in ("source", "low", "other"):
            assert await world.status(name) is SessionStatus.FAILED
            assert await _reasons(world, name) == ["No longer needed."]
        assert await _owes(world) == []
        # Nothing leads a further sweep to it.
        again = await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert not {one.session_id for one in again} & {"source", "low", "other"}
        await _cleaned(world)

    _in_world(scenario, backend, request, sqlite_resources)


_MOVES = {
    # What it does, and how the close leaves it.
    "runs without a start": "owed",
    "runs": "left alone",
    "asks something new": "left alone",
    "is claimed": "closed",
    "ends": "left alone",
}


@pytest.mark.parametrize("move", _MOVES)
@pytest.mark.parametrize(
    "at", ["the checks", "the session's write", "its own close", "a repeated close"]
)
def test_whatever_it_does_is_judged_by_what_the_close_found(
    at, move, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await world.source("other", parent="child")
        await _low(world, claimed=move == "is claimed")
        abandonment, turns = world.app._session_abandonment, []

        async def moves():
            if move == "is claimed":
                await _claimed(world)
            elif move == "runs without a start":
                await world.store.update_status("low", SessionStatus.RUNNING)
            elif move == "runs":
                turns.append(asyncio.create_task(world.resume("low", "wait")))
                await asyncio.wait_for(world.model.entered.wait(), 30)
            else:
                steps = ["answer"] if move == "ends" else ["ask_user"]
                await asyncio.create_task(world.resume("low", *steps))

        if at == "a repeated close":
            await _stop_close_before(world, "other", monkeypatch)
            await moves()
        else:
            recovery = abandonment._incomplete_recovery
            owner, name, about = {
                "the checks": (abandonment, "_require_closable", "source"),
                "the session's write": (recovery, "close_waiting_session", "source"),
                "its own close": (abandonment, "_close_below", "source"),
            }[at]
            original, moved = getattr(owner, name), []

            async def moves_first(first, *args, **options):
                named = first if type(first) is str else first.id
                if named == about and not options.get("check_only") and not moved:
                    moved.append(at)
                    await moves()
                return await original(first, *args, **options)

            monkeypatch.setattr(owner, name, moves_first)

        refused = at == "the checks" and move == "runs without a start"
        left = _MOVES[move]
        if refused or left == "owed":
            with pytest.raises(SessionStatusConflict, match="[Ss]ession 'low'"):
                await world.app.close_session("source", reason="No longer needed.")
        else:
            await world.app.close_session("source", reason="No longer needed.")
        if refused:
            for name in ("source", "other"):
                assert await world.status(name) is SessionStatus.INTERRUPTED
        else:
            assert await world.status("source") is SessionStatus.FAILED
            # A repeated close checks everything again before it closes the rest.
            waits = left == "owed" and at == "a repeated close"
            assert await world.status("other") is (
                SessionStatus.INTERRUPTED if waits else SessionStatus.FAILED
            )
            assert ("low" in await _owes(world)) is (left == "owed")
        if left == "owed" and not refused:
            sweep = abandonment.resume_stopped_closes
            [result] = await sweep(inactive_for_seconds=0)
            assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            started = Event(type=EventType.SESSION_RESUMED, session_id="low", agent_name="writer")
            await world.store.append_event("low", started)
            await world.app.close_session("source", reason="Again.")
            assert await world.status("other") is SessionStatus.FAILED
            assert await _owes(world) == []
        expected = {
            "runs without a start": SessionStatus.RUNNING,
            "runs": SessionStatus.RUNNING,
            "asks something new": SessionStatus.INTERRUPTED,
            "is claimed": SessionStatus.FAILED,
            "ends": SessionStatus.COMPLETED,
        }[move]
        assert await world.status("low") is expected
        assert await _reasons(world, "low") == (["No longer needed."] if left == "closed" else [])
        world.model.go_on.set()
        await asyncio.gather(*turns)

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize(
    "at", ["the checks", "the session's write", "the children's close", "a repeated close"]
)
def test_what_an_open_child_leaves_open_when_it_ends_meanwhile_is_closed(
    at, monkeypatch, request, sqlite_resources
):
    """The child ends by itself, so it is never closed, and what is below it still is."""

    async def scenario(world):
        await world.source()
        await world.source("child", parent="source")
        await world.source("low", parent="child")
        abandonment, ended = world.app._session_abandonment, []

        async def ends():
            await asyncio.create_task(world.resume("child", "answer"))
            assert await world.status("child") is SessionStatus.COMPLETED

        if at == "a repeated close":
            await _stop_close_before(world, "child", monkeypatch)
            await ends()
        else:
            recovery = abandonment._incomplete_recovery
            owner, name = {
                "the checks": (abandonment, "_require_closable"),
                "the session's write": (recovery, "close_waiting_session"),
                "the children's close": (abandonment, "_close_below"),
            }[at]
            original = getattr(owner, name)

            async def ends_first(first, *args, **options):
                about = first if type(first) is str else first.id
                closed = await world.status("source") is SessionStatus.FAILED
                if (
                    about == "source"
                    and not options.get("check_only")
                    and not ended
                    and closed is (at == "the children's close")
                ):
                    ended.append(at)
                    await ends()
                return await original(first, *args, **options)

            monkeypatch.setattr(owner, name, ends_first)
        await world.app.close_session("source", reason="No longer needed.")
        assert ended or at == "a repeated close"
        assert await world.status("child") is SessionStatus.COMPLETED
        for name in ("source", "low"):
            assert await world.status(name) is SessionStatus.FAILED
            assert await _reasons(world, name) == ["No longer needed."]
        assert await _owes(world) == []

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("child", ["waits", "asks something new too"])
@pytest.mark.parametrize("low", ["waits", "asks something new", "runs"])
@pytest.mark.parametrize("at", ["the children's close", "a repeated close", "the sweep"])
def test_below_an_open_child_each_is_judged_by_itself(
    at, low, child, monkeypatch, request, sqlite_resources
):
    """Whatever becomes of the child, and of the finished one between them."""

    async def scenario(world):
        await world.source()
        await world.source("child", parent="source")
        await _below(world, "middle", "child", "answer")
        await world.source("low", parent="middle")
        abandonment, turns, moved = world.app._session_abandonment, [], []

        async def moves():
            moved.append(at)
            if child != "waits":
                await asyncio.create_task(world.resume("child", "ask_user"))
            if low == "asks something new":
                await asyncio.create_task(world.resume("low", "ask_user"))
            elif low == "runs":
                turns.append(asyncio.create_task(world.resume("low", "wait")))
                await asyncio.wait_for(world.model.entered.wait(), 30)

        if at == "the children's close":
            close_below = abandonment._close_below

            async def moves_first(session_id, found, **options):
                if not moved:
                    await moves()
                return await close_below(session_id, found, **options)

            monkeypatch.setattr(abandonment, "_close_below", moves_first)
            await world.app.close_session("source", reason="No longer needed.")
        else:
            await _stop_close_before(world, "child", monkeypatch)
            await moves()
            if at == "a repeated close":
                await world.app.close_session("source", reason="Again.")
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert moved
        waits = child == "waits"
        assert await _reasons(world, "child") == (["No longer needed."] if waits else [])
        assert await world.status("child") is (
            SessionStatus.FAILED if waits else SessionStatus.INTERRUPTED
        )
        assert (
            await world.status("low")
            is {
                "waits": SessionStatus.FAILED,
                "asks something new": SessionStatus.INTERRUPTED,
                "runs": SessionStatus.RUNNING,
            }[low]
        )
        assert await _owes(world) == []
        world.model.go_on.set()
        await asyncio.gather(*turns)

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("name", ["child", "low"], ids=["an open child", "below a finished one"])
def test_one_that_ran_when_the_close_began_refuses_it_even_if_it_has_stopped(
    name, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await world.source("low", parent="child")
        turn = asyncio.create_task(world.resume(name, "wait"))
        await asyncio.wait_for(world.model.entered.wait(), 30)
        abandonment = world.app._session_abandonment
        check = abandonment._require_closable

        async def stops_first(*args, **options):
            world.model.go_on.set()
            await turn
            return await check(*args, **options)

        with monkeypatch.context() as stopping:
            stopping.setattr(abandonment, "_require_closable", stops_first)
            with pytest.raises(SessionStatusConflict, match=f"^Session {name!r}, .*repeat"):
                await world.app.close_session("source", reason="No longer needed.")
        assert await world.status("source") is SessionStatus.INTERRUPTED
        await world.app.close_session("source", reason="No longer needed.")
        assert await world.status("source") is SessionStatus.FAILED
        assert await world.status("low") is (
            SessionStatus.COMPLETED if name == "low" else SessionStatus.FAILED
        )

    _in_world(scenario, "memory", request, sqlite_resources)


def test_one_that_moved_and_lost_events_is_left_to_a_person(monkeypatch, request, sqlite_resources):
    """What was pruned may have been its start, so nothing says that nobody took it up."""

    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await _low(world, claimed=True)
        await _stop_close_before(world, "low", monkeypatch)
        await _claimed(world)

        async def pruned(*_):
            return False

        monkeypatch.setattr(_session_abandonment, "nothing_pruned_since", pruned)
        [result] = await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert result.session_id == "source"
        assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
        with pytest.raises(SessionStatusConflict, match="'low'.*close it by itself"):
            await world.app.close_session("source", reason="Again.")
        assert await world.status("low") is SessionStatus.INTERRUPTED
        assert await _owes(world) == ["low"]
        await world.app.close_session("low", reason="By itself.")
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert await _owes(world) == []
        assert await _reasons(world, "low") == ["By itself."]

    _in_world(scenario, "memory", request, sqlite_resources)


def test_one_that_was_erased_is_owed_no_more(monkeypatch, request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        await world.source("low", parent="child")
        await _stop_close_before(world, "low", monkeypatch)
        await world.store.delete_session("low")
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert await _owes(world) == []
        assert await _reasons(world, "source") == ["No longer needed."]

    _in_world(scenario, "memory", request, sqlite_resources)


def test_two_closes_at_once_finish_the_same_one(request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        for name in ("low", "lowest"):
            await world.source(name, parent="child")
        await asyncio.gather(
            *(world.app.close_session("source", reason="No longer needed.") for _ in range(2)),
            return_exceptions=True,
        )
        # Whichever lost a step may have been refused. Repeating it finds nothing left over.
        await world.app.close_session("source", reason="No longer needed.")
        for name in ("source", "low", "lowest"):
            assert await world.status(name) is SessionStatus.FAILED
            assert await _reasons(world, name) == ["No longer needed."]

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("left", ["waiting", "asleep", "only its cleanup"])
def test_a_close_below_that_stopped_part_way_goes_on_as_it_was_asked_for(
    left, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        await _below(world, "child", "source", "answer")
        for name, parent in (("low", "child"), ("lowest", "low")):
            await _below(world, name, parent, "ask_user", status=SessionStatus.INTERRUPTED)
        abandonment = world.app._session_abandonment
        recovery = abandonment._incomplete_recovery
        close, finish = recovery.close_waiting_session, abandonment._finish

        async def stops_before_the_last(session_id, **options):
            if session_id == "lowest" and not options.get("check_only"):
                raise ConnectionError("The process is gone.")
            return await close(session_id, **options)

        async def stops_before_its_end(session, **options):
            if session.id == "low":
                raise ConnectionError("The process is gone.")
            return await finish(session, **options)

        with monkeypatch.context() as stopping:
            if left == "only its cleanup":
                stopping.setattr(abandonment, "_finish", stops_before_its_end)
            else:
                stopping.setattr(recovery, "close_waiting_session", stops_before_the_last)
            with pytest.raises(ConnectionError):
                await world.app.close_session("low", reason="First.")
        assert await world.status("low") is SessionStatus.FAILED
        closed = left == "only its cleanup"
        lowest = SessionStatus.FAILED if closed else SessionStatus.INTERRUPTED
        assert await world.status("lowest") is lowest
        assert await _reasons(world, "low") == []
        assert await abandonment._retained(await world.store.load("low"))
        if left == "asleep":
            await _below(world, "middle", "low", "sleep_until", status=SessionStatus.INTERRUPTED)
            with pytest.raises(SessionStatusConflict, match="^Session 'middle', below"):
                await world.app.close_session("source", reason="Second.")
            assert await world.status("source") is SessionStatus.INTERRUPTED
            return
        await world.app.close_session("source", reason="Second.")
        for name, reason in (("source", "Second."), ("low", "First."), ("lowest", "First.")):
            # What it held is released, and its end is recorded once.
            assert not await abandonment._retained(await world.store.load(name))
            assert await _reasons(world, name) == [reason]

    _in_world(scenario, "memory", request, sqlite_resources)
