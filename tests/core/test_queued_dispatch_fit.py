"""A queued dispatch waits only for a worker that can exist. Who is at fault decides."""

from __future__ import annotations

import asyncio
import logging

import pytest
from tests.core import test_dispatch_closed_session as closed_session
from tests.core import test_held_dispatches as held

from cayu import EventType, ResumeRequest, SessionStatus
from cayu._request_refusals import missing_here
from cayu.approvals.tools import PendingToolCallApproval
from cayu.sessions import _pending_tool_round_reader as pending_rounds
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions._model_failover import ModelFailoverPolicy, ModelTarget
from cayu.sessions._pending_tool_round import PendingToolRound
from cayu.tasks import TaskStatus
from cayu.tools.exposure import ToolCapabilityCeiling
from cayu.tools.grants import TargetedToolGrant

unique = closed_session.unique
world = closed_session.world
patient = held.patient
every_store = held.every_store
VERSION = "cayu.runtime._execution_profile_continuation._runtime_version"


class _During:
    """Another turn of the session runs until the block ends, and then completes."""

    def __init__(self, world, session, monkeypatch) -> None:
        self.world, self.session, self.patch = world, session, monkeypatch

    async def __aenter__(self):
        stream, asked, self.answer = self.world.provider.stream, asyncio.Event(), asyncio.Event()

        async def slow(request):
            asked.set()
            await self.answer.wait()
            async for event in stream(request):
                yield event

        self.patch.setattr(self.world.provider, "stream", slow)
        self.turn = asyncio.create_task(held._resume(self.world, self.session, "go on"))
        await asked.wait()

    async def __aexit__(self, *_):
        self.answer.set()
        await self.turn


def _leave_a_round_behind(world, session, monkeypatch):
    """A process that ended in a tool round leaves one behind."""

    read = pending_rounds.pending_tool_round_from_checkpoint

    def pending(checkpoint, **options):
        found = read(checkpoint, **options)
        active = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if found is not None or active is None or active.session_id != session:
            return found
        return PendingToolRound(
            model_step_id=f"mstep_{'1' * 32}",
            model_attempt_id=f"matt_{'2' * 32}",
            tool_round_id=f"tround_{'3' * 32}",
            agent_name="root",
            execution_profile_fingerprint=active.profile.fingerprint,
            tool_calls=[
                PendingToolCallApproval(tool_call_id="call", tool_name="ask_user", arguments={})
            ],
        )

    monkeypatch.setattr(pending_rounds, "pending_tool_round_from_checkpoint", pending)


async def _drain(app, dispatcher, worker_id):
    seen = []
    while (handle := await dispatcher.process_next(app, worker_id=worker_id)) is not None:
        seen.append(handle.dispatch_id)
        assert len(seen) < 10
    return seen


async def _outcome(world, handle):
    task = await world.task(handle)
    return task.status, None if task.error is None else task.error["error_type"]


WAITS = (TaskStatus.PENDING, None)


def _with_other_tools(world):
    tools, world.tools = world.tools, world.tools[:-1]
    try:
        return held._process(world)
    finally:
        world.tools = tools


@every_store
@pytest.mark.parametrize("crashed", [False, True], ids=["after the turn", "in its place"])
@pytest.mark.parametrize("worker", ["the sender", "one with other tools"])
def test_a_request_that_contradicts_the_turn_fails_once_on_any_worker(
    worker, crashed, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        async with _During(world, session, monkeypatch):
            first = await held._submit(world, session, unique("first"), max_steps=5)
            second = await held._submit(world, session, unique("second"))
        app, dispatcher = (
            (world.app, world.dispatcher) if worker == "the sender" else _with_other_tools(world)
        )
        with monkeypatch.context() as while_pending:
            if crashed:
                _leave_a_round_behind(world, session, while_pending)
                await world.sessions.update_status(session, SessionStatus.INTERRUPTED)
            await dispatcher.process_next(app, worker_id="first")
        status, error = await _outcome(world, first)
        assert status is TaskStatus.FAILED
        assert error in {
            "ExecutionProfileMismatchError",
            "ExecutionProfileRunSettingsMismatch",
            # Its tools are looked at before its settings.
            "ValueError",
        }
        await _drain(world.app, world.dispatcher, "sender")
        assert await _outcome(world, second) == (TaskStatus.COMPLETED, None)

    world(scenario, backend)


@every_store
def test_a_worker_with_other_tools_leaves_the_turn_to_one_that_can_continue_it(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        async with _During(world, session, monkeypatch):
            first = await held._submit(world, session, unique("first"))
        app, dispatcher = _with_other_tools(world)
        with monkeypatch.context() as while_pending:
            _leave_a_round_behind(world, session, while_pending)
            await world.sessions.update_status(session, SessionStatus.INTERRUPTED)
            events = await world.sessions.load_events(session)
            await dispatcher.process_next(app, worker_id="other")
        assert await _outcome(world, first) == WAITS
        # Any worker first records the end of the turn that the crash left without one.
        added = (await world.sessions.load_events(session))[len(events) :]
        assert [event.type for event in added] == [EventType.SESSION_INTERRUPTED]
        await _drain(world.app, world.dispatcher, "sender")
        assert await _outcome(world, first) == (TaskStatus.COMPLETED, None)

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("sent", ["in a turn", "between turns"])
@pytest.mark.parametrize("asks", ["a provider nobody has", "grants without a mode"])
def test_what_the_sender_itself_lacks_is_refused_when_it_is_sent(
    asks, sent, backend, world, unique, monkeypatch
) -> None:
    changes = {
        "a provider nobody has": {
            "failover": ModelFailoverPolicy(
                fallbacks=(ModelTarget(provider_name="gone", model="gone"),),
                max_total_attempts=3,
            )
        },
        "grants without a mode": {
            "tool_grants": (TargetedToolGrant(request_id="once", tool_id="cayu:ask_user"),)
        },
    }[asks]
    why = "gone" if asks == "a provider nobody has" else "targeted_tool_mode"

    async def scenario(world):
        # The built-in store, which can keep a failover.
        world.sessions.__class__ = type(world.sessions).__mro__[1]
        session = unique("session")
        await world.run(session, "hello")

        async def send():
            with pytest.raises((KeyError, ValueError), match=why):
                await held._submit(world, session, unique("first"), **changes)

        if sent == "in a turn":
            async with _During(world, session, monkeypatch):
                await send()
        else:
            await send()
        assert await world.step() is None

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("worker", ["the sender", "one with other tools", "one without the agent"])
@pytest.mark.parametrize(
    "change",
    [
        {"tool_capability_ceiling": ToolCapabilityCeiling(tool_names=("ask_user",))},
        {"target": ModelTarget(provider_name="scripted", model="another")},
    ],
    ids=["its tools", "its model"],
)
def test_a_session_that_changed_since_fails_it_once_on_any_worker(
    change, worker, backend, world, unique, monkeypatch
) -> None:
    monkeypatch.setattr(
        closed_session._Provider, "preflight_portable_messages", lambda *_, **__: None
    )

    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        first = await held._submit(world, session, unique("first"))
        await held._resume(world, session, "go on", **change)
        app, dispatcher = world.app, world.dispatcher
        if worker == "one with other tools":
            app, dispatcher = _with_other_tools(world)
        elif worker == "one without the agent":
            app, dispatcher = held._process(world)
            monkeypatch.setattr(app._agent_registry, "_agents", {})
        await dispatcher.process_next(app, worker_id="any")
        status, error = await _outcome(world, first)
        assert status is TaskStatus.FAILED
        assert error in {"ExecutionProfileMismatchError", "KeyError"}

    world(scenario, backend)


@every_store
@pytest.mark.parametrize("sent", ["a change of model", "a change of tools"])
@pytest.mark.parametrize("worker", ["fits", "lacks it"])
def test_a_change_that_the_session_no_longer_allows_fails_once_on_any_worker(
    worker, sent, backend, world, unique, monkeypatch
) -> None:
    """The session is judged before what the change needs is looked at."""

    monkeypatch.setattr(
        closed_session._Provider, "preflight_portable_messages", lambda *_, **__: None
    )
    given_up = ToolCapabilityCeiling(tool_names=("post",))
    changes = (
        {"target": held.GONE}
        if sent == "a change of model"
        else {"tool_capability_ceiling": given_up}
    )
    since = (
        {"target": ModelTarget(provider_name="scripted", model="another")}
        if sent == "a change of model"
        else {"tool_capability_ceiling": ToolCapabilityCeiling(tool_names=("ask_user",))}
    )

    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        fits, fitting = held._process(world)
        fits.register_provider(held._Gone())
        here, world.app = world.app, fits
        first = await held._submit(world, session, unique("first"), **changes)
        world.app = here
        await held._resume(world, session, "go on", **since)
        behind = await held._submit(world, session, unique("behind"))
        app, dispatcher = (fits, fitting)
        if worker == "lacks it":
            app, dispatcher = (
                (world.app, world.dispatcher)
                if sent == "a change of model"
                else _with_other_tools(world)
            )
        await dispatcher.process_next(app, worker_id="any")
        assert (await _outcome(world, first))[0] is TaskStatus.FAILED
        await _drain(world.app, world.dispatcher, "sender")
        assert await _outcome(world, behind) == (TaskStatus.COMPLETED, None)

    world(scenario, backend)


@every_store
def test_a_worker_as_good_as_the_sender_that_refuses_fails_it_once(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        first = await held._submit(world, session, unique("first"))
        behind = await held._submit(world, session, unique("behind"))
        app, dispatcher = held._process(world)
        coordinator = app._queued_dispatch_coordinator

        async def refuses(*_args, **_options):
            raise missing_here(ValueError("not on this machine"))
            yield

        with monkeypatch.context() as patched:
            patched.setattr(coordinator, "_dispatch", refuses)
            await dispatcher.process_next(app, worker_id="like the sender")
        assert await _outcome(world, first) == (TaskStatus.FAILED, "ValueError")
        await _drain(app, dispatcher, "like the sender")
        assert await _outcome(world, behind) == (TaskStatus.COMPLETED, None)

    world(scenario, backend)


@every_store
def test_unfit_workers_beside_each_other_ask_once_each(
    backend, world, unique, monkeypatch, caplog
) -> None:
    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        first = await held._submit(world, session, unique("first"))
        unfit = [(*_with_other_tools(world), name) for name in ("a", "b")]
        app_a, a, _ = unfit[0]
        app_b, b, _ = unfit[1]
        claims = []
        execute = {}
        for app, _dispatcher, name in unfit:
            coordinator = app._queued_dispatch_coordinator
            execute[name] = coordinator.execute

            def counted(envelope, name=name):
                claims.append(name)
                return execute[name](envelope)

            monkeypatch.setattr(coordinator, "execute", counted)

        await a.process_next(app_a, worker_id="a")
        # The first one looks again while the second has it claimed.
        coordinator_b = app_b._queued_dispatch_coordinator
        counted_b = coordinator_b.execute

        async def meanwhile(envelope):
            assert await a.process_next(app_a, worker_id="a") is None
            async for event in counted_b(envelope):
                yield event

        monkeypatch.setattr(coordinator_b, "execute", meanwhile)
        await b.process_next(app_b, worker_id="b")
        for _ in range(5):
            assert await a.process_next(app_a, worker_id="a") is None
            assert await b.process_next(app_b, worker_id="b") is None
        assert claims == ["a", "b"]
        warned = [r for r in caplog.records if first.metadata["queue_task_id"] in r.getMessage()]
        assert len(warned) == 2
        assert await _outcome(world, first) == WAITS

        fits, fitting = held._process(world)
        assert await _drain(fits, fitting, "fits") == [first.dispatch_id]
        assert await _outcome(world, first) == (TaskStatus.COMPLETED, None)
        assert await a.process_next(app_a, worker_id="a") is None
        assert await b.process_next(app_b, worker_id="b") is None
        assert claims == ["a", "b"]

    with caplog.at_level(logging.WARNING, logger="cayu"):
        world(scenario, backend)


@every_store
@pytest.mark.parametrize(("sent_by", "other"), [("1", "2"), ("2", "1")])
@pytest.mark.parametrize("unfit", [None, "1", "2"])
@pytest.mark.parametrize("target", [False, True], ids=["same model", "another model"])
def test_two_dispatches_through_a_mixed_upgrade(
    target, unfit, sent_by, other, backend, world, unique, monkeypatch
) -> None:
    """One version sends both, the other runs the first. The second may meet any worker."""

    async def scenario(world):
        def version(number):
            monkeypatch.setattr(VERSION, lambda: f"{number}.0.0")

        session = unique("session")
        version(sent_by)
        await world.run(session, "hello", agent_name="other")
        # The second one asks for another model, so the first is not to change it.
        first = await held._submit(world, session, unique("first"))
        changes = {"target": ModelTarget(provider_name="scripted", model="m")} if target else {}
        second = await held._submit(world, session, unique("second"), **changes)
        version(other)
        app, dispatcher = held._process(world)
        await dispatcher.process_next(app, worker_id="other version")
        assert await _outcome(world, first) == (TaskStatus.COMPLETED, None)
        if unfit is not None:
            version(unfit)
            app, dispatcher = held._process(world)
            monkeypatch.setattr(app._agent_registry, "_agents", {})
            await dispatcher.process_next(app, worker_id="unfit")
            assert await _outcome(world, second) == WAITS
        # The sending version comes first, and it may have to leave it.
        for number in (sent_by, other):
            version(number)
            app, dispatcher = held._process(world)
            await dispatcher.process_next(app, worker_id=f"version {number}")
        assert await _outcome(world, second) == (TaskStatus.COMPLETED, None)

    world(scenario, backend)


def test_a_failover_the_session_does_not_have_fails_on_every_worker(world, unique) -> None:
    failover = ModelFailoverPolicy(
        fallbacks=(ModelTarget(provider_name="gone", model="gone"),), max_total_attempts=3
    )

    async def scenario(world):
        world.sessions.__class__ = type(world.sessions).__mro__[1]
        session = unique("session")
        await world.run(session, "hello")
        with_it, fitting = held._process(world)
        with_it.register_provider(held._Gone())
        here, world.app = world.app, with_it
        handles = [
            await held._submit(world, session, unique(name), failover=failover)
            for name in ("first", "second")
        ]
        world.app = here
        await world.step()
        await fitting.process_next(with_it, worker_id="the sender")
        for handle in handles:
            assert await held._status(world, handle) is TaskStatus.FAILED

    world(scenario, "memory")


def test_a_resume_with_other_settings_is_refused_as_before(world, unique) -> None:
    """Why a dispatch with other settings than the turn it follows can't start."""

    async def scenario(world):
        session = unique("session")
        await world.run(session, "hello")
        request = ResumeRequest(session_id=session, messages=[held.HELLO], max_steps=5)
        with pytest.raises(Exception, match="profile"):
            async for _ in world.app.resume(request):
                pass

    world(scenario, "memory")
