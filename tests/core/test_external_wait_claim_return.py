"""A recovery claim that ran nothing puts the session back where it took it from."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from tests.core.test_external_wait_hosting import WORKER, _reserve
from tests.core.test_external_waits_in_tasks import _session_id
from tests.core.test_external_waits_in_tasks_recovery import hosted

from cayu import Message, RunRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.providers import ModelStreamEvent
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._external_wait_binding import load_prepared_continuation
from cayu.runtime._model_completion_recovery import ModelCompletionRecovery
from cayu.runtime._recovery_ownership import RecoveryOwnership
from cayu.sessions import EnqueueSessionMessageRequest, ResumeRequest, SessionMessageDeliveryMode
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions.external_waits import ExternalWaitUnavailable
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tools.user_input import UserInputTool

_TASK = "job-1"
_SESSION = _session_id(_TASK)

#: Where recovery is refused, in the order it gets there.
_POINTS = {
    "claimed": (RecoveryOwnership, "run_with_heartbeat"),
    "boundary": (ModelCompletionRecovery, "reconcile_model_completion_boundary"),
    "result": (_ExternalExecutionToWait, "recovered_result"),
    "transcript": (None, "load_transcript_snapshot"),
    "resumed": (RuntimeEventWriter, "emit"),
}


@pytest.fixture
def postgres_dsn(postgres_test_dsn):
    """A database for each test: they all use one session id."""
    return postgres_test_dsn


def _asking():
    """A provider whose turn asks a person, and one answer after that."""
    asks = ModelStreamEvent.tool_call(
        id="ask", name="ask_user", arguments={"question": "Submit the job?"}
    )
    return ScriptedModelProvider(
        [
            [asks, ModelStreamEvent.completed({"finish_reason": "tool_calls"})],
            [
                ModelStreamEvent.text_delta("Submitted."),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )


async def _unparked(app, hosting, scope, clock, *, ends):
    """A turn that answered, whose parking failed or was stopped.

    One that ends "completed" asked a person, whose answer completed its session without it.
    """
    correlation, registration = await _reserve(
        hosting, scope, key=_TASK, deadline=clock() + timedelta(days=30)
    )
    await hosting.register(registration, context=WORKER)
    reached = asyncio.Event()

    async def park(*args, **kwargs):
        if ends == "failed":
            raise ConnectionError("the store is away")
        reached.set()
        await asyncio.Event().wait()

    turn = RunRequest(
        agent_name="root", session_id=_SESSION, messages=[Message.text("user", "Answer.")]
    )
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_ExternalExecutionToWait, "park", park)
        run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
        if ends == "interrupted":
            await asyncio.wait_for(reached.wait(), 60)
            async for _ in app.interrupt_session(
                InterruptSessionRequest(session_id=_SESSION, reason="Later.")
            ):
                pass
        await asyncio.gather(run, return_exceptions=True)
    if ends == "completed":
        [asked] = [
            event
            for event in await app.session_store.load_events(_SESSION)
            if event.type is EventType.SESSION_AWAITING_USER_INPUT
        ]
        answer = UserInputResponse(
            session_id=_SESSION, input_id=asked.payload["input_id"], answer="yes"
        )
        async for _ in app.resolve_user_input(answer):
            pass
    clock.advance(3600)

    async def ticket():
        wait = await app.session_store._read_external_wait(
            correlation.request.scope, correlation.request.correlation_key
        )
        return (await load_prepared_continuation(app.session_store, wait.continuation)).ticket

    return registration, ticket


def _refusing(patched, app, point, act):
    """Call ``act`` before the step ``point`` of a recovery."""
    owner, name = _POINTS[point]
    owner = owner or type(app.session_store)
    step = getattr(owner, name)

    async def refused(self, *args, **kwargs):
        if point != "resumed" or args[0].type is EventType.SESSION_RESUMED:
            await act()
        return await step(self, *args, **kwargs)

    patched.setattr(owner, name, refused)


async def _state(app):
    """The session's status, and whether its invocation is released."""
    session = await app.session_store.load(_SESSION)
    active = active_invocation_execution_profile_from_checkpoint(
        await app.session_store.load_checkpoint(_SESSION)
    )
    return session.status.value, active_invocation_execution_profile_is_released(
        active, session_id=_SESSION, run_epoch=session.run_epoch
    )


def _poll(hosting, registration):
    # A task of its own, as each poll has: what it leaves in its context ends with it.
    return asyncio.ensure_future(
        hosting.adapter.recover_to_wait(registration, context=WORKER, inactive_for_seconds=0)
    )


async def _resume(app):
    async for _ in app.resume(
        ResumeRequest(session_id=_SESSION, messages=[Message.text("user", "Go on.")])
    ):
        pass


@pytest.mark.parametrize(
    ("backend", "how"),
    [
        ("memory", "refused"),
        ("memory", "cancelled"),
        ("sqlite", "refused"),
        ("postgres", "refused"),
    ],
)
@pytest.mark.parametrize("ends", ["interrupted", "failed", "completed"])
@pytest.mark.parametrize("point", _POINTS)
def test_the_session_goes_back_and_can_be_recovered_later(
    point, how, ends, backend, tmp_path, request
):
    async def scenario():
        completed = ends == "completed"
        async with hosted(
            backend,
            tmp_path,
            request,
            provider=_asking() if completed else None,
            tools=[UserInputTool()] if completed else (),
        ) as (clock, app, hosting, scope, provider):
            registration, ticket = await _unparked(app, hosting, scope, clock, ends=ends)
            held = await ticket()
            assert await _state(app) == (ends, True)
            events = len(await app.session_store.load_events(_SESSION))
            reached, told_to_end = asyncio.Event(), asyncio.Event()

            async def act():
                assert (await app.session_store.load(_SESSION)).status.value == "running"
                reached.set()
                if how == "cancelled":
                    # The step in progress ends before the claim is given up.
                    await told_to_end.wait()
                raise ConnectionError("not now")

            for _ in range(2):
                reached.clear()
                with pytest.MonkeyPatch.context() as patched:
                    _refusing(patched, app, point, act)
                    poll = _poll(hosting, registration)
                    await asyncio.wait_for(reached.wait(), 60)
                    if how == "cancelled":
                        poll.cancel()
                        asyncio.get_running_loop().call_later(0.1, told_to_end.set)
                    [error] = await asyncio.gather(poll, return_exceptions=True)
                assert isinstance(error, BaseException)
                assert await _state(app) == (ends, True)
                assert len(await app.session_store.load_events(_SESSION)) == events
                after = await ticket()
                assert after.state == "ARMING"
                assert after.interaction_id == held.interaction_id
            await _poll(hosting, registration)
            assert (await ticket()).state == "WAITING"
            assert len(provider.requests) == (2 if completed else 1)

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("taken_from", ["pending", "running"])
def test_a_session_no_process_runs_any_more_keeps_its_status(taken_from, tmp_path, request):
    async def scenario():
        async with hosted("sqlite", tmp_path, request) as (clock, app, hosting, scope, provider):
            registration, ticket = await _unparked(app, hosting, scope, clock, ends="failed")
            store = app.session_store

            async def refuse():
                raise ConnectionError("not now")

            async def resumed_and_gone():
                await store.append_event(
                    _SESSION, Event(type=EventType.SESSION_RESUMED, session_id=_SESSION)
                )
                raise ConnectionError("the process is gone")

            if taken_from == "pending":
                await store.transition_status(
                    _SESSION, from_statuses={SessionStatus.FAILED}, to_status=SessionStatus.PENDING
                )
            for act in (resumed_and_gone if taken_from == "running" else refuse, refuse, refuse):
                with pytest.MonkeyPatch.context() as patched:
                    _refusing(patched, app, "result", act)
                    with pytest.raises(ConnectionError):
                        await _poll(hosting, registration)
                assert (await store.load(_SESSION)).status.value == taken_from
                clock.advance(3600)
            await _poll(hosting, registration)
            assert (await ticket()).state == "WAITING"
            assert len(provider.requests) == 1

    asyncio.run(asyncio.wait_for(scenario(), 120))


def test_a_claim_that_is_lost_as_soon_as_it_is_made_gives_the_session_back(tmp_path, request):
    async def scenario():
        async with hosted("memory", tmp_path, request) as (clock, app, hosting, scope, _):
            registration, ticket = await _unparked(app, hosting, scope, clock, ends="failed")

            async def lost(self, *args, **kwargs):
                return None

            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(RecoveryOwnership, "renew_claim", lost)
                with pytest.raises(ExternalWaitUnavailable):
                    await _poll(hosting, registration)
            assert await _state(app) == ("failed", True)
            await _poll(hosting, registration)
            assert (await ticket()).state == "WAITING"

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("when", ["before", "during"])
def test_a_resume_that_does_not_name_its_run_counts_only_after_the_last_ending(
    when, tmp_path, request
):
    async def scenario():
        async with hosted("memory", tmp_path, request) as (clock, app, hosting, scope, _):
            registration, _ = await _unparked(app, hosting, scope, clock, ends="failed")

            async def resumed():
                await app.session_store.append_event(
                    _SESSION, Event(type=EventType.SESSION_RESUMED, session_id=_SESSION)
                )

            if when == "before":
                await resumed()
                await app.session_store.append_event(
                    _SESSION, Event(type=EventType.SESSION_FAILED, session_id=_SESSION)
                )

            async def refuse():
                if when == "during":
                    await resumed()
                raise ConnectionError("not now")

            with pytest.MonkeyPatch.context() as patched:
                _refusing(patched, app, "result", refuse)
                with pytest.raises(ConnectionError):
                    await _poll(hosting, registration)
            status = (await app.session_store.load(_SESSION)).status.value
            assert status == ("failed" if when == "before" else "running")

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_stop_that_arrives_meanwhile_is_kept(backend, tmp_path, request):
    async def scenario():
        async with hosted(backend, tmp_path, request) as (clock, app, hosting, scope, provider):
            registration, ticket = await _unparked(app, hosting, scope, clock, ends="failed")

            async def stop():
                async for _ in app.interrupt_session(
                    InterruptSessionRequest(session_id=_SESSION, reason="Not needed.")
                ):
                    pass

            stopping = []

            async def act():
                stopping.append(asyncio.ensure_future(stop()))
                while (await app.session_store.load(_SESSION)).status.value == "running":
                    await asyncio.sleep(0.01)
                raise ConnectionError("not now")

            with pytest.MonkeyPatch.context() as patched:
                _refusing(patched, app, "result", act)
                with pytest.raises(ConnectionError):
                    await _poll(hosting, registration)
            await asyncio.gather(*stopping, return_exceptions=True)
            assert (await app.session_store.load(_SESSION)).status.value == "interrupting"
            with pytest.raises(ExternalWaitUnavailable, match="being stopped"):
                await _poll(hosting, registration)
            assert (await app.session_store.load(_SESSION)).status.value == "interrupting"
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert (await _state(app))[0] == "interrupted"
            [stopped] = [
                event
                for event in await app.session_store.load_events(_SESSION)
                if event.type is EventType.SESSION_INTERRUPTED
            ]
            assert stopped.payload["reason"] == "Not needed."
            # Its answer was complete before it was stopped, so it can still be parked.
            clock.advance(3600)
            await _poll(hosting, registration)
            assert (await ticket()).state == "WAITING"
            assert len(provider.requests) == 1

    asyncio.run(asyncio.wait_for(scenario(), 120))


def test_a_close_is_refused_meanwhile_and_a_message_is_kept(tmp_path, request):
    async def scenario():
        async with hosted("memory", tmp_path, request) as (clock, app, hosting, scope, _):
            registration, ticket = await _unparked(app, hosting, scope, clock, ends="failed")

            async def act():
                with pytest.raises(SessionStatusConflict, match="running"):
                    await app.close_session(_SESSION, reason="Not needed.")
                await app.enqueue_session_message(
                    EnqueueSessionMessageRequest(
                        session_id=_SESSION,
                        content="And then?",
                        delivery_mode=SessionMessageDeliveryMode.NEXT_TURN,
                        idempotency_key="then",
                    )
                )
                raise ConnectionError("not now")

            with pytest.MonkeyPatch.context() as patched:
                _refusing(patched, app, "result", act)
                with pytest.raises(ConnectionError):
                    await _poll(hosting, registration)
            assert await _state(app) == ("failed", True)
            events = await app.session_store.load_events(_SESSION)
            assert events[-1].type is EventType.SESSION_MESSAGE_QUEUED
            await _poll(hosting, registration)
            assert (await ticket()).state == "WAITING"
            types = [event.type for event in await app.session_store.load_events(_SESSION)]
            assert EventType.SESSION_MESSAGE_DELIVERED not in types

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("resumed", [False, True])
def test_a_process_that_dies_while_it_goes_back_leaves_a_claim_that_runs_out(
    resumed, tmp_path, request
):
    async def scenario():
        async with hosted("sqlite", tmp_path, request) as (clock, app, hosting, scope, provider):
            registration, ticket = await _unparked(app, hosting, scope, clock, ends="failed")
            store = type(app.session_store)
            write = store.transition_status_and_checkpoint

            async def refuse():
                raise ConnectionError("not now")

            async def last_write(self, *args, **kwargs):
                written = await write(self, *args, **kwargs)
                if kwargs["to_status"].value == "failed":
                    raise ConnectionError("the process is gone")
                return written

            async def gone(self, *args, **kwargs):
                raise ConnectionError("the process is gone")

            with pytest.MonkeyPatch.context() as patched:
                _refusing(patched, app, "result", refuse)
                patched.setattr(store, "transition_status_and_checkpoint", last_write)
                patched.setattr(RecoveryOwnership, "release_claim", gone)
                with pytest.raises(ConnectionError):
                    await _poll(hosting, registration)
            assert await _state(app) == ("failed", False)
            with pytest.raises(RuntimeError, match="active incomplete-session recovery"):
                await asyncio.ensure_future(_resume(app))
            with pytest.raises(ExternalWaitUnavailable):
                await _poll(hosting, registration)
            assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            assert await _state(app) == ("failed", False)
            clock.advance(3600)
            if resumed:
                with pytest.raises(ValueError, match="retry with run epoch"):
                    await asyncio.ensure_future(_resume(app))
                assert await _state(app) == ("failed", True)
            await _poll(hosting, registration)
            assert (await ticket()).state == "WAITING"
            assert len(provider.requests) == 1

    asyncio.run(asyncio.wait_for(scenario(), 120))


def test_a_turn_that_was_resumed_records_its_own_ending(tmp_path, request):
    async def scenario():
        async with hosted("memory", tmp_path, request) as (clock, app, hosting, scope, _):
            registration, ticket = await _unparked(app, hosting, scope, clock, ends="interrupted")

            async def park(*args, **kwargs):
                raise ConnectionError("the store is away")

            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(_ExternalExecutionToWait, "park", park)
                with pytest.raises(ExternalWaitUnavailable):
                    await _poll(hosting, registration)
            types = [event.type for event in await app.session_store.load_events(_SESSION)]
            resumed = len(types) - types[::-1].index(EventType.SESSION_RESUMED)
            assert EventType.SESSION_FAILED in types[resumed:]
            assert (await app.session_store.load(_SESSION)).status.value == "failed"
            clock.advance(3600)
            await _poll(hosting, registration)
            assert (await ticket()).state == "WAITING"

    asyncio.run(asyncio.wait_for(scenario(), 120))
