"""A wait registered with ``on_timeout="leave"``: its deadline runs no turn."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from tests.core.test_external_wait_hosting import (
    WORKER,
    _delivery,
    _park,
    _reserve,
    hosted_app,
)
from tests.core.test_external_wait_hosting import _drain as _work
from tests.core.test_external_wait_turn_endings import _host, _interrupt_it, _retire, _timeouts
from tests.core.test_external_waits_in_tasks import (
    _JOB,
    _drain,
    _job,
    _parked,
    _session_id,
    _WorkerDied,
)
from tests.core.test_external_waits_in_tasks_edges import _DYING_LEASE_SECONDS, _die, _expire
from tests.core.test_external_waits_in_tasks_recovery import hosted
from tests.core.test_sleep_until import _Clock

from cayu import Message, external_wait_tasks, session_external_waits
from cayu.external_wait_tasks import ExternalWaitOwnerBusy
from cayu.observability import EventWatcher, InMemoryEventSink, run_event_watchers_until_idle
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._external_wait_binding import load_prepared_continuation
from cayu.runtime._external_wait_receiver import ExternalWaitLatchReceiver
from cayu.runtime._session_task_lifecycle import SessionTaskLifecycle
from cayu.session_external_waits import SessionExternalWaitAdapter
from cayu.sessions._session_continuation import ContinuationConflict
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.external_waits import (
    EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE,
    ExternalWaitConflict,
    ExternalWaitRegistration,
    ExternalWaitUnavailable,
    external_wait_digest,
)
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage import _external_wait_postgres
from cayu.tasks import (
    TaskClaimLost,
    TaskCreate,
    TaskQuery,
    TaskRecurrence,
    TaskRetryBudget,
    TaskRetryPolicy,
    TaskSeries,
    TaskStatus,
    run_task_worker_until_idle,
    series_task_handler,
)

BACKENDS = ["memory", "sqlite", "postgres"]


class _Time:
    """The wait's deadline, and how it passes.

    Memory and SQLite follow an injected clock, so the worker's own deadline task
    services the wait. PostgreSQL elects by its server's clock: the wait owner is given
    a later one, and the tests service the wait themselves.
    """

    def __init__(self, backend, monkeypatch):
        self.clock = None if backend == "postgres" else _Clock(datetime.now(UTC))
        now = datetime.now(UTC) if self.clock is None else self.clock()
        self.deadline = now + timedelta(minutes=10)
        self._monkeypatch = monkeypatch

    def passes(self):
        if self.clock is not None:
            self.clock.advance(11 * 60)
            return
        elect = _external_wait_postgres.transition

        def later(*args, now_ms, **kwargs):
            return elect(*args, now_ms=now_ms + 11 * 60 * 1000, **kwargs)

        self._monkeypatch.setattr(_external_wait_postgres, "transition", later)


@asynccontextmanager
async def _leaving(backend, tmp_path, request, monkeypatch=None, *, dispatches=3):
    time = _Time(backend, monkeypatch)
    async with hosted_app(backend, tmp_path, request, dispatches=dispatches, clock=time.clock) as (
        app,
        hosting,
        scope,
        provider,
    ):
        correlation, registration = await _reserve(hosting, scope, deadline=time.deadline)
        registration = registration.model_copy(update={"on_timeout": "leave"})
        yield app, hosting, provider, correlation, registration, time


async def _service(backend, hosting, registration, app, handler=None):
    """Service the wait: its worker does, or on PostgreSQL the test itself."""
    if backend == "postgres":
        await hosting.adapter.service_wait(registration, context=WORKER)
    await (_work(app) if handler is None else _drain(app, handler))


async def _left(app, hosting, correlation, session_id, provider):
    """The session was left: interrupted, with one event and no further model call."""
    wait = await hosting.waits.inspect(correlation, context=WORKER)
    assert (wait.outcome.kind, wait.handoff) == ("timeout", "excluded")
    assert not wait.pending_handoff
    assert (await app.session_store.load(session_id)).status is SessionStatus.INTERRUPTED
    assert len(provider.requests) == 1
    [event] = await _timeouts(app, session_id)
    return event


def _video(name="video"):
    return f"{name}-{uuid4().hex[:8]}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_deadline_leaves_the_session_and_reports_it_once(
    backend, tmp_path, request, monkeypatch
):
    async def scenario():
        async with _leaving(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            session_id = _video()
            sink = InMemoryEventSink()
            app._event_writer._event_sinks += (sink,)
            watched = []
            app.register_event_watcher(
                EventWatcher(
                    name="timeouts-" + session_id,
                    query=EventQuery(
                        session_id=session_id, event_type=EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE
                    ),
                    handler=lambda context: watched.append(context.record.event.payload),
                )
            )
            await hosting.register(registration, context=WORKER)
            await _park(hosting, registration, session_id)
            time.passes()
            await _service(backend, hosting, registration, app)

            event = await _left(app, hosting, correlation, session_id, provider)
            assert event.payload == {
                "wait_id": external_wait_digest(registration),
                "application_scope": correlation.request.scope.application_scope,
                "generation": 1,
                "source": "renderer",
                "correlation_key": "job-42",
                "deadline": time.deadline.isoformat(),
                "on_timeout": "leave",
            }
            assert [e.type for e in sink.events].count(EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE) == 1
            await run_event_watchers_until_idle(app)
            assert watched == [event.payload]

            # Neither a second servicing nor a late event starts or reports anything.
            await hosting.adapter.service_wait(registration, context=WORKER)
            receipt = await hosting.deliver(_delivery(correlation), context=WORKER)
            assert receipt.disposition == "settled"
            await _work(app)
            await _left(app, hosting, correlation, session_id, provider)

            # A person resumes it later, with their own message.
            async for _ in app.resume(
                ResumeRequest(session_id=session_id, messages=[Message.text("user", "Try again.")])
            ):
                pass
            assert (await app.session_store.load(session_id)).status is SessionStatus.COMPLETED
            assert len(provider.requests) == 2

    asyncio.run(scenario())


def test_the_default_keeps_a_registration_as_it_was_stored():
    async def scenario():
        async with hosted_app("memory", None, None) as (_, hosting, scope, _provider):
            _, registration = await _reserve(hosting, scope)
            stored = registration.model_dump(mode="json")
            assert "on_timeout" not in stored
            explicit = ExternalWaitRegistration.model_validate(
                registration.model_dump() | {"on_timeout": "continue"}
            )
            assert external_wait_digest(explicit) == external_wait_digest(registration)
            leaving = registration.model_copy(update={"on_timeout": "leave"})
            assert external_wait_digest(leaving) != external_wait_digest(registration)
            assert leaving.model_dump(mode="json")["on_timeout"] == "leave"

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_event_before_the_deadline_continues_the_session(backend, tmp_path, request):
    async def scenario():
        async with _leaving(backend, tmp_path, request) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            await hosting.register(registration, context=WORKER)
            await _park(hosting, registration)
            await hosting.deliver(_delivery(correlation), context=WORKER)
            time.passes()
            await _work(app)
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert (wait.outcome.kind, wait.handoff) == ("event", "settled")
            assert len(provider.requests) == 2
            assert await _timeouts(app, "video-session") == []

    asyncio.run(scenario())


def test_a_cancelled_wait_reports_no_timeout():
    async def scenario():
        async with _leaving("memory", None, None) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            await hosting.register(registration, context=WORKER)
            await _park(hosting, registration)
            await hosting.waits.cancel(correlation, operation_key="stop", context=WORKER)
            time.passes()
            await _work(app)
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert wait.outcome.kind == "cancelled" and not wait.pending_handoff
            assert await _timeouts(app, "video-session") == []
            assert len(provider.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_deadline_that_passes_before_the_turn_parks_waits_for_the_turn(
    backend, tmp_path, request
):
    async def scenario():
        async with _leaving(backend, tmp_path, request) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            during = []
            stream = provider.stream

            async def deadline_passes(*args, **kwargs):
                time.passes()
                wait = await hosting.waits.observe(correlation, context=WORKER)
                assert wait.outcome.kind == "timeout"
                with pytest.raises(ExternalWaitUnavailable, match="parked boundary"):
                    await hosting.adapter.service_wait(registration, context=WORKER)
                during.append(True)
                async for event in stream(*args, **kwargs):
                    yield event

            provider.stream = deadline_passes
            await hosting.register(registration, context=WORKER)
            await _park(hosting, registration)
            await _work(app)
            assert during == [True]
            await _left(app, hosting, correlation, "video-session", provider)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_servicings_at_once_leave_the_session_once(backend, tmp_path, request, monkeypatch):
    async def scenario():
        async with _leaving(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            session_id = _video()
            await hosting.register(registration, context=WORKER)
            await _park(hosting, registration, session_id)
            time.passes()
            await asyncio.gather(
                *(hosting.adapter.service_wait(registration, context=WORKER) for _ in range(4)),
                hosting.adapter.retire_execution(
                    registration, operation_key="operator", context=WORKER
                ),
                return_exceptions=True,
            )
            await _work(app)
            await _left(app, hosting, correlation, session_id, provider)

    asyncio.run(scenario())


def test_a_person_who_resumes_before_the_retirement_is_refused():
    async def scenario():
        async with _leaving("memory", None, None) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            await hosting.register(registration, context=WORKER)
            await _park(hosting, registration)
            time.passes()
            with pytest.raises(ContinuationConflict):
                async for _ in app.resume(
                    ResumeRequest(
                        session_id="video-session", messages=[Message.text("user", "Go on.")]
                    )
                ):
                    pass
            await _work(app)
            await _left(app, hosting, correlation, "video-session", provider)

    asyncio.run(scenario())


#: Every way a task asks to be started again.
_AGAIN = {
    "restartable": True,
    "max_restarts": 3,
    "retry_key": "render-job-42",
    "retry_budget": TaskRetryBudget(max_attempts=3),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("again", [{}, _AGAIN], ids=["plain", "restartable"])
def test_the_task_fails_and_is_not_started_again(backend, again, tmp_path, request, monkeypatch):
    async def scenario():
        async with _leaving(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            job = _video("job")
            calls = []
            handler = _job(hosting, registration, calls=calls)
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(TaskCreate(task_id=job, type=_JOB, **again))
            await _drain(app, handler)
            assert (await _parked(app, job)).kind == "external_wait"
            time.passes()
            await _service(backend, hosting, registration, app, handler)

            task = await app.task_store.load_task(job)
            assert task.status is TaskStatus.FAILED
            assert task.error["error"] == "ExternalWaitTimedOut"
            assert "job-42" in task.error["message"]
            event = await _left(app, hosting, correlation, _session_id(job), provider)
            assert event.payload["task_id"] == job

            # Nothing starts it again, however late a worker looks.
            if time.clock is not None:
                time.clock.advance(24 * 60 * 60)
            await _drain(app, handler)
            assert calls == [job] and len(provider.requests) == 1

    asyncio.run(scenario())


def test_a_task_with_a_retry_policy_never_reaches_a_wait():
    """Its attempts can't own a session, so it fails before a model call, once."""

    async def scenario():
        async with _leaving("memory", None, None) as (
            app,
            hosting,
            provider,
            _correlation,
            registration,
            _time,
        ):
            calls = []
            handler = _job(hosting, registration, calls=calls)
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(
                TaskCreate(
                    task_id="job-1",
                    type=_JOB,
                    retry_policy=TaskRetryPolicy(max_attempts=3, initial_backoff_seconds=0.0),
                )
            )
            await _drain(app, handler)
            assert (await app.task_store.load_task("job-1")).status is TaskStatus.FAILED
            assert calls == ["job-1"] and provider.requests == []

    asyncio.run(scenario())


def test_an_occurrence_of_a_schedule_is_not_run_again():
    async def scenario():
        async with _leaving("memory", None, None) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            calls = []
            await hosting.register(registration, context=WORKER)
            handler = series_task_handler(app.task_store, _job(hosting, registration, calls=calls))
            await app.task_store.save_task_series(
                TaskSeries(
                    series_id="nightly",
                    # The next occurrence comes a day later, after this test's end.
                    recurrence=TaskRecurrence(every_seconds=86_400, start_at=time.clock()),
                    task=TaskCreate(type=_JOB),
                )
            )
            await _drain(app, handler)
            [occurrence] = calls
            time.passes()
            await _drain(app, handler)
            task = await app.task_store.load_task(occurrence)
            assert task.status is TaskStatus.FAILED
            assert task.error["error"] == "ExternalWaitTimedOut"
            assert calls == [occurrence]
            await _left(app, hosting, correlation, _session_id(occurrence), provider)
            # Only the schedule's own next occurrence is queued.
            jobs = await app.task_store.list_tasks(TaskQuery(type=_JOB, limit=10))
            assert sorted(job.status.value for job in jobs) == ["failed", "pending"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("lost", ["before the retirement", "after the retirement"])
def test_a_process_lost_halfway_leaves_the_rest_to_the_next_one(
    backend, lost, tmp_path, request, monkeypatch
):
    async def scenario():
        async with _leaving(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            job = _video("job")
            handler = _job(hosting, registration)
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(TaskCreate(task_id=job, type=_JOB))
            await _drain(app, handler)
            time.passes()
            step = "retire_released" if lost == "before the retirement" else "reconcile_handoff"

            async def lose(self, *args, **kwargs):
                raise ConnectionError("The process was lost.")

            with monkeypatch.context() as patched:
                patched.setattr(ExternalWaitLatchReceiver, step, lose)
                with pytest.raises(ConnectionError):
                    await hosting.adapter.service_wait(registration, context=WORKER)
            # The task already failed, so no worker can run its session again.
            assert (await app.task_store.load_task(job)).status is TaskStatus.FAILED
            assert len(await _timeouts(app, _session_id(job))) == (lost == "after the retirement")
            await _service(backend, hosting, registration, app, handler)
            await _left(app, hosting, correlation, _session_id(job), provider)

    asyncio.run(scenario())


def test_an_event_its_process_never_delivered_reaches_the_sinks_later(monkeypatch):
    async def scenario():
        async with _leaving("memory", None, None) as (
            app,
            hosting,
            _provider,
            _correlation,
            registration,
            time,
        ):
            sink = InMemoryEventSink()
            app._event_writer._event_sinks += (sink,)
            await hosting.register(registration, context=WORKER)
            await _park(hosting, registration)
            time.passes()

            async def lose(events):
                raise ConnectionError("The process was lost.")

            with monkeypatch.context() as patched:
                patched.setattr(app._event_writer, "fan_out_persisted", lose)
                await hosting.adapter.service_wait(registration, context=WORKER)
            assert EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE not in [e.type for e in sink.events]
            await app.recover_persisted_event_side_effects()
            assert [e.type for e in sink.events].count(EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE) == 1

    asyncio.run(scenario())


def test_cancelling_the_task_after_the_deadline_leaves_it_cancelled():
    async def scenario():
        async with _leaving("memory", None, None) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            handler = _job(hosting, registration)
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(TaskCreate(task_id="job-1", type=_JOB))
            await _drain(app, handler)
            time.passes()
            await hosting.waits.observe(correlation, context=WORKER)
            await app.task_store.cancel_task("job-1")
            await _drain(app, handler)
            assert (await app.task_store.load_task("job-1")).status is TaskStatus.CANCELLED
            await _left(app, hosting, correlation, _session_id("job-1"), provider)

    asyncio.run(scenario())


async def _interrupt(app, hosting, registration):
    async for _ in app.interrupt_session(
        InterruptSessionRequest(session_id=_session_id("job-1"), reason="stop")
    ):
        pass


@asynccontextmanager
async def _timed_out_task(backend="memory", tmp_path=None, request=None, monkeypatch=None):
    """A task parked on its wait, whose deadline has passed and is not serviced yet."""
    async with _leaving(backend, tmp_path, request, monkeypatch) as (
        app,
        hosting,
        provider,
        correlation,
        registration,
        time,
    ):
        handler = _job(hosting, registration)
        await hosting.register(registration, context=WORKER)
        await app.task_store.create_task(TaskCreate(task_id="job-1", type=_JOB))
        await _drain(app, handler)
        time.passes()
        await hosting.waits.observe(correlation, context=WORKER)

        async def failed():
            await _left(app, hosting, correlation, _session_id("job-1"), provider)
            task = await app.task_store.load_task("job-1")
            assert task.status is TaskStatus.FAILED
            assert task.error["error"] == "ExternalWaitTimedOut"

        yield app, hosting, provider, registration, handler, failed


@pytest.mark.parametrize("stop", [_interrupt, _retire])
def test_whoever_retires_the_wait_after_the_deadline_the_task_fails(stop):
    async def scenario():
        async with _timed_out_task() as (app, hosting, _provider, registration, handler, failed):
            await stop(app, hosting, registration)
            await failed()

            async def recovered(_app, _task, _worker_id):
                raise AssertionError("A failed task is not handed back.")

            await run_task_worker_until_idle(
                app,
                app.task_store,
                handler,
                worker_id="worker-1",
                recovered_interrupted_task_handler=recovered,
            )
            await failed()

    asyncio.run(scenario())


def test_a_servicing_overtaken_by_an_interruption_changes_nothing(monkeypatch):
    async def scenario():
        async with _timed_out_task() as (app, hosting, _provider, registration, _handler, failed):
            fail = session_external_waits.fail_timed_out_task
            reached, overtaken = asyncio.Event(), asyncio.Event()

            async def paused(*args):
                if not reached.is_set():
                    reached.set()
                    await overtaken.wait()
                await fail(*args)

            monkeypatch.setattr(session_external_waits, "fail_timed_out_task", paused)
            servicing = asyncio.create_task(
                hosting.adapter.service_wait(registration, context=WORKER)
            )
            await reached.wait()
            await _interrupt(app, hosting, registration)
            await failed()
            overtaken.set()
            await servicing
            await failed()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_session_of_the_failed_task_can_be_resumed(backend, tmp_path, request, monkeypatch):
    async def scenario():
        async with _timed_out_task(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            provider,
            registration,
            handler,
            failed,
        ):
            resume = ResumeRequest(
                session_id=_session_id("job-1"), messages=[Message.text("user", "Go on.")]
            )
            await _service(backend, hosting, registration, app, handler)
            await failed()
            async for _ in app.resume(resume):
                pass
            assert len(provider.requests) == 2
            session = await app.session_store.load(resume.session_id)
            assert session.status is SessionStatus.COMPLETED
            assert (await app.task_store.load_task("job-1")).status is TaskStatus.FAILED

    asyncio.run(scenario())


def test_the_session_of_the_failed_task_can_wait_again_on_its_own():
    async def scenario():
        async with _timed_out_task() as (app, hosting, provider, registration, handler, failed):
            await _drain(app, handler)
            await failed()
            correlation, again = await _reserve(
                hosting, registration.correlation.request.scope, key="job-43"
            )
            await hosting.register(again, context=WORKER)
            session_id = _session_id("job-1")
            await hosting.resume_to_wait(
                ResumeRequest(session_id=session_id, messages=[Message.text("user", "Go on.")]),
                again,
                context=WORKER,
            )
            await hosting.deliver(_delivery(correlation), context=WORKER)
            await _work(app)
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert (wait.outcome.kind, wait.handoff) == ("event", "settled")
            assert len(provider.requests) == 3
            assert (await app.session_store.load(session_id)).status is SessionStatus.COMPLETED
            assert (await app.task_store.load_task("job-1")).status is TaskStatus.FAILED

    asyncio.run(scenario())


def test_a_session_whose_task_failed_otherwise_is_still_refused():
    async def scenario():
        async with _timed_out_task() as (app, _hosting, _provider, registration, _handler, _failed):
            # The task has failed, but its wait isn't retired: nothing proves it left.
            await session_external_waits.fail_timed_out_task(
                app, registration, _session_id("job-1")
            )
            with pytest.raises(TaskClaimLost):
                async for _ in app.resume(
                    ResumeRequest(
                        session_id=_session_id("job-1"), messages=[Message.text("user", "Go on.")]
                    )
                ):
                    pass

    asyncio.run(scenario())


async def _nobody(app, hosting, registration):
    pass


async def _plainly(app, hosting, registration):
    """Another process recovers the session, without its wait."""
    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(
            session_id=_session_id(registration.correlation.request.correlation_key),
            inactive_for_seconds=0,
        )
    )


async def _cancel_task(app, hosting, registration):
    await app.task_store.cancel_task(registration.correlation.request.correlation_key)


async def _delete(app, hosting, registration):
    await app.delete_session(_session_id(registration.correlation.request.correlation_key))


async def _dies(where, run):
    """The worker is lost in ``where`` of its turn."""
    owner, name, after = where
    step = getattr(owner, name)

    async def dies(*args, **kwargs):
        if after:
            await step(*args, **kwargs)
        raise _WorkerDied

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(owner, name, dies)
        await run()


#: What a turn had reached when its worker was lost.
_STATES = {
    "before a result": (SessionTaskLifecycle, "start_task", True),
    "before parking": (_ExternalExecutionToWait, "park", False),
    "parked": (_ExternalExecutionToWait, "park", True),
    # A person stopped it in its model call, and the worker was lost after that.
    "stopped": None,
}


@asynccontextmanager
async def _lost(backend, tmp_path, request, state, *, in_task=True):
    """A turn whose worker is lost, long after its deadline and any inactivity interval."""
    async with hosted(backend, tmp_path, request) as (clock, app, hosting, scope, provider):
        job = _video("job")
        # PostgreSQL elects by its server's clock, which the test then waits for.
        deadline = (
            datetime.now(UTC) + timedelta(seconds=_DYING_LEASE_SECONDS)
            if backend == "postgres"
            else clock() + timedelta(minutes=10)
        )
        correlation, registration = await _reserve(hosting, scope, key=job, deadline=deadline)
        registration = registration.model_copy(update={"on_timeout": "leave"})
        await hosting.register(registration, context=WORKER)
        handler = _job(hosting, registration)

        async def run():
            if in_task:
                await app.task_store.create_task(TaskCreate(task_id=job, type=_JOB))
                await _die(app, lost if state == "stopped" else handler)
            else:
                with pytest.raises(_WorkerDied):
                    await (lost(app, None, None) if state == "stopped" else turn())

        async def turn():
            await _park(hosting, registration, _session_id(job))

        async def lost(_app, task, worker_id):
            answering, stream = asyncio.Event(), provider.stream

            async def slow(*args, **kwargs):
                answering.set()
                await asyncio.sleep(3600)
                async for event in stream(*args, **kwargs):
                    yield event

            provider.stream = slow
            running = asyncio.create_task(turn() if task is None else handler(app, task, worker_id))
            await answering.wait()
            await _interrupt_it(app, hosting, registration)
            await asyncio.gather(running, return_exceptions=True)
            provider.stream = stream
            raise _WorkerDied

        where = _STATES[state]
        if state == "before a result" and not in_task:
            where = (_ExternalExecutionToWait, "prepare", True)
        await (run() if where is None else _dies(where, run))
        turns = len(provider.requests)
        await _expire(backend, clock)

        async def worker():
            # Past the pause before a service that failed is tried again.
            clock.advance(3600)
            await _drain(app, handler)

        async def at_rest():
            """Nothing runs again, and no session is left running with nobody to run it."""
            assert len(provider.requests) == turns
            session = await app.session_store.load(_session_id(job))
            assert session.status is SessionStatus.INTERRUPTED

        async def ended(status=TaskStatus.FAILED):
            await at_rest()
            if in_task:
                task = await app.task_store.load_task(job)
                assert task.status is status
                if status is TaskStatus.FAILED:
                    assert task.error["error"] == "ExternalWaitTimedOut"
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert (wait.outcome.kind, wait.handoff) == ("timeout", "excluded")
            assert not wait.pending_handoff
            assert len(await _timeouts(app, _session_id(job))) == 1

        yield app, hosting, registration, worker, at_rest, ended


async def _comes(arrives, app, hosting, registration):
    if arrives is _retire:
        # An operator can only retire a wait whose outcome is known.
        await hosting.waits.observe(registration.correlation, context=WORKER)
    try:
        await arrives(app, hosting, registration)
    except ExternalWaitOwnerBusy:
        # The lost worker's task isn't handed off yet: the next worker does that.
        assert arrives is _retire


#: Who comes first after the worker is lost. A worker always comes in the end.
_ARRIVALS = [_nobody, _host, _retire, _plainly]


@pytest.mark.parametrize("recovered", [False, True], ids=["", "plainly recovered"])
@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("arrives", _ARRIVALS)
def test_whoever_comes_the_task_fails_and_nothing_is_left_running(
    arrives, state, recovered, tmp_path, request
):
    async def scenario():
        async with _lost("memory", tmp_path, request, state) as (
            app,
            hosting,
            registration,
            worker,
            at_rest,
            ended,
        ):
            if recovered:
                await _plainly(app, hosting, registration)
            await _comes(arrives, app, hosting, registration)
            if arrives in {_host, _retire}:
                await at_rest()
            await worker()
            await worker()
            await ended()

    asyncio.run(scenario())


@pytest.mark.parametrize("recovered", [False, True], ids=["", "plainly recovered"])
@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("arrives", [_host, _retire, _nobody])
def test_a_session_without_a_task_is_left_by_whoever_comes(
    arrives, state, recovered, tmp_path, request
):
    async def scenario():
        async with _lost("memory", tmp_path, request, state, in_task=False) as (
            app,
            hosting,
            registration,
            worker,
            _at_rest,
            ended,
        ):
            if recovered:
                await _plainly(app, hosting, registration)
            await _comes(arrives, app, hosting, registration)
            if arrives is _nobody:
                # The worker's own services do it.
                await worker()
            await ended()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("state", _STATES)
def test_a_lost_turn_is_left_in_every_store(state, backend, tmp_path, request):
    async def scenario():
        async with _lost(backend, tmp_path, request, state) as (
            app,
            hosting,
            registration,
            worker,
            at_rest,
            ended,
        ):
            await _plainly(app, hosting, registration)
            await _comes(_retire, app, hosting, registration)
            await at_rest()
            await worker()
            await worker()
            await ended()

    asyncio.run(scenario())


@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("first", [_delete, _cancel_task])
def test_removing_a_lost_turn_leaves_no_task_to_run_again(first, state, tmp_path, request):
    async def scenario():
        async with _lost("memory", tmp_path, request, state) as (
            app,
            hosting,
            registration,
            worker,
            _at_rest,
            ended,
        ):
            await hosting.waits.observe(registration.correlation, context=WORKER)
            if first is _delete:
                with pytest.raises(ValueError):
                    await first(app, hosting, registration)
            else:
                await first(app, hosting, registration)
            await worker()
            await worker()
            await ended(TaskStatus.CANCELLED if first is _cancel_task else TaskStatus.FAILED)

    asyncio.run(scenario())


@pytest.mark.parametrize("state", ["before a result", "before parking", "parked"])
def test_a_person_who_stops_a_turn_after_its_worker_was_lost(state, tmp_path, request):
    async def scenario():
        async with _lost("memory", tmp_path, request, state) as (
            app,
            hosting,
            registration,
            worker,
            _at_rest,
            ended,
        ):
            # Nobody is left to finish the interruption, unless the turn had parked.
            with suppress(TimeoutError, ExternalWaitOwnerBusy):
                await _interrupt_it(app, hosting, registration)
            await worker()
            await worker()
            await ended()

    asyncio.run(scenario())


#: The writes an ending goes through; whoever makes one may be lost right before it.
_WRITES = [
    (external_wait_tasks, "run_under_parked_claim"),
    (SessionExternalWaitAdapter, "recover_to_wait"),
    (ExternalWaitLatchReceiver, "retire_released"),
    (ExternalWaitLatchReceiver, "reconcile_handoff"),
]


@pytest.mark.parametrize("write", _WRITES, ids=lambda write: write[1])
@pytest.mark.parametrize("next_one", [_host, _retire, _nobody])
def test_an_ending_cut_short_is_finished_by_whoever_comes_next(next_one, write, tmp_path, request):
    async def scenario():
        async with _lost("memory", tmp_path, request, "parked") as (
            app,
            hosting,
            registration,
            worker,
            at_rest,
            ended,
        ):
            await _plainly(app, hosting, registration)
            stop, owner, name = asyncio.Event(), *write
            step = getattr(owner, name)

            async def lost(*args, **kwargs):
                if not stop.is_set():
                    raise ExternalWaitUnavailable("The process ends here.")
                return await step(*args, **kwargs)

            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(owner, name, lost)
                await worker()
                stop.set()
            await _comes(next_one, app, hosting, registration)
            await at_rest()
            await worker()
            await worker()
            await ended()

    asyncio.run(scenario())


@pytest.mark.parametrize("elected", [True, False], ids=["elected", "not elected yet"])
def test_a_running_turn_that_is_retired_after_the_deadline(elected, tmp_path, request):
    async def scenario():
        async with hosted("memory", tmp_path, request) as (clock, app, hosting, scope, provider):
            job = _video("job")
            correlation, registration = await _reserve(
                hosting, scope, key=job, deadline=clock() + timedelta(seconds=5)
            )
            registration = registration.model_copy(update={"on_timeout": "leave"})
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(TaskCreate(task_id=job, type=_JOB))
            answering, stream = asyncio.Event(), provider.stream

            async def slow(*args, **kwargs):
                answering.set()
                await asyncio.sleep(0.5)
                async for event in stream(*args, **kwargs):
                    yield event

            provider.stream = slow
            worker = asyncio.create_task(_drain(app, _job(hosting, registration)))
            await answering.wait()
            clock.advance(6)
            if elected:
                await hosting.waits.observe(correlation, context=WORKER)
            if elected:
                # It is recorded, and done once the turn that still runs is at rest.
                with pytest.raises(ExternalWaitUnavailable, match="parked boundary"):
                    await _retire(app, hosting, registration)
            else:
                # Only an elected wait can be retired; the turn then goes on to its wait.
                with pytest.raises(ExternalWaitConflict):
                    await _retire(app, hosting, registration)
            await worker
            for _ in range(2):
                await _drain(app, _job(hosting, registration))
            task = await app.task_store.load_task(job)
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert task.status is TaskStatus.FAILED
            assert task.error["error"] == "ExternalWaitTimedOut"
            session = await app.session_store.load(_session_id(job))
            assert session.status is SessionStatus.INTERRUPTED
            assert (wait.outcome.kind, wait.handoff) == ("timeout", "excluded")
            assert len(provider.requests) == 1
            assert len(await _timeouts(app, _session_id(job))) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("on_time", [True, False], ids=["event", "deadline"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_answer_cut_off_before_it_parked_is_brought_to_its_wait(
    backend, on_time, tmp_path, request
):
    async def scenario():
        async with _leaving(backend, tmp_path, request) as (
            app,
            hosting,
            provider,
            correlation,
            registration,
            time,
        ):
            await hosting.register(registration, context=WORKER)
            session_id, parking = _session_id("job-1"), asyncio.Event()

            async def waits(*args, **kwargs):
                parking.set()
                await asyncio.Event().wait()

            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(_ExternalExecutionToWait, "park", waits)
                turn = asyncio.create_task(_park(hosting, registration, session_id))
                await asyncio.wait_for(parking.wait(), 30)
                turn.cancel()
                await asyncio.gather(turn, return_exceptions=True)
            session = await app.session_store.load(session_id)
            assert session.status is SessionStatus.INTERRUPTED

            await hosting.adapter.recover_to_wait(
                registration, context=WORKER, inactive_for_seconds=0
            )
            assert len(provider.requests) == 1
            wait = await app.session_store._read_external_wait(
                correlation.request.scope, correlation.request.correlation_key
            )
            native = await load_prepared_continuation(app.session_store, wait.continuation)
            assert native.ticket.state == "WAITING"
            if not on_time:
                time.passes()
                await hosting.adapter.service_wait(registration, context=WORKER)
                await _left(app, hosting, correlation, session_id, provider)
                return
            await hosting.deliver(_delivery(correlation), context=WORKER)
            await hosting.adapter.service_wait(registration, context=WORKER)
            session = await app.session_store.load(session_id)
            assert session.status is SessionStatus.COMPLETED
            assert len(provider.requests) == 2

    asyncio.run(scenario())
