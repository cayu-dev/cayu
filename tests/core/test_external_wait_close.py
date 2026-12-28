"""Closing a session that waits on an external event stops its wait first."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_external_wait_hosting import (
    WORKER,
    RegistrarPolicy,
    _delivery,
    _park,
    _reserve,
    _service_tasks,
)
from tests.core.test_external_wait_hosting import _drain as _work
from tests.core.test_external_wait_on_timeout import BACKENDS, _leaving, _service, _timeouts, _video
from tests.core.test_external_waits_in_tasks import _JOB, _drain, _job, _session_id, _WorkerDied
from tests.core.test_external_waits_in_tasks_edges import _deliver_and_die_mid_admission, clocked
from tests.core.test_external_waits_in_tasks_edges import _park as _park_task
from tests.core.test_external_waits_in_tasks_recovery import hosted
from tests.core.test_sleep_until import _Clock

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._external_wait_receiver import ExternalWaitLatchReceiver
from cayu.runtime._incomplete_session_recovery import IncompleteSessionRecovery
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.external_waits import ExternalWaitScope, ExternalWaitUnavailable
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus
from cayu.tools.base import Tool, ToolEffect, ToolSpec


@asynccontextmanager
async def _waiting(backend, tmp_path, request, monkeypatch, *, on_timeout="continue"):
    """A session parked on its wait, and what it looks like once it is closed for good."""
    async with _leaving(backend, tmp_path, request, monkeypatch) as (
        app,
        hosting,
        provider,
        correlation,
        registration,
        time,
    ):
        registration = registration.model_copy(update={"on_timeout": on_timeout})
        await hosting.register(registration, context=WORKER)
        session_id = _video()

        async def closed(*, outcome="cancelled"):
            time.passes()
            await _work(app)
            if outcome != "event":
                receipt = await hosting.deliver(_delivery(correlation), context=WORKER)
                assert receipt.disposition == "settled"
            await _service(backend, hosting, registration, app)
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert (wait.outcome.kind, wait.handoff) == (outcome, "excluded")
            assert not wait.pending_handoff
            assert (await app.session_store.load(session_id)).status is SessionStatus.FAILED
            assert len(provider.requests) == 1

        yield app, hosting, registration, time, session_id, closed


async def _close(app, session_id):
    return await app.close_session(session_id, reason="No longer needed.")


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_closed_session_stays_closed_after_the_deadline(backend, tmp_path, request, monkeypatch):
    async def scenario():
        async with _waiting(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            reg,
            _,
            session_id,
            closed,
        ):
            await _park(hosting, reg, session_id)
            result = await _close(app, session_id)
            assert result.status is SessionStatus.FAILED
            await closed()
            # Closing it again replays.
            assert (await _close(app, session_id)).status is SessionStatus.FAILED
            await closed()

    asyncio.run(scenario())


@pytest.mark.parametrize("on_timeout", ["continue", "leave"])
def test_a_deadline_already_reached_is_retired_with_its_outcome(on_timeout, monkeypatch):
    async def scenario():
        async with _waiting("memory", None, None, monkeypatch, on_timeout=on_timeout) as (
            app,
            hosting,
            reg,
            time,
            session_id,
            closed,
        ):
            await _park(hosting, reg, session_id)
            time.passes()
            await hosting.waits.observe(reg.correlation, context=WORKER)
            await _close(app, session_id)
            await closed(outcome="timeout")
            assert len(await _timeouts(app, session_id)) == (on_timeout == "leave")

    asyncio.run(scenario())


def test_an_event_nobody_serviced_yet_is_retired(monkeypatch):
    async def scenario():
        async with _waiting("memory", None, None, monkeypatch) as (
            app,
            hosting,
            reg,
            _,
            session_id,
            closed,
        ):
            await _park(hosting, reg, session_id)
            await hosting.deliver(_delivery(reg.correlation), context=WORKER)
            await _close(app, session_id)
            await closed(outcome="event")

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("lost", ["before the retirement", "after the retirement"])
@pytest.mark.parametrize("finished_by", ["closing again", "the service"])
def test_a_process_lost_halfway_is_finished(
    backend, lost, finished_by, tmp_path, request, monkeypatch
):
    async def scenario():
        async with _waiting(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            reg,
            _,
            session_id,
            closed,
        ):
            await _park(hosting, reg, session_id)

            owner, name = (
                (ExternalWaitLatchReceiver, "retire_released")
                if lost == "before the retirement"
                else (IncompleteSessionRecovery, "close_waiting_session")
            )
            step = getattr(owner, name)

            async def dies_at_the_write(self, *args, **kwargs):
                if kwargs.get("check_only"):
                    return await step(self, *args, **kwargs)
                raise _WorkerDied

            with monkeypatch.context() as patched:
                patched.setattr(owner, name, dies_at_the_write)
                with pytest.raises(_WorkerDied):
                    await _close(app, session_id)
            assert (await app.session_store.load(session_id)).status is SessionStatus.INTERRUPTED
            if finished_by == "the service":
                await hosting.adapter.service_wait(reg, context=WORKER)
                wait = await hosting.waits.inspect(reg.correlation, context=WORKER)
                assert wait.handoff == "excluded"
                session = await app.session_store.load(session_id)
                assert session.status is SessionStatus.INTERRUPTED
            await _close(app, session_id)
            await closed()

    asyncio.run(scenario())


@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("recovered", [False, True])
def test_a_session_whose_process_died_in_its_turn(
    parked, recovered, tmp_path, request, monkeypatch
):
    async def scenario():
        async with _waiting("sqlite", tmp_path, request, monkeypatch) as (
            app,
            hosting,
            reg,
            time,
            session_id,
            closed,
        ):
            park = _ExternalExecutionToWait.park

            async def dies(self, *args, **kwargs):
                if parked:
                    await park(self, *args, **kwargs)
                raise _WorkerDied

            with monkeypatch.context() as patched:
                patched.setattr(_ExternalExecutionToWait, "park", dies)
                with pytest.raises(_WorkerDied):
                    await _park(hosting, reg, session_id)
            time.clock.advance(60 * 5)
            if recovered:
                await app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
                )
            await _close(app, session_id)
            await closed()

    asyncio.run(scenario())


def test_the_session_of_an_ended_task_is_closed(monkeypatch):
    async def scenario():
        async with _waiting("memory", None, None, monkeypatch) as (
            app,
            hosting,
            reg,
            _,
            _,
            _closed,
        ):
            await app.task_store.create_task(TaskCreate(task_id="job-1", type=_JOB))
            await _drain(app, _job(hosting, reg))
            session_id = _session_id("job-1")
            with pytest.raises(SessionStatusConflict, match="task that is not finished"):
                await _close(app, session_id)
            assert (await hosting.waits.inspect(reg.correlation, context=WORKER)).outcome is None
            await app.task_store.cancel_task("job-1")
            await _close(app, session_id)
            wait = await hosting.waits.inspect(reg.correlation, context=WORKER)
            assert (wait.outcome.kind, wait.handoff) == ("cancelled", "excluded")
            assert (await app.session_store.load(session_id)).status is SessionStatus.FAILED
            assert (await app.task_store.load_task("job-1")).status is TaskStatus.CANCELLED

    asyncio.run(scenario())


class _MayNotCancel(RegistrarPolicy):
    def authorize(self, context, *, scope, source, action):
        return action != "cancel" and super().authorize(
            context, scope=scope, source=source, action=action
        )


def test_a_wait_the_hosting_may_not_cancel_refuses_the_close(monkeypatch):
    async def scenario():
        async with _waiting("memory", None, None, monkeypatch) as (
            app,
            hosting,
            reg,
            _,
            session_id,
            closed,
        ):
            await _park(hosting, reg, session_id)
            with monkeypatch.context() as patched:
                patched.setattr(hosting.waits, "access_policy", _MayNotCancel())
                with pytest.raises(SessionStatusConflict, match="waits on an external event"):
                    await _close(app, session_id)
            wait = await hosting.waits.inspect(reg.correlation, context=WORKER)
            assert wait.outcome is None
            assert (await app.session_store.load(session_id)).status is SessionStatus.INTERRUPTED
            await _close(app, session_id)
            await closed()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_close_while_the_event_is_being_delivered_is_refused(
    backend, tmp_path, request, monkeypatch
):
    async def scenario():
        async with clocked(backend, tmp_path, request) as (clock, app, _, hosting, scope, provider):
            job, correlation, _, handler = await _park_task(app, hosting, scope)
            await _deliver_and_die_mid_admission(app, hosting, correlation, handler, monkeypatch)
            with pytest.raises(SessionStatusConflict, match="already being delivered"):
                await _close(app, _session_id(job))
            # Nothing changed, so the delivery still finishes.
            clock.advance(60)
            await _drain(app, handler, worker_id="worker-2")
            assert len(provider.requests) == 2
            assert (await app.task_store.load_task(job)).status is TaskStatus.COMPLETED

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_waiting_task_is_seen_or_the_close_is_refused(backend, tmp_path, request):
    """From processes that host no waits, with and without the store that has the task."""

    async def scenario():
        async with clocked(backend, tmp_path, request) as (_, app, _, hosting, scope, provider):

            def process(task_store):
                other = CayuApp(
                    session_store=app.session_store, task_store=task_store, enable_logging=False
                )
                other.register_provider(ScriptedModelProvider([]), default=True)
                other.register_agent(AgentSpec(name="root", model="model"))
                return other

            # One has no task store, one another application's, and one the worker's.
            blind, other = process(None), process(InMemoryTaskStore())
            seeing = process(app.task_store)
            job, correlation, _, handler = await _park_task(app, hosting, scope)
            session_id = _session_id(job)
            for unsure in (blind, other):
                with pytest.raises(SessionStatusConflict, match=f"task {job}.*cancel the task"):
                    await _close(unsure, session_id)
            with pytest.raises(SessionStatusConflict, match="task that is not finished"):
                await _close(seeing, session_id)
            # Neither touched the wait: its event still continues the task.
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert (wait.outcome, wait.handoff) == (None, "pending")
            if backend == "postgres":  # Its tasks run on the database's clock, not this one.
                await app.task_store.cancel_task(job)
                for unsure in (blind, other):
                    with pytest.raises(SessionStatusConflict, match="task store"):
                        await _close(unsure, session_id)
                await _close(seeing, session_id)
                wait = await hosting.waits.inspect(correlation, context=WORKER)
                assert (wait.outcome.kind, wait.handoff) == ("cancelled", "excluded")
                assert (await app.session_store.load(session_id)).status is SessionStatus.FAILED
            else:
                await hosting.deliver(_delivery(correlation), context=WORKER)
                await _drain(app, handler)
                assert len(provider.requests) == 2
                assert (await app.task_store.load_task(job)).status is TaskStatus.COMPLETED
            for closer in (blind, other, seeing):
                await closer.aclose()

    asyncio.run(scenario())


async def _below(store, session_id):
    """A finished child, an open session below it, and a finished child with nothing below."""

    parent = await store.load(session_id)
    identity = SessionIdentity(provider_name=parent.provider_name, model=parent.model)
    for name, above, ends in (
        (f"{session_id}-finished", session_id, True),
        (f"{session_id}-open", f"{session_id}-finished", False),
        (f"{session_id}-also-finished", session_id, True),
    ):
        await store.create(
            RunRequest(
                agent_name=parent.agent_name,
                session_id=name,
                parent_session_id=above,
                messages=[Message.text("user", "go on")],
            ),
            identity=identity,
        )
        for before, after in ends * (
            (SessionStatus.PENDING, SessionStatus.RUNNING),
            (SessionStatus.RUNNING, SessionStatus.COMPLETED),
        ):
            await store.transition_status(name, from_statuses={before}, to_status=after)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("closer", ["with the task store", "without a task store"])
@pytest.mark.parametrize("in_a_task", [False, True])
def test_what_is_below_finished_children_goes_with_the_wait(
    in_a_task, closer, backend, tmp_path, request
):
    """From a process that hosts no waits. A refused close changes neither."""

    async def scenario():
        async with clocked(backend, tmp_path, request) as (_, app, _, hosting, scope, _provider):
            if in_a_task:
                job, correlation, _, _handler = await _park_task(app, hosting, scope)
                session_id = _session_id(job)
            else:
                correlation, registration = await _reserve(hosting, scope)
                await hosting.register(registration, context=WORKER)
                session_id = _video()
                await _park(hosting, registration, session_id)
            store = app.session_store
            await _below(store, session_id)
            other = CayuApp(
                session_store=store,
                task_store=app.task_store if closer == "with the task store" else None,
                enable_logging=False,
            )
            other.register_provider(ScriptedModelProvider([]), default=True)
            other.register_agent(AgentSpec(name="root", model="model"))

            async def now():
                wait = await hosting.waits.inspect(correlation, context=WORKER)
                return (
                    wait.outcome and wait.outcome.kind,
                    (await store.load(session_id)).status,
                    (await store.load(f"{session_id}-open")).status,
                )

            untouched = (None, SessionStatus.INTERRUPTED, SessionStatus.PENDING)
            assert await now() == untouched
            if in_a_task:
                with pytest.raises(SessionStatusConflict, match="cancel"):
                    await _close(other, session_id)
                assert await now() == untouched
                await app.task_store.cancel_task(job)
                if closer == "without a task store":
                    with pytest.raises(SessionStatusConflict, match="task store"):
                        await _close(other, session_id)
                    assert await now() == untouched
                    await other.aclose()
                    return
            await _close(other, session_id)
            assert await now() == ("cancelled", SessionStatus.FAILED, SessionStatus.FAILED)
            record = (await store.load_checkpoint(session_id))["abandoned_session"]
            assert record["open_below"] == []
            finished = await store.load(f"{session_id}-finished")
            assert finished.status is SessionStatus.COMPLETED
            await other.aclose()

    asyncio.run(scenario())


_ANSWER = [
    ModelStreamEvent.text_delta("ok"),
    ModelStreamEvent.completed({"finish_reason": "stop"}),
]


class _Charge(Tool):
    """A tool with an effect outside, which the process died in."""

    def __init__(self):
        self.spec = ToolSpec(
            name="charge",
            description="Charge the customer.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            effect=ToolEffect.EXTERNAL,
        )
        super().__init__()
        self.calls = 0

    async def run(self, ctx, args):
        self.calls += 1
        raise _WorkerDied


@pytest.mark.parametrize("end", ["close", "abandon"])
@pytest.mark.parametrize("recovered", [False, True])
def test_a_turn_stopped_on_an_unknown_effect(end, recovered, tmp_path, request):
    async def scenario():
        charge = _Charge()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(name="charge", arguments={}, id="call-1"),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            ]
        )
        async with hosted("memory", tmp_path, request, provider=provider, tools=[charge]) as (
            clock,
            app,
            hosting,
            scope,
            _,
        ):
            _, reg = await _reserve(hosting, scope, deadline=clock() + timedelta(hours=1))
            await hosting.register(reg, context=WORKER)
            session_id = _video()
            with pytest.raises(_WorkerDied):
                await _park(hosting, reg, session_id)
            clock.advance(60 * 10)
            if recovered:
                await app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
                )
            if end == "close":
                await _close(app, session_id)
            else:
                await app.abandon_session(session_id)
            clock.advance(2 * 3600)
            await _work(app)
            session = await app.session_store.load(session_id)
            assert session.status is SessionStatus.FAILED
            assert charge.calls == 1 and len(provider.requests) == 1
            [failed] = await app.session_store.query_events(
                EventQuery(session_id=session_id, event_type=EventType.SESSION_FAILED)
            )
            [unknown] = failed.event.payload["tool_effect_outcome_unknown"]
            assert unknown["tool_name"] == "charge"
            wait = await hosting.waits.inspect(reg.correlation, context=WORKER)
            if end == "close":
                assert (wait.outcome.kind, wait.handoff) == ("cancelled", "excluded")
            else:
                # Nothing stopped it first: it starts nothing, and stays pending.
                assert (wait.outcome.kind, wait.handoff) == ("timeout", "pending")

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("outcome", ["timeout", "event"])
def test_a_session_closed_with_its_wait_open_is_never_reopened(
    backend, outcome, tmp_path, request, monkeypatch
):
    """As an earlier release, or a process that hosts no waits, closed it."""

    async def scenario():
        async with _waiting(backend, tmp_path, request, monkeypatch) as (
            app,
            hosting,
            reg,
            time,
            session_id,
            _closed,
        ):
            await _park(hosting, reg, session_id)

            async def nothing(*args, **kwargs):
                return None

            with monkeypatch.context() as patched:
                patched.setattr(app._session_abandonment._external_waits, "held", nothing)
                await _close(app, session_id)
            if outcome == "event":
                await hosting.deliver(_delivery(reg.correlation), context=WORKER)
            time.passes()
            for _ in range(2):
                await _work(app)
            with pytest.raises(ExternalWaitUnavailable, match="closed for good"):
                await hosting.adapter.service_wait(reg, context=WORKER)
            wait = await hosting.waits.inspect(reg.correlation, context=WORKER)
            assert (wait.outcome.kind, wait.handoff) == (outcome, "pending")
            session = await app.session_store.load(session_id)
            assert session.status is SessionStatus.FAILED
            if backend != "postgres":
                # Nothing can settle it, so its service isn't tried again and again.
                tasks = await _service_tasks(app, reg.correlation)
                assert not [t for t in tasks if t.status is TaskStatus.PENDING]

    asyncio.run(scenario())


@pytest.mark.parametrize("missing", ["environment", "provider", "profile"])
def test_a_lost_turn_is_closed_where_it_could_not_be_recovered(missing):
    async def scenario():
        clock = _Clock(datetime.now(UTC))
        sessions, tasks = (
            InMemorySessionStore(ownership_clock=clock),
            InMemoryTaskStore(clock=clock, ownership_clock=clock),
        )
        scope = ExternalWaitScope(application_scope=_video(), generation=1)
        apps, hostings = [], []
        for other in (None, missing):
            app = CayuApp(
                session_store=sessions, task_store=tasks, enable_logging=False, clock=clock
            )
            provider = ScriptedModelProvider([_ANSWER])
            provider.name = "another" if other == "provider" else "scripted"
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="root", model="model"))
            # Without an identity of its own, the same environment in another process is
            # a changed profile.
            if other != "environment":
                app.register_environment(Environment(spec=EnvironmentSpec(name="its-worker")))
            apps.append(app)
            hostings.append(
                app.host_external_waits(
                    access_policy=RegistrarPolicy(), context=WORKER, scopes={scope: ("renderer",)}
                )
            )
        session_id = _video()
        _, reg = await _reserve(hostings[0], scope, deadline=clock() + timedelta(hours=1))
        await hostings[0].register(reg, context=WORKER)

        async def dies(*args, **kwargs):
            raise _WorkerDied

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(_ExternalExecutionToWait, "park", dies)
            with pytest.raises(_WorkerDied):
                await hostings[0].run_to_wait(
                    RunRequest(
                        agent_name="root",
                        environment_name="its-worker",
                        session_id=session_id,
                        messages=[Message.text("user", "Submit the render.")],
                    ),
                    reg,
                    context=WORKER,
                )
        clock.advance(600)
        await _close(apps[1], session_id)
        clock.advance(2 * 3600)
        await _work(apps[1])
        assert (await sessions.load(session_id)).status is SessionStatus.FAILED
        for hosting, app in zip(hostings, apps, strict=True):
            await app.aclose()
            await hosting.aclose()

    asyncio.run(scenario())
