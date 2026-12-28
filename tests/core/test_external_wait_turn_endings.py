"""How a turn that didn't reach its external wait ends, whoever comes for it.

Both values of ``on_timeout`` go through one recovery: they differ only once the
deadline has passed.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import timedelta
from typing import NamedTuple

import pytest
from tests.core.test_external_wait_hosting import WORKER, _delivery, _reserve
from tests.core.test_external_wait_hosting import _park as _park_root
from tests.core.test_external_waits_in_tasks import _JOB, _drain, _job, _session_id, _WorkerDied
from tests.core.test_external_waits_in_tasks_edges import _die
from tests.core.test_external_waits_in_tasks_recovery import (
    _answer,
    _Lookup,
    _lookup_then_answers,
    hosted,
)
from tests.core.test_tool_completion import FinalTool

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.context import StructuredOutputSpec
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider, scripted_structured_output
from cayu.events import EventType
from cayu.external_wait_host import ExternalWaitHost
from cayu.providers import ModelStreamEvent
from cayu.runtime import ToolCompletionPolicy
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._external_wait_binding import load_prepared_continuation
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.session_external_waits import SessionExternalWaitAdapter
from cayu.sessions import ResumeRequest
from cayu.sessions._session_continuation import ContinuationConflict
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.external_waits import (
    EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE,
    ExternalWaitConflict,
    ExternalWaitUnavailable,
)
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tasks import (
    TaskCreate,
    TaskHandlerOutcome,
    TaskStatus,
    complete_managed_task,
    run_task_worker_until_idle,
)

_TASK = "job-1"
_SESSION = _session_id(_TASK)

#: How far the turn got. "later" is its second model call, after a tool round.
_TURNS = [
    "running",
    "stopped",
    "cancelled",
    "stopped later",
    "cancelled later",
    "answered",
    "failed",
    "failed later",
    "parked",
]


class _End(NamedTuple):
    session: str
    ticket: str
    outcome: str | None
    #: Model calls after somebody came.
    calls: int
    timeouts: int
    task: str | None


async def _recover(app, hosting, registration):
    """Bring the turn to its wait, by hand."""
    await hosting.adapter.recover_to_wait(registration, context=WORKER, inactive_for_seconds=0)


async def _host(app, hosting, registration):
    """A host that services the scope's waits, by hand instead of from its worker."""
    request = registration.correlation.request
    page = await ExternalWaitHost(hosting.adapter, context=WORKER).service_once(
        scope=request.scope, source=request.source
    )
    assert page.failures == ()


async def _retire(app, hosting, registration):
    await hosting.adapter.retire_execution(registration, operation_key="operator", context=WORKER)


async def _interrupt_it(app, hosting, registration):
    session_id = _session_id(registration.correlation.request.correlation_key)
    async for _ in app.interrupt_session(
        InterruptSessionRequest(session_id=session_id, reason="stop")
    ):
        pass


async def _timeouts(app, session_id):
    records = await app.session_store.query_events(
        EventQuery(session_id=session_id, event_type=EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE)
    )
    return [record.event for record in records]


async def _event(app, hosting, registration):
    await hosting.deliver(_delivery(registration.correlation), context=WORKER)
    await _host(app, hosting, registration)


async def _end(backend, tmp_path, request, *, turn, mode, late, comes, in_task) -> _End:
    later = turn.endswith("later")
    provider = (
        _lookup_then_answers() if later else ScriptedModelProvider([_answer() for _ in range(4)])
    )
    async with hosted(backend, tmp_path, request, provider=provider, tools=(_Lookup(),)) as (
        clock,
        app,
        hosting,
        scope,
        _,
    ):
        correlation, registration = await _reserve(
            hosting,
            scope,
            key=_TASK,
            # A turn that still runs is overtaken by a near one, within its task's lease.
            deadline=clock()
            + (timedelta(seconds=30) if late and turn == "running" else timedelta(days=1)),
        )
        registration = registration.model_copy(update={"on_timeout": mode})
        await hosting.register(registration, context=WORKER)
        reached, go_on, stream, seen = asyncio.Event(), asyncio.Event(), provider.stream, []

        async def model(model_request):
            seen.append(model_request)
            if turn == ("failed later" if len(seen) == 2 else "failed"):
                raise RuntimeError("the model is broken")
            if len(seen) == (2 if later else 1) and turn not in {"answered", "parked"}:
                reached.set()
                await go_on.wait()
            async for event in stream(model_request):
                yield event

        async def before_parking(*args, **kwargs):
            reached.set()
            await asyncio.Event().wait()

        async def ends(run):
            """Run the turn as far as it gets."""
            running = asyncio.ensure_future(run)
            if not turn.startswith("failed") and turn != "parked":
                await asyncio.wait_for(reached.wait(), 60)
                if turn.startswith("stopped"):
                    await _interrupt_it(app, hosting, registration)
                else:
                    running.cancel()
            await asyncio.gather(running, return_exceptions=True)

        handler = _job(hosting, registration)

        async def lost(owned_app, task, worker_id):
            await ends(handler(owned_app, task, worker_id))
            raise _WorkerDied

        async def handed_back(owned_app, task, worker_id):
            current = await owned_app.task_store.load_task(task.id)
            await complete_managed_task(owned_app.task_store, current, worker_id, {"back": True})
            return TaskHandlerOutcome.HANDLED

        async def worker():
            await run_task_worker_until_idle(
                app,
                app.task_store,
                handler,
                worker_id="worker-2",
                recovered_interrupted_task_handler=handed_back,
            )

        provider.stream = model
        live = None
        with pytest.MonkeyPatch.context() as patched:
            if turn == "answered":
                patched.setattr(_ExternalExecutionToWait, "park", before_parking)
            if in_task:
                await app.task_store.create_task(TaskCreate(task_id=_TASK, type=_JOB))
            if turn == "running":
                live = asyncio.create_task(
                    worker() if in_task else _park_root(hosting, registration, _SESSION)
                )
                await asyncio.wait_for(reached.wait(), 60)
            elif in_task:
                await _die(app, lost)
            else:
                await ends(_park_root(hosting, registration, _SESSION))
        if live is None:
            # Past every lease and inactivity interval.
            clock.advance(3600)
        if late:
            clock.advance(24 * 3600 if live is None else 31)
        calls = len(seen)
        if late:
            await hosting.waits.observe(correlation, context=WORKER)
        with suppress(ContinuationConflict, ExternalWaitConflict, ExternalWaitUnavailable):
            await comes(app, hosting, registration)
        go_on.set()
        if live is not None:
            await live
        for _ in range(3):
            clock.advance(3600)
            await worker()
        wait = await app.session_store._read_external_wait(
            correlation.request.scope, correlation.request.correlation_key
        )
        native = await load_prepared_continuation(app.session_store, wait.continuation)
        task = await app.task_store.load_task(_TASK) if in_task else None
        return _End(
            session=(await app.session_store.load(_SESSION)).status.value,
            ticket=native.ticket.state,
            outcome=None if wait.outcome is None else wait.outcome.kind,
            calls=len(seen) - calls,
            timeouts=len(await _timeouts(app, _SESSION)),
            task=None
            if task is None
            else (task.error or {}).get("error") or f"{task.status.value} {task.result}",
        )


#: How a task that was handed back ends here: its recovered-task handler completes it.
_HANDED_BACK = "completed {'back': True}"


def _expected(*, turn, mode, late, comes, in_task) -> _End:
    """The rules, in place of a table of every case."""
    failed = turn.startswith("failed")
    session = "failed" if failed else "interrupted"

    def task(ends):
        return None if not in_task else "failed None" if failed else ends

    if late and mode == "leave":
        # The deadline decides, wherever the turn stood and whoever comes.
        return _End(session, "RETIRED", "timeout", 0, 1, task("ExternalWaitTimedOut"))
    if late and comes is _retire:
        return _End(session, "RETIRED", "timeout", 0, 0, task(_HANDED_BACK))

    # From here on, both values of ``on_timeout`` do the same.
    outcome = "timeout" if late else "event" if comes is _event else None
    # A cancelled turn goes on after its tool round, but not without its task's claim.
    goes_on = turn == "cancelled later" and not in_task
    if turn in {"running", "answered", "parked"} or goes_on:
        if comes is _retire and turn in {"answered", "cancelled later"}:
            # Refused before the deadline, and nobody else brings the turn to its wait: a
            # worker stops the wait of a turn that was interrupted before it parked.
            if in_task:
                return _End(session, "RETIRED", "cancelled", 0, 0, _HANDED_BACK)
            return _End(session, "ARMING", None, 0, 0, None)
        if outcome is None:
            return _End(session, "WAITING", None, int(goes_on), 0, task("running None"))
        done = {"session_id": _SESSION, "agent_name": "root", "environment_name": None}
        calls = 1 + int(goes_on)
        return _End("completed", "CONSUMED", outcome, calls, 0, task(f"completed {done}"))
    if in_task and not failed:
        # The turn can't reach its wait: that is stopped, and the task handed back.
        return _End(session, "RETIRED", outcome or "cancelled", 0, 0, _HANDED_BACK)
    # At rest, and nothing claimed it: an operator decides about the wait.
    return _End(session, "ARMING", outcome, 0, 0, task(None))


_ARRIVALS = {
    "memory": [_recover, _host, _event, _retire],
    # Recovery is what the host does first.
    "sqlite": [_host, _event, _retire],
}


@pytest.mark.parametrize("late", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("in_task", [False, True], ids=["root", "task"])
@pytest.mark.parametrize("turn", _TURNS)
@pytest.mark.parametrize(
    ("backend", "comes"),
    [(backend, comes) for backend, arrivals in _ARRIVALS.items() for comes in arrivals],
)
def test_each_turn_ends_as_its_state_and_the_deadline_say(
    backend, comes, turn, in_task, late, tmp_path, request
):
    async def scenario():
        for mode in ("continue", "leave"):
            case = {"turn": turn, "mode": mode, "late": late, "comes": comes, "in_task": in_task}
            path = tmp_path / mode
            path.mkdir()
            assert (await _end(backend, path, request, **case), mode) == (_expected(**case), mode)

    asyncio.run(scenario())


@pytest.mark.parametrize("late", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("mode", ["continue", "leave"])
def test_a_person_who_stops_a_running_turn_decides_how_its_task_fails(
    mode, late, tmp_path, request
):
    """Its worker is alive, so its handler fails with the turn, whatever the deadline says."""

    async def scenario():
        async with hosted("memory", tmp_path, request) as (clock, app, hosting, scope, provider):
            correlation, registration = await _reserve(
                hosting, scope, key=_TASK, deadline=clock() + timedelta(seconds=30)
            )
            registration = registration.model_copy(update={"on_timeout": mode})
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(TaskCreate(task_id=_TASK, type=_JOB))
            answering = asyncio.Event()

            async def slow(model_request):
                answering.set()
                await asyncio.Event().wait()
                yield

            provider.stream = slow
            worker = asyncio.create_task(_drain(app, _job(hosting, registration)))
            await asyncio.wait_for(answering.wait(), 60)
            if late:
                clock.advance(31)
                await hosting.waits.observe(correlation, context=WORKER)
            await _interrupt_it(app, hosting, registration)
            await worker
            task = await app.task_store.load_task(_TASK)
            assert (task.status, task.error["error"]) == (
                TaskStatus.FAILED,
                "ExternalWaitUnavailable",
            )
            session = await app.session_store.load(_SESSION)
            assert session.status is SessionStatus.INTERRUPTED

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["continue", "leave"])
@pytest.mark.parametrize(
    ("comes", "late"),
    [(_event, False), (_host, True), (_retire, True)],
    ids=["event", "deadline", "retired"],
)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_nothing_reopens_a_closed_session(backend, comes, late, mode, tmp_path, request):
    async def scenario():
        async with hosted(backend, tmp_path, request) as (clock, app, hosting, scope, provider):
            correlation, registration = await _reserve(
                hosting, scope, key=_TASK, deadline=clock() + timedelta(days=1)
            )
            registration = registration.model_copy(update={"on_timeout": mode})
            await hosting.register(registration, context=WORKER)
            await _park_root(hosting, registration, _SESSION)
            await app.close_session(_SESSION, reason="No longer needed.")
            clock.advance(3600)
            if late:
                clock.advance(24 * 3600)
                await hosting.waits.observe(correlation, context=WORKER)
            # The close retired the wait already, so a retirement comes too late.
            with suppress(ExternalWaitConflict, ExternalWaitUnavailable):
                await comes(app, hosting, registration)
            session = await app.session_store.load(_SESSION)
            assert session.status is SessionStatus.FAILED
            assert len(provider.requests) == 1
            assert await _timeouts(app, _SESSION) == []

    asyncio.run(scenario())


def _script(answer):
    """One model turn that goes no further, or one that asks for another step."""
    if answer == "final_tool":
        return [
            ModelStreamEvent.tool_call(name="ask_customer", arguments={}, id="question"),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
    if answer.endswith("output_tool"):
        output = {"answer": "OK"} if answer == "output_tool" else {"wrong": 1}
        return list(scripted_structured_output(output, id="answer"))
    if answer == "paused":
        return [
            ModelStreamEvent.text_delta("Still looking."),
            ModelStreamEvent.completed({"finish_reason": "stop", "end_turn": False}),
        ]
    if answer in {"length", "content_filter"}:
        return [
            ModelStreamEvent.text_delta("Half an"),
            ModelStreamEvent.completed({"finish_reason": answer}),
        ]
    return [
        ModelStreamEvent.text_delta('{"answer":"OK"}' if answer == "native" else "{}"),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


@asynccontextmanager
async def _answering(answer, mode, tmp_path, request):
    """A root turn whose first model step ends as ``answer`` says."""
    provider = ScriptedModelProvider(
        [_script(answer), _script("native") if answer.endswith("native") else _answer()],
        supports_native_structured_output=answer.endswith("native"),
    )
    async with hosted("sqlite", tmp_path, request, provider=provider, tools=(FinalTool(),)) as (
        clock,
        app,
        hosting,
        scope,
        _,
    ):
        _correlation, registration = await _reserve(
            hosting, scope, key=_TASK, deadline=clock() + timedelta(days=1)
        )
        registration = registration.model_copy(update={"on_timeout": mode})
        await hosting.register(registration, context=WORKER)
        spec = StructuredOutputSpec(
            json_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
            strategy="native" if answer.endswith("native") else "tool",
            max_retries=0 if answer.startswith("only") else 2,
        )
        turn = RunRequest(
            agent_name="root",
            session_id=_SESSION,
            messages=[Message.text("user", "Answer.")],
            structured_output=spec if answer.endswith(("native", "output_tool")) else None,
            tool_completion=(
                ToolCompletionPolicy(tool_names=["ask_customer"])
                if answer == "final_tool"
                else None
            ),
        )

        async def state():
            wait = await app.session_store._read_external_wait(
                registration.correlation.request.scope,
                registration.correlation.request.correlation_key,
            )
            native = await load_prepared_continuation(app.session_store, wait.continuation)
            session = await app.session_store.load(_SESSION)
            return session.status, native.ticket.state

        yield app, hosting, registration, provider, clock, turn, state


@pytest.mark.parametrize("mode", ["continue", "leave"])
@pytest.mark.parametrize("ends", ["failed", "stopped"])
@pytest.mark.parametrize("answer", ["native", "output_tool", "final_tool"])
def test_a_complete_answer_reaches_its_wait_however_the_parking_ended(
    answer, ends, mode, tmp_path, request
):
    async def scenario():
        async with _answering(answer, mode, tmp_path, request) as (
            app,
            hosting,
            registration,
            provider,
            clock,
            turn,
            state,
        ):
            reached = asyncio.Event()

            async def park(*args, **kwargs):
                if ends == "failed":
                    raise ConnectionError("the store is away")
                reached.set()
                await asyncio.Event().wait()

            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(_ExternalExecutionToWait, "park", park)
                run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
                if ends == "stopped":
                    await asyncio.wait_for(reached.wait(), 60)
                    await _interrupt_it(app, hosting, registration)
                [error] = await asyncio.gather(run, return_exceptions=True)
            assert isinstance(error, BaseException)
            left = SessionStatus.FAILED if ends == "failed" else SessionStatus.INTERRUPTED
            assert await state() == (left, "ARMING")
            clock.advance(3600)
            await _recover(app, hosting, registration)
            assert await state() == (SessionStatus.INTERRUPTED, "WAITING")
            assert len(provider.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["continue", "leave"])
@pytest.mark.parametrize("ends", ["failed", "stopped"])
@pytest.mark.parametrize("answer", ["paused", "invalid native", "invalid output_tool"])
def test_a_turn_that_asked_for_another_step_is_not_run_again(answer, ends, mode, tmp_path, request):
    """It ended in that step, though the step before it published an answer of its own."""

    async def scenario():
        async with _answering(answer, mode, tmp_path, request) as (
            app,
            hosting,
            registration,
            provider,
            clock,
            turn,
            state,
        ):
            reached, stream, calls = asyncio.Event(), provider.stream, []

            async def model(model_request):
                calls.append(model_request)
                if len(calls) == 2:
                    if ends == "failed":
                        raise RuntimeError("the model is broken")
                    reached.set()
                    await asyncio.Event().wait()
                async for event in stream(model_request):
                    yield event

            provider.stream = model
            run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
            if ends == "stopped":
                await asyncio.wait_for(reached.wait(), 60)
                await _interrupt_it(app, hosting, registration)
            await asyncio.gather(run, return_exceptions=True)
            left = SessionStatus.FAILED if ends == "failed" else SessionStatus.INTERRUPTED
            assert (await state(), len(calls)) == ((left, "ARMING"), 2)
            clock.advance(3600)
            with pytest.raises(ExternalWaitUnavailable):
                await _recover(app, hosting, registration)
            await _event(app, hosting, registration)
            assert (await state(), len(calls)) == ((left, "ARMING"), 2)

    asyncio.run(scenario())


@pytest.mark.parametrize("ends", ["stopped", "cancelled"])
@pytest.mark.parametrize("answer", ["native", "invalid native"])
def test_an_answer_that_was_not_checked_yet_is_checked_before_a_persons_stop_decides(
    answer, ends, tmp_path, request, monkeypatch
):
    """A valid one is complete. For an invalid one recovery would call the model again."""

    async def scenario():
        async with _answering(answer, "continue", tmp_path, request) as (
            app,
            hosting,
            registration,
            provider,
            clock,
            turn,
            state,
        ):
            reached, emit = asyncio.Event(), RuntimeEventWriter.emit

            async def before_the_check(self, event, *args, **kwargs):
                if event.type is EventType.STRUCTURED_OUTPUT_VALIDATING:
                    reached.set()
                    await asyncio.Event().wait()
                return await emit(self, event, *args, **kwargs)

            with monkeypatch.context() as patched:
                patched.setattr(RuntimeEventWriter, "emit", before_the_check)
                run = asyncio.ensure_future(hosting.run_to_wait(turn, registration, context=WORKER))
                await asyncio.wait_for(reached.wait(), 60)
                if ends == "stopped":
                    await _interrupt_it(app, hosting, registration)
                else:
                    run.cancel()
                await asyncio.gather(run, return_exceptions=True)
            assert await state() == (SessionStatus.INTERRUPTED, "ARMING")
            clock.advance(3600)
            if ends == "stopped" and answer == "invalid native":
                with pytest.raises(ExternalWaitUnavailable, match="A person stopped"):
                    await _recover(app, hosting, registration)
                assert await state() == (SessionStatus.INTERRUPTED, "ARMING")
                assert len(provider.requests) == 1
            else:
                # It is complete, or nobody decided against it.
                await _recover(app, hosting, registration)
                assert await state() == (SessionStatus.INTERRUPTED, "WAITING")
                assert len(provider.requests) == (1 if answer == "native" else 2)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "answer", ["length", "content_filter", "only invalid native", "only invalid output_tool"]
)
def test_a_turn_that_failed_without_an_answer_is_left_alone(answer, tmp_path, request, monkeypatch):
    """Its last step is published, but nothing in it can be recovered."""

    async def scenario():
        async with _answering(answer, "continue", tmp_path, request) as (
            app,
            hosting,
            registration,
            provider,
            clock,
            turn,
            state,
        ):
            if answer == "content_filter":
                # The runtime ends such a turn normally, so only its parking can fail it.
                async def park(*args, **kwargs):
                    raise ConnectionError("the store is away")

                monkeypatch.setattr(_ExternalExecutionToWait, "park", park)
            with pytest.raises((RuntimeError, ConnectionError)):
                await hosting.run_to_wait(turn, registration, context=WORKER)
            assert await state() == (SessionStatus.FAILED, "ARMING")
            before = await app.session_store.load(_SESSION)
            written = len(await app.session_store.load_events(_SESSION))
            clock.advance(3600)
            with pytest.raises(ExternalWaitUnavailable, match="The turn"):
                await _recover(app, hosting, registration)
            for _ in range(2):
                await _host(app, hosting, registration)
            assert await app.session_store.load(_SESSION) == before
            assert len(await app.session_store.load_events(_SESSION)) == written
            assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_an_earlier_turns_answer_is_not_taken_for_this_ones(tmp_path, request):
    """The session keeps an earlier turn's last step until the next one has its own."""

    async def scenario():
        async with _answering("final_tool", "continue", tmp_path, request) as (
            app,
            hosting,
            registration,
            provider,
            clock,
            turn,
            state,
        ):
            async for _ in app.run(turn):
                pass
            reached = asyncio.Event()

            async def model(model_request):
                reached.set()
                await asyncio.Event().wait()
                yield

            provider.stream = model
            run = asyncio.ensure_future(
                hosting.adapter.resume_to_wait(
                    ResumeRequest(
                        session_id=_SESSION,
                        messages=[Message.text("user", "Next.")],
                        tool_completion=turn.tool_completion,
                    ),
                    registration,
                    context=WORKER,
                )
            )
            await asyncio.wait_for(reached.wait(), 60)
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            assert await state() == (SessionStatus.INTERRUPTED, "ARMING")
            clock.advance(3600)
            with pytest.raises(ExternalWaitUnavailable, match="before it had a result"):
                await _recover(app, hosting, registration)
            assert await state() == (SessionStatus.INTERRUPTED, "ARMING")

    asyncio.run(scenario())


@pytest.mark.parametrize("ends", ["stopped", "cancelled"])
def test_a_host_without_the_turns_agent_goes_on_with_its_other_waits(
    ends, tmp_path, request, monkeypatch
):
    """The turn ended during a tool round, so its agent says whether that completed it."""

    async def scenario():
        provider = _lookup_then_answers()
        async with hosted("sqlite", tmp_path, request, provider=provider, tools=(_Lookup(),)) as (
            _clock,
            app,
            hosting,
            scope,
            _,
        ):
            _correlation, registration = await _reserve(hosting, scope, key=_TASK)
            await hosting.register(registration, context=WORKER)
            reached = asyncio.Event()

            async def run_tool(self, ctx, args):
                reached.set()
                await asyncio.Event().wait()

            monkeypatch.setattr(_Lookup, "run", run_tool)
            run = asyncio.ensure_future(_park_root(hosting, registration, _SESSION))
            await asyncio.wait_for(reached.wait(), 60)
            if ends == "stopped":
                await _interrupt_it(app, hosting, registration)
            else:
                run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            await hosting.deliver(_delivery(registration.correlation), context=WORKER)

            deployed = CayuApp(
                session_store=app.session_store, task_store=app.task_store, enable_logging=False
            )
            deployed.register_provider(provider, default=True)
            deployed.register_agent(AgentSpec(name="another", model="model"))
            host = ExternalWaitHost(
                SessionExternalWaitAdapter(deployed, hosting.waits), context=WORKER
            )
            page = await host.service_once(scope=scope, source="renderer")
            assert page.pending == (_TASK,)
            session = await app.session_store.load(_SESSION)
            assert session.status is SessionStatus.INTERRUPTED
            assert len(provider.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("missing", ["tool", "environment", "provider"])
def test_a_host_that_lacks_what_a_stopped_turn_ran_with_leaves_it_alone(
    missing, tmp_path, request, monkeypatch
):
    """Nothing of the turn runs again, so nothing it ran with is needed to say so."""

    async def scenario():
        provider = _lookup_then_answers()
        async with hosted("sqlite", tmp_path, request, provider=provider, tools=(_Lookup(),)) as (
            _clock,
            app,
            hosting,
            scope,
            _,
        ):
            app.register_environment(Environment(EnvironmentSpec(name="studio")))
            _correlation, registration = await _reserve(hosting, scope, key=_TASK)
            await hosting.register(registration, context=WORKER)
            reached = asyncio.Event()

            async def model(model_request):
                reached.set()
                await asyncio.Event().wait()
                yield

            monkeypatch.setattr(provider, "stream", model)
            run = asyncio.ensure_future(
                hosting.run_to_wait(
                    RunRequest(
                        agent_name="root",
                        session_id=_SESSION,
                        environment_name="studio",
                        messages=[Message.text("user", "Submit the render.")],
                    ),
                    registration,
                    context=WORKER,
                )
            )
            await asyncio.wait_for(reached.wait(), 60)
            await _interrupt_it(app, hosting, registration)
            await asyncio.gather(run, return_exceptions=True)
            await hosting.deliver(_delivery(registration.correlation), context=WORKER)

            deployed = CayuApp(
                session_store=app.session_store, task_store=app.task_store, enable_logging=False
            )
            other = ScriptedModelProvider([])
            other.name = "another" if missing == "provider" else provider.name
            deployed.register_provider(other, default=True)
            if missing != "environment":
                deployed.register_environment(Environment(EnvironmentSpec(name="studio")))
            deployed.register_agent(
                AgentSpec(name="root", model="model"),
                tools=[] if missing == "tool" else [_Lookup()],
            )
            before = await app.session_store.load(_SESSION)
            assert before.status is SessionStatus.INTERRUPTED
            host = ExternalWaitHost(
                SessionExternalWaitAdapter(deployed, hosting.waits), context=WORKER
            )
            for _ in range(2):
                page = await host.service_once(scope=scope, source="renderer")
                assert (page.pending, page.failures) == ((_TASK,), ())
            assert await app.session_store.load(_SESSION) == before

    asyncio.run(scenario())


def test_an_answer_waits_for_a_process_that_has_its_final_tool(tmp_path, request, monkeypatch):
    async def scenario():
        async with _answering("final_tool", "continue", tmp_path, request) as (
            app,
            hosting,
            registration,
            provider,
            clock,
            turn,
            state,
        ):

            async def park(*args, **kwargs):
                raise ConnectionError("the store is away")

            with monkeypatch.context() as patched:
                patched.setattr(_ExternalExecutionToWait, "park", park)
                with pytest.raises((ConnectionError, ExternalWaitUnavailable)):
                    await hosting.run_to_wait(turn, registration, context=WORKER)
            clock.advance(3600)
            deployed = CayuApp(
                session_store=app.session_store,
                task_store=app.task_store,
                enable_logging=False,
                clock=clock,
            )
            deployed.register_provider(provider, default=True)
            deployed.register_agent(AgentSpec(name="root", model="model"))
            adapter = SessionExternalWaitAdapter(deployed, hosting.waits)
            with pytest.raises(ExecutionProfileMismatchError):
                await adapter.recover_to_wait(registration, context=WORKER, inactive_for_seconds=0)
            assert await state() == (SessionStatus.FAILED, "ARMING")
            await _recover(app, hosting, registration)
            assert await state() == (SessionStatus.INTERRUPTED, "WAITING")
            assert len(provider.requests) == 1

    asyncio.run(scenario())
