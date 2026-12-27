"""A stop that lands while a run publishes its failure: the first durable outcome wins."""

from __future__ import annotations

import asyncio
import contextvars
from uuid import uuid4

import pytest
from tests.core.interruption_cascade_support import checkpoint_after_the_cascade
from tests.core.test_approval_pause_stop import (
    _approve,
    _break_the_first_publication,
    _comparable,
    _fail_the_stop_check,
    _StableApprovalPolicy,
)
from tests.core.test_external_wait_hosting import WORKER, _reserve, hosted_app
from tests.core.test_external_waits_in_tasks import _drain, _job, _session_id
from tests.core.test_foreground_subagent_recovery import _identity as _foreground_identity
from tests.core.test_foreground_subagent_recovery import _Provider as _ForegroundProvider
from tests.core.test_sleep_until import _collect, _StableScriptedProvider
from tests.runtime.runtime_tool_support import SideEffectTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.factory import EnvironmentFactory, EnvironmentFactoryResult
from cayu.events import Event
from cayu.messages import TextPart
from cayu.observability.hooks import RuntimeHook, RuntimeHookContext
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime import _session_control, _session_engine, _session_outcome_publication
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._session_finalization import SessionFinalization
from cayu.runtime._session_outcome_publication import SessionOutcomePublication
from cayu.runtime._terminal_finalization_lifetime import InterruptionFinalization
from cayu.runtime._tool_invocation.admission import ToolInvocationAdmission
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.orphaned_sessions import DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS
from cayu.sessions import _pending_tool_round_reader
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.tasks.dispatch import DispatchRequest
from cayu.tasks.records import TaskStatus
from cayu.tools.subagents import SubagentSpec, SubagentTool

# Where a stop lands inside the failure's publication, and which call it lands beside.
_POINTS = {
    "first_await": (_session_outcome_publication, "inspect_provider_operation", "before"),
    "before_task_start": (SessionOutcomePublication, "start_linked_task_if_needed", "before"),
    "after_task_start": (SessionOutcomePublication, "start_linked_task_if_needed", "after"),
    "before_claim": (SessionOutcomePublication, "claim_invocation_terminal_decision", "before"),
    "after_claim": (SessionOutcomePublication, "claim_invocation_terminal_decision", "after"),
    "after_task_failed": (SessionFinalization, "fail_task", "after"),
    "before_transition": (SessionFinalization, "publish_interaction_transition", "before"),
    "after_transition": (SessionFinalization, "publish_interaction_transition", "after"),
}
# The task's own failure is only reached once the session store holds the claim.
_AFTER_THE_FAILURE_IS_DURABLE = {"after_claim", "after_task_failed", "after_transition"}


class _TerminalHook(RuntimeHook):
    def __init__(self) -> None:
        self.seen: list[str] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:failure-stop:hook", behavior_version="1", implementation_version="1"
        )

    async def after_session_interrupted(self, context: RuntimeHookContext) -> None:
        self.seen.append(str(context.terminal_event.payload["interruption_type"]))

    async def after_session_failed(self, context: RuntimeHookContext) -> None:
        self.seen.append("failed")


def _break_or_answer(request: ModelRequest):
    word = getattr(request.messages[-1].content[0], "text", "")
    if word == "break":
        raise RuntimeError("The provider broke.")
    if word == "use a tool":
        return [
            ModelStreamEvent.tool_call(id="call_1", name="side_effect", arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
    return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]


def _build(sessions, tasks, hook: _TerminalHook) -> CayuApp:
    app = CayuApp(
        session_store=sessions, task_store=tasks, enable_logging=False, runtime_hooks=[hook]
    )
    app.register_provider(_StableScriptedProvider(response_factory=_break_or_answer), default=True)
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model"),
        tools=[SideEffectTool()],
        tool_policy=_StableApprovalPolicy(),
    )
    return app


_IN_THE_STOP = contextvars.ContextVar("in_the_stop", default=False)


class _Stop:
    """One stop, started where the test asks and seen as far as the test asks."""

    def __init__(self, patch, app: CayuApp, session_id: str, timing: str) -> None:
        self.landed: list[asyncio.Task] = []
        self._start = lambda: _collect(
            app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="enough"))
        )
        # The stop's caller is not the run, so it must not inherit the run's fence.
        self._caller = contextvars.copy_context()
        self._caller.run(_IN_THE_STOP.set, True)
        self.committed = asyncio.Event()
        self.run_ended = asyncio.Event()
        cancel_active_runs = app._session_control.cancel_active_runs
        prepare_dispatch = InterruptionFinalization.prepare_dispatch

        def note_cancelled(stopped_id: str) -> bool:
            signalled = cancel_active_runs(stopped_id)
            self.committed.set()
            return signalled

        async def commit_without_cancelling(finalization, **options):
            # The session has moved on; the run is not cancelled until it has ended.
            self.committed.set()
            await self.run_ended.wait()
            return await prepare_dispatch(finalization, **options)

        if timing == "cancels":
            patch.setattr(app._session_control, "cancel_active_runs", note_cancelled)
        else:
            patch.setattr(InterruptionFinalization, "prepare_dispatch", commit_without_cancelling)

    async def land(self) -> None:
        if self.landed:
            return
        self.landed.append(asyncio.create_task(self._start(), context=self._caller.copy()))
        reached = asyncio.create_task(self.committed.wait())
        try:
            # A refused stop ends without reaching the run.
            await asyncio.wait({reached, self.landed[0]}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            reached.cancel()
        await asyncio.sleep(0)


class _Crash:
    """The run's process dies where a stop would land: that call never returns."""

    def __init__(self) -> None:
        self.landed: list[asyncio.Task] = []
        self.run_ended = asyncio.Event()

    async def land(self) -> None:
        self.run_ended.set()
        await asyncio.Event().wait()


def _land_at(patch, stop: _Stop | _Crash, where: str) -> None:
    failing: list[str] = []
    fail = SessionOutcomePublication.fail
    emit = RuntimeEventWriter.emit

    async def note_failing(self, *args, **options):
        failing.append(where)
        async for event in fail(self, *args, **options):
            yield event

    patch.setattr(SessionOutcomePublication, "fail", note_failing)
    if where == "ordinary_after_model_error":

        async def emit_then_stop(self, event, *args, **options):
            emitted = await emit(self, event, *args, **options)
            if event.type is EventType.MODEL_ERROR:
                await stop.land()
            return emitted

        patch.setattr(RuntimeEventWriter, "emit", emit_then_stop)
        return
    ordinary = where.startswith("ordinary_")
    owner, name, when = _POINTS[where.removeprefix("ordinary_")]
    call = getattr(owner, name)

    async def call_with_a_stop(*args, **options):
        due = ordinary or bool(failing)
        if due and when == "before":
            await stop.land()
        result = await call(*args, **options)
        if due and when == "after":
            await stop.land()
        return result

    patch.setattr(owner, name, call_with_a_stop)


def _from_the_outcome(ran: list[Event]) -> list[str]:
    """What a run yielded of its end. A stop can cut off the event being yielded before it."""

    first = {
        EventType.TOOL_CALL_FAILED,
        EventType.INTERACTION_INTERRUPTED,
        EventType.INTERACTION_FAILED,
        EventType.TASK_FAILED,
    }
    types = [event.type for event in ran]
    return types[next((n for n, name in enumerate(types) if name in first), len(types)) :]


async def _read(stream, stop: _Stop | _Crash, close_at, wait_at) -> list[Event]:
    """Read a run. At the given event, close it or wait there for the stop to end."""

    seen: list[Event] = []

    async def read() -> None:
        async for event in stream:
            seen.append(event)
            if event.type is wait_at:
                stop.run_ended.set()
                await asyncio.wait(stop.landed)
            if event.type is close_at:
                return

    if close_at is None:
        await read()
    else:
        # A server closes the stream from another task than the one that read it.
        await asyncio.create_task(read())
        await asyncio.create_task(stream.aclose())
    return seen


async def _fail_a_run(
    stores,
    monkeypatch,
    *,
    task: str | None,
    start: str = "run",
    where: str | None = None,
    timing: str = "cancels",
    fault=None,
    close_at: EventType | None = None,
    wait_at: EventType | None = None,
    resume_from: str | None = "same_app",
    breaks_on: str = "break",
    stopped_by: str | None = "same_app",
    then=None,
) -> dict:
    """Break a run, stop it at ``where``, and say what a caller can see of the end.

    ``task`` is the linked task: started before the run breaks, or ``late`` when the
    run breaks first. An ``ordinary_`` stop lands at the same place in a healthy
    run, or right after the provider broke. Left out: generated ids, times,
    durations and event positions, and checkpoint values (their keys are compared).

    ``stopped_by`` is ``another_app`` on the same stores, ``crash`` for a process that
    dies there instead, or None. ``then`` runs on the app that resumes, before that.
    """

    sessions, tasks = stores
    session_id = f"s_{uuid4().hex}"
    hook = _TerminalHook()
    app = _build(sessions, tasks, hook)
    other = None if resume_from in {None, "same_app"} else _build(sessions, tasks, hook)
    stopper = _build(sessions, tasks, hook) if stopped_by == "another_app" else app
    reading = None
    task_id = None

    def run(word: str):
        messages = [Message.text("user", word)]
        request = RunRequest(
            agent_name="worker", session_id=session_id, task_id=task_id, messages=messages
        )
        return app.run(request)

    def resume(on: CayuApp, word: str):
        messages = [Message.text("user", word)]
        return on.resume(ResumeRequest(session_id=session_id, messages=messages))

    def continue_the_session(word: str):
        if task is None:
            return resume(app, word)
        # The resume that starts a linked task is a dispatched one.
        messages = [Message.text("user", word)]
        request = DispatchRequest(session_id=session_id, task_id=task_id, messages=messages)
        return app.dispatch_inline(request)

    require_support = _session_engine._require_native_structured_output_support
    preflights = [start] if start == "resume" else []

    def refuse(*args, **options) -> None:
        # A resume makes the same check before it is admitted.
        if preflights:
            preflights.clear()
            return require_support(*args, **options)
        raise RuntimeError("The run broke before its task started.")

    try:
        if start == "resume":
            messages = [Message.text("user", "hello")]
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
            )
        if task is not None:
            existing = session_id if start == "resume" else None
            task_id = (await app.create_task(TaskCreate(type="job", session_id=existing))).id
        earlier = len(await sessions.query_events(EventQuery(session_id=session_id, limit=500)))
        hook.seen.clear()
        ordinary = where is not None and where.startswith("ordinary_")
        with monkeypatch.context() as patch:
            patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
            crashes = stopped_by == "crash"
            stop = _Crash() if crashes else _Stop(patch, stopper, session_id, timing)
            if task == "late" and not ordinary:
                patch.setattr(_session_engine, "_require_native_structured_output_support", refuse)
            if fault is not None:
                fault(patch, app, stop)
            if where is not None:
                _land_at(patch, stop, where)
            word = "hello" if task == "late" else breaks_on
            stream = run(word) if start == "run" else continue_the_session(word)
            reading = asyncio.create_task(_read(stream, stop, close_at, wait_at))
            if crashes:
                died = asyncio.create_task(stop.run_ended.wait())
                await asyncio.wait({reading, died}, return_when=asyncio.FIRST_COMPLETED)
                died.cancel()
                assert not reading.done(), "The run ended before the point it was to die at."
                ran = []
            else:
                [ran] = await asyncio.gather(reading, return_exceptions=True)
            stop.run_ended.set()
            stopped = await asyncio.gather(*stop.landed, return_exceptions=True)
        stops = stopped_by in {"same_app", "another_app"}
        assert len(stopped) == (stops and (where is not None or fault is not None))
        if then is not None:
            await then(other or app, session_id)
        session = await sessions.load(session_id)
        checkpoint = await checkpoint_after_the_cascade(sessions, session_id)
        records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
        events = [record.event for record in records][earlier:]
        pending = await sessions.query_pending_actions(PendingActionQuery(session_id=session_id))
        settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
        linked = None if task_id is None else await tasks.load_task(task_id)
        seen = {
            "status": session.status,
            "run": _from_the_outcome(ran) if isinstance(ran, list) else repr(ran),
            "stop": [
                [event.type for event in end] if isinstance(end, list) else type(end)
                for end in stopped
            ],
            "events": [event.type for event in events],
            "payloads": [_comparable(event.payload) for event in events],
            "hooks": list(hook.seen),
            "checkpoint": sorted(checkpoint),
            "decision_owed": invocation_terminal_decision_from_checkpoint(checkpoint) is not None,
            "settled_outcome": None if settled is None else settled.outcome.value,
            # While this holds, a child's result is not delivered to the session.
            "still_publishing": app._session_control.is_emitting_interrupted(session_id),
            "pending_actions": [str(action.kind) for action in pending.actions],
            "task": None if linked is None else (linked.status, _comparable(linked.error)),
        }
        if resume_from is not None:
            again = resume(other or app, "go on")
            [outcome] = await asyncio.gather(_collect(again), return_exceptions=True)
            seen["resumed"] = outcome[-1].type if isinstance(outcome, list) else repr(outcome)
        return seen
    finally:
        if reading is not None:
            # Only a crashed run is still being read here.
            reading.cancel()
            await asyncio.gather(reading, return_exceptions=True)
        for used in {id(built): built for built in (app, stopper, other) if built}.values():
            await used.aclose()


def _memory():
    return InMemorySessionStore(), InMemoryTaskStore()


@pytest.fixture(scope="module")
def sqlite_paths(tmp_path_factory):
    # Sessions and tasks in separate databases: no write covers both.
    folder = tmp_path_factory.mktemp("failure_publication_stop")
    asyncio.run(SQLiteSessionStore(folder / "sessions.db").load("s_none"))
    asyncio.run(SQLiteTaskStore(folder / "tasks.db").load_task("t_none"))
    return folder / "sessions.db", folder / "tasks.db"


@pytest.fixture(scope="module")
def postgres_schema(postgres_dsn):
    asyncio.run(PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE).load("s_none"))
    return postgres_dsn


@pytest.fixture
def stores(backend, request):
    if backend == "memory":
        return _memory()
    session_path, task_path = request.getfixturevalue("sqlite_paths")
    if backend == "sqlite":
        return SQLiteSessionStore(session_path), SQLiteTaskStore(task_path)
    dsn = request.getfixturevalue("postgres_schema")
    return PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE), SQLiteTaskStore(task_path)


@pytest.fixture(scope="module")
def endings() -> dict:
    return {}


@pytest.fixture
def ending_of(endings, monkeypatch):
    """An uncontested failure, or an ordinary stop: made once, in memory."""

    def make(**options) -> dict:
        key = tuple(sorted(options.items()))
        if key not in endings:
            endings[key] = asyncio.run(_fail_a_run(_memory(), monkeypatch, **options))
        return endings[key]

    return make


def _ordinary_stop(task: str | None, where: str, timing: str) -> str:
    if task != "late":
        return "ordinary_after_model_error"
    # A stop that has not cancelled the run yet lets it start its task first.
    started = where in {"after_task_start", "before_claim"} or timing == "commits"
    return f"ordinary_{'after' if started else 'before'}_task_start"


_PLACES = {
    None: ("first_await", "before_transition", "after_transition"),
    "started": ("first_await", "before_claim", "after_claim", "after_task_failed"),
    "late": (
        "first_await",
        "before_task_start",
        "after_task_start",
        "before_claim",
        "after_claim",
        "after_task_failed",
        "before_transition",
    ),
}


@pytest.mark.parametrize(
    ("backend", "start", "task", "where", "timing"),
    [
        *(
            ("memory", "run", task, where, timing)
            for task, places in _PLACES.items()
            for where in places
            for timing in ("cancels", "commits")
        ),
        ("memory", "resume", None, "before_transition", "cancels"),
        ("memory", "resume", "started", "before_claim", "commits"),
        ("memory", "resume", "late", "after_task_start", "cancels"),
        *(
            (backend, "run", task, where, timing)
            for backend, task, where in (
                ("sqlite", None, "before_transition"),
                ("sqlite", "started", "before_claim"),
                # The session and task databases are separate: no write covers both.
                ("sqlite", "late", "after_task_start"),
                ("sqlite", "late", "after_task_failed"),
                ("postgres", None, "before_transition"),
                ("postgres", "started", "before_claim"),
                ("postgres", "late", "after_claim"),
            )
            for timing in ("cancels", "commits")
        ),
        ("sqlite", "resume", "late", "before_claim", "commits"),
    ],
)
def test_the_first_durable_outcome_of_a_failing_run_is_the_only_one(
    start, task, where, timing, stores, backend, monkeypatch, ending_of
) -> None:
    """``commits`` is a stop that moved the session and has not cancelled the run."""

    failed_first = where in _AFTER_THE_FAILURE_IS_DURABLE or (
        task is not None and where == "before_transition"
    )
    ordinary = ending_of(
        task=task,
        start=start,
        where=None if failed_first else _ordinary_stop(task, where, timing),
    )
    raced = asyncio.run(
        _fail_a_run(
            stores,
            monkeypatch,
            task=task,
            start=start,
            where=where,
            timing=timing,
            resume_from="same_app" if backend == "memory" else "another_app",
        )
    )
    [stopped] = raced.pop("stop")
    assert raced == {name: seen for name, seen in ordinary.items() if name != "stop"}
    if failed_first:
        assert raced["status"] is SessionStatus.FAILED and raced["hooks"] == ["failed"]
        # Refused at once, as a stop of a failed session is, or of a claimed failure.
        assert isinstance(stopped, type) and not issubclass(stopped, TimeoutError)
        assert issubclass(stopped, ValueError if where == "after_transition" else RuntimeError)
        assert task is None or raced["task"][0] is TaskStatus.FAILED
    else:
        assert raced["status"] is SessionStatus.INTERRUPTED
        assert raced["hooks"] == ["operator_requested"]
        assert stopped == [EventType.SESSION_INTERRUPTED]
        assert raced["resumed"] == EventType.SESSION_COMPLETED
        assert task is None or raced["task"][0] in {TaskStatus.PENDING, TaskStatus.RUNNING}
    assert not raced["decision_owed"] and not raced["still_publishing"]
    assert not {"pending_session_interrupt", "pending_interruption_cascade"} & {
        *raced["checkpoint"]
    }
    terminal = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
    assert len([event for event in raced["events"] if event in terminal]) == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_linked_task_fails_the_same_way_whether_or_not_the_run_had_started_it(
    stores, backend, monkeypatch
) -> None:
    late = asyncio.run(_fail_a_run(stores, monkeypatch, task="late"))
    started = asyncio.run(_fail_a_run(stores, monkeypatch, task="started"))
    assert late["events"] == [
        EventType.INTERACTION_STARTED,
        EventType.SESSION_STARTED,
        EventType.TASK_STARTED,
        EventType.TASK_FAILED,
        EventType.TURN_COMPLETED,
        EventType.INTERACTION_FAILED,
        EventType.SESSION_FAILED,
        EventType.HOOK_STARTED,
        EventType.HOOK_COMPLETED,
    ]
    published = late["events"].index(EventType.TASK_FAILED)
    assert started["events"][-len(late["events"][published:]) :] == late["events"][published:]
    assert (
        late["checkpoint"]
        == started["checkpoint"]
        == [
            "active_invocation_execution_profile",
            "checkpoint_schema_version",
            "invocation_configuration",
            "invocation_lifecycle_receipt",
            "settled_invocation_terminal_decision",
        ]
    )
    assert late["settled_outcome"] == started["settled_outcome"] == "failed"
    # A resume replays the stored failure.
    assert late["resumed"] == started["resumed"] == EventType.SESSION_FAILED


@pytest.mark.parametrize("task", [None, "started", "late"])
def test_a_failing_run_yields_its_end_in_the_order_the_store_holds_it(task, monkeypatch) -> None:
    failed = asyncio.run(_fail_a_run(_memory(), monkeypatch, task=task))
    stored = failed["events"]
    assert {EventType.INTERACTION_FAILED, EventType.TURN_COMPLETED} < {*failed["run"]}
    assert failed["run"] == stored[stored.index(failed["run"][0]) :]


@pytest.mark.parametrize("close_at", [EventType.TURN_COMPLETED, EventType.INTERACTION_FAILED])
@pytest.mark.parametrize("task", ["started", "late"])
def test_a_consumer_that_closes_inside_a_linked_failure_leaves_it_whole(
    task, close_at, monkeypatch, ending_of
) -> None:
    whole = ending_of(task=task)
    closed = asyncio.run(_fail_a_run(_memory(), monkeypatch, task=task, close_at=close_at))
    yielded = whole["run"][: whole["run"].index(close_at) + 1]
    assert closed == {**whole, "run": yielded}


class _ReadyEnvironment(EnvironmentFactory):
    """A run that has a factory starts its task before it recovers a round."""

    async def create(self, request):
        return EnvironmentFactoryResult(
            environment=Environment(EnvironmentSpec(name=request.environment_name))
        )


def _interaction_ends(events: list[EventType]) -> list[EventType]:
    ends = {EventType.INTERACTION_PAUSED, EventType.INTERACTION_INTERRUPTED}
    return [event for event in events if event in ends]


async def _fail_while_a_round_is_open(
    stores,
    monkeypatch,
    *,
    task: str = "late",
    where: str | None = None,
    timing: str = "cancels",
) -> dict:
    """Break a dispatched run whose session still has a tool round to recover.

    The run's one failed store read is the first of that recovery, while the message it
    brings waits behind the round. The run has not started a ``late`` task by then. A
    second dispatch, with a task of its own, then goes on.
    """

    sessions, tasks = stores
    session_id = f"s_{uuid4().hex}"
    faults: list[str] = []
    asked: list[list[str]] = []
    tool = SideEffectTool()

    def respond(request: ModelRequest):
        parts = [part for message in request.messages for part in message.content]
        asked.append([part.text for part in parts if isinstance(part, TextPart)])
        return _break_or_answer(request)

    app = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
    app.register_provider(_StableScriptedProvider(response_factory=respond), default=True)
    app.register_agent(AgentSpec(name="worker", model="scripted-model"), tools=[tool])
    if task == "started":
        environment = EnvironmentSpec(name="made")
        app.register_environment_factory(environment, _ReadyEnvironment(), default=True)
    append_events = sessions.append_events
    load_round = _pending_tool_round_reader.load_pending_tool_round
    recover = PendingToolRoundRecovery.recover_pending_tool_round

    async def lose_the_result(session: str, events: list[Event]) -> None:
        if not faults and any(event.type is EventType.TOOL_CALL_COMPLETED for event in events):
            faults.append("result")
            raise RuntimeError("The tool's event was not stored.")
        await append_events(session, events)

    async def recover_after_a_fault(self, **options):
        with monkeypatch.context() as patch:

            async def fail_once(*args, **read_options):
                if faults == ["result"]:
                    faults.append("read")
                    raise RuntimeError("The round was not read.")
                return await load_round(*args, **read_options)

            patch.setattr(_pending_tool_round_reader, "load_pending_tool_round", fail_once)
            async for event in recover(self, **options):
                yield event

    async def dispatch(word: str) -> tuple[str, list[Event] | BaseException]:
        task = await app.create_task(TaskCreate(type="job", session_id=session_id))
        messages = [Message.text("user", word)]
        request = DispatchRequest(session_id=session_id, task_id=task.id, messages=messages)
        [ran] = await asyncio.gather(_collect(app.dispatch_inline(request)), return_exceptions=True)
        return task.id, ran

    async def stored() -> list[Event]:
        records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
        return [record.event for record in records]

    try:
        with monkeypatch.context() as patch:
            patch.setattr(sessions, "append_events", lose_the_result)
            messages = [Message.text("user", "use a tool")]
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
            )
        assert faults == ["result"]
        assert "pending_tool_round" in await sessions.load_checkpoint(session_id)
        earlier = len(await stored())
        with monkeypatch.context() as patch:
            patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
            patch.setattr(
                PendingToolRoundRecovery, "recover_pending_tool_round", recover_after_a_fault
            )
            stop = _Stop(patch, app, session_id, timing)
            if where is not None:
                _land_at(patch, stop, where)
            task_id, ran = await dispatch("wait for the round")
            stop.run_ended.set()
            stopped = await asyncio.gather(*stop.landed, return_exceptions=True)
        assert faults == ["result", "read"] and len(stopped) == (where is not None)
        checkpoint = await checkpoint_after_the_cascade(sessions, session_id)
        asked.clear()
        seen = {
            "status": (await sessions.load(session_id)).status,
            "run": _from_the_outcome(ran) if isinstance(ran, list) else repr(ran),
            "stop": [
                [event.type for event in end] if isinstance(end, list) else repr(end)
                for end in stopped
            ],
            "events": [
                event.type
                for event in (await stored())[earlier:]
                if not event.type.startswith("environment.")
            ],
            "round_is_open": "pending_tool_round" in checkpoint,
            "decided": invocation_terminal_decision_from_checkpoint(checkpoint) is not None
            or settled_invocation_terminal_decision_from_checkpoint(checkpoint) is not None,
            "task": (await tasks.load_task(task_id)).status,
        }
        _, again = await dispatch("go on")
        seen["next"] = again[-1].type if isinstance(again, list) else repr(again)
        return {**seen, "asked": asked, "tool_calls": len(tool.calls)}
    finally:
        await app.aclose()


# The message that waited behind the round is delivered once the round is closed.
_THE_ROUND_IS_RECOVERED = {
    "round_is_open": True,
    "decided": False,
    "next": EventType.SESSION_COMPLETED,
    "asked": [["use a tool", "wait for the round", "go on"]],
    "tool_calls": 1,
}
# A stop that wins closes the round itself, so nothing is left to recover.
_THE_STOP_CLOSES_THE_ROUND = {**_THE_ROUND_IS_RECOVERED, "round_is_open": False, "decided": True}


@pytest.mark.parametrize("task", ["late", "started"])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_linked_failure_leaves_an_open_tool_round_and_its_message_recoverable(
    stores, backend, task, monkeypatch
) -> None:
    failed = asyncio.run(_fail_while_a_round_is_open(stores, monkeypatch, task=task))
    ending = [
        EventType.INTERACTION_PAUSED,
        EventType.TASK_FAILED,
        EventType.TURN_COMPLETED,
        EventType.SESSION_FAILED,
    ]
    started = [EventType.INTERACTION_RESUMED, EventType.SESSION_RESUMED]
    started.insert(0 if task == "started" else 2, EventType.TASK_STARTED)
    assert failed == {
        "status": SessionStatus.FAILED,
        "run": ending[1:],
        "stop": [],
        "events": [*started, *ending],
        "task": TaskStatus.FAILED,
        **_THE_ROUND_IS_RECOVERED,
    }


@pytest.mark.parametrize("timing", ["cancels", "commits"])
@pytest.mark.parametrize(
    ("task", "where"),
    [
        ("late", "before_task_start"),
        *(
            (task, where)
            for task in ("late", "started")
            for where in ("before_transition", "after_transition", "after_task_failed")
        ),
    ],
)
def test_a_stop_of_a_linked_failure_beside_an_open_tool_round_leaves_one_outcome(
    task, where, timing, monkeypatch
) -> None:
    raced = asyncio.run(
        _fail_while_a_round_is_open(_memory(), monkeypatch, task=task, where=where, timing=timing)
    )
    failed_first = where in {"after_transition", "after_task_failed"}
    ended = EventType.SESSION_FAILED if failed_first else EventType.SESSION_INTERRUPTED
    terminal = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
    assert [event for event in raced["events"] if event in terminal] == [ended]
    settled = EventType.INTERACTION_PAUSED if failed_first else EventType.INTERACTION_INTERRUPTED
    assert _interaction_ends(raced["events"]) == [settled]
    assert raced["status"] is (SessionStatus.FAILED if failed_first else SessionStatus.INTERRUPTED)
    refused = ["ValueError('Session cannot be interrupted from status: failed')"]
    assert raced["stop"] == (refused if failed_first else [[ended]])
    # The session's own transition decides, and only a run whose failure won fails its task.
    unstarted = (where, timing) == ("before_task_start", "cancels")
    lost = TaskStatus.PENDING if unstarted else TaskStatus.RUNNING
    assert raced["task"] is (TaskStatus.FAILED if failed_first else lost)
    started = [] if unstarted else [EventType.TASK_STARTED]
    told = [EventType.TASK_FAILED] if failed_first else []
    assert [event for event in raced["events"] if event.startswith("task.")] == started + told
    left = _THE_ROUND_IS_RECOVERED if failed_first else _THE_STOP_CLOSES_THE_ROUND
    assert left.items() <= raced.items()
    # The call that had finished keeps its result when the stop closes its round.
    assert raced["events"].count(EventType.TOOL_CALL_COMPLETED) == (not failed_first)


async def _fail_beside_a_recovered_approval(
    stores,
    monkeypatch,
    *,
    where: str | None = None,
    timing: str = "cancels",
    retire: str = "stop",
) -> dict:
    """Break a dispatched run right after its recovery of a round wrote an approval.

    The first run loses the approval that it asks for, so its round has no stored
    policy decision. The dispatch recovers the round, stores the approval, and fails
    on delivering its event, before it has started its task. Recovery and then a stop,
    or a close, are what a person can do about it.
    """

    sessions, tasks = stores
    session_id = f"s_{uuid4().hex}"
    faults: list[str] = []
    app = _build(sessions, tasks, _TerminalHook())
    deliver = RuntimeEventWriter.fan_out_persisted

    async def lose_the_approval(self, **options):
        faults.append("approval")
        raise RuntimeError("The approval was not stored.")

    async def fail_once(self, events: list[Event]) -> list[Event]:
        asked = any(event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED for event in events)
        if asked and faults == ["approval"]:
            faults.append("delivery")
            raise RuntimeError("The approval's event was not delivered.")
        return await deliver(self, events)

    async def held() -> dict:
        checkpoint = await checkpoint_after_the_cascade(sessions, session_id)
        return {
            "status": (await sessions.load(session_id)).status,
            "pending": sorted(key for key in checkpoint if key.startswith("pending_tool_")),
            "message": await sessions.load_deferred_interaction_input(session_id) is not None,
        }

    async def stored() -> list[Event]:
        records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
        return [record.event for record in records]

    try:
        with monkeypatch.context() as patch:
            patch.setattr(ToolInvocationAdmission, "pause_for_approval", lose_the_approval)
            messages = [Message.text("user", "use a tool")]
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
            )
        earlier = len(await stored())
        task = await app.create_task(TaskCreate(type="job", session_id=session_id))
        messages = [Message.text("user", "wait for the round")]
        request = DispatchRequest(session_id=session_id, task_id=task.id, messages=messages)
        with monkeypatch.context() as patch:
            patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
            patch.setattr(RuntimeEventWriter, "fan_out_persisted", fail_once)
            stop = _Stop(patch, app, session_id, timing)
            if where is not None:
                _land_at(patch, stop, where)
            await asyncio.gather(_collect(app.dispatch_inline(request)), return_exceptions=True)
            stop.run_ended.set()
            stopped = await asyncio.gather(*stop.landed, return_exceptions=True)
        assert faults == ["approval", "delivery"] and len(stopped) == (where is not None)
        seen = {
            "events": [event.type for event in (await stored())[earlier:]],
            "stop": [
                [event.type for event in end] if isinstance(end, list) else repr(end)
                for end in stopped
            ],
            "task": (await tasks.load_task(task.id)).status,
            "left": await held(),
        }
        recovery = IncompleteSessionRecoveryRequest(session_id=session_id)
        seen["recovery"] = list((await app.recover_incomplete_session(recovery)).actions)
        seen["recovered"] = await held()
        if retire == "stop":
            await _collect(app.interrupt_session(InterruptSessionRequest(session_id=session_id)))
        else:
            await app.close_session(session_id, reason="enough")
        seen["retired"] = await held()
        return seen
    finally:
        await app.aclose()


_THE_APPROVAL_IS_HELD = {
    "pending": ["pending_tool_approval", "pending_tool_round"],
    "message": True,
}
_THE_APPROVAL_IS_RESTORED = {
    "recovery": [
        IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,
        IncompleteSessionRecoveryAction.PENDING_APPROVAL,
    ],
    "recovered": {"status": SessionStatus.INTERRUPTED, **_THE_APPROVAL_IS_HELD},
}


@pytest.mark.parametrize(
    ("backend", "retire"),
    [("memory", "stop"), ("sqlite", "stop"), ("postgres", "stop"), ("memory", "close")],
)
def test_a_late_failure_leaves_a_recovered_approval_that_can_be_retired(
    stores, backend, retire, monkeypatch
) -> None:
    failed = asyncio.run(_fail_beside_a_recovered_approval(stores, monkeypatch, retire=retire))
    # Neither leaves the message behind: a stop delivers it, and a close ends the session.
    ended = SessionStatus.INTERRUPTED if retire == "stop" else SessionStatus.FAILED
    retired = {"status": ended, "pending": [], "message": False}
    assert failed == {
        "events": [
            EventType.INTERACTION_RESUMED,
            EventType.SESSION_RESUMED,
            EventType.SESSION_CHECKPOINTED,
            EventType.TOOL_CALL_APPROVAL_REQUESTED,
            EventType.TASK_STARTED,
            EventType.INTERACTION_PAUSED,
            EventType.TASK_FAILED,
            EventType.TURN_COMPLETED,
            EventType.SESSION_FAILED,
            EventType.HOOK_STARTED,
            EventType.HOOK_COMPLETED,
        ],
        "stop": [],
        "task": TaskStatus.FAILED,
        "left": {"status": SessionStatus.FAILED, **_THE_APPROVAL_IS_HELD},
        **_THE_APPROVAL_IS_RESTORED,
        "retired": retired,
    }


@pytest.mark.parametrize("timing", ["cancels", "commits"])
@pytest.mark.parametrize(
    "where", ["before_task_start", "after_task_failed", "before_transition", "after_transition"]
)
def test_a_stop_of_a_late_failure_beside_a_recovered_approval_leaves_one_outcome(
    where, timing, monkeypatch
) -> None:
    raced = asyncio.run(
        _fail_beside_a_recovered_approval(_memory(), monkeypatch, where=where, timing=timing)
    )
    failed_first = where in {"after_transition", "after_task_failed"}
    ended = EventType.SESSION_FAILED if failed_first else EventType.SESSION_INTERRUPTED
    terminal = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
    assert [event for event in raced["events"] if event in terminal] == [ended]
    settled = EventType.INTERACTION_PAUSED if failed_first else EventType.INTERACTION_INTERRUPTED
    assert _interaction_ends(raced["events"]) == [settled]
    refused = ["ValueError('Session cannot be interrupted from status: failed')"]
    assert raced["stop"] == (refused if failed_first else [[ended]])
    unstarted = (where, timing) == ("before_task_start", "cancels")
    lost = TaskStatus.PENDING if unstarted else TaskStatus.RUNNING
    assert raced["task"] is (TaskStatus.FAILED if failed_first else lost)
    if failed_first:
        assert raced["left"] == {"status": SessionStatus.FAILED, **_THE_APPROVAL_IS_HELD}
        # The approval is still there to restore and to retire.
        assert _THE_APPROVAL_IS_RESTORED.items() <= raced.items()
        assert raced["retired"]["pending"] == []
        return
    # The stop retired the approval with its round and delivered the message behind it.
    closed = {"status": SessionStatus.INTERRUPTED, "pending": [], "message": False}
    assert raced["left"] == raced["recovered"] == raced["retired"] == closed
    assert raced["recovery"] == [IncompleteSessionRecoveryAction.SKIPPED_TERMINAL]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_late_failure_leaves_a_wait_for_a_foreground_child_recoverable(
    stores, backend, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        parent_id = f"s_{uuid4().hex}"
        faults: list[str] = []
        done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        spawn = ModelStreamEvent.tool_call(
            id="spawn", name="subagent", arguments={"agent": "child", "task": "work"}
        )
        record = ModelStreamEvent.tool_call(id="record", name="side_effect", arguments={})
        provider = _ForegroundProvider(
            [[spawn, ModelStreamEvent.completed()], [record, ModelStreamEvent.completed()]]
            + [done] * 3
        )
        app = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        app.register_provider(provider, default=True)
        subagent = SubagentTool(
            app,
            agents={"child": SubagentSpec(agent_name="child")},
            execution_profile_identity=_foreground_identity("late-failure"),
        )
        app.register_agent(AgentSpec(name="parent", model="scripted-model"), tools=[subagent])
        tool = SideEffectTool()
        app.register_agent(
            AgentSpec(name="child", model="scripted-model"),
            tools=[tool],
            tool_policy=_StableApprovalPolicy(),
        )
        load_round = _pending_tool_round_reader.load_pending_tool_round
        recover = PendingToolRoundRecovery.recover_pending_tool_round

        async def stored(session_id: str) -> list[Event]:
            records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
            return [record.event for record in records]

        async def dispatch(word: str) -> tuple[EventType, TaskStatus]:
            task = await app.create_task(TaskCreate(type="job", session_id=parent_id))
            messages = [Message.text("user", word)]
            request = DispatchRequest(session_id=parent_id, task_id=task.id, messages=messages)
            ran = await _collect(app.dispatch_inline(request))
            return ran[-1].type, (await tasks.load_task(task.id)).status

        async def recover_after_a_fault(self, **options):
            with monkeypatch.context() as patch:

                async def fail_once(*args, **read_options):
                    if not faults:
                        faults.append("read")
                        raise RuntimeError("The round was not read.")
                    return await load_round(*args, **read_options)

                patch.setattr(_pending_tool_round_reader, "load_pending_tool_round", fail_once)
                async for event in recover(self, **options):
                    yield event

        try:
            messages = [Message.text("user", "delegate")]
            await _collect(
                app.run(RunRequest(agent_name="parent", session_id=parent_id, messages=messages))
            )
            [child] = (
                await sessions.list_sessions(SessionQuery(parent_session_id=parent_id))
            ).sessions
            earlier = len(await stored(parent_id))
            with monkeypatch.context() as patch:
                patch.setattr(
                    PendingToolRoundRecovery, "recover_pending_tool_round", recover_after_a_fault
                )
                failed = await dispatch("wait for the child")
            assert faults == ["read"]
            assert failed == (EventType.SESSION_FAILED, TaskStatus.FAILED)
            assert [event.type for event in (await stored(parent_id))[earlier:]] == [
                EventType.INTERACTION_RESUMED,
                EventType.SESSION_RESUMED,
                EventType.TASK_STARTED,
                EventType.INTERACTION_PAUSED,
                EventType.TASK_FAILED,
                EventType.TURN_COMPLETED,
                EventType.SESSION_FAILED,
            ]
            # The next dispatch waits for the child again, before it starts its task.
            assert await dispatch("go on") == (EventType.SESSION_INTERRUPTED, TaskStatus.PENDING)
            [asked] = [
                event
                for event in await stored(child.id)
                if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
            ]
            await _collect(app.resolve_tool_approval(_approve(child.id, asked)))
            async with asyncio.timeout(20):
                while (await sessions.load(parent_id)).status is not SessionStatus.COMPLETED:
                    await asyncio.sleep(0.01)
            assert len(tool.calls) == 1
            texts = [
                part.text
                for message in provider.requests[-1].messages
                for part in message.content
                if isinstance(part, TextPart)
            ]
            assert texts == ["delegate", "wait for the child", "go on"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("where", "timing"),
    [
        (None, "cancels"),
        *(
            (where, timing)
            for where in ("after_task_failed", "before_transition")
            for timing in ("cancels", "commits")
        ),
    ],
)
def test_a_late_failure_on_the_way_to_an_external_wait_is_claimed(
    where, timing, monkeypatch
) -> None:
    async def scenario() -> None:
        async with hosted_app("memory", None, None) as (app, hosting, scope, provider):
            session_id = _session_id("job-1")
            _, registration = await _reserve(hosting, scope)
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(TaskCreate(task_id="job-1", type="job"))
            faults: list[str] = []

            def refuse(*args, **options) -> None:
                faults.append("setup")
                raise RuntimeError("The run broke before its task started.")

            with monkeypatch.context() as patch:
                patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
                patch.setattr(_session_engine, "_require_native_structured_output_support", refuse)
                stop = _Stop(patch, app, session_id, timing)
                if where is not None:
                    _land_at(patch, stop, where)
                await asyncio.wait_for(_drain(app, _job(hosting, registration)), 40)
                stop.run_ended.set()
                stopped = await asyncio.gather(*stop.landed, return_exceptions=True)
            assert faults == ["setup"] and provider.requests == []
            # The claim was durable before the stop, which is refused.
            refused = "Another invocation terminal outcome already owns this run."
            assert [(type(end), str(end)) for end in stopped] == (
                [] if where is None else [(RuntimeError, refused)]
            )
            records = await app.session_store.query_events(EventQuery(session_id=session_id))
            assert [record.event.type for record in records] == [
                EventType.INTERACTION_STARTED,
                EventType.SESSION_STARTED,
                EventType.TASK_STARTED,
                EventType.TASK_FAILED,
                EventType.TURN_COMPLETED,
                EventType.INTERACTION_FAILED,
                EventType.SESSION_FAILED,
            ]
            assert (await app.session_store.load(session_id)).status is SessionStatus.FAILED
            assert (await app.task_store.load_task("job-1")).status is TaskStatus.FAILED
            checkpoint = await app.session_store.load_checkpoint(session_id)
            settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
            assert settled is not None and settled.outcome.value == "failed"

    asyncio.run(scenario())


def _publication_fails(patch, app, stop) -> None:
    _break_the_first_publication(patch, "publication_fails")


def _cancelled_again(patch, app, stop) -> None:
    _break_the_first_publication(patch, "cancelled_again")


@pytest.mark.parametrize(
    ("start", "task", "timing"),
    [
        ("run", None, "cancels"),
        ("run", None, "commits"),
        ("run", "started", "commits"),
        ("resume", "started", "cancels"),
    ],
)
@pytest.mark.parametrize("fault", [_publication_fails, _cancelled_again])
def test_a_stop_whose_publication_goes_wrong_ends_as_an_ordinary_one_does(
    fault, start, task, timing, monkeypatch, ending_of
) -> None:
    ordinary = ending_of(task=task, start=start, where="ordinary_after_model_error", fault=fault)
    where = "before_transition" if task is None else "before_claim"
    raced = asyncio.run(
        _fail_a_run(
            _memory(), monkeypatch, task=task, start=start, where=where, timing=timing, fault=fault
        )
    )
    assert raced == ordinary


def _status_unread(times: int):
    return lambda patch, app, stop: _fail_the_stop_check(patch, app, times=times)


@pytest.mark.parametrize(("timing", "times"), [("cancels", 1), ("cancels", 2), ("commits", 2)])
def test_a_stop_check_that_fails_is_made_again(timing, times, monkeypatch, ending_of) -> None:
    raced = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=None,
            where="before_transition",
            timing=timing,
            fault=_status_unread(times),
        )
    )
    assert raced == ending_of(task=None, start="run", where="ordinary_after_model_error")


def _assert_ended_by_the_stop_alone(raced: dict, ordinary: dict) -> None:
    # Settlement may publish the stop after the run, which then ends with its own error.
    for name in ("status", "stop", "hooks", "settled_outcome", "checkpoint", "resumed"):
        assert raced[name] == ordinary[name], name
    assert raced["resumed"] == EventType.SESSION_COMPLETED
    assert raced["events"].count(EventType.SESSION_INTERRUPTED) == 1
    assert EventType.SESSION_FAILED not in raced["events"]
    assert not raced["still_publishing"]


@pytest.mark.parametrize(
    ("start", "task", "timing"),
    [
        ("run", None, "cancels"),
        ("run", None, "commits"),
        ("resume", None, "cancels"),
        ("run", "started", "cancels"),
        ("resume", "started", "commits"),
        # These stops recorded their decision, which settlement leaves to recovery elsewhere.
        ("run", "late", "cancels"),
        ("run", "late", "commits"),
        ("resume", "late", "cancels"),
    ],
)
def test_a_stop_check_that_never_succeeds_leaves_one_outcome_and_a_session_that_resumes(
    start, task, timing, monkeypatch, ending_of
) -> None:
    raced = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=task,
            start=start,
            where="before_transition" if task is None else "before_claim",
            timing=timing,
            fault=_status_unread(3),
        )
    )
    ordinary = _ordinary_stop(task, "before_claim", timing)
    _assert_ended_by_the_stop_alone(raced, ending_of(task=task, start=start, where=ordinary))


def test_a_consumer_that_closes_after_an_unread_stop_check_leaves_a_session_that_resumes(
    monkeypatch, ending_of
) -> None:
    closed = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=None,
            where="before_transition",
            fault=_status_unread(3),
            close_at=EventType.INTERACTION_INTERRUPTED,
        )
    )
    ordinary = ending_of(task=None, start="run", where="ordinary_after_model_error")
    _assert_ended_by_the_stop_alone(closed, ordinary)


@pytest.mark.parametrize(
    ("fault", "start"), [(_publication_fails, "run"), (_cancelled_again, "resume")]
)
def test_settlement_publishes_a_recorded_stop_the_failing_run_could_not(
    fault, start, monkeypatch, ending_of
) -> None:
    raced = asyncio.run(
        _fail_a_run(
            _memory(), monkeypatch, task="late", start=start, where="before_claim", fault=fault
        )
    )
    ordinary = ending_of(task="late", start=start, where="ordinary_after_task_start")
    _assert_ended_by_the_stop_alone(raced, ordinary)


def _fail_once(patch, owner, name: str, when: str, due=lambda *args, **options: True) -> None:
    """Fail one call of a store, before it writes or after it has."""

    call = getattr(owner, name)
    failed: list[str] = []

    async def call_or_fail(self, *args, **options):
        fails = not failed and due(*args, **options)
        if fails:
            failed.append(name)
        result = None if fails and when == "before" else await call(self, *args, **options)
        if fails:
            raise RuntimeError("The store was briefly unavailable.")
        return result

    patch.setattr(owner, name, call_or_fail)


def _turn_is_not_recorded(patch, app, stop) -> None:
    """Fail the first write after a stop has stored its decision, before it settles."""

    _fail_once(
        patch,
        type(app.session_store),
        "append_event_and_claim_side_effect",
        "before",
        lambda session_id, event, *args, **options: event.type is EventType.TURN_COMPLETED,
    )


@pytest.mark.parametrize(("task", "timing"), [(None, "cancels"), ("started", "commits")])
def test_a_stop_that_beat_a_failure_is_published_after_its_decision_was_stored(
    task, timing, monkeypatch, ending_of
) -> None:
    raced = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=task,
            where="before_transition" if task is None else "before_claim",
            timing=timing,
            fault=_turn_is_not_recorded,
        )
    )
    ordinary = ending_of(task=task, start="run", where="ordinary_after_model_error")
    _assert_ended_by_the_stop_alone(raced, ordinary)


def test_a_store_error_after_a_stop_has_settled_ends_as_an_ordinary_stop_does(
    monkeypatch, ending_of
) -> None:
    def fence_is_not_released(patch, app, stop) -> None:
        _fail_once(patch, type(app.session_store), "release_session_invocation", "before")

    raced = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=None,
            where="before_transition",
            fault=fence_is_not_released,
        )
    )
    # Recovery releases the fence. Until then a resume is refused, as after an ordinary stop.
    assert "still owns terminal hooks" in raced["resumed"]
    assert raced == ending_of(
        task=None, start="run", where="ordinary_after_model_error", fault=fence_is_not_released
    )


def _open_model_step_is_not_read(patch, app, stop) -> None:
    """Fail a read the run needs to publish a stop that has committed."""

    _fail_once(
        patch,
        type(app.session_store),
        "load_active_model_completion_stage",
        "before",
        lambda *args, **options: stop.committed.is_set() and not _IN_THE_STOP.get(),
    )


def _settlement_is_refused_once(patch, app, stop) -> None:
    """Fail the write of the stop's status and event once, before it commits."""

    _fail_once(
        patch,
        SessionFinalization,
        "publish_sibling_interaction_transition",
        "before",
        lambda *args, **options: options.get("terminal_decision") is not None,
    )


def _first_hook_is_not_recorded(patch, app, stop) -> None:
    _fail_once(
        patch,
        type(app.session_store),
        "append_event",
        "before",
        lambda session_id, event, *args, **options: event.type is EventType.HOOK_STARTED,
    )


@pytest.mark.parametrize(
    ("start", "task", "where", "timing", "first"),
    [
        ("run", None, "before_transition", "cancels", _turn_is_not_recorded),
        ("resume", None, "before_transition", "commits", _turn_is_not_recorded),
        ("resume", "late", "before_claim", "cancels", _turn_is_not_recorded),
        # Stops that raced no failure.
        ("run", None, "ordinary_after_model_error", "cancels", _open_model_step_is_not_read),
        ("resume", None, "ordinary_after_model_error", "cancels", _open_model_step_is_not_read),
    ],
)
@pytest.mark.parametrize("second", [_settlement_is_refused_once, _first_hook_is_not_recorded])
def test_two_store_errors_leave_a_stop_published_once(
    second, start, task, where, timing, first, monkeypatch
) -> None:
    def two_errors(patch, app, stop) -> None:
        first(patch, app, stop)
        second(patch, app, stop)

    async def reconcile(app: CayuApp, session_id: str) -> None:
        await app.reconcile_orphaned_sessions(
            inactive_for_seconds=DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS
        )

    stopped = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=task,
            start=start,
            where=where,
            timing=timing,
            fault=two_errors,
            then=reconcile,
        )
    )
    assert stopped["status"] is SessionStatus.INTERRUPTED
    assert stopped["events"].count(EventType.SESSION_INTERRUPTED) == 1
    assert stopped["events"].count(EventType.INTERACTION_INTERRUPTED) == 1
    # Hooks run for this stop only, and not when the error fell on their own record.
    settled_late = second is _settlement_is_refused_once
    assert stopped["hooks"] == (["operator_requested"] if settled_late else [])


@pytest.mark.parametrize(
    ("owner", "name", "when", "finished_by"),
    [
        (InMemoryTaskStore, "fail_task", "before", "same_app"),
        # The task failed, but the run was told that it had not.
        (InMemoryTaskStore, "fail_task", "after", "another_app"),
    ],
)
def test_a_late_failure_the_run_could_not_finish_is_finished_by_the_periodic_sweep(
    owner, name, when, finished_by, monkeypatch, ending_of
) -> None:
    async def sweep(app: CayuApp, session_id: str) -> None:
        session = await app.session_store.load(session_id)
        checkpoint = await app.session_store.load_checkpoint(session_id)
        assert session is not None and session.status is SessionStatus.RUNNING
        assert invocation_terminal_decision_from_checkpoint(checkpoint) is not None
        # What a server or worker runs every minute, with its default window.
        await app.reconcile_orphaned_sessions(
            inactive_for_seconds=DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS
        )

    failed = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task="late",
            fault=lambda patch, app, stop: _fail_once(patch, owner, name, when),
            stopped_by=None,
            resume_from=finished_by,
            then=sweep,
        )
    )
    uncontested = ending_of(task="late")
    assert "briefly unavailable" in failed["run"] or "broke before" in failed["run"]
    for seen in ("status", "events", "hooks", "checkpoint", "settled_outcome", "task", "resumed"):
        assert failed[seen] == uncontested[seen], seen
    assert failed["events"].count(EventType.SESSION_FAILED) == 1 and failed["hooks"] == ["failed"]


def _claim_fails(times: int, when: str = "before", first=None, failed: list[str] | None = None):
    """Fail the write that claims a linked task's failure, and note it in ``failed``.

    ``first`` runs before each failure.
    """

    noted = [] if failed is None else failed

    def fault(patch, app, stop) -> None:
        owner = type(app.session_store)
        publish = owner.publish_checkpoint_and_events
        claim = SessionOutcomePublication.claim_invocation_terminal_decision
        claiming = contextvars.ContextVar("claiming", default=False)

        async def note_claim(*args, **options) -> None:
            token = claiming.set(True)
            try:
                await claim(*args, **options)
            finally:
                claiming.reset(token)

        async def publish_or_fail(self, *args, **options):
            fails = claiming.get() and len(noted) < times
            if fails:
                noted.append(when)
                if first is not None:
                    await first(stop)
            result = None if fails and when == "before" else await publish(self, *args, **options)
            if fails:
                raise RuntimeError("The store was briefly unavailable.")
            return result

        patch.setattr(SessionOutcomePublication, "claim_invocation_terminal_decision", note_claim)
        patch.setattr(owner, "publish_checkpoint_and_events", publish_or_fail)

    return fault


@pytest.mark.parametrize("task", ["late", "started"])
@pytest.mark.parametrize(("when", "times"), [("before", 1), ("before", 2), ("after", 1)])
def test_a_claim_that_fails_is_made_again_and_the_failure_ends_as_usual(
    when, times, task, monkeypatch, ending_of
) -> None:
    errors: list[str] = []
    failed = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=task,
            fault=_claim_fails(times, when, failed=errors),
            stopped_by=None,
        )
    )
    assert errors == [when] * times
    assert failed == ending_of(task=task, stopped_by=None)
    assert failed["events"].count(EventType.SESSION_FAILED) == 1


@pytest.mark.parametrize("task", ["late", "started"])
@pytest.mark.parametrize("timing", ["cancels", "commits"])
def test_a_claim_made_again_loses_to_a_stop_that_committed_in_between(
    timing, task, monkeypatch, ending_of
) -> None:
    raced = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=task,
            timing=timing,
            fault=_claim_fails(1, first=lambda stop: stop.land()),
        )
    )
    ordinary = ending_of(task=task, start="run", where=_ordinary_stop(task, "before_claim", timing))
    _assert_ended_by_the_stop_alone(raced, ordinary)


def test_a_claim_that_never_succeeds_ends_as_a_crash_before_it_does(monkeypatch) -> None:
    async def recover(app: CayuApp, session_id: str) -> None:
        session = await app.session_store.load(session_id)
        checkpoint = await app.session_store.load_checkpoint(session_id)
        assert session is not None and session.status is SessionStatus.RUNNING
        assert invocation_terminal_decision_from_checkpoint(checkpoint) is None
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id)
        )

    def end(**options) -> dict:
        ended = _fail_a_run(
            _memory(),
            monkeypatch,
            task="late",
            resume_from="another_app",
            then=recover,
            **options,
        )
        return asyncio.run(ended)

    errors: list[str] = []
    outage = end(fault=_claim_fails(100, failed=errors), stopped_by=None)
    assert len(errors) == 3
    crash = end(where="before_claim", stopped_by="crash")
    assert "briefly unavailable" in outage.pop("run")
    crash.pop("run")
    assert outage == crash
    assert outage["events"].count(EventType.SESSION_INTERRUPTED) == 1
    assert outage["resumed"] == EventType.SESSION_COMPLETED


@pytest.mark.parametrize(
    ("task", "where"),
    [(None, "before_transition"), ("late", "before_claim"), ("late", "after_claim")],
)
def test_a_stop_from_another_app_leaves_one_outcome(task, where, monkeypatch, ending_of) -> None:
    raced = asyncio.run(
        _fail_a_run(_memory(), monkeypatch, task=task, where=where, stopped_by="another_app")
    )
    failed_first = where in _AFTER_THE_FAILURE_IS_DURABLE
    # The other app cannot cancel this run, which finds the stop in the store.
    ordinary = None if failed_first else _ordinary_stop(task, where, "commits")
    expected = ending_of(task=task, start="run", where=ordinary)
    [stopped] = raced.pop("stop")
    assert raced == {name: seen for name, seen in expected.items() if name != "stop"}
    if failed_first:
        assert isinstance(stopped, type) and issubclass(stopped, RuntimeError)
    else:
        assert stopped == [EventType.SESSION_INTERRUPTED]


@pytest.mark.parametrize(
    ("where", "outcome"),
    [
        ("after_task_start", EventType.SESSION_INTERRUPTED),
        ("after_claim", EventType.SESSION_FAILED),
        ("after_task_failed", EventType.SESSION_FAILED),
        ("before_transition", EventType.SESSION_FAILED),
    ],
)
def test_a_crash_while_a_late_failure_is_published_recovers_to_one_outcome(
    where, outcome, monkeypatch, ending_of
) -> None:
    async def recover(app: CayuApp, session_id: str) -> None:
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id)
        )

    crashed = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task="late",
            where=where,
            stopped_by="crash",
            resume_from="another_app",
            then=recover,
        )
    )
    terminal = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
    assert [event for event in crashed["events"] if event in terminal] == [outcome]
    if outcome is EventType.SESSION_FAILED:
        # The recorded claim is finished, as the run would have.
        uncontested = ending_of(task="late")
        for seen in ("status", "events", "hooks", "settled_outcome", "task", "resumed"):
            assert crashed[seen] == uncontested[seen], seen
    else:
        assert crashed["status"] is SessionStatus.INTERRUPTED
        assert crashed["hooks"] == ["runtime_interrupted"]
        assert crashed["task"][0] is TaskStatus.RUNNING
        assert crashed["resumed"] == EventType.SESSION_COMPLETED


def _stop_the_pause(patch, app, stop) -> None:
    """An ordinary stop of a run that has a tool round open."""

    pause = ToolInvocationAdmission.pause_for_approval

    async def pause_then_stop(self, **options):
        paused = await pause(self, **options)
        await stop.land()
        return paused

    patch.setattr(ToolInvocationAdmission, "pause_for_approval", pause_then_stop)


def _break_the_pause(patch, app, stop) -> None:
    """Fail the run while it has a tool round open."""

    pause = ToolInvocationAdmission.pause_for_approval

    async def pause_then_break(self, **options):
        await pause(self, **options)
        raise RuntimeError("The round broke.")

    patch.setattr(ToolInvocationAdmission, "pause_for_approval", pause_then_break)


@pytest.mark.parametrize(("task", "timing"), [(None, "commits"), ("started", "cancels")])
def test_a_stop_of_a_failing_run_closes_the_tool_round_that_run_had_open(
    task, timing, monkeypatch, ending_of
) -> None:
    ordinary = ending_of(task=task, breaks_on="use a tool", fault=_stop_the_pause)
    raced = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=task,
            breaks_on="use a tool",
            where="before_transition",
            timing=timing,
            fault=_break_the_pause,
        )
    )
    assert raced == ordinary
    assert raced["pending_actions"] == [] and raced["resumed"] == EventType.SESSION_COMPLETED


@pytest.mark.parametrize("backend", ["sqlite"])
def test_a_stop_that_beats_the_retry_of_a_failed_write_wins(
    stores, backend, monkeypatch, ending_of
) -> None:
    def fail_once_as_the_stop_commits(patch, app, stop) -> None:
        settle = type(app.session_store).settle_session_invocation

        async def settle_or_fail(self, command):
            if command.transition.to_status is SessionStatus.FAILED and not stop.landed:
                await stop.land()
                raise RuntimeError("The store was briefly unavailable.")
            return await settle(self, command)

        patch.setattr(type(app.session_store), "settle_session_invocation", settle_or_fail)

    raced = asyncio.run(
        _fail_a_run(
            stores, monkeypatch, task=None, timing="commits", fault=fail_once_as_the_stop_commits
        )
    )
    assert raced == ending_of(task=None, start="run", where="ordinary_after_model_error")


def test_a_consumer_that_closes_before_a_late_failure_is_claimed_loses_no_stop(
    monkeypatch, ending_of
) -> None:
    closed = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task="late",
            where="after_task_start",
            timing="commits",
            close_at=EventType.TASK_STARTED,
        )
    )
    ordinary = ending_of(task="late", start="run", where="ordinary_after_task_start")
    assert closed == {**ordinary, "run": []}


_YIELDED_BY_A_STOP = [
    EventType.TOOL_CALL_FAILED,
    EventType.INTERACTION_INTERRUPTED,
    EventType.TURN_COMPLETED,
    EventType.SESSION_INTERRUPTED,
    EventType.HOOK_STARTED,
    EventType.HOOK_COMPLETED,
]


@pytest.mark.parametrize(
    "consumer",
    [
        {"wait_at": EventType.TOOL_CALL_FAILED},
        *({"close_at": event} for event in _YIELDED_BY_A_STOP),
    ],
    ids=lambda consumer: "-".join(f"{name}-{event.value}" for name, event in consumer.items()),
)
def test_a_stop_of_a_failing_run_does_not_depend_on_the_consumer(
    consumer, monkeypatch, ending_of
) -> None:
    ordinary = ending_of(task=None, breaks_on="use a tool", fault=_stop_the_pause)
    assert ordinary["run"] == _YIELDED_BY_A_STOP and not ordinary["still_publishing"]
    raced = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task=None,
            breaks_on="use a tool",
            where="before_transition",
            fault=_break_the_pause,
            **consumer,
        )
    )
    yielded = _YIELDED_BY_A_STOP
    if "close_at" in consumer:
        yielded = yielded[: yielded.index(consumer["close_at"]) + 1]
    assert raced == {**ordinary, "run": yielded}


def test_a_stop_that_has_not_cancelled_the_run_ends_while_the_consumer_waits(
    monkeypatch, ending_of
) -> None:
    waited = asyncio.run(
        _fail_a_run(
            _memory(),
            monkeypatch,
            task="started",
            where="before_claim",
            timing="commits",
            wait_at=EventType.INTERACTION_INTERRUPTED,
        )
    )
    assert waited == ending_of(task="started", start="run", where="ordinary_after_model_error")
