"""A stop that lands while a run fails in its own setup: the first durable outcome wins."""

from __future__ import annotations

import asyncio
import contextvars
from uuid import uuid4

import pytest
from tests.core import test_failure_publication_stop
from tests.core.interruption_cascade_support import checkpoint_after_the_cascade
from tests.core.test_approval_pause_stop import _comparable
from tests.core.test_failure_publication_stop import (
    _break_or_answer,
    _build,
    _from_the_outcome,
    _land_at,
    _memory,
    _read,
    _Stop,
    _TerminalHook,
)
from tests.core.test_sleep_until import _collect, _StableScriptedProvider
from tests.runtime.runtime_tool_support import SideEffectTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.factory import EnvironmentFactory, EnvironmentFactoryResult
from cayu.runtime import _session_control
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.tasks import (
    TaskCreate,
    TaskGraphCreate,
    TaskGraphNode,
    TaskGroupCreate,
    TaskGroupPolicy,
    TaskGroupQuiescencePolicy,
)
from cayu.tasks.dispatch import DispatchRequest
from cayu.tasks.records import TaskStatus

# The stores a test runs on: sessions and tasks, for each backend.
sqlite_paths = test_failure_publication_stop.sqlite_paths
postgres_schema = test_failure_publication_stop.postgres_schema
stores = test_failure_publication_stop.stores

_BROKE = "The setup broke."
# The task's own failure is only reached once the session store holds the claim.
_AFTER_THE_FAILURE_IS_DURABLE = {"after_claim", "after_task_failed", "after_transition"}


class _Factory(EnvironmentFactory):
    def __init__(self) -> None:
        self.reached = None

    async def create(self, request):
        if self.reached is None:
            return EnvironmentFactoryResult(environment=Environment(EnvironmentSpec(name="made")))
        await self.reached()
        raise AssertionError("Setup went on.")


async def _end_a_setup(
    stores,
    monkeypatch,
    *,
    start: str = "run",
    task: str | None = None,
    where: str | None = None,
    timing: str = "cancels",
    stopped_by: str = "same_app",
) -> dict:
    """End a session in the setup of ``start`` and say what is left of it.

    ``where`` is where in the failure's publication a stop lands. ``ordinary`` stops a
    setup that did not break, at the place where it would have, and ``before_failure``
    stops one that then breaks, before anything publishes the failure. ``task`` is the linked
    task: ``started`` by the setup (or before a resume), or ``late`` when setup breaks first.
    """

    sessions, tasks = stores
    session_id = f"s_{uuid4().hex}"
    hook = _TerminalHook()
    app = _build(sessions, tasks, hook)
    other = _build(sessions, tasks, hook)
    factory = _Factory()
    if start == "run" and task != "late":
        for built in (app, other):
            built.register_environment_factory(EnvironmentSpec(name="made"), factory, default=True)
    task_id = None
    messages = [Message.text("user", "hello")]
    stopper = app if stopped_by == "same_app" else other
    try:
        if start == "resume":
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
            )
        if task == "started" and start == "resume":
            task_id = f"t_{uuid4().hex}"
            await tasks.create_running_task(
                TaskCreate(task_id=task_id, type="job", session_id=session_id),
                session_invocation=await sessions.load_invocation_snapshot(session_id),
            )
        elif task is not None:
            linked_to = session_id if start == "resume" else None
            task_id = (await app.create_task(TaskCreate(type="job", session_id=linked_to))).id
        earlier = len(await sessions.query_events(EventQuery(session_id=session_id, limit=500)))
        hook.seen.clear()
        with monkeypatch.context() as patch:
            patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
            stop = _Stop(patch, stopper, session_id, timing)

            armed = [True]

            async def reached() -> None:
                # Inject the fault once. Settling a failed factory now also
                # publishes the initial transcript.
                armed.clear()
                if where == "ordinary":
                    await stop.land()
                    if start == "resume":
                        # No stop cancels a resume's setup. The run sees it right after.
                        return
                    await asyncio.Event().wait()
                if where == "before_failure":
                    await stop.land()
                raise RuntimeError(_BROKE)

            factory.reached = reached
            read_in_setup = (
                "load_transcript_snapshot"
                if start == "resume"
                else "replace_initial_transcript_messages"
            )
            read = getattr(app._runtime_session_store, read_in_setup)

            async def read_or_break(read_id, *args, **options):
                current = await sessions.load(read_id)
                if armed and current.status is SessionStatus.RUNNING:
                    await reached()
                return await read(read_id, *args, **options)

            patch.setattr(app._runtime_session_store, read_in_setup, read_or_break)
            if where not in {None, "ordinary", "before_failure"}:
                _land_at(patch, stop, where)
            if start == "run":
                request = RunRequest(
                    agent_name="worker", session_id=session_id, task_id=task_id, messages=messages
                )
                stream = app.run(request)
            elif task == "late":
                stream = app.dispatch_inline(
                    DispatchRequest(session_id=session_id, task_id=task_id, messages=messages)
                )
            else:
                stream = app.resume(ResumeRequest(session_id=session_id, messages=messages))
            reading = asyncio.create_task(_read(stream, stop, None, None))
            async with asyncio.timeout(60):
                [ran] = await asyncio.gather(reading, return_exceptions=True)
            stop.run_ended.set()
            stopped = await asyncio.gather(*stop.landed, return_exceptions=True)
        assert len(stopped) == (where is not None)
        session = await sessions.load(session_id)
        checkpoint = await checkpoint_after_the_cascade(sessions, session_id)
        records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
        # How far the environment came is not part of how the session ends.
        events = [
            record.event
            for record in records[earlier:]
            if not str(record.event.type).startswith("environment.")
        ]
        settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
        linked = None if task_id is None else await tasks.load_task(task_id)
        seen = {
            "status": session.status,
            "run": _from_the_outcome(ran) if isinstance(ran, list) else repr(ran),
            "stop": [
                [event.type for event in end] if isinstance(end, list) else type(end)
                for end in stopped
            ],
            "events": [(event.type, _comparable(event.payload)) for event in events],
            "hooks": list(hook.seen),
            "checkpoint": sorted(checkpoint),
            "decision_owed": invocation_terminal_decision_from_checkpoint(checkpoint) is not None,
            "settled_outcome": None if settled is None else settled.outcome.value,
            "task": None if linked is None else linked.status,
        }
        # Resume retries environment creation now that setup can publish the
        # transcript on a stop. Do not inject the initial stop on the retry.
        factory.reached = None
        # An environment factory without a declared identity resumes only in its own app.
        again = (app if start == "run" else other).resume(
            ResumeRequest(session_id=session_id, messages=messages)
        )
        async with asyncio.timeout(60):
            [outcome] = await asyncio.gather(_collect(again), return_exceptions=True)
        seen["resumed"] = outcome[-1].type if isinstance(outcome, list) else repr(outcome)
        return seen
    finally:
        await app.aclose()
        await other.aclose()


_PLACES = {
    None: ("first_await", "before_transition", "after_transition"),
    "started": ("first_await", "before_claim", "after_claim", "after_task_failed"),
    "late": ("before_task_start", "after_task_start", "before_claim", "after_claim"),
}


@pytest.mark.parametrize(
    ("backend", "start", "task", "where", "timing", "stopped_by"),
    [
        *(
            ("memory", start, task, where, timing, "same_app")
            for start in ("run", "resume")
            for task, places in _PLACES.items()
            for where in places
            for timing in ("cancels", "commits")
        ),
        *(
            (backend, start, task, where, "commits", "another_app")
            for backend in ("memory", "sqlite", "postgres")
            for start in ("run", "resume")
            for task, where in (
                (None, "before_failure"),
                (None, "before_transition"),
                (None, "after_transition"),
                ("started", "before_failure"),
                ("started", "before_claim"),
                ("started", "after_claim"),
                ("late", "before_failure"),
                ("late", "before_claim"),
            )
        ),
    ],
)
def test_the_first_durable_outcome_of_a_failing_setup_is_the_only_one(
    start,
    task,
    where,
    timing,
    stopped_by,
    stores,
    monkeypatch,
) -> None:
    failed_first = where in _AFTER_THE_FAILURE_IS_DURABLE
    ordinary = asyncio.run(
        _end_a_setup(
            _memory(),
            monkeypatch,
            start=start,
            task=task,
            where=None if failed_first else "ordinary",
        )
    )
    raced = asyncio.run(
        _end_a_setup(
            stores,
            monkeypatch,
            start=start,
            task=task,
            where=where,
            timing=timing,
            stopped_by=stopped_by,
        )
    )
    [stopped] = raced.pop("stop")
    ordinary.pop("stop")
    if not failed_first:
        # An ordinary stop finds a resume that set up, and a late task not started yet
        # by a run. A failing setup never resumed, and starts the task before it finds
        # that the stop won.
        apart = {EventType.TASK_STARTED} if task == "late" else set()
        if start == "resume":
            apart |= {EventType.SESSION_RESUMED, EventType.TURN_COMPLETED}
        for end in (raced, ordinary):
            end["events"] = [event for event in end["events"] if event[0] not in apart]
            end["run"] = [event for event in end["run"] if event not in apart]
            if task == "late":
                assert end.pop("task") in {TaskStatus.PENDING, TaskStatus.RUNNING}
    assert raced == ordinary
    if failed_first:
        assert raced["status"] is SessionStatus.FAILED and raced["hooks"] == ["failed"]
        assert isinstance(stopped, type) and not issubclass(stopped, TimeoutError)
        assert task is None or raced["task"] is TaskStatus.FAILED
        types = [event for event, _ in raced["events"]]
        ending = [EventType.TURN_COMPLETED, EventType.INTERACTION_FAILED]
        if task is None:
            ending.reverse()
        at = types.index(ending[0])
        assert types[at : at + 3] == [*ending, EventType.SESSION_FAILED]
    else:
        assert raced["status"] is SessionStatus.INTERRUPTED
        assert raced["hooks"] == ["operator_requested"]
        if stopped_by == "same_app":
            assert stopped == [EventType.SESSION_INTERRUPTED]
        assert "initial_transcript_pending" not in raced["checkpoint"]
        assert raced["resumed"] == EventType.SESSION_COMPLETED
        assert task != "started" or raced["task"] is TaskStatus.RUNNING
    assert not raced["decision_owed"]
    assert not {"pending_session_interrupt", "pending_interruption_cascade"} & {
        *raced["checkpoint"]
    }
    terminal = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
    assert len([event for event, _ in raced["events"] if event in terminal]) == 1


async def _stop_a_resume_beside_an_open_round(stores, monkeypatch, ends: str) -> dict:
    """Stop the setup of a resume whose session still has a tool round to recover.

    The setup ``fails``, and the stop moves the session just before the failure does. Or
    the stop comes first, and then the caller has the setup ``cancelled`` or it ``goes_on``.
    """

    sessions, tasks = stores
    session_id = f"s_{uuid4().hex}"
    hook = _TerminalHook()

    def build() -> CayuApp:
        app = CayuApp(
            session_store=sessions, task_store=tasks, enable_logging=False, runtime_hooks=[hook]
        )
        provider = _StableScriptedProvider(response_factory=_break_or_answer)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"), tools=[SideEffectTool()]
        )
        return app

    app, other = build(), build()
    append = sessions.append_events

    async def lose_the_result(appended_id, events):
        if any(event.type is EventType.TOOL_CALL_COMPLETED for event in events):
            raise RuntimeError("The tool's event was not stored.")
        await append(appended_id, events)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(sessions, "append_events", lose_the_result)
            messages = [Message.text("user", "use a tool")]
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
            )
        assert "pending_tool_round" in await sessions.load_checkpoint(session_id)
        earlier = len(await sessions.query_events(EventQuery(session_id=session_id, limit=500)))
        hook.seen.clear()
        messages = [Message.text("user", "go on")]
        with monkeypatch.context() as patch:
            patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
            stop = _Stop(patch, other, session_id, "commits")
            store = app._runtime_session_store
            read, move = store.load_transcript_snapshot, store.transition_status
            broken: list[bool] = []

            async def break_once(read_id):
                if not broken:
                    broken.append(True)
                    if ends == "fails":
                        raise RuntimeError(_BROKE)
                    await stop.land()
                    if ends == "cancelled":
                        raise asyncio.CancelledError
                return await read(read_id)

            async def move_beside_a_stop(*args, **options):
                await stop.land()
                return await move(*args, **options)

            patch.setattr(store, "load_transcript_snapshot", break_once)
            if ends == "fails":
                patch.setattr(store, "transition_status", move_beside_a_stop)
            stream = app.resume(ResumeRequest(session_id=session_id, messages=messages))
            async with asyncio.timeout(60):
                [ran] = await asyncio.gather(_collect(stream), return_exceptions=True)
            stop.run_ended.set()
            await asyncio.gather(*stop.landed, return_exceptions=True)
        assert broken and stop.landed
        checkpoint = await checkpoint_after_the_cascade(sessions, session_id)
        records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
        seen = {
            "status": (await sessions.load(session_id)).status,
            "run": [event.type for event in ran] if isinstance(ran, list) else repr(ran),
            "events": [record.event.type for record in records][earlier:],
            "hooks": list(hook.seen),
            "checkpoint": sorted(checkpoint),
            "roles": [str(message.role) for message in await sessions.load_transcript(session_id)],
            "held": await sessions.load_deferred_interaction_input(session_id),
        }
        again = other.resume(ResumeRequest(session_id=session_id, messages=messages))
        [outcome] = await asyncio.gather(_collect(again), return_exceptions=True)
        seen["resumed"] = outcome[-1].type if isinstance(outcome, list) else repr(outcome)
        return seen
    finally:
        await app.aclose()
        await other.aclose()


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("ends", ["fails", "cancelled", "goes_on"])
def test_a_stop_in_the_setup_of_a_resume_closes_the_open_round(ends, stores, monkeypatch) -> None:
    seen = asyncio.run(_stop_a_resume_beside_an_open_round(stores, monkeypatch, ends))
    terminal = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
    assert [event for event in seen["events"] if event in terminal] == [
        EventType.SESSION_INTERRUPTED
    ]
    assert seen["status"] is SessionStatus.INTERRUPTED
    assert seen["hooks"] == ["operator_requested"]
    assert not {
        "pending_session_interrupt",
        "pending_interruption_cascade",
        "pending_tool_round",
    } & {*seen["checkpoint"]}
    # The tool had returned: only its event was lost, so the call keeps its result.
    assert EventType.TOOL_CALL_COMPLETED in seen["events"]
    assert EventType.INTERACTION_INTERRUPTED in seen["events"]
    if ends != "cancelled":
        assert EventType.SESSION_INTERRUPTED in seen["run"]
    # The message that waited behind the round enters the transcript after its results.
    assert seen["held"] is None
    assert seen["roles"] == ["user", "assistant", "tool", "user"]
    assert seen["resumed"] == EventType.SESSION_COMPLETED


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("fails", ["the_input", "the_task"])
def test_a_recovered_setup_failure_keeps_the_first_message(fails, stores, monkeypatch) -> None:
    """A write that fails while a setup failure is published leaves the rest to recovery."""

    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        app = _build(sessions, tasks, _TerminalHook())
        factory = _Factory()
        app.register_environment_factory(EnvironmentSpec(name="made"), factory, default=True)

        async def break_setup() -> None:
            raise RuntimeError(_BROKE)

        factory.reached = break_setup
        owner, name = (
            (app._runtime_session_store, "replace_initial_transcript_messages")
            if fails == "the_input"
            else (tasks, "fail_task")
        )

        async def lose_the_write(*args, **options):
            raise RuntimeError("The write was lost.")

        try:
            task = await app.create_task(TaskCreate(type="job"))
            with monkeypatch.context() as patch:
                patch.setattr(owner, name, lose_the_write)
                [ran] = await asyncio.gather(
                    _collect(
                        app.run(
                            RunRequest(
                                agent_name="worker",
                                session_id=session_id,
                                task_id=task.id,
                                messages=[Message.text("user", "hello")],
                            )
                        )
                    ),
                    return_exceptions=True,
                )
            assert isinstance(ran, BaseException)
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id)
            )
            session = await sessions.load(session_id)
            assert session.status in {SessionStatus.FAILED, SessionStatus.INTERRUPTED}
            if fails == "the_task":
                assert session.status is SessionStatus.FAILED
                assert (await tasks.load_task(task.id)).status is TaskStatus.FAILED
            [message] = await sessions.load_transcript(session_id)
            assert message.content[0].text == "hello"
            assert await sessions.load_deferred_interaction_input(session_id) is None
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("task", [None, "late"])
def test_recovery_leaves_a_resume_alone_while_its_failure_hooks_run(task, stores) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        recovered = []

        class _RecoverInTheHook(_TerminalHook):
            async def after_session_failed(self, context) -> None:
                # Recovery is another caller's, so it must not inherit the run's fence.
                recovery = other.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id)
                )
                recovered.append(await asyncio.create_task(recovery, context=caller.copy()))
                await super().after_session_failed(context)

        hook = _RecoverInTheHook()
        app, other = _build(sessions, tasks, hook), _build(sessions, tasks, hook)
        caller = contextvars.copy_context()
        try:
            messages = [Message.text("user", "hello")]
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
            )
            before = await sessions.load(session_id)
            read = app._runtime_session_store.load_transcript_snapshot

            async def break_setup(read_id):
                if (await sessions.load(read_id)).status is SessionStatus.RUNNING:
                    raise RuntimeError(_BROKE)
                return await read(read_id)

            app._runtime_session_store.load_transcript_snapshot = break_setup
            if task is None:
                stream = app.resume(ResumeRequest(session_id=session_id, messages=messages))
            else:
                made = await app.create_task(TaskCreate(type="job", session_id=session_id))
                stream = app.dispatch_inline(
                    DispatchRequest(session_id=session_id, task_id=made.id, messages=messages)
                )
            ran = await _collect(stream)
            assert EventType.SESSION_FAILED in {event.type for event in ran}
            assert hook.seen == ["failed"]
            [during] = recovered
            assert during.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
            assert (await sessions.load(session_id)).run_epoch == before.run_epoch + 2
            assert not app._session_control.has_active_tasks(session_id)
            hooks = [
                record.event.type
                for record in await sessions.query_events(
                    EventQuery(session_id=session_id, limit=500)
                )
                if str(record.event.type).startswith("hook.")
            ]
            assert hooks == [EventType.HOOK_STARTED, EventType.HOOK_COMPLETED]
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("start", ["run", "resume"])
def test_a_group_settles_when_the_setup_of_its_member_fails(start, backend, request) -> None:
    """The failure starts the member's task late, so it also says that its run returned."""

    sessions, tasks = _memory() if backend == "memory" else request.getfixturevalue("stores")
    group = f"g_{uuid4().hex}"
    member, sibling, finalizer = (f"{group}_{name}" for name in ("a", "b", "finalize"))
    session_id = f"{group}_session"

    async def scenario() -> None:
        app = _build(sessions, tasks, _TerminalHook())
        messages = [Message.text("user", "hello")]
        broken_read = (
            "load_transcript_snapshot"
            if start == "resume"
            else "replace_initial_transcript_messages"
        )
        try:
            if start == "resume":
                await _collect(
                    app.run(
                        RunRequest(agent_name="worker", session_id=session_id, messages=messages)
                    )
                )
            linked_to = session_id if start == "resume" else None
            await app.create_task_group(
                TaskGroupCreate(
                    group_id=group,
                    graph=TaskGraphCreate(
                        graph_id=f"{group}_graph",
                        nodes=(
                            TaskGraphNode(
                                task=TaskCreate(task_id=member, type="a", session_id=linked_to)
                            ),
                            TaskGraphNode(task=TaskCreate(task_id=sibling, type="b")),
                            TaskGraphNode(task=TaskCreate(task_id=finalizer, type="finalize")),
                        ),
                    ),
                    member_task_ids=(member, sibling),
                    policy=TaskGroupPolicy(kind="first_success"),
                    quiescence=TaskGroupQuiescencePolicy(timeout_seconds=60),
                    finalizer_task_id=finalizer,
                )
            )
            read = getattr(app._runtime_session_store, broken_read)

            async def break_setup(read_id, *args, **options):
                if (await sessions.load(read_id)).status is SessionStatus.RUNNING:
                    raise RuntimeError(_BROKE)
                return await read(read_id, *args, **options)

            setattr(app._runtime_session_store, broken_read, break_setup)
            if start == "run":
                stream = app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=session_id,
                        task_id=member,
                        messages=messages,
                    )
                )
            else:
                stream = app.dispatch_inline(
                    DispatchRequest(session_id=session_id, task_id=member, messages=messages)
                )
            ran = await _collect(stream)
            assert EventType.SESSION_FAILED in {event.type for event in ran}
            assert (await tasks.load_task(member)).status is TaskStatus.FAILED
            snapshot = await app.reconcile_task_group(group)
            [execution] = [
                item for item in snapshot.quiescence.executions if item.task_id == member
            ]
            assert execution.invocation.owner_settled
            assert execution.settled_at is not None
        finally:
            await app.aclose()

    asyncio.run(scenario())
