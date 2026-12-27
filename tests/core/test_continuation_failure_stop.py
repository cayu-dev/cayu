"""A stop that lands while an answered or approved round fails: the first outcome wins."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from tests.core import test_failure_publication_stop
from tests.core.interruption_cascade_support import checkpoint_after_the_cascade
from tests.core.test_failure_publication_stop import (
    _build,
    _Stop,
    _TerminalHook,
)
from tests.core.test_sleep_until import _collect, _StableScriptedProvider
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import UserInputRecoveryRequest, UserInputResponse
from cayu.events import Event
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime import _session_control
from cayu.runtime._recovery_coordinator import RecoveryCoordinator
from cayu.runtime._terminal_event_publication import TerminalEventPublication
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tasks import TaskCreate
from cayu.tasks.records import TaskStatus
from cayu.tools.user_input import UserInputTool

# The stores a test runs on: sessions and tasks, for each backend.
sqlite_paths = test_failure_publication_stop.sqlite_paths
postgres_schema = test_failure_publication_stop.postgres_schema
stores = test_failure_publication_stop.stores

_TERMINAL = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
_MARKERS = {"pending_session_interrupt", "pending_interruption_cascade"}


async def _what_is_left(sessions, session_id: str, earlier: int) -> dict:
    checkpoint = await checkpoint_after_the_cascade(sessions, session_id)
    records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
    return {
        "status": (await sessions.load(session_id)).status,
        "events": [record.event.type for record in records][earlier:],
        "checkpoint": sorted(checkpoint),
        "decision_owed": invocation_terminal_decision_from_checkpoint(checkpoint) is not None,
    }


async def _count(sessions, session_id: str) -> int:
    return len(await sessions.query_events(EventQuery(session_id=session_id, limit=500)))


async def _fail_after_an_approval_closed(
    stores, monkeypatch, *, task: bool, where: str | None, timing: str, stopped_by: str
) -> dict:
    """Approve a call, then lose the read its closed round goes on from."""

    sessions, tasks = stores
    session_id = f"s_{uuid4().hex}"
    hook = _TerminalHook()
    app, other = (_build(sessions, tasks, hook) for _ in range(2))
    try:
        task_id = (await app.create_task(TaskCreate(type="job"))).id if task else None
        approved = await _ask_and_approve(app, session_id, task_id)
        earlier = await _count(sessions, session_id)
        hook.seen.clear()
        with monkeypatch.context() as patch:
            patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
            stopper = app if stopped_by == "same_app" else other
            stop = _Stop(patch, stopper, session_id, timing)
            store = app._runtime_session_store
            publish, read = store.publish_runtime_publication, store.load_transcript_snapshot
            move = store.transition_status
            closed: list[bool] = []

            async def note_the_close(published_id, **options):
                receipt = await publish(published_id, **options)
                if options["request"].kind == "approval-close":
                    closed.append(True)
                return receipt

            async def lose_the_read(read_id):
                if closed:
                    closed.clear()
                    if where == "before_failure":
                        await stop.land()
                    raise OSError("The transcript was not read.")
                return await read(read_id)

            async def move_beside_a_stop(moved_id, **options):
                fails = options["to_status"] is SessionStatus.FAILED
                if fails and where == "before_transition":
                    await stop.land()
                moved = await move(moved_id, **options)
                if fails and where == "after_failure":
                    await stop.land()
                return moved

            patch.setattr(store, "publish_runtime_publication", note_the_close)
            patch.setattr(store, "load_transcript_snapshot", lose_the_read)
            patch.setattr(store, "transition_status", move_beside_a_stop)
            running = asyncio.create_task(_collect(app.resolve_tool_approval(approved)))
            async with asyncio.timeout(60):
                [ran] = await asyncio.gather(running, return_exceptions=True)
            stop.run_ended.set()
            stopped = await asyncio.gather(*stop.landed, return_exceptions=True)
        assert len(stopped) == (where is not None)
        seen = {
            **await _what_is_left(sessions, session_id, earlier),
            "run": [event.type for event in ran] if isinstance(ran, list) else repr(ran),
            "stop": [end if isinstance(end, BaseException) else end[-1].type for end in stopped],
            "hooks": list(hook.seen),
            "task": (await tasks.load_task(task_id)).status if task else None,
        }
        # The exact retry tells how the approval ended, and adds nothing.
        stored = await _count(sessions, session_id)
        seen["retried"] = [e.type for e in await _collect(other.resolve_tool_approval(approved))]
        assert await _count(sessions, session_id) == stored
        again = other.resume(
            ResumeRequest(session_id=session_id, messages=[Message.text("user", "go on")])
        )
        [outcome] = await asyncio.gather(_collect(again), return_exceptions=True)
        seen["resumed"] = outcome[-1].type if isinstance(outcome, list) else type(outcome).__name__
        return seen
    finally:
        await app.aclose()
        await other.aclose()


@pytest.mark.parametrize("task", [False, True])
@pytest.mark.parametrize(
    ("backend", "where", "timing", "stopped_by"),
    [
        ("memory", "before_failure", "cancels", "same_app"),
        ("memory", "before_failure", "commits", "same_app"),
        ("memory", "before_transition", "cancels", "same_app"),
        ("memory", "before_transition", "commits", "same_app"),
        ("memory", "after_failure", "commits", "same_app"),
        *(
            (backend, where, "commits", "another_app")
            for backend in ("memory", "sqlite", "postgres")
            for where in ("before_failure", "before_transition", "after_failure")
        ),
    ],
)
def test_a_stop_and_a_closed_approvals_failure_leave_one_outcome(
    task,
    where,
    timing,
    stopped_by,
    stores,
    monkeypatch,
) -> None:
    seen = asyncio.run(
        _fail_after_an_approval_closed(
            stores, monkeypatch, task=task, where=where, timing=timing, stopped_by=stopped_by
        )
    )
    [stopped] = seen["stop"]
    failed_first = where == "after_failure"
    told = [EventType.SESSION_FAILED] if failed_first else []
    assert seen["retried"] == [EventType.SESSION_CHECKPOINTED, *told]
    ended = EventType.SESSION_FAILED if failed_first else EventType.SESSION_INTERRUPTED
    assert [event for event in seen["events"] if event in _TERMINAL] == [ended]
    assert not seen["decision_owed"] and not _MARKERS & {*seen["checkpoint"]}
    if failed_first:
        assert seen["status"] is SessionStatus.FAILED and seen["hooks"] == ["failed"]
        assert isinstance(stopped, ValueError) and not isinstance(stopped, TimeoutError)
        assert seen["task"] is (TaskStatus.FAILED if task else None)
        told = [EventType.TASK_FAILED] if task else []
        ending = {EventType.TASK_FAILED, EventType.SESSION_FAILED}
        assert [event for event in seen["run"] if event in ending] == [*told, ended]
    else:
        assert seen["status"] is SessionStatus.INTERRUPTED
        assert seen["hooks"] == ["operator_requested"]
        assert seen["task"] is (TaskStatus.RUNNING if task else None)
        assert EventType.TASK_FAILED not in seen["events"]
        assert seen["resumed"] == EventType.SESSION_COMPLETED
        if stopped_by == "same_app":
            assert stopped == EventType.SESSION_INTERRUPTED


async def _ask_and_approve(app: CayuApp, session_id: str, task_id: str | None):
    """Pause a run on an approval, and make the request that grants it."""

    paused = await _collect(
        app.run(
            RunRequest(
                agent_name="worker",
                session_id=session_id,
                task_id=task_id,
                messages=[Message.text("user", "use a tool")],
            )
        )
    )
    asked = next(e for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED).payload
    return ToolApprovalRequest(
        session_id=session_id,
        approval_id=asked["approval_id"],
        tool_round_id=asked["tool_round_id"],
        tool_call_id=asked["tool_call_id"],
        decision=ToolApprovalDecision.APPROVE,
    )


def _lose_the_read_after_the_close(patch, app: CayuApp) -> None:
    store = app._runtime_session_store
    publish, read = store.publish_runtime_publication, store.load_transcript_snapshot
    closed: list[bool] = []

    async def note_the_close(published_id, **options):
        receipt = await publish(published_id, **options)
        if options["request"].kind == "approval-close":
            closed.append(True)
        return receipt

    async def lose_the_read(read_id):
        if closed:
            closed.clear()
            raise OSError("The transcript was not read.")
        return await read(read_id)

    patch.setattr(store, "publish_runtime_publication", note_the_close)
    patch.setattr(store, "load_transcript_snapshot", lose_the_read)


def _lose_a_write(patch, tasks, lost: str) -> None:
    """Lose the task's failure or the session's event, which follow the status."""

    async def lose_the_write(*args, **options):
        raise OSError("The write was lost.")

    async def lose_the_event(*args, **options):
        raise OSError("The write was lost.")
        yield

    if lost == "task_failure":
        patch.setattr(tasks, "fail_task", lose_the_write)
    else:
        patch.setattr(TerminalEventPublication, "publish_recovered", lose_the_event)


@pytest.mark.parametrize(
    ("task", "lost"), [(True, "task_failure"), (True, "session_event"), (False, "session_event")]
)
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_recovery_finishes_a_closed_approvals_failure_lost_after_its_status(
    task, lost, stores, monkeypatch
) -> None:
    """The profile did not change, so nothing but the lost failure asks for the rest."""

    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        hook = _TerminalHook()
        app, other = (_build(sessions, tasks, hook) for _ in range(2))
        try:
            task_id = (await app.create_task(TaskCreate(type="job"))).id if task else None
            approved = await _ask_and_approve(app, session_id, task_id)
            hook.seen.clear()

            with monkeypatch.context() as patch:
                _lose_the_read_after_the_close(patch, app)
                _lose_a_write(patch, tasks, lost)
                with pytest.raises(OSError, match="The write was lost"):
                    await _collect(app.resolve_tool_approval(approved))
            assert (await sessions.load(session_id)).status is SessionStatus.FAILED
            if task:
                expected = TaskStatus.RUNNING if lost == "task_failure" else TaskStatus.FAILED
                assert (await tasks.load_task(task_id)).status is expected

            # A retry says that the failure is not published, and leaves it alone.
            left = (
                await sessions.load(session_id),
                await sessions.load_checkpoint(session_id),
                await _count(sessions, session_id),
            )
            for retrying in (app, other):
                with pytest.raises(SessionStatusConflict, match="recover_incomplete_session"):
                    await _collect(retrying.resolve_tool_approval(approved))
            assert left == (
                await sessions.load(session_id),
                await sessions.load_checkpoint(session_id),
                await _count(sessions, session_id),
            )

            for _ in range(2):
                await other.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id)
                )
            replayed = await _collect(other.resolve_tool_approval(approved))
            assert [event.type for event in replayed] == [
                EventType.SESSION_CHECKPOINTED,
                EventType.SESSION_FAILED,
            ]
            assert (await sessions.load(session_id)).status is SessionStatus.FAILED
            if task:
                assert (await tasks.load_task(task_id)).status is TaskStatus.FAILED
            records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
            ending = {EventType.TASK_FAILED, EventType.SESSION_FAILED}
            told = [EventType.TASK_FAILED] if task else []
            assert [r.event.type for r in records if r.event.type in ending] == [
                *told,
                EventType.SESSION_FAILED,
            ]
            assert hook.seen == ["failed"]
            # Whoever finished the failure also released the invocation it had left.
            checkpoint = await sessions.load_checkpoint(session_id)
            assert active_invocation_execution_profile_is_released(
                active_invocation_execution_profile_from_checkpoint(checkpoint),
                session_id=session_id,
                run_epoch=(await sessions.load(session_id)).run_epoch,
            )
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


def test_closing_at_the_task_failure_keeps_the_event_of_a_closed_approvals_failure(
    monkeypatch,
) -> None:
    async def scenario() -> None:
        sessions, tasks = test_failure_publication_stop._memory()
        session_id = f"s_{uuid4().hex}"
        app = _build(sessions, tasks, _TerminalHook())
        publish = TerminalEventPublication.publish_recovered

        async def finalize_a_workspace_first(self, request):
            # A bound workspace is finalized, and tells so, before the session's event.
            yield Event(type=EventType.ENVIRONMENT_BINDING_FINALIZE_STARTED, session_id=session_id)
            async for event in publish(self, request):
                yield event

        try:
            task_id = (await app.create_task(TaskCreate(type="job"))).id
            approved = await _ask_and_approve(app, session_id, task_id)
            with monkeypatch.context() as patch:
                _lose_the_read_after_the_close(patch, app)
                patch.setattr(
                    TerminalEventPublication, "publish_recovered", finalize_a_workspace_first
                )
                stream = app.resolve_tool_approval(approved)
                async for event in stream:
                    if event.type is EventType.TASK_FAILED:
                        break
                else:
                    raise AssertionError("The task's failure was not told.")
                await stream.aclose()
            records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
            assert EventType.SESSION_FAILED in {record.event.type for record in records}
        finally:
            await app.aclose()

    asyncio.run(scenario())


def _answering(sessions, hook: _TerminalHook) -> CayuApp:
    """An app whose agent asks a person, and calls a tool in the same round."""

    def respond(request: ModelRequest):
        if getattr(request.messages[-1].content[0], "text", "") != "go":
            return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        return [
            ModelStreamEvent.tool_call(id="ask", name="ask_user", arguments={"question": "Q?"}),
            ModelStreamEvent.tool_call(id="act", name="side_effect", arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app = CayuApp(session_store=sessions, enable_logging=False, runtime_hooks=[hook])
    app.register_provider(_StableScriptedProvider(response_factory=respond), default=True)
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model"),
        tools=[UserInputTool(), PureRecordingTool()],
    )
    return app


async def _supersede_an_answer(sessions, monkeypatch, *, start: str, waits: bool) -> dict:
    """Stop a session that an answer has claimed, just before the answer goes on.

    The stop takes the question over, so the answer, or the manual ``recovery`` of
    its lost call, finds its claim gone and fails. The stop's caller either ``waits``
    for that, or has given up by then.
    """

    session_id = f"s_{uuid4().hex}"
    hook = _TerminalHook()
    app, other = (_answering(sessions, hook) for _ in range(2))
    try:
        messages = [Message.text("user", "go")]
        paused = await _collect(
            app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
        )
        asked = next(e for e in paused if e.type is EventType.SESSION_AWAITING_USER_INPUT)
        input_id = asked.payload["input_id"]
        answer = UserInputResponse(session_id=session_id, input_id=input_id, answer="yes")
        recovery = UserInputRecoveryRequest(
            session_id=session_id,
            input_id=input_id,
            answer="yes",
            tool_call_id="act",
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="recorded outside",
        )
        if start == "recovery":
            append = sessions.append_events

            async def lose_the_result(appended_id, events):
                if any(e.type is EventType.TOOL_CALL_COMPLETED for e in events):
                    raise RuntimeError("The tool's event was not stored.")
                await append(appended_id, events)

            with monkeypatch.context() as patch:
                patch.setattr(sessions, "append_events", lose_the_result)
                await _collect(app.resolve_user_input(answer))
        earlier = await _count(sessions, session_id)
        hook.seen.clear()
        with monkeypatch.context() as patch:
            patch.setattr(
                _session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100 if waits else 2
            )
            stop = _Stop(patch, other, session_id, "commits" if waits else "cancels")
            admit = RecoveryCoordinator._admit_user_input_resolution_execution

            async def admit_after_the_stop(self, **options):
                await stop.land()
                if not waits:
                    await asyncio.wait(stop.landed)
                return await admit(self, **options)

            patch.setattr(
                RecoveryCoordinator, "_admit_user_input_resolution_execution", admit_after_the_stop
            )
            stream = (
                app.resolve_user_input(answer)
                if start == "answer"
                else app.recover_user_input(recovery)
            )
            async with asyncio.timeout(60):
                [ran] = await asyncio.gather(_collect(stream), return_exceptions=True)
            stop.run_ended.set()
            await asyncio.gather(*stop.landed, return_exceptions=True)
        assert stop.landed
        seen = {
            **await _what_is_left(sessions, session_id, earlier),
            "run": [event.type for event in ran] if isinstance(ran, list) else repr(ran),
            "hooks": list(hook.seen),
        }
        again = other.resume(
            ResumeRequest(session_id=session_id, messages=[Message.text("user", "go on")])
        )
        [outcome] = await asyncio.gather(_collect(again), return_exceptions=True)
        seen["resumed"] = outcome[-1].type if isinstance(outcome, list) else repr(outcome)
        return seen
    finally:
        await app.aclose()
        await other.aclose()


@pytest.mark.parametrize("waits", [True, False])
@pytest.mark.parametrize("start", ["answer", "recovery"])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_stop_that_supersedes_an_answer_is_published_when_the_answer_fails(
    start, waits, stores, monkeypatch
) -> None:
    sessions, _ = stores
    seen = asyncio.run(_supersede_an_answer(sessions, monkeypatch, start=start, waits=waits))
    assert seen["status"] is SessionStatus.INTERRUPTED
    assert seen["events"][:2] == [
        EventType.INTERACTION_INTERRUPTED,
        EventType.SESSION_INTERRUPTED,
    ]
    assert seen["run"] == seen["events"]
    assert seen["hooks"] == ["operator_requested"]
    assert not seen["decision_owed"]
    assert not {*_MARKERS, "pending_user_input"} & {*seen["checkpoint"]}
    assert seen["resumed"] == EventType.SESSION_COMPLETED


@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_failure_after_the_interaction_closed_leaves_a_stop_alone(published, stores) -> None:
    """With the interaction closed only the status is left, and a stop owns it."""

    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        app = _build(sessions, tasks, _TerminalHook())
        try:
            messages = [Message.text("user", "use a tool")]
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id=session_id, messages=messages))
            )
            if published:
                await _collect(
                    app.interrupt_session(InterruptSessionRequest(session_id=session_id))
                )
            else:
                await sessions.update_status(session_id, SessionStatus.INTERRUPTING)
            stopped = await sessions.load(session_id)
            with pytest.raises(SessionStatusConflict):
                await app._session_finalization.publish_interaction_transition(
                    session=stopped,
                    agent_name="worker",
                    environment_name=None,
                    to_status=SessionStatus.FAILED,
                    run_publishes_stop=True,
                )
            assert (await sessions.load(session_id)).status is stopped.status
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("task", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_recovery_runs_the_failure_hooks_that_a_lost_process_left(
    task, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        hook = _TerminalHook()
        app, other = (_build(sessions, tasks, hook) for _ in range(2))
        publish = app._terminal_event_publication.publish_recovered

        async def lost_before_the_hooks(request):
            async for event in publish(request):
                yield event
                if event.type is EventType.SESSION_FAILED:
                    raise OSError("The process was lost.")

        try:
            task_id = (await app.create_task(TaskCreate(type="job"))).id if task else None
            approved = await _ask_and_approve(app, session_id, task_id)
            hook.seen.clear()
            with monkeypatch.context() as patch:
                _lose_the_read_after_the_close(patch, app)
                patch.setattr(
                    app._terminal_event_publication, "publish_recovered", lost_before_the_hooks
                )
                with pytest.raises(OSError, match="The process was lost"):
                    await _collect(app.resolve_tool_approval(approved))

            told = [EventType.SESSION_CHECKPOINTED, EventType.SESSION_FAILED]
            assert [e.type for e in await _collect(other.resolve_tool_approval(approved))] == told
            assert hook.seen == []
            for _ in range(2):
                await other.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id)
                )
                assert hook.seen == ["failed"]
            assert [e.type for e in await _collect(other.resolve_tool_approval(approved))] == told
            assert hook.seen == ["failed"]
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())
