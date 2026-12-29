"""A failure that its owner is still publishing belongs to that owner."""

from __future__ import annotations

import asyncio
import contextvars
from uuid import uuid4

import pytest
from tests.core import test_failure_publication_stop
from tests.core.test_continuation_failure_stop import (
    _ask_and_approve,
    _lose_a_write,
    _lose_the_read_after_the_close,
)
from tests.core.test_failure_publication_stop import _break_or_answer, _build, _TerminalHook
from tests.core.test_sleep_until import _collect, _StableScriptedProvider
from tests.runtime.runtime_tool_support import SideEffectTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import ToolApprovalRecoveryOutcome
from cayu.runtime import _failure_ownership
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    SessionExecutionInProgress,
    SessionRunEnding,
)
from cayu.tasks import DispatchRequest, TaskCreate
from cayu.tasks.records import TaskStatus
from cayu.tools.rounds import ToolRoundRecoveryRequest

# The stores a test runs on: sessions and tasks, for each backend.
sqlite_paths = test_failure_publication_stop.sqlite_paths
postgres_schema = test_failure_publication_stop.postgres_schema
stores = test_failure_publication_stop.stores


def _go_on(app, session_id: str):
    return app.resume(
        ResumeRequest(session_id=session_id, messages=[Message.text("user", "go on")])
    )


async def _goes_on(app, session_id: str, *, task: bool) -> None:
    """The failed invocation is released, so the next turn is not fenced."""

    if task:
        # The session of a failed task goes on only with a task of its own.
        again = await app.create_task(TaskCreate(type="job", session_id=session_id))
        messages = [Message.text("user", "go on")]
        turn = app.dispatch_inline(
            DispatchRequest(session_id=session_id, task_id=again.id, messages=messages)
        )
    else:
        turn = _go_on(app, session_id)
    assert (await _collect(turn))[-1].type is EventType.SESSION_COMPLETED


@pytest.mark.parametrize("taken_by", ["retry", "recovery", "resume"])
@pytest.mark.parametrize("from_app", ["another_app", "same_app"])
@pytest.mark.parametrize("task", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_nobody_takes_over_a_failure_that_its_owner_still_publishes(
    task, from_app, taken_by, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        hook = _TerminalHook()
        app, other = (_build(sessions, tasks, hook) for _ in range(2))
        caller = contextvars.copy_context()
        taker = other if from_app == "another_app" else app
        taken: list[object] = []
        try:
            task_id = (await app.create_task(TaskCreate(type="job"))).id if task else None
            approved = await _ask_and_approve(app, session_id, task_id)
            hook.seen.clear()

            async def take_over():
                if taken_by == "retry":
                    return await _collect(taker.resolve_tool_approval(approved))
                if taken_by == "resume":
                    return await _collect(_go_on(taker, session_id))
                return await taker.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id)
                )

            with monkeypatch.context() as patch:
                _lose_the_read_after_the_close(patch, app)
                store = app._runtime_session_store
                move = store.transition_status

                async def move_and_be_overtaken(moved_id, **options):
                    moved = await move(moved_id, **options)
                    if options["to_status"] is SessionStatus.FAILED and not taken:
                        taken.append(None)
                        # Another caller, so it does not inherit the owner's fence.
                        overtaking = asyncio.create_task(take_over(), context=caller.copy())
                        taken[:] = await asyncio.gather(overtaking, return_exceptions=True)
                    return moved

                patch.setattr(store, "transition_status", move_and_be_overtaken)
                async with asyncio.timeout(60):
                    [ran] = await asyncio.gather(
                        _collect(app.resolve_tool_approval(approved)), return_exceptions=True
                    )
            assert isinstance(ran, list), repr(ran)
            assert EventType.SESSION_FAILED in {event.type for event in ran}
            [outcome] = taken
            if taken_by == "retry":
                assert isinstance(outcome, SessionStatusConflict)
                assert "recover_incomplete_session" in str(outcome)
            elif taken_by == "recovery":
                skipped = IncompleteSessionRecoveryAction.SKIPPED_ACTIVE
                if from_app == "another_app":
                    skipped = IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER
                assert outcome.actions == (skipped,)
            else:
                assert isinstance(outcome, SessionRunEnding)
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
            await _goes_on(other, session_id, task=task)
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["task_failure", "session_event"])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_recovery_in_another_process_finishes_a_failure_its_owner_gave_up(
    lost, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        hook = _TerminalHook()
        app, other = (_build(sessions, tasks, hook) for _ in range(2))
        try:
            task_id = (await app.create_task(TaskCreate(type="job"))).id
            approved = await _ask_and_approve(app, session_id, task_id)
            with monkeypatch.context() as patch:
                _lose_the_read_after_the_close(patch, app)
                _lose_a_write(patch, tasks, lost)
                with pytest.raises(OSError, match="The write was lost"):
                    await _collect(app.resolve_tool_approval(approved))
            # The first process lives on, and its run has ended.
            monkeypatch.setattr(_failure_ownership, "process_owner_id", lambda: "another")
            recovered = await other.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id)
            )
            assert recovered.actions == (IncompleteSessionRecoveryAction.FAILED,)
            await _goes_on(other, session_id, task=True)
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


async def _stored(sessions, session_id: str) -> tuple:
    records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
    session = await sessions.load(session_id)
    checkpoint = await sessions.load_checkpoint(session_id)
    return session.status, session.run_epoch, checkpoint, [r.event.id for r in records]


@pytest.mark.parametrize("asked", ["retry", "recovery"])
@pytest.mark.parametrize("from_app", ["another_app", "same_app"])
@pytest.mark.parametrize("ended", ["failed", "completed"])
@pytest.mark.parametrize("task", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_an_old_approval_leaves_a_later_turn_alone(
    task, ended, from_app, asked, stores, monkeypatch
) -> None:
    """The later turn is live, before its own task starts, and then over."""

    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        app, other = (_build(sessions, tasks, _TerminalHook()) for _ in range(2))
        caller = contextvars.copy_context()
        asker = other if from_app == "another_app" else app

        async def ask():
            if asked == "retry":
                return await _collect(asker.resolve_tool_approval(approved))
            # Without the inactivity bound a recovery takes any run, by contract.
            return await asker.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
            )

        try:
            task_id = (await app.create_task(TaskCreate(type="job"))).id if task else None
            approved = await _ask_and_approve(app, session_id, task_id)
            with monkeypatch.context() as patch:
                if ended == "failed":
                    _lose_the_read_after_the_close(patch, app)
                await _collect(app.resolve_tool_approval(approved))
            assert (await sessions.load(session_id)).status == ended
            told = [EventType.SESSION_CHECKPOINTED]
            if ended == "failed":
                told.append(EventType.SESSION_FAILED)

            if task:
                again = await app.create_task(TaskCreate(type="job", session_id=session_id))
                messages = [Message.text("user", "go on")]
                turn = app.dispatch_inline(
                    DispatchRequest(session_id=session_id, task_id=again.id, messages=messages)
                )
            else:
                turn = _go_on(app, session_id)
            async for event in turn:
                if event.type is EventType.SESSION_RESUMED:
                    break
            before = await _stored(sessions, session_id)
            asking = asyncio.create_task(ask(), context=caller.copy())
            [outcome] = await asyncio.gather(asking, return_exceptions=True)
            if asked == "recovery":
                skipped = {
                    IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
                    IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
                }
                assert outcome.actions[0] in skipped
            elif task and ended == "failed":
                assert [event.type for event in outcome] == told
            else:
                assert isinstance(outcome, SessionExecutionInProgress)
            assert await _stored(sessions, session_id) == before
            assert [event async for event in turn][-1].type is EventType.SESSION_COMPLETED

            before = await _stored(sessions, session_id)
            asking = asyncio.create_task(ask(), context=caller.copy())
            [outcome] = await asyncio.gather(asking, return_exceptions=True)
            if asked == "retry":
                assert [event.type for event in outcome] == told
            assert await _stored(sessions, session_id) == before
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_recovering_a_later_turn_now_leaves_the_old_approvals_failure_alone(
    stores, monkeypatch
) -> None:
    """Without the inactivity bound recovery takes the live run, and only that run."""

    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        app, other = (_build(sessions, tasks, _TerminalHook()) for _ in range(2))
        caller = contextvars.copy_context()
        try:
            old = await app.create_task(TaskCreate(type="job"))
            approved = await _ask_and_approve(app, session_id, old.id)
            with monkeypatch.context() as patch:
                _lose_the_read_after_the_close(patch, app)
                await _collect(app.resolve_tool_approval(approved))
            failed = await tasks.load_task(old.id)
            again = await app.create_task(TaskCreate(type="job", session_id=session_id))
            messages = [Message.text("user", "go on")]
            turn = app.dispatch_inline(
                DispatchRequest(session_id=session_id, task_id=again.id, messages=messages)
            )
            async for event in turn:
                if event.type is EventType.SESSION_RESUMED:
                    break
            _, _, _, before = await _stored(sessions, session_id)
            request = IncompleteSessionRecoveryRequest(session_id=session_id)
            recovered = await asyncio.create_task(
                other.recover_incomplete_session(request), context=caller.copy()
            )
            assert recovered.actions == (IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED,)
            records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
            added = {record.event.type for record in records if record.event.id not in before}
            assert not added & {EventType.SESSION_FAILED, EventType.TASK_FAILED}
            assert await tasks.load_task(old.id) == failed
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("taken_by", ["manual_recovery", "recovery", "resume"])
@pytest.mark.parametrize("task", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_nobody_takes_an_open_round_from_a_failure_that_is_still_published(
    task, taken_by, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        app, other = (
            CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
            for _ in range(2)
        )
        for each in (app, other):
            each.register_provider(
                _StableScriptedProvider(response_factory=_break_or_answer), default=True
            )
            each.register_agent(
                AgentSpec(name="worker", model="scripted-model"), tools=[SideEffectTool()]
            )
        caller = contextvars.copy_context()
        taken: list[object] = []

        async def take_over():
            if taken_by == "recovery":
                return await other.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id)
                )
            if taken_by == "resume":
                return await _collect(_go_on(other, session_id))
            pending = (await sessions.load_checkpoint(session_id))["pending_tool_round"]
            return await _collect(
                other.recover_tool_round(
                    ToolRoundRecoveryRequest(
                        session_id=session_id,
                        round_id=pending["tool_round_id"],
                        tool_call_id=pending["tool_calls"][0]["tool_call_id"],
                        outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                        message="recorded outside",
                    )
                )
            )

        publish = app._session_finalization.publish_sibling_interaction_transition

        async def publish_and_be_overtaken(**options):
            published = await publish(**options)
            if options["to_status"] is SessionStatus.FAILED and not taken:
                overtaking = asyncio.create_task(take_over(), context=caller.copy())
                taken[:] = await asyncio.gather(overtaking, return_exceptions=True)
            return published

        append = sessions.append_events

        async def lose_the_result(appended_id, events):
            if any(event.type is EventType.TOOL_CALL_COMPLETED for event in events):
                raise RuntimeError("The tool's event was not stored.")
            await append(appended_id, events)

        try:
            task_id = (await app.create_task(TaskCreate(type="job"))).id if task else None
            with monkeypatch.context() as patch:
                patch.setattr(sessions, "append_events", lose_the_result)
                patch.setattr(
                    app._session_finalization,
                    "publish_sibling_interaction_transition",
                    publish_and_be_overtaken,
                )
                request = RunRequest(
                    agent_name="worker",
                    session_id=session_id,
                    task_id=task_id,
                    messages=[Message.text("user", "use a tool")],
                )
                async with asyncio.timeout(60):
                    [ran] = await asyncio.gather(_collect(app.run(request)), return_exceptions=True)
            assert isinstance(ran, list), repr(ran)
            assert ran[-1].type is EventType.SESSION_FAILED
            if task:
                assert (await tasks.load_task(task_id)).status is TaskStatus.FAILED
            [outcome] = taken
            if taken_by == "recovery":
                assert outcome.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
            elif taken_by == "resume":
                assert isinstance(outcome, SessionRunEnding)
            else:
                assert isinstance(outcome, SessionRunFenced)
            await _goes_on(other, session_id, task=task)
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())
