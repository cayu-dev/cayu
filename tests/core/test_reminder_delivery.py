"""Reminder schedule integrity, creation receipts and permanent session closure."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import timedelta
from unittest.mock import patch

import pytest
from tests.core.test_reminders import (
    _ARGS,
    _DUE,
    _Clock,
    _Inbox,
    _make,
    _Policy,
    _Provider,
    _resume,
    _start,
)

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest
from cayu.messages import ToolResultPart
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore, SessionStatus
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions._access_rules import SessionAccessScope
from cayu.storage import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    run_task_worker_until_idle,
)
from cayu.tasks.scheduling import (
    TaskRescheduleRequest,
    TaskScheduleCancelRequest,
    TaskScheduleConflict,
    TaskSchedulePolicy,
)
from cayu.tools import UserInputTool
from cayu.tools.reminders import REMINDER_TASK_TYPE, reminder_tool


async def _deliver(app, tasks, tool):
    result = await run_task_worker_until_idle(
        app, tasks, tool.handle_task, worker_id="worker", query=TaskQuery(type=REMINDER_TASK_TYPE)
    )
    assert result.handled == 1


@pytest.mark.parametrize("minutes", [-15, 0, 15])
def test_reminder_rejects_schedule_edit_without_losing_delivery(tmp_path, minutes):
    async def scenario():
        clock = _Clock()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, tool, _ = _make(InMemorySessionStore(), tasks, clock, inbox)
        async with app:
            await _start(app)
            [row] = await tasks.list_tasks()
            events = await tasks.list_task_schedule_events(row.id)
            request = TaskRescheduleRequest(
                task_id=row.id,
                operation_id="move",
                expected_revision=1,
                available_at=_DUE + timedelta(minutes=minutes),
            )
            with pytest.raises(TaskScheduleConflict):
                await app.reschedule_task(request)
            with pytest.raises(TaskScheduleConflict):
                await tasks.reschedule_task(request)
            assert await tasks.load_task(row.id) == row
            assert await tasks.list_task_schedule_events(row.id) == events
            clock.now = _DUE - timedelta.resolution
            assert await tasks.claim_task("early") is None
            clock.now = _DUE
            await _deliver(app, tasks, tool)
            [event] = inbox.calls
            assert event.event_id == row.id and event.at == _DUE
            assert (await tasks.load_task(row.id)).status == TaskStatus.COMPLETED

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("task_id", "task_type"),
    [("ordinary", REMINDER_TASK_TYPE), ("reminder-" + "a" * 64, "job")],
)
def test_reminder_cancellation_and_ordinary_reschedule_still_work(tmp_path, task_id, task_type):
    async def scenario():
        clock = _Clock()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, _, _ = _make(InMemorySessionStore(), tasks, clock, inbox)
        async with app:
            await _start(app)
            [row] = await tasks.list_tasks()
            await app.cancel_scheduled_task(
                TaskScheduleCancelRequest(
                    task_id=row.id, operation_id="cancel", expected_revision=1
                )
            )
            assert (await tasks.load_task(row.id)).status == TaskStatus.CANCELLED
            other = await app.create_task(
                TaskCreate(
                    task_id=task_id,
                    type=task_type,
                    available_at=_DUE,
                    schedule_policy=TaskSchedulePolicy(),
                )
            )
            later = _DUE + timedelta(hours=1)
            receipt = await app.reschedule_task(
                TaskRescheduleRequest(
                    task_id=other.id, operation_id="move", expected_revision=1, available_at=later
                )
            )
            assert receipt.available_at == later and receipt.schedule.revision == 2
            clock.now = _DUE
            assert await tasks.claim_task("worker") is None and not inbox.calls

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["create", "lookup", "scoped", "revoked", "missing", "unrelated"])
def test_reminder_reads_back_only_ambiguous_native_writes(tmp_path, sqlite_resources, fault):
    async def scenario():
        clock = _Clock()
        async with sqlite_resources as resources:
            tasks = resources.own(
                SQLiteTaskStore(resources.path(), clock=clock, ownership_clock=clock)
            )
            inbox = _Inbox(tmp_path / "inbox.db")
            policy = _Policy()
            app, tool, calls = _make(InMemorySessionStore(), tasks, clock, inbox, policy=policy)
            async with app:
                actor = await app.access("member") if fault in {"scoped", "revoked"} else app
                method = "load_invocation_snapshot" if fault == "lookup" else "_create_task"
                original = getattr(tasks, method)

                async def interrupted(*args, **kwargs):
                    if fault != "missing":
                        await original(*args, **kwargs)
                    if fault == "revoked":
                        policy.tasks = SessionAccessScope()
                    error = sqlite3.OperationalError("store failure")
                    error.sqlite_errorname = (
                        "SQLITE_BUSY" if fault == "unrelated" else "SQLITE_IOERR_READ"
                    )
                    raise error

                with (
                    patch.object(tasks, method, side_effect=interrupted) as invoked,
                    patch.object(tasks, "load_task", wraps=tasks.load_task) as read,
                ):
                    await _start(actor)
                invoked.assert_awaited_once()
                if fault in {"unrelated", "revoked"}:
                    read.assert_not_awaited()
                else:
                    read.assert_awaited_once()
                    if fault == "scoped":
                        assert read.await_args.kwargs["_access_bounds"] is not None
                [part] = [
                    p
                    for m in calls[-1].messages
                    for p in m.content
                    if isinstance(p, ToolResultPart)
                ]
                if fault == "missing":
                    assert part.is_error and not await tasks.list_tasks()
                    return
                [row] = await tasks.list_tasks()
                if fault in {"unrelated", "revoked"}:
                    assert part.is_error
                    return
                assert not part.is_error and part.structured["event_id"] == row.id
                assert (row.invocation.resource_access is not None) == (fault == "scoped")
                clock.now = _DUE
                await _deliver(app, tasks, tool)
                [event] = inbox.calls
                assert event.event_id == row.id

    asyncio.run(scenario())


@pytest.mark.parametrize("closed", [True, False])
def test_reminder_distinguishes_abandonment_from_failed_turn(tmp_path, closed):
    async def scenario():
        clock = _Clock()
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app = CayuApp(session_store=sessions, task_store=tasks, clock=clock, enable_logging=False)
        tool = reminder_tool(app, namespace="example", resolve=inbox.resolve, enqueue=inbox.enqueue)
        batches = iter(
            [
                [
                    ModelStreamEvent.tool_call(id="notify", name="set_reminder", arguments=_ARGS),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [ModelStreamEvent.text_delta("scheduled"), ModelStreamEvent.completed()],
                [
                    ModelStreamEvent.tool_call(
                        id="ask", name="ask_user", arguments={"question": "Continue?"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
                if closed
                else [ModelStreamEvent.error("provider unavailable"), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("received"), ModelStreamEvent.completed()],
            ]
        )
        app.register_provider(
            _Provider(response_factory=lambda request: next(batches)), default=True
        )
        app.register_agent(AgentSpec(name="orders", model="local"), tools=[tool, UserInputTool()])
        async with app:
            await _start(app)
            [row] = await tasks.list_tasks()
            request = ResumeRequest(session_id="root", messages=[Message.text("user", "update")])
            events = [event async for event in app.resume(request)]
            if closed:
                assert events[-1].type is EventType.SESSION_INTERRUPTED
                await app.close_session("root", reason="Conversation ended.")
            assert (await sessions.load("root")).status is SessionStatus.FAILED
            checkpoint = await sessions.load_checkpoint("root")
            assert (ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {})) == closed
            clock.now = _DUE
            await _deliver(app, tasks, tool)
            current = await tasks.load_task(row.id)
            if closed:
                assert not inbox.calls and current.status is TaskStatus.FAILED
            else:
                [event] = inbox.calls
                assert current.status is TaskStatus.COMPLETED
                await _resume(app, event.note)

    asyncio.run(scenario())
