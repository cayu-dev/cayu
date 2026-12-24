"""Nonblocking reminder scheduling and claimed delivery through the native stores."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.evals.testing import ScriptedModelProvider
from cayu.messages import ToolResultPart
from cayu.providers import ModelStreamEvent
from cayu.resource_access import (
    ResourceAccessDecision,
    ResourceAccessGrant,
    ResourceAccessPolicy,
    execution_access,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, SessionStatus
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope, SessionAccessSelector
from cayu.sessions.invocation import InvocationOriginClaim
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, TaskStatus, requeue_restartable_task
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskClaimLost
from cayu.tasks.scheduling import TaskRescheduleRequest, TaskScheduleConflict
from cayu.tasks.worker import run_task_worker
from cayu.tools.base import ToolContext
from cayu.tools.reminders import (
    REMINDER_TASK_TYPE,
    ReminderDestination,
    ReminderEvent,
    _digest,
    _operation_key,
    reminder_tool,
)

_ARGS = {"at": "2028-01-01T08:00:00-04:00", "note": "check shipment"}
_DUE = datetime(2028, 1, 1, 12, tzinfo=UTC)
_LABELS = {"team": "blue"}


class _Clock:
    now = _DUE - timedelta(hours=1)

    def __call__(self):
        return self.now


class _Provider(ScriptedModelProvider):
    @property
    def execution_profile_identity(self):
        return ExecutionProfileBehaviorIdentity(
            name="example:reminders", behavior_version="1", implementation_version="1"
        )


class _Inbox:
    """One durable thread per application and caller, also after a lost reply."""

    def __init__(self, path: Path):
        self.path = path
        self.destination = ReminderDestination("orders", "blue")
        self.calls: list[ReminderEvent] = []
        self.lose_reply = False

    async def resolve(self, session):
        assert session.labels == _LABELS
        return self.destination

    async def enqueue(self, event: ReminderEvent):
        self.calls.append(event)
        assert event.destination == self.destination
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS inbox (scope, thread, id, instance, note, "
                "PRIMARY KEY(scope, thread, id))"
            )
            key = (event.destination.scope, event.destination.thread_id, event.event_id)
            data = (event.session_instance_id, event.note)
            db.execute("INSERT OR IGNORE INTO inbox VALUES (?,?,?,?,?)", (*key, *data))
            assert (
                db.execute(
                    "SELECT instance,note FROM inbox WHERE scope=? AND thread=? AND id=?", key
                ).fetchone()
                == data
            )
        if self.lose_reply:
            self.lose_reply = False
            raise ConnectionError("reply lost after commit")
        return event.event_id


def _make(sessions, tasks, clock, inbox, *, schedule=True, policy=None, namespace="example"):
    app = CayuApp(
        session_store=sessions,
        task_store=tasks,
        clock=clock,
        enable_logging=False,
        resource_access_policy=policy,
    )
    tool = reminder_tool(app, namespace=namespace, resolve=inbox.resolve, enqueue=inbox.enqueue)
    calls = []

    def respond(request):
        calls.append(request)
        if schedule and len(calls) == 1:
            return [
                ModelStreamEvent.tool_call(id="notify", name="set_reminder", arguments=_ARGS),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]

    app.register_provider(_Provider(response_factory=respond), default=True)
    app.register_agent(AgentSpec(name="orders", model="local"), tools=[tool])
    return app, tool, calls


async def _start(app, **kwargs):
    request = RunRequest(
        agent_name="orders",
        session_id="root",
        messages=[Message.text("user", "start")],
        labels=_LABELS,
        **kwargs,
    )
    events = [e async for e in app.run(request)]
    assert events[-1].type is EventType.SESSION_COMPLETED


async def _resume(app, text):
    request = ResumeRequest(session_id="root", messages=[Message.text("user", text)])
    events = [e async for e in app.resume(request)]
    assert events[-1].type is EventType.SESSION_COMPLETED


async def _claim(tasks):
    task = await tasks.claim_task("worker", TaskQuery(type=REMINDER_TASK_TYPE))
    assert task is not None
    return await tasks.mark_claimed_task_execution_started(
        task.id, "worker", claim_generation=task.claim_generation
    )


def test_sqlite_reminder_survives_two_turns_and_reopen(tmp_path: Path):
    async def scenario():
        clock = _Clock()

        def open_stores():
            return SQLiteSessionStore(tmp_path / "sessions.db"), SQLiteTaskStore(
                tmp_path / "tasks.db", clock=clock, ownership_clock=clock
            )

        sessions, tasks = open_stores()
        inbox = _Inbox(tmp_path / "inbox.db")
        try:
            app, tool, calls = _make(sessions, tasks, clock, inbox)
            async with app:
                await _start(app)
                original = await sessions.load("root")
                assert original and original.status is SessionStatus.COMPLETED
                [result] = [
                    p
                    for m in calls[-1].messages
                    for p in m.content
                    if isinstance(p, ToolResultPart)
                ]
                assert not result.is_error and result.structured
                [row] = await tasks.list_tasks()
                assert row.id == result.structured["event_id"] and row.available_at == _DUE
                assert row.session_id is None and row.restartable and row.schedule
                assert row.invocation.access_labels == _LABELS
                with pytest.raises(TaskScheduleConflict):
                    await app.reschedule_task(
                        TaskRescheduleRequest(
                            task_id=row.id,
                            expected_revision=1,
                            operation_id="move",
                            available_at=_DUE + timedelta(hours=1),
                        )
                    )
                assert await tasks.load_task(row.id) == row
                await _resume(app, "first update")
                await _resume(app, "second update")
                assert len(calls) == 4 and not inbox.calls
                assert await tasks.claim_task("early") is None
        finally:
            await tasks.close()
            await sessions.close()

        sessions, tasks = open_stores()
        try:
            app, tool, calls = _make(sessions, tasks, clock, inbox, schedule=False)
            async with app:
                assert await tasks.claim_task("early") is None
                clock.now = _DUE + timedelta(days=1)
                inbox.lose_reply = True
                handled = await run_task_worker(
                    app,
                    tasks,
                    tool.handle_task,
                    worker_id="worker",
                    max_tasks=1,
                    query=TaskQuery(type=REMINDER_TASK_TYPE),
                )
                assert handled == 1 and not calls
                done = await tasks.load_task(row.id)
                assert (
                    done
                    and done.status is TaskStatus.COMPLETED
                    and done.result == {"event_id": row.id}
                )
                [event, replay] = inbox.calls
                assert event == replay
                assert event.at == _DUE and event.session_instance_id == original.instance_id
                assert await tasks.claim_task("again") is None
                with closing(sqlite3.connect(inbox.path)) as db:
                    [(note,)] = db.execute("SELECT note FROM inbox").fetchall()
                await _resume(app, note)
                final = await sessions.load("root")
                assert final and final.instance_id == original.instance_id
                assert len(calls) == 1
                transcript = await sessions.load_transcript("root")
                assert [m.content[0].text for m in transcript if m.role == "user"] == [
                    "start",
                    "first update",
                    "second update",
                    _ARGS["note"],
                ]
        finally:
            await tasks.close()
            await sessions.close()

    asyncio.run(scenario())


def test_lost_acknowledgements_and_exact_replay(tmp_path: Path):
    async def scenario():
        clock = _Clock()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, tool, _ = _make(InMemorySessionStore(), tasks, clock, inbox)
        real = tool.run
        contexts = []

        async def replay(ctx, args):
            contexts.append(ctx)
            with pytest.raises(ResourceAccessDenied):
                await real(ctx, {**args, "note": "changed"})
            create = app.create_task

            async def lost_reply(request):
                await create(request)
                raise ConnectionError("reply lost after schedule creation")

            with patch.object(app, "create_task", side_effect=lost_reply):
                recovered = await real(ctx, args)
            first, second = await asyncio.gather(real(ctx, args), real(ctx, args))
            assert first == second == recovered
            return first

        async with app:
            with patch.object(tool, "run", side_effect=replay):
                await _start(app)
            [row] = await tasks.list_tasks()
            # The key must still find operations written before a restart.
            key = f"reminder.v1:{_digest(contexts[0].idempotency_key)}"
            assert await app.session_store.load_session_operation("root", key) is not None
            transcript = await app.session_store.load_transcript("root")
            assert any(
                isinstance(p, ToolResultPart) and not p.is_error
                for m in transcript
                for p in m.content
            )
            with pytest.raises(ResourceAccessDenied):
                await real(contexts[0], _ARGS)
            clock.now = _DUE
            task = await _claim(tasks)
            inbox.lose_reply = True
            await tool.handle_task(app, task, "worker")
            current = await tasks.load_task(row.id)
            assert current and current.status is TaskStatus.COMPLETED
            assert len(inbox.calls) == 2 and inbox.calls[0] == inbox.calls[1]
            with closing(sqlite3.connect(inbox.path)) as db:
                assert db.execute("SELECT count(*) FROM inbox").fetchone() == (1,)
            with pytest.raises(TaskClaimLost):
                await tool.handle_task(app, task, "worker")
            assert len(inbox.calls) == 2

    asyncio.run(scenario())


def test_refuse_forged_changed_and_replaced_targets(tmp_path: Path):
    async def scenario():
        clock = _Clock()
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, tool, _ = _make(sessions, tasks, clock, inbox)
        async with app:
            ctx = ToolContext(session_id="root")
            with pytest.raises(ResourceAccessDenied):
                await tool.run(ctx, _ARGS)
            for args in (
                {**_ARGS, "at": "2028-01-01T00:00:00"},
                {**_ARGS, "note": " "},
                {**_ARGS, "target": "other"},
            ):
                assert (await tool.run(ctx, args)).is_error
            await _start(app)
            clock.now = _DUE
            task = await _claim(tasks)
            for updates in (
                {"type": "other"},
                {"input": {}},
                {"input": {**task.input, "at": "invalid"}},
                {"input": {**task.input, "note": None}},
                {"input": {**task.input, "note": "altered"}},
            ):
                with pytest.raises(ResourceAccessDenied):
                    await tool.handle_task(app, task.model_copy(update=updates), "worker")
            other = reminder_tool(
                app, namespace="other", resolve=inbox.resolve, enqueue=inbox.enqueue
            )
            with pytest.raises(ResourceAccessDenied):
                await other.handle_task(app, task, "worker")
            session = await sessions.load("root")
            assert session
            forged, _ = await tool._request(session, "a" * 64, _DUE, "forged")
            await app.create_task(forged)
            unproven = await _claim(tasks)
            with pytest.raises(ResourceAccessDenied):
                await tool.handle_task(app, unproven, "worker")
            previous = inbox.destination
            inbox.destination = ReminderDestination("other", "blue")
            with pytest.raises(ResourceAccessDenied):
                await tool.handle_task(app, task, "worker")
            inbox.destination = previous
            other_tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
            other_app, other, _ = _make(
                InMemorySessionStore(), other_tasks, clock, inbox, namespace="second"
            )
            async with other_app:
                await _start(other_app)
                [other_row] = await other_tasks.list_tasks()
                assert other_row.id != task.id
                with pytest.raises(ResourceAccessDenied):
                    await other.handle_task(other_app, task, "worker")
            await sessions.delete_session("root")
            await _start(app)
            with pytest.raises(ResourceAccessDenied):
                await tool.handle_task(app, task, "worker")
            assert not inbox.calls

    asyncio.run(scenario())


class _Policy(ResourceAccessPolicy):
    authority = "example"
    rules = (SessionAccessRule(allow_all=True),)
    full = SessionAccessScope(
        read=rules, create=rules, execute=rules, inspect_state=rules, modify=rules
    )
    tasks = full

    async def resolve(self, subject):
        return ResourceAccessGrant(sessions=self.full, tasks=self.tasks)


def test_distinct_task_grants_checked_at_creation_and_delivery(tmp_path: Path):
    async def scenario():
        for allowed in (False, True):
            clock = _Clock()
            policy = _Policy()
            if not allowed:
                policy.tasks = SessionAccessScope()
            tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
            sessions = InMemorySessionStore()
            inbox = _Inbox(tmp_path / "inbox.db")
            app, tool, _ = _make(sessions, tasks, clock, inbox, policy=policy)
            async with app:
                scoped = await app.access("member")
                await _start(scoped)
                if not allowed:
                    assert not await tasks.list_tasks()
                    continue
                [row] = await tasks.list_tasks()
                binding = row.invocation.resource_access
                assert binding is not None
                clock.now = _DUE
                task = await _claim(tasks)
                with pytest.raises(ResourceAccessDenied):
                    await tool.handle_task(app, task, "worker")
                async with execution_access(binding, policy, _LABELS, kind="tasks"):
                    policy.tasks = SessionAccessScope()
                    with pytest.raises(PermissionError):
                        await tool.handle_task(app, task, "worker")
                assert not inbox.calls
                policy.tasks = policy.full
                async with execution_access(binding, policy, _LABELS, kind="tasks"):
                    await tool.handle_task(app, task, "worker")
                assert len(inbox.calls) == 1

    asyncio.run(scenario())


def test_attributed_origin_cannot_be_silently_dropped(tmp_path: Path):
    async def scenario():
        clock = _Clock()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, _, _ = _make(InMemorySessionStore(), tasks, clock, inbox)
        async with app:
            await _start(app, invocation_origin=InvocationOriginClaim(subject="member"))
            assert not await tasks.list_tasks()

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["revision", "wider", "narrower"])
def test_reminders_keep_original_binding_across_turns(tmp_path, change):
    class Policy(_Policy):
        version = 1 if change == "revision" else 0

        async def resolve(self, subject):
            return ResourceAccessDecision(await super().resolve(subject), self.version)

    async def scenario():
        policy = Policy()
        blue = (
            SessionAccessRule(selectors=(SessionAccessSelector(key="team", values=("blue",)),)),
        )
        limited = SessionAccessScope(read=blue, create=blue, execute=blue)
        if change == "wider":
            policy.tasks = limited
        clock = _Clock()
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, tool, calls = _make(sessions, tasks, clock, inbox, policy=policy)
        async with app:
            await _start(await app.access("member"))
            binding = (await sessions.load("root")).invocation.resource_access
            assert binding is not None
            if change == "revision":
                policy.version += 1
            else:
                policy.tasks = limited if change == "narrower" else policy.full
            calls.clear()
            await _resume(await app.access("member"), "another reminder")
            rows = await tasks.list_tasks()
            assert len(rows) == 2 and all(row.invocation.resource_access == binding for row in rows)
            clock.now = _DUE
            await run_task_worker(app, tasks, tool.handle_task, worker_id="worker", max_tasks=2)
            assert len(inbox.calls) == 2
            assert {e.event_id for e in inbox.calls} == {row.id for row in rows}

    asyncio.run(scenario())


@pytest.mark.parametrize("deny", ["admission", "current", "resolver", "create"])
def test_missing_task_permission_prevents_proof_and_receipt(tmp_path, deny):
    async def scenario():
        policy = _Policy()
        create_only = SessionAccessScope(read=policy.rules, create=policy.rules)
        if deny == "admission":
            policy.tasks = create_only
        clock = _Clock()
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, tool, calls = _make(sessions, tasks, clock, inbox, policy=policy)

        async def resolve(session):
            if deny == "resolver":
                policy.tasks = create_only
            return await inbox.resolve(session)

        async with app:
            actor = await app.access("member")
            policy.tasks = policy.full
            if deny == "current":
                policy.tasks = create_only
            elif deny == "create":
                policy.tasks = SessionAccessScope(read=policy.rules, execute=policy.rules)
            with (
                patch.object(tool, "run", wraps=tool.run) as run,
                patch.object(tool, "_resolve", resolve),
            ):
                await _start(actor)
            [part] = [
                p for m in calls[-1].messages for p in m.content if isinstance(p, ToolResultPart)
            ]
            assert part.is_error and not await tasks.list_tasks() and not inbox.calls
            [call] = run.await_args_list
            key = _operation_key(_digest(call.args[0].idempotency_key))
            assert await sessions.load_session_operation("root", key) is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "stamp",
    [
        "2028-01-01T14:00:00+01:60",
        "2028-01-01T12:00:00-24:00",
        "2028-01-01T12:00:00.0000009Z",
        "2028-01-01T12:00:00.1234567-04:00",
        "2028-01-01T12:30.5Z",
    ],
)
def test_invalid_instant_leaves_no_proof_or_task(tmp_path, monkeypatch, stamp):
    async def scenario():
        clock = _Clock()
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        app, tool, calls = _make(sessions, tasks, clock, _Inbox(tmp_path / "inbox.db"))
        monkeypatch.setitem(_ARGS, "at", stamp)
        async with app:
            with patch.object(tool, "run", wraps=tool.run) as run:
                await _start(app)
            [part] = [
                p for m in calls[-1].messages for p in m.content if isinstance(p, ToolResultPart)
            ]
            assert part.is_error and not await tasks.list_tasks()
            [call] = run.await_args_list
            key = _operation_key(_digest(call.args[0].idempotency_key))
            assert await sessions.load_session_operation("root", key) is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("stamp", "microseconds"),
    [
        ("2028-01-01T12:00:09Z", 0),
        ("2028-01-01T17:45:09.123456+05:45", 123456),
        ("2028-01-01T08:30:09.1-03:30", 100000),
        ("2028-01-01T12:00:09.000001Z", 1),
    ],
)
def test_reminder_keeps_exact_future_instant(tmp_path, monkeypatch, stamp, microseconds):
    async def scenario():
        clock = _Clock()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        inbox = _Inbox(tmp_path / "inbox.db")
        app, tool, calls = _make(InMemorySessionStore(), tasks, clock, inbox)
        monkeypatch.setitem(_ARGS, "at", stamp)
        due = _DUE + timedelta(seconds=9, microseconds=microseconds)
        async with app:
            await _start(app)
            [task] = await tasks.list_tasks()
            [part] = [
                p for m in calls[-1].messages for p in m.content if isinstance(p, ToolResultPart)
            ]
            assert not part.is_error and part.structured["at"] == due.isoformat()
            assert task.available_at == due
            clock.now = due - timedelta.resolution
            assert await tasks.claim_task("early") is None
            clock.now = due
            await tool.handle_task(app, await _claim(tasks), "worker")
            [event] = inbox.calls
            assert event.at == due and event.event_id == task.id
            assert (await tasks.load_task(task.id)).status is TaskStatus.COMPLETED

    asyncio.run(scenario())


@pytest.mark.parametrize("committed", [False, True])
def test_host_requeues_live_reminder_after_inbox_outage(tmp_path, sqlite_resources, committed):
    async def scenario():
        clock = _Clock()
        inbox = _Inbox(tmp_path / "inbox.db")
        attempts = []

        async def unavailable(event):
            attempts.append(event)
            if committed:
                await inbox.enqueue(event)
            raise ConnectionError("inbox unavailable")

        async with sqlite_resources as resources:
            tasks = resources.own(
                SQLiteTaskStore(resources.path(), clock=clock, ownership_clock=clock)
            )
            app, tool, _ = _make(InMemorySessionStore(), tasks, clock, inbox, policy=_Policy())
            async with app:
                await _start(await app.access("member"))
                clock.now = _DUE
                task = await _claim(tasks)
                binding = task.invocation.resource_access
                async with execution_access(
                    binding, app.resource_access_policy, _LABELS, kind="tasks"
                ):
                    with (
                        patch.object(tool, "_enqueue", unavailable),
                        pytest.raises(ConnectionError),
                    ):
                        await tool.handle_task(app, task, "worker")
                first, second = attempts
                assert first == second and first.event_id == task.id
                assert inbox.path.exists() is committed
                pending = await requeue_restartable_task(tasks, task, "worker")
                assert pending.status is TaskStatus.PENDING and pending.schedule == task.schedule
                await run_task_worker(app, tasks, tool.handle_task, worker_id="next", max_tasks=1)
                [done] = await tasks.list_tasks()
                assert done.status is TaskStatus.COMPLETED and done.id == task.id
                assert done.invocation.resource_access == binding and inbox.calls[-1] == first
                with closing(sqlite3.connect(inbox.path)) as db:
                    assert db.execute("SELECT id FROM inbox").fetchall() == [(task.id,)]

    asyncio.run(scenario())
