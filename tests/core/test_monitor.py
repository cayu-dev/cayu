"""A monitor binds one read to its original conversation and tool execution."""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.messages import ToolResultPart
from cayu.providers import DEMO_MODEL, DemoModelProvider, ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.tasks import (
    InMemoryTaskStepStore,
    InMemoryTaskStore,
    TaskQuery,
    TaskStatus,
    run_task_worker,
    run_task_worker_until_idle,
)
from cayu.tasks.records import TaskClaimLost
from cayu.tools.base import ToolContext
from cayu.tools.monitor import MONITOR_TASK_TYPE, monitor_tool
from cayu.tools.reminders import ReminderDestination

ARGS = {"command": "read status"}
QUERY = TaskQuery(type=MONITOR_TASK_TYPE)


class Host:
    def __init__(self, *outputs, interval=1, checks=3):
        self.now = datetime(2028, 1, 1, tzinfo=UTC)
        self.skew = timedelta()
        self.tasks = InMemoryTaskStore(clock=self.clock, ownership_clock=self.clock)
        self.app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=self.tasks,
            task_step_store=InMemoryTaskStepStore(),
            clock=lambda: self.clock() + self.skew,
            enable_logging=False,
        )
        self.samples = iter(outputs)
        self.reads = 0
        self.messages = []
        self.outages = 0
        self.route_error = None
        self.destination = ReminderDestination("thread", "orders")
        self.tool = monitor_tool(
            self.app,
            namespace="test",
            resolve=self.resolve,
            read=self.read,
            enqueue=self.enqueue,
            interval_seconds=interval,
            timeout_seconds=1,
            max_checks=checks,
            max_bytes=6,
        )
        self.provider = DemoModelProvider(
            [ModelStreamEvent.tool_call(name="monitor", arguments=ARGS), "done"]
        )
        self.app.register_provider(self.provider, default=True)
        self.app.register_agent(AgentSpec(name="observer", model=DEMO_MODEL), tools=[self.tool])

    def clock(self):
        return self.now

    async def resolve(self, session):
        assert session.id == "root"
        if self.route_error is not None:
            raise self.route_error
        return self.destination

    async def read(self, session, command):
        assert session.id == "root" and command == ARGS["command"]
        self.reads += 1
        value = next(self.samples)
        if isinstance(value, Exception):
            raise value
        return value

    async def enqueue(self, event):
        self.messages.append(event)
        if len(self.messages) <= self.outages:
            raise ConnectionError("Inbox unavailable")
        return event.event_id

    async def start(self, session_id="root"):
        request = RunRequest(
            agent_name="observer",
            session_id=session_id,
            messages=[Message.text("user", "Watch the status.")],
        )
        events = [e async for e in self.app.run(request)]
        assert events[-1].type == EventType.SESSION_COMPLETED

    async def register(self, session_id="root"):
        await self.start(session_id)
        transcript = await self.app.session_store.load_transcript(session_id)
        (result,) = [p for m in transcript for p in m.content if isinstance(p, ToolResultPart)]
        return result

    async def poll(self, seconds=1):
        self.now += timedelta(seconds=seconds)
        await run_task_worker_until_idle(
            self.app,
            self.tasks,
            self.tool.handle_task,
            worker_id="worker",
            query=self.tool.query,
            max_tasks=1,
        )
        (row,) = await self.tasks.list_tasks(QUERY)
        return row


def test_baseline_before_return_and_exact_replay():
    async def scenario():
        host = Host("", "ready")
        host.outages = 2
        original = host.tool.run

        async def replay(ctx, args):
            receipt = await original(ctx, args)
            assert host.reads == 1
            assert await original(ctx, args) == receipt
            with pytest.raises(ResourceAccessDenied):
                await original(ctx, {"command": "other"})
            return receipt

        async with host.app:
            with patch.object(host.tool, "run", side_effect=replay):
                result = await host.register()
            assert not result.is_error and host.reads == 1
            assert await host.tasks.claim_task("early", QUERY) is None
            pending = await host.poll()
            assert pending.status == TaskStatus.PENDING and host.reads == 2
            assert len(host.messages) == 1
            assert (await host.poll()).status == TaskStatus.PENDING
            assert host.messages == [host.messages[0]] * 2 and host.reads == 2
            done = await host.poll()
            assert host.messages == [host.messages[0]] * 3 and host.reads == 2
            assert done.status == TaskStatus.COMPLETED
            assert done.id == result.structured["task_id"] == host.messages[0].event_id
            assert done.id in host.messages[0].text and ARGS["command"] not in host.messages[0].text
            assert host.messages[0].text.endswith('"ready"')
            assert host.provider.turns_played == 2

    asyncio.run(scenario())


def test_failed_reads_never_replace_baseline_or_extend_budget():
    async def scenario():
        host = Host("old", None, "é" * 4, "old")
        async with host.app:
            assert not (await host.register()).is_error
            for expected in (TaskStatus.PENDING, TaskStatus.PENDING, TaskStatus.COMPLETED):
                row = await host.poll()
                assert row.status == expected
            assert row.result == {"status": "exhausted"}
            assert host.reads == 4 and not host.messages
        for rejected in (None, TimeoutError(), "é" * 4):
            host = Host(rejected)
            async with host.app:
                result = await host.register()
                assert result.is_error and "baseline" in result.content
                assert not await host.tasks.list_tasks()

    asyncio.run(scenario())


def test_refuse_forgery_stale_claim_and_replaced_conversation():
    async def scenario():
        host = Host("first", "second")
        async with host.app:
            with pytest.raises(ResourceAccessDenied):
                await host.tool.run(ToolContext(session_id="root"), ARGS)
            assert not (await host.register()).is_error
            host.now += timedelta(seconds=1)
            task = await host.tasks.claim_task("owner", QUERY)
            assert task
            task = await host.tasks.mark_claimed_task_execution_started(
                task.id, "owner", claim_generation=task.claim_generation
            )
            forged = task.model_copy(update={"input": {**task.input, "command": "other"}})
            with pytest.raises(ResourceAccessDenied):
                await host.tool.handle_task(host.app, forged, "owner")
            stale = task.model_copy(update={"claim_generation": task.claim_generation + 1})
            with pytest.raises(TaskClaimLost):
                await host.tool.handle_task(host.app, stale, "owner")
            original = host.destination
            host.destination = ReminderDestination("thread", "other")
            with pytest.raises(ResourceAccessDenied):
                await host.tool.handle_task(host.app, task, "owner")
            host.destination = original
            first = await host.app.session_store.load("root")
            await host.app.session_store.delete_session("root")
            await host.start()
            replacement = await host.app.session_store.load("root")
            assert first and replacement and first.instance_id != replacement.instance_id
            with pytest.raises(ResourceAccessDenied):
                await host.tool.handle_task(host.app, task, "owner")
            assert host.reads == 1 and not host.messages

    asyncio.run(scenario())


def test_cancellation_and_read_denial_stop_monitoring():
    async def scenario():
        host = Host("first")
        async with host.app:
            result = await host.register()
            await host.tasks.cancel_task(result.structured["task_id"])
            assert (await host.poll()).status == TaskStatus.CANCELLED
            assert host.reads == 1 and not host.messages
        host = Host("first", PermissionError("revoked"))
        async with host.app:
            assert not (await host.register()).is_error
            assert (await host.poll()).status == TaskStatus.FAILED
            assert host.reads == 2 and not host.messages

    asyncio.run(scenario())


def test_change_survives_ambiguous_last_save_and_recovery_outages():
    async def scenario():
        host = Host("old", None, "old", "new")
        async with host.app:
            assert not (await host.register()).is_error
            for _ in range(2):
                assert (await host.poll()).status == TaskStatus.PENDING
            steps = host.app.task_step_store
            assert steps is not None
            save = steps.save_step

            async def lose_ack(task_id, step, result):
                saved = await save(task_id, step, result)
                if step == "change":
                    raise TimeoutError("Lost save reply")
                return saved

            with patch.object(steps, "save_step", side_effect=lose_ack):
                pending = await host.poll()
            assert pending.status == TaskStatus.PENDING
            saved = await steps.load_step(pending.id, "change")
            assert saved and saved.result == "new"
            with patch.object(steps, "load_step", side_effect=TimeoutError):
                assert (await host.poll()).status == TaskStatus.PENDING
            host.route_error = ConnectionError("Temporary route outage")
            assert (await host.poll()).status == TaskStatus.PENDING
            assert not host.messages and host.reads == 4
            host.route_error = None
            done = await host.poll()
            assert done.status == TaskStatus.COMPLETED and host.reads == 4
            (message,) = host.messages
            assert message.event_id == done.id and message.text.endswith('"new"')

    asyncio.run(scenario())


def test_execution_deadline_is_not_a_sample_timeout_or_outage():
    async def scenario():
        for during_read in (True, False):
            deadline = ExecutionDeadlineExceeded(ExecutionDeadline.after(0, source="test"), "read")
            host = Host("old", deadline)
            async with host.app:
                assert not (await host.register()).is_error
                if not during_read:
                    host.route_error = deadline
                assert (await host.poll()).status == TaskStatus.FAILED
                assert host.reads == (2 if during_read else 1)
                assert not host.messages

    asyncio.run(scenario())


def test_slow_delivery_retries_rejoin_behind_overdue_monitors():
    class Threads(Host):
        status = "old"

        async def resolve(self, session):
            return ReminderDestination(session.id, "orders")

        async def read(self, session, command):
            self.reads += 1
            return self.status

        async def enqueue(self, event):
            self.messages.append(event)
            if event.session_id != "last":
                # Each timeout is longer than the other monitor's retry delay.
                self.now += timedelta(seconds=2)
                raise TimeoutError
            return event.event_id

    async def scenario():
        host = Threads()
        async with host.app:
            ids = []
            for name in ("first", "second", "last"):
                result = await host.register(name)
                ids.append(result.structured["task_id"])
                host.now += timedelta(seconds=1)

            host.status = "ready"
            worker = await run_task_worker_until_idle(
                host.app,
                host.tasks,
                host.tool.handle_task,
                worker_id="worker",
                query=host.tool.query,
                max_tasks=4,
            )
            assert worker.handled == 4
            assert [event.event_id for event in host.messages] == [*ids, ids[0]]
            assert host.reads == 6
            for event in host.messages:
                assert event.event_id in event.text and event.text.endswith('"ready"')
            assert len({event.text for event in host.messages}) == 3
            last = await host.tasks.load_task(ids[-1])
            assert last and last.status == TaskStatus.COMPLETED

    asyncio.run(scenario())


@pytest.mark.parametrize("restart_after", [2, 90])
def test_interrupted_read_preserves_next_check_on_store_clock(restart_after):
    async def scenario():
        host = Host("old", "new", interval=60, checks=2)
        host.skew = timedelta(hours=2)
        async with host.app:
            start = host.now
            registered = await host.register()
            task_id = registered.structured["task_id"]
            row = await host.tasks.load_task(task_id)
            assert row and row.available_at == start + timedelta(seconds=60)
            host.now = start + timedelta(seconds=60)
            entered = asyncio.Event()

            async def interrupted(session, command):
                entered.set()
                await asyncio.Event().wait()

            with patch.object(host.tool, "_read", interrupted):
                worker = asyncio.create_task(
                    run_task_worker(
                        host.app,
                        host.tasks,
                        host.tool.handle_task,
                        worker_id="first",
                        query=host.tool.query,
                        max_tasks=1,
                    )
                )
                try:
                    await asyncio.wait_for(entered.wait(), 10)
                finally:
                    worker.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(worker, 10)
            row = await host.tasks.load_task(task_id)
            assert row and row.status == TaskStatus.PENDING and row.restart_count == 1

            # Application time can move independently of the store on replacement.
            host.skew = timedelta(hours=-2)
            row = await host.poll(restart_after)
            if restart_after < 60:
                assert row.status == TaskStatus.PENDING and not host.messages
                assert row.available_at == start + timedelta(seconds=120)
                assert host.reads == 1
                row = await host.poll(60 - restart_after)
            assert row.status == TaskStatus.COMPLETED and host.reads == 2
            assert len(host.messages) == 1 and host.messages[0].text.endswith('"new"')

    asyncio.run(scenario())


def test_synchronous_read_crossing_timeout_cannot_register_or_notify():
    async def scenario():
        host = Host("old", "new")
        sample = host.tool._sample
        loop = asyncio.get_running_loop()

        async def late_sample(session, command):
            # Advance only inside the read. The loop gets no chance to run the timer.
            async def late_read(session, command):
                clock.return_value += 1
                return "late"

            with (
                patch.object(loop, "time", return_value=loop.time()) as clock,
                patch.object(host.tool, "_read", late_read),
            ):
                return await sample(session, command)

        async with host.app:
            assert not (await host.register()).is_error
            with patch.object(host.tool, "_sample", late_sample):
                assert (await host.poll()).status == TaskStatus.PENDING
                assert not host.messages
            assert (await host.poll()).status == TaskStatus.COMPLETED
            assert host.messages[0].text.endswith('"new"')

        host = Host()
        sample = host.tool._sample
        async with host.app:
            with patch.object(host.tool, "_sample", late_sample):
                result = await host.register()
            assert result.is_error and "baseline" in result.content
            assert not await host.tasks.list_tasks()

    asyncio.run(scenario())
