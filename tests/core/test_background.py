"""Exercise background submission, fenced execution and independent delivery."""

import asyncio
from unittest.mock import patch

import pytest
from tests.core.test_continuation_deadlines import skip_ahead as skip_ahead

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    HandlerTimeLimit,
    bind_execution_deadline,
)
from cayu.messages import ToolResultPart
from cayu.providers import DEMO_MODEL, DemoModelProvider, ModelStreamEvent
from cayu.resource_access import ResourceAccessGrant, ResourceAccessPolicy, execution_access
from cayu.sessions import InMemorySessionStore
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.storage.task_steps_sqlite import SQLiteTaskStepStore
from cayu.tasks import (
    InMemoryTaskStepStore,
    InMemoryTaskStore,
    TaskStatus,
    current_task_cancellation,
    run_task_worker_until_idle,
)
from cayu.tasks.records import TaskClaimLost
from cayu.tasks.steps import TaskSteps
from cayu.tasks.terminalization import TaskTerminalizationConflict
from cayu.tools.background import BackgroundResult, background_tool
from cayu.tools.reminders import ReminderDestination


class Host:
    def __init__(self, *, path=None, policy=None, command="test"):
        if path is None:
            self.tasks = InMemoryTaskStore()
            self.steps = InMemoryTaskStepStore()
            self.sessions = InMemorySessionStore()
            owned = ()
        else:
            self.tasks = SQLiteTaskStore(path)
            self.steps = SQLiteTaskStepStore(path)
            self.sessions = SQLiteSessionStore(path)
            owned = (self.sessions, self.tasks, self.steps)
        self.app = CayuApp(
            session_store=self.sessions,
            task_store=self.tasks,
            task_step_store=self.steps,
            resource_access_policy=policy,
            enable_logging=False,
            owned_resources=owned,
        )
        self.allowed = {"test"}
        self.destination = ReminderDestination("thread", "build")
        self.launches = []
        self.messages = []
        self.probes = []
        self.recovered = None
        self.outcome: BackgroundResult | Exception = BackgroundResult("exited", 7)
        self.ack: bool | Exception = True
        self.tool = self.make_tool()
        call = ModelStreamEvent.tool_call(name="background", arguments={"command": command})
        self.provider = DemoModelProvider([call, "queued", call, "queued", "another turn"])
        self.app.register_provider(self.provider, default=True)
        self.app.register_agent(AgentSpec(name="builder", model=DEMO_MODEL), tools=[self.tool])

    def make_tool(self, namespace="build"):
        return background_tool(
            self.app,
            namespace=namespace,
            resolve=self.resolve,
            authorize=self.authorize,
            execute=self.execute,
            reconcile=self.reconcile,
            enqueue=self.enqueue,
        )

    async def resolve(self, session):
        return self.destination

    async def authorize(self, session, command):
        return command in self.allowed

    async def execute(self, task, worker_id):
        assert task.input["command"] in self.allowed and task.worker_id == worker_id
        self.launches.append(task.id)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    async def reconcile(self, task):
        self.probes.append(task.id)
        return self.recovered

    async def enqueue(self, event):
        self.messages.append(event)
        if isinstance(self.ack, Exception):
            raise self.ack
        return event.event_id if self.ack else "mismatch"

    async def submit(self, session_id="root", *, resume=False, access=None):
        messages = [Message.text("user", "Run tests.")]
        if resume:
            stream = self.app.resume(ResumeRequest(session_id=session_id, messages=messages))
        else:
            stream = (access or self.app).run(
                RunRequest(agent_name="builder", session_id=session_id, messages=messages)
            )
        events = [e async for e in stream]
        assert events[-1].type == EventType.SESSION_COMPLETED
        transcript = await self.sessions.load_transcript(session_id)
        return [p for m in transcript for p in m.content if isinstance(p, ToolResultPart)][-1]

    async def worker(self, **kwargs):
        await run_task_worker_until_idle(
            self.app,
            self.tasks,
            self.tool.handle_task,
            worker_id="worker",
            query=self.tool.query,
            **kwargs,
        )


def test_lost_creation_reply_replay_and_distinct_invocations():
    async def scenario():
        host = Host()
        original = host.tool.run
        create = host.app.create_task

        async def lose_reply(request):
            await create(request)
            raise ConnectionError()

        async def replay(ctx, args):
            receipt = await original(ctx, args)
            assert await original(ctx, args) == receipt
            assert (await original(ctx, {**args, "stream": True})).is_error
            with pytest.raises(ResourceAccessDenied):
                await original(ctx, {"command": "different"})
            return receipt

        async with host.app:
            with (
                patch.object(host.app, "create_task", side_effect=lose_reply),
                patch.object(host.tool, "run", side_effect=replay),
            ):
                first = await host.submit()
            assert not first.is_error and first.structured["state"] == "queued"
            job = first.structured["job_id"]
            assert await host.tool.deliver(job) == "pending"
            assert not host.launches and not host.messages
            second = (await host.submit(resume=True)).structured["job_id"]
            assert second != job
            assert len(await host.tasks.list_tasks()) == 2
            await host.worker()
            assert sorted(host.launches) == sorted([job, second])
            task = await host.tasks.load_task(job)
            assert task is not None
            assert task.status is TaskStatus.COMPLETED and not task.restartable
            assert task.result == {"status": "exited", "exit_code": 7}
            assert not host.messages and not host.probes
            assert await host.tool.deliver(job) == "accepted"
            assert await host.tool.deliver(job) == "accepted"
            (event,) = host.messages
            assert event.result == host.outcome and event.destination == host.destination
            assert event.event_id == job and event.session_id == "root"
            session = await host.sessions.load("root")
            assert session and session.instance_id == event.session_instance_id
            assert job in event.text and '"exit_code": 7' in event.text and "test" not in event.text
            assert host.provider.turns_played == 4

    asyncio.run(scenario())


def test_command_allowlist_at_submission_and_dispatch():
    async def scenario():
        denied = Host(command="test extra")
        async with denied.app:
            assert (await denied.submit()).is_error
            assert not await denied.tasks.list_tasks()
        host = Host()
        async with host.app:
            job = (await host.submit()).structured["job_id"]
            host.allowed.clear()
            await host.worker()
            assert not host.launches
            row = await host.tasks.load_task(job)
            assert row and row.status is TaskStatus.FAILED
            assert await host.tool.deliver(job) == "accepted"
            assert host.messages[0].result == BackgroundResult("failed")
            assert not host.probes

    asyncio.run(scenario())


def test_cancel_before_claim_without_supervisor():
    async def scenario():
        host = Host()
        async with host.app:
            job = (await host.submit()).structured["job_id"]
            await host.tasks.cancel_task(job)
            await host.worker()
            page = await host.tool.deliver_page(limit=2)
            assert page.results == {job: "accepted"} and page.next_offset is None
            assert host.messages[0].result == BackgroundResult("cancelled")
            assert not host.launches and not host.probes

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["before_dispatch", "proof_lost", "inside_execute"])
def test_cancel_after_reservation_requires_proof_across_reopen(tmp_path, stop):
    async def scenario():
        path = tmp_path / "jobs.db"
        host = Host(path=path)
        begin = TaskSteps.begin
        save = host.steps.save_step

        async def reserve(steps, step, data=None):
            claim = await begin(steps, step, data)
            if step == "background.launch" and claim.acquired and stop != "inside_execute":
                await host.tasks.cancel_task(steps.task_id)
            return claim

        async def persist(task_id, step, result):
            if step == "background.not_dispatched" and stop == "proof_lost":
                raise ConnectionError()
            return await save(task_id, step, result)

        async def execute(task, worker_id):
            host.launches.append(task.id)
            await host.tasks.cancel_task(task.id)
            raise TaskTerminalizationConflict("Lost supervisor reply")

        async with host.app:
            job = (await host.submit()).structured["job_id"]
            with (
                patch.object(TaskSteps, "begin", reserve),
                patch.object(host.steps, "save_step", side_effect=persist),
                patch.object(host.tool, "_execute", side_effect=execute),
            ):
                await host.worker()
            row = await host.tasks.load_task(job)
            assert row and row.status is TaskStatus.CANCELLED
            assert host.launches == ([job] if stop == "inside_execute" else [])
            claim = await TaskSteps(host.steps, job).claim("background.launch")
            assert claim is not None

        reopened = Host(path=path)
        async with reopened.app:
            await reopened.worker()
            steps = TaskSteps(reopened.steps, job)
            assert await steps.claim("background.launch") == claim
            proof = await steps.load("background.not_dispatched")
            if stop == "before_dispatch":
                assert proof and proof.result == claim.token
                assert await reopened.tool.deliver(job) == "accepted"
                assert await reopened.tool.deliver(job) == "accepted"
                (event,) = reopened.messages
                assert event.event_id == job and event.result == BackgroundResult("cancelled")
                assert not reopened.probes
            else:
                assert proof is None
                assert await reopened.tool.deliver(job) == "unknown"
                assert reopened.probes == [job] and not reopened.messages
            assert not reopened.launches

    asyncio.run(scenario())


@pytest.mark.parametrize("inside_execute", [False, True])
def test_interrupt_at_last_ownership_check_or_inside_executor(inside_execute):
    async def scenario():
        host = Host()
        async with host.app:
            job = (await host.submit()).structured["job_id"]
            task = await host.tasks.claim_task("worker", host.tool.query)
            assert task is not None
            steps = TaskSteps(host.steps, job)
            blocked = asyncio.Event()
            mark = host.tasks.mark_claimed_task_execution_started

            async def check(*args, **kwargs):
                if not inside_execute and await steps.claim("background.launch"):
                    blocked.set()
                    await asyncio.Event().wait()
                return await mark(*args, **kwargs)

            async def execute(task, worker_id):
                host.launches.append(task.id)
                blocked.set()
                await asyncio.Event().wait()

            with (
                patch.object(host.tasks, "mark_claimed_task_execution_started", check),
                patch.object(host.tool, "_execute", execute),
            ):
                handler = asyncio.create_task(host.tool.handle_task(host.app, task, "worker"))
                await asyncio.wait_for(blocked.wait(), timeout=10)
                handler.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await handler
            await host.tasks.fail_task(
                job, {}, worker_id="worker", claim_generation=task.claim_generation
            )
            claim = await steps.claim("background.launch")
            assert claim is not None
            proof = await steps.load("background.not_dispatched")
            if inside_execute:
                assert proof is None and host.launches == [job]
                assert await host.tool.deliver(job) == "unknown"
                assert host.probes == [job] and not host.messages
            else:
                assert proof and proof.result == claim.token and not host.launches
                assert await host.tool.deliver(job) == "accepted"
                assert not host.probes and host.messages[0].result == BackgroundResult("failed")

    asyncio.run(scenario())


def test_ambiguous_launch_needs_evidence_and_never_relaunches():
    async def scenario():
        host = Host()
        host.outcome = ConnectionError("private process detail")
        async with host.app:
            job = (await host.submit()).structured["job_id"]
            await host.worker()
            task = await host.tasks.load_task(job)
            assert task is not None
            assert task.status is TaskStatus.FAILED
            assert "private process detail" not in str(task.error)
            assert await host.tool.deliver(job) == "unknown"
            assert not host.messages
            await host.worker()
            host.recovered = BackgroundResult("timed_out")
            host.ack = False
            with pytest.raises(RuntimeError, match="acknowledged"):
                await host.tool.deliver(job)
            host.recovered = BackgroundResult("failed")
            host.ack = True
            assert await host.tool.deliver(job) == "accepted"
            assert host.launches == [job] and host.probes == [job, job]
            assert host.messages[0] == host.messages[1]
            assert host.messages[0].result == BackgroundResult("timed_out")

    asyncio.run(scenario())


@pytest.mark.parametrize("settled", [BackgroundResult("cancelled"), BackgroundResult("exited", 0)])
def test_stop_request_waits_for_cleanup_and_preserves_winning_exit(settled):
    async def scenario():
        host = Host()
        started, stopping, joined = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def supervise(task, worker_id):
            signal = current_task_cancellation()
            assert signal is not None
            started.set()
            await signal.wait()
            stopping.set()
            await joined.wait()
            return settled

        async with host.app, asyncio.timeout(15):
            with patch.object(host.tool, "_execute", side_effect=supervise):
                job = (await host.submit()).structured["job_id"]
                worker = asyncio.create_task(host.worker(lease_seconds=3))
                try:
                    await started.wait()
                    await host.tasks.cancel_task(job)
                    await stopping.wait()
                    with pytest.raises(TaskTerminalizationConflict, match="still draining"):
                        await host.tasks.cancel_task(job)
                    assert await host.tool.deliver(job) == "pending"
                    assert not host.messages
                finally:
                    joined.set()
                    await worker
            row = await host.tasks.load_task(job)
            assert row and row.status is TaskStatus.CANCELLED
            assert await host.tool.deliver(job) == "accepted"
            assert host.messages[0].result == settled and not host.probes

    asyncio.run(scenario())


def test_stale_wrong_and_concurrent_handlers_cannot_launch():
    async def scenario():
        host = Host()
        async with host.app:
            job = (await host.submit()).structured["job_id"]
            task = await host.tasks.claim_task("worker", host.tool.query)
            assert task is not None
            with pytest.raises(TaskClaimLost):
                await host.tool.handle_task(
                    host.app,
                    task.model_copy(update={"claim_generation": task.claim_generation + 1}),
                    "worker",
                )
            with pytest.raises(ResourceAccessDenied):
                await host.tool.handle_task(
                    host.app,
                    task.model_copy(update={"input": dict(task.input, command="different")}),
                    "worker",
                )
            with pytest.raises(ResourceAccessDenied):
                await host.make_tool("other").handle_task(host.app, task, "worker")
            assert not host.launches

            async def concurrent(current, worker_id):
                with pytest.raises(RuntimeError, match="already reserved"):
                    await host.tool.handle_task(host.app, task, "worker")
                return await host.execute(current, worker_id)

            with patch.object(host.tool, "_execute", side_effect=concurrent):
                await host.tool.handle_task(host.app, task, "worker")
            assert host.launches == [job]
            with pytest.raises(TaskClaimLost):
                await host.tool.handle_task(host.app, task, "worker")

    asyncio.run(scenario())


def test_pages_isolate_errors_revisit_earlier_jobs_and_recheck_destinations():
    async def scenario():
        host = Host()
        async with host.app:
            jobs = [(await host.submit(name)).structured["job_id"] for name in ("a", "b", "c")]
            await host.worker()
            host.ack = ConnectionError()
            first = await host.tool.deliver_page(limit=1)
            assert first.results == {jobs[0]: "error"} and first.next_offset == 1
            host.ack = True
            await host.sessions.delete_session("b")
            await host.submit("b")
            rest = await host.tool.deliver_page(limit=4, offset=first.next_offset)
            assert rest.results[jobs[1]] == "denied" and rest.results[jobs[2]] == "accepted"
            assert rest.next_offset is None
            host.destination = ReminderDestination("other", "build")
            with pytest.raises(ResourceAccessDenied):
                await host.tool.deliver(jobs[0])
            host.destination = ReminderDestination("thread", "build")
            assert (await host.tool.deliver_page(limit=1)).results == {jobs[0]: "accepted"}
            assert host.messages[0] == host.messages[-1]
            assert all(e.session_id != "b" for e in host.messages)

    asyncio.run(scenario())


def test_callback_deadline_is_local_to_one_job_in_a_page():
    async def scenario():
        host = Host()
        async with host.app:
            first, second = [(await host.submit(name)).structured["job_id"] for name in ("a", "b")]
            await host.worker()
            attempts = []

            async def enqueue(event):
                if event.event_id == first:
                    attempts.append(event)
                    async with HandlerTimeLimit(0):
                        await asyncio.Event().wait()
                return await host.enqueue(event)

            with patch.object(host.tool, "_enqueue", enqueue):
                with pytest.raises(ExecutionDeadlineExceeded):
                    await host.tool.deliver(first)
                async with HandlerTimeLimit(30):
                    page = await host.tool.deliver_page(limit=2)
            assert page.results == {first: "error", second: "accepted"}
            assert page.next_offset == 2 and host.messages[0].event_id == second
            assert await host.tool.deliver(first) == "accepted"
            assert attempts == [host.messages[-1]] * 2

    asyncio.run(scenario())


def test_page_respects_enclosing_execution_and_handler_deadlines(skip_ahead):
    async def scenario():
        host = Host()
        async with host.app:
            job = (await host.submit()).structured["job_id"]
            await host.tasks.cancel_task(job)
            expired = ExecutionDeadline.after(0)
            with bind_execution_deadline(expired), pytest.raises(ExecutionDeadlineExceeded):
                await host.tool.deliver_page(limit=1)
            async with HandlerTimeLimit(30) as parent, HandlerTimeLimit(60):
                skip_ahead(parent.soft_timeout_s)
                with pytest.raises(ExecutionDeadlineExceeded) as raised:
                    await host.tool.deliver_page(limit=1)
                assert raised.value.time_limit is parent
            assert not host.messages

    asyncio.run(scenario())


def test_page_finishes_inflight_delivery_during_grace_then_stops(skip_ahead):
    async def scenario():
        host = Host()
        async with host.app:
            first, second = [(await host.submit(name)).structured["job_id"] for name in ("a", "b")]
            for job in (first, second):
                await host.tasks.cancel_task(job)

            async def enqueue(event):
                if event.event_id == first:
                    assert not parent.expired
                    skip_ahead(parent.soft_timeout_s + parent.grace_s / 2)
                    assert parent.expired and not parent.cancelled
                return await host.enqueue(event)

            async with HandlerTimeLimit(30) as parent, HandlerTimeLimit(60) as inner:
                with (
                    patch.object(host.tool, "_enqueue", enqueue),
                    pytest.raises(ExecutionDeadlineExceeded) as raised,
                ):
                    await host.tool.deliver_page(limit=2)
                assert raised.value.time_limit is parent and not inner.expired
            assert [event.event_id for event in host.messages] == [first]
            page = await host.tool.deliver_page(limit=2)
            assert page.results == {first: "accepted", second: "accepted"}
            assert [event.event_id for event in host.messages] == [first, second]

    asyncio.run(scenario())


class Policy(ResourceAccessPolicy):
    authority = "example"
    rules = (SessionAccessRule(allow_all=True),)
    full = SessionAccessScope(
        read=rules, create=rules, execute=rules, inspect_state=rules, modify=rules
    )
    tasks = full

    async def resolve(self, subject):
        return ResourceAccessGrant(sessions=self.full, tasks=self.tasks)


def test_original_subject_and_current_grant_required_for_delivery():
    async def scenario():
        policy = Policy()
        host = Host(policy=policy)
        async with host.app:
            member = await host.app.access("member")
            job = (await host.submit(access=member)).structured["job_id"]
            await host.worker()
            other = (await host.submit("other", access=await host.app.access("another"))).structured
            other_task = await host.tasks.load_task(other["job_id"])
            assert other_task is not None
            binding = other_task.invocation.resource_access
            assert binding is not None
            async with execution_access(binding, policy, {}, kind="tasks"):
                with pytest.raises(PermissionError):
                    await host.tool.deliver(job)
            policy.tasks = SessionAccessScope()
            assert (await host.tool.deliver_page(limit=2)).results[job] == "denied"
            assert not host.messages
            policy.tasks = policy.full
            assert await host.tool.deliver(job) == "accepted"
            assert host.messages[0].result == BackgroundResult("exited", 7)

    asyncio.run(scenario())


def test_sqlite_reopen_before_claim_after_execution_and_after_lost_ack(tmp_path):
    async def scenario():
        path = tmp_path / "jobs.db"
        first = Host(path=path)
        async with first.app:
            job = (await first.submit()).structured["job_id"]
            assert not first.launches
        second = Host(path=path)
        async with second.app:
            await second.worker()
            assert second.launches == [job]
        third = Host(path=path)
        async with third.app:
            third.ack = ConnectionError()
            assert (await third.tool.deliver_page(limit=1)).results == {job: "error"}
            assert not third.launches and not third.probes
        last = Host(path=path)
        async with last.app:
            with (
                patch.object(last.tool, "_steps", InMemoryTaskStepStore()),
                pytest.raises(ResourceAccessDenied),
            ):
                await last.tool.deliver(job)
            await last.worker()
            assert await last.tool.deliver(job) == "accepted"
            assert last.messages == third.messages and len(last.messages) == 1
            assert not last.launches and not last.probes

    asyncio.run(scenario())


@pytest.mark.parametrize("args", [("exited",), ("exited", True), ("failed", 0), ("unknown",)])
def test_only_settled_results_are_publishable(args):
    with pytest.raises(ValueError):
        BackgroundResult(*args)


def test_lost_outcome_save_reply_reuses_result_without_probe():
    async def scenario():
        host = Host()
        save = host.steps.save_step

        async def lose_reply(task_id, step, result):
            record = await save(task_id, step, result)
            if step == "background.outcome":
                raise ConnectionError()
            return record

        async with host.app:
            job = (await host.submit()).structured["job_id"]
            with patch.object(host.steps, "save_step", side_effect=lose_reply):
                await host.worker()
            assert await host.tool.deliver(job) == "accepted"
            assert host.launches == [job] and not host.probes
            assert host.messages[0].result == BackgroundResult("exited", 7)

    asyncio.run(scenario())


def test_recheck_route_after_reconciliation_before_enqueue():
    async def scenario():
        host = Host()
        host.outcome = ConnectionError()
        original = host.destination

        async def reconcile(task):
            host.destination = ReminderDestination("other", "build")
            return BackgroundResult("cancelled")

        async with host.app:
            job = (await host.submit()).structured["job_id"]
            await host.worker()
            with (
                patch.object(host.tool, "_reconcile", side_effect=reconcile),
                pytest.raises(ResourceAccessDenied),
            ):
                await host.tool.deliver(job)
            assert not host.messages
            host.destination = original
            assert await host.tool.deliver(job) == "accepted"
            assert host.messages[0].result == BackgroundResult("cancelled")
            assert not host.probes and host.launches == [job]

    asyncio.run(scenario())
