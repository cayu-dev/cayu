"""Ordered delivery under tied clocks with a real standing worker."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from tests.core.test_human_review_key import _keyring

from cayu import AgentSpec, CayuApp
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import SyncBinding
from cayu.knowledge.access import running_session_labels, session_knowledge_labels
from cayu.providers import DEMO_MODEL, DemoModelProvider, ModelStreamEvent
from cayu.sessions import _invocation_lifecycle
from cayu.standing import StandingScope, _proof, register_standing_agent
from cayu.tasks import (
    InMemoryTaskStepStore,
    InMemoryTaskStore,
    TaskStatus,
    run_task_worker_until_idle,
)
from cayu.tasks.steps import TaskSteps
from cayu.tools.background import (
    BackgroundCapture,
    BackgroundResult,
    BackgroundStream,
    background_tool,
)
from cayu.tools.reminders import ReminderDestination
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor
from cayu.workspaces.local import LocalWorkspace


class Host:
    def __init__(self, *, configured=True, args=None, updates=2, limit=128, clock=None):
        self.tasks = InMemoryTaskStore(clock=clock)
        self.steps = InMemoryTaskStepStore()
        self.app = CayuApp(
            task_store=self.tasks,
            task_step_store=self.steps,
            enable_logging=False,
            secret_redactor=SecretRedactor("hidden-value"),
            public_authority_alias_keyring=_keyring(),
        )
        self.destination = ReminderDestination("thread", "build")
        self.allowed = True
        self.launches = []
        self.updates = []
        self.finals = []
        self.recovered = None
        self.chunks = [b"one\ntwo\n"]
        self.complete = True
        self.release = asyncio.Event()
        self.release.set()
        self.outcome = BackgroundResult("exited", 7)
        self.ack = "ok"
        stream = BackgroundStream(
            standing=lambda: self.agent,
            authorize=self.allow_stream,
            execute=self.stream,
            publish=self.publish,
            max_bytes=limit,
            max_updates=updates,
        )
        self.tool = background_tool(
            self.app,
            namespace="build",
            resolve=self.resolve,
            authorize=self.authorize,
            execute=self.execute,
            enqueue=self.enqueue,
            reconcile=self.reconcile,
            stream=stream if configured else None,
        )
        call = ModelStreamEvent.tool_call(
            name="background",
            arguments={"command": "test", **({"stream": True} if args is None else args)},
        )
        self.app.register_provider(
            DemoModelProvider([call, "queued", "first", "second", "gap", "exit"]), default=True
        )
        self.app.register_agent(AgentSpec(name="builder", model=DEMO_MODEL), tools=[self.tool])
        self.agent = register_standing_agent(
            self.app,
            "builder",
            scope=StandingScope("tasks", "sessions", "build", "local"),
            defer_seconds=1,
        )

    async def resolve(self, session):
        return self.destination

    async def authorize(self, session, command):
        return command == "test"

    async def allow_stream(self, session, command):
        return self.allowed

    async def execute(self, task, worker_id):
        self.launches.append("ordinary")
        return self.outcome

    async def stream(self, task, worker_id, sink):
        assert type(sink) is BackgroundCapture
        self.launches.append("stdout")
        for chunk in self.chunks:
            sink.feed(chunk)
        await self.release.wait()
        if self.complete:
            sink.finish_complete()
        if self.outcome is None:
            raise RuntimeError("lost outcome")
        return self.outcome

    async def reconcile(self, task):
        return self.recovered

    async def enqueue(self, event):
        self.finals.append(event)
        await self.send(event)
        return event.event_id

    async def send(self, event):
        return await self.agent.enqueue(
            self.app,
            thread_key=event.destination.thread_id,
            event_id=event.event_id,
            text=event.text,
        )

    async def publish(self, update):
        self.updates.append(update)
        task = await self.send(update)
        if self.ack == "lost":
            raise ConnectionError()
        if self.ack == "wrong":
            return task.model_copy(update={"input": {}})
        return task

    async def turn(self):
        await run_task_worker_until_idle(
            self.app,
            self.tasks,
            self.agent.handler,
            worker_id="standing",
            query=self.agent.query,
            max_tasks=1,
        )

    async def submit(self, *, labels=None):
        with session_knowledge_labels(labels or {}):
            await self.agent.enqueue(
                self.app, thread_key="thread", event_id="start", text="Run tests."
            )
        await self.turn()
        jobs = await self.tasks.list_tasks(self.tool.query)
        assert len(jobs) == 1
        self.job = jobs[0].id
        self.journal = TaskSteps(self.steps, self.job)
        return self.job

    async def work(self):
        await run_task_worker_until_idle(
            self.app,
            self.tasks,
            self.tool.handle_task,
            worker_id="job",
            query=self.tool.query,
            max_tasks=1,
        )


def test_live_prefix_concurrent_sweeps_and_tied_clock(monkeypatch):
    created = datetime.now(UTC)

    class FrozenCreation(datetime):
        @classmethod
        def now(cls, tz=None):
            return created if tz is None else created.astimezone(tz)

    monkeypatch.setattr("cayu.tasks.creation.datetime", FrozenCreation)

    async def scenario():
        host = Host()
        host.release.clear()
        host.chunks = [b"same\nsame\n"]
        ready = asyncio.Event()
        save = host.steps.save_step

        async def observe(task_id, step, result):
            saved = await save(task_id, step, result)
            if step == "background.output.2":
                ready.set()
            return saved

        async with host.app:
            job = await host.submit()
            with patch.object(host.steps, "save_step", observe):
                worker = asyncio.create_task(host.work())
                try:
                    async with asyncio.timeout(20):
                        await ready.wait()
                    assert await asyncio.gather(host.tool.deliver(job), host.tool.deliver(job)) == [
                        "pending",
                        "pending",
                    ]
                    assert {u.ordinal for u in host.updates} == {1}
                    await host.turn()
                    page = await host.tool.deliver_page(limit=1)
                    assert page.results == {job: "pending"}
                    assert host.updates[-1].ordinal == 2
                    assert host.updates[-1].event_id != host.updates[0].event_id
                    assert all(u.text.endswith('"same"') for u in host.updates)
                    await host.turn()
                    assert await host.tool.deliver(job) == "pending"
                    assert await host.journal.load("background.done.2")
                    assert not worker.done() and not host.finals
                finally:
                    host.release.set()
                    await worker
            assert await host.tool.deliver(job) == "accepted"
            assert await host.tool.deliver(job) == "accepted"
            assert [f.event_id for f in host.finals] == [job]
            await host.turn()
            turns = await host.tasks.list_tasks(host.agent.query)
            assert len(turns) == 4 and len({t.created_at for t in turns}) == 1
            assert all(t.status is TaskStatus.COMPLETED for t in turns)

    asyncio.run(scenario())


@pytest.mark.parametrize("configured,args", [(True, {}), (True, {"stream": False}), (False, {})])
def test_completion_only(configured, args):
    async def scenario():
        host = Host(configured=configured, args=args)
        host.allowed = False
        async with host.app:
            assert ("stream" in host.tool.spec.input_schema["properties"]) == configured
            job = await host.submit()
            await host.work()
            assert await host.tool.deliver(job) == "accepted"
            assert host.launches == ["ordinary"] and not host.updates
            assert await host.journal.load("background.output.1") is None

    asyncio.run(scenario())


def test_reject_undeclared_or_non_boolean_mode_and_bad_limits():
    async def scenario():
        for configured, flag in ((False, False), (False, True), (True, 1), (True, "false")):
            host = Host(configured=configured)
            async with host.app:
                result = await host.tool.run(None, {"command": "test", "stream": flag})
                assert result.is_error
        with pytest.raises(ValueError):
            Host(limit=True)
        with pytest.raises(ValueError):
            Host(updates=0)

    asyncio.run(scenario())


def test_lost_ack_wrong_receipt_denial_and_invalid_retained_proof():
    async def scenario():
        host = Host()
        async with host.app:
            job = await host.submit()
            await host.work()
            host.allowed = False
            with pytest.raises(ResourceAccessDenied):
                await host.tool.deliver(job)
            host.allowed = True
            host.destination = ReminderDestination("other", "build")
            assert (await host.tool.deliver_page(limit=1)).results[job] == "denied"
            assert not host.updates
            host.destination = ReminderDestination("thread", "build")
            host.ack = "lost"
            with pytest.raises(ConnectionError):
                await host.tool.deliver(job)
            host.ack = "wrong"
            assert await host.tool.deliver(job) == "unknown"
            assert await host.journal.load("background.sent.1") is None
            host.ack = "ok"
            assert await host.tool.deliver(job) == "pending"
            assert host.updates == [host.updates[0]] * 3
            await host.turn()
            load = host.tasks.load_task
            tid = host.agent.task_id(host.updates[0].event_id)
            original = await load(tid)
            assert original.status is TaskStatus.COMPLETED

            async def corrupt(task_id):
                return replacement if task_id == tid else await load(task_id)

            with patch.object(host.tasks, "load_task", corrupt):
                for key in (
                    "completion_event_id",
                    "interaction_id",
                    "session_instance_id",
                    "event_id",
                ):
                    replacement = original.model_copy(
                        update={"result": {**original.result, key: "wrong"}}
                    )
                    assert await host.tool.deliver(job) == "unknown"
                replacement = original.model_copy(update={"status": TaskStatus.FAILED})
                assert await host.tool.deliver(job) == "unknown"
                replacement = None
                assert await host.tool.deliver(job) == "unknown"
            assert not host.finals and len(host.updates) == 3
            assert await host.tool.deliver(job) == "pending"
            assert host.updates[-1].ordinal == 2
            assert len(await host.tasks.list_tasks(host.agent.query)) == 3

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "chunks,complete,limit",
    [
        ([b"one\nunfinished"], False, 128),
        ([b"one\n\xff\n"], True, 128),
        ([b"one\nsecond\n"], True, 128),
        ([b"one\nx", b"y\n"], True, 4),
    ],
)
def test_gap_must_complete_before_exit(chunks, complete, limit):
    async def scenario():
        host = Host(updates=1, limit=limit)
        host.chunks, host.complete = chunks, complete
        async with host.app:
            job = await host.submit()
            await host.work()
            assert await host.tool.deliver(job) == "pending"
            assert host.updates[0].text.endswith('"one"')
            await host.turn()
            assert await host.tool.deliver(job) == "pending"
            assert host.updates[1].gap and "Output gap" in host.updates[1].text
            assert await host.tool.deliver(job) == "pending"
            assert not host.finals
            await host.turn()
            assert await host.tool.deliver(job) == "accepted"
            assert host.finals[0].result == host.outcome

    asyncio.run(scenario())


def test_redact_split_secret_and_only_flush_proven_utf8_tail():
    async def scenario():
        host = Host()
        async with host.app, asyncio.timeout(10):
            sink = BackgroundCapture(128)
            steps = TaskSteps(host.steps, "synthetic")
            redactor = host.app.stream_redacted_bytes(max_retained_bytes=128)
            feed = redactor.feed
            seen = asyncio.Event()

            def observe(chunk):
                seen.set()
                return feed(chunk)

            with (
                patch.object(host.app, "stream_redacted_bytes", return_value=redactor),
                patch.object(redactor, "feed", observe),
            ):
                writer = asyncio.create_task(
                    host.tool._stream._write(host.app, steps, "test", sink)
                )
                sink.feed(b"hidden-")
                await seen.wait()
                assert not await steps.saved()
                sink.feed(b"value\n\xc3\xa9")
                sink.finish_complete()
                assert await writer == (3, True)
            records = await steps.saved()
            assert "hidden-" not in str(records)
            assert REDACTED_SECRET in records[0].result["text"]
            assert records[1].result["text"].endswith('"é"')

    asyncio.run(scenario())


def test_unsettled_launch_needs_reconciliation_then_gap_fences_late_writes():
    async def scenario():
        host = Host()
        host.chunks = []
        host.outcome = None
        async with host.app:
            job = await host.submit()
            await host.work()
            assert await host.tool.deliver(job) == "unknown"
            assert not host.updates and not host.finals
            host.recovered = BackgroundResult("cancelled")
            assert await host.tool.deliver(job) == "pending"
            assert host.updates[0].gap
            saved = await host.journal.save("background.output.1", {"kind": "record"})
            assert saved.result["kind"] == "gap"
            await host.turn()
            assert await host.tool.deliver(job) == "accepted"
            assert host.launches == ["stdout"] and host.finals[0].result == host.recovered

    asyncio.run(scenario())


def test_revoked_before_dispatch_has_no_output_or_launch():
    async def scenario():
        host = Host()
        async with host.app:
            job = await host.submit()
            host.allowed = False
            await host.work()
            assert not host.launches
            assert await host.journal.claim("background.launch") is None
            host.allowed = True
            assert await host.tool.deliver(job) == "accepted"
            assert not host.updates and host.finals[0].result == BackgroundResult("failed")

    asyncio.run(scenario())


@pytest.mark.parametrize("streaming", [True, False])
def test_independent_sweeps_preserve_unbound_labels_through_lost_ack(streaming):
    async def scenario():
        host = Host(configured=streaming, args={"stream": True} if streaming else {})
        host.chunks = [b"record\nunfinished"]
        host.complete = False
        labels = {"topic": "guide"}

        async def stored(event_id):
            task = await host.tasks.load_task(host.agent.task_id(event_id))
            assert task is not None and task.invocation.resource_access is None
            assert task.invocation.access_labels == labels
            return task

        async def refused():
            for ambient in ({"topic": "other"}, {"extra": "unrelated"}):
                with session_knowledge_labels(ambient):
                    assert (await host.tool.deliver_page(limit=1)).results[job] == "denied"
                    assert running_session_labels() == ambient
            assert not running_session_labels()

        async with host.app:
            job = await host.submit(labels=labels)
            root = await host.app.session_store.load(host.agent.session_id("thread"))
            assert root.labels == labels and root.invocation.resource_access is None
            assert (await host.tasks.load_task(job)).invocation.access_labels == labels
            await host.work()
            await refused()
            assert not host.updates and not host.finals
            if streaming:
                host.ack = "lost"
                with pytest.raises(ConnectionError):
                    await host.tool.deliver(job)
                assert not running_session_labels()
                update = host.updates[0]
                before = await stored(update.event_id)
                assert before.input["text"] == update.text
                host.ack = "ok"
                assert await host.tool.deliver(job) == "pending"
                assert await stored(update.event_id) == before
                await host.turn()
                await refused()
                assert await host.tool.deliver(job) == "pending"
                assert host.updates[-1].gap
                await stored(host.updates[-1].event_id)
                await host.turn()
                await refused()

            async def lose_final(event):
                await host.enqueue(event)
                raise ConnectionError()

            with patch.object(host.tool, "_enqueue", lose_final), pytest.raises(ConnectionError):
                await host.tool.deliver(job)
            final = await stored(job)
            assert not running_session_labels()
            assert await host.tool.deliver(job) == "accepted"
            assert await stored(job) == final
            await host.turn()
            assert (await stored(job)).status is TaskStatus.COMPLETED
            turns = await host.tasks.list_tasks(host.agent.query)
            assert len(turns) == (4 if streaming else 2)
            assert all(t.invocation.access_labels == labels for t in turns)

    asyncio.run(scenario())


@pytest.mark.parametrize("gap", [False, True])
def test_failed_turn_reports_loss_in_final_inbox_despite_lost_replies(gap):
    async def scenario():
        host = Host()
        if gap:
            host.chunks = []
            host.complete = False
        labels = {"topic": "guide"}
        async with host.app:
            job = await host.submit(labels=labels)
            await host.work()
            host.ack = "lost"
            with pytest.raises(ConnectionError):
                await host.tool.deliver(job)
            update = host.updates[0]
            assert update.gap is gap
            with patch.object(
                DemoModelProvider, "stream", side_effect=ValueError("private detail")
            ):
                await host.turn()
            tid = host.agent.task_id(update.event_id)
            failed = await host.tasks.load_task(tid)
            assert failed.status is TaskStatus.FAILED
            assert failed.error["reason"] == "interaction_failed"
            host.ack = "ok"
            host.allowed = False
            with pytest.raises(ResourceAccessDenied):
                await host.tool.deliver(job)
            host.allowed = True

            async def lose_final(event):
                await host.enqueue(event)
                raise ConnectionError()

            with patch.object(host.tool, "_enqueue", lose_final), pytest.raises(ConnectionError):
                await host.tool.deliver(job)
            host.allowed = False
            assert (await host.tool.deliver_page(limit=1)).results[job] == "denied"
            host.allowed = True
            assert await asyncio.gather(host.tool.deliver(job), host.tool.deliver(job)) == [
                "accepted",
                "accepted",
            ]
            assert host.updates == [update, update]
            assert all(event == host.finals[0] for event in host.finals)
            assert host.finals[0].result == BackgroundResult("exited", 7)
            assert host.launches == ["stdout"]
            await host.turn()
            final = await host.tasks.load_task(host.agent.task_id(job))
            assert final.status is TaskStatus.PENDING and final.invocation.access_labels == labels
            assert final.input["session_id"] == update.session_id
            text = final.input["text"]
            assert "Output gap from update 1" in text and '"exit_code": 7' in text
            assert "Reconcile" in text and "private detail" not in text
            assert await host.tasks.load_task(tid) == failed
            assert len(await host.tasks.list_tasks(host.agent.query)) == 3

    asyncio.run(scenario())


def test_delayed_sweep_survives_evicted_admission_and_lost_ack(monkeypatch):
    async def scenario():
        host = Host()
        async with host.app:
            job = await host.submit()
            await host.work()
            host.ack = "lost"
            with pytest.raises(ConnectionError):
                await host.tool.deliver(job)
            await host.turn()
            first = host.updates[0]
            row = await host.tasks.load_task(host.agent.task_id(first.event_id))
            proof = _proof(row.result, first.session_id)
            assert proof is not None
            for n in range(6):
                await host.agent.enqueue(
                    host.app, thread_key="thread", event_id=f"other-{n}", text="Continue."
                )
                await host.turn()
            checkpoint = await host.app.session_store.load_checkpoint(first.session_id)
            assert proof.original_admission(checkpoint) is None
            assert await host.journal.load("background.done.1") is None
            host.ack = "ok"
            assert await host.tool.deliver(job) == "pending"
            assert [u.ordinal for u in host.updates] == [1, 1, 2]
            await host.turn()
            assert await host.tool.deliver(job) == "accepted"
            await host.turn()
            turns = await host.tasks.list_tasks(host.agent.query)
            assert len(turns) == 10 and all(t.status is TaskStatus.COMPLETED for t in turns)
            assert not host.finals[0].text.startswith("Output gap")
            assert host.launches == ["stdout"]

    monkeypatch.setattr(_invocation_lifecycle, "INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS", 8)
    asyncio.run(scenario())


def test_invalid_failure_or_missing_preparation_cannot_release_final():
    async def scenario():
        host = Host()
        async with host.app:
            job = await host.submit()
            await host.work()
            assert await host.tool.deliver(job) == "pending"
            with patch.object(DemoModelProvider, "stream", side_effect=ValueError("failed")):
                await host.turn()
            tid = host.agent.task_id(host.updates[0].event_id)
            load = host.tasks.load_task
            row = await load(tid)
            assert row.status is TaskStatus.FAILED

            async def corrupt(task_id):
                return replacement if task_id == tid else await load(task_id)

            with patch.object(host.tasks, "load_task", corrupt):
                for change in (
                    {"status": "superseded"},
                    {"status": "unknown"},
                    {"reason": "other"},
                    {"interaction_id": "wrong"},
                    {"released_run_epoch": row.error["released_run_epoch"] + 2},
                    {"completion_event_id": "wrong"},
                    {"session_instance_id": "other"},
                ):
                    replacement = row.model_copy(update={"error": {**row.error, **change}})
                    assert await host.tool.deliver(job) == "unknown"
                replacement = row.model_copy(update={"error": {"message": "worker failed"}})
                assert await host.tool.deliver(job) == "unknown"
                replacement = row.model_copy(update={"status": TaskStatus.CANCELLED})
                assert await host.tool.deliver(job) == "unknown"

            load_step = host.steps.load_step

            async def missing(task_id, step):
                saved = await load_step(task_id, step)
                if task_id == tid and saved and "attempt_nonce" in saved.result:
                    return None
                return saved

            with patch.object(host.steps, "load_step", missing):
                assert await host.tool.deliver(job) == "unknown"
            with patch.object(
                host.app._runtime_session_store,
                "_load_historical_interaction_settlement_record",
                return_value={},
            ):
                assert await host.tool.deliver(job) == "unknown"
            assert not host.finals and await host.journal.load("background.done.1") is None
            assert await host.tool.deliver(job) == "accepted"

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_copy", [False, True])
def test_copy_back_requires_the_matching_session_publication(tmp_path, fail_copy):
    async def scenario():
        source, target = tmp_path / "source", tmp_path / "target"
        source.mkdir()
        target.mkdir()
        now = datetime.now(UTC)
        host = Host(clock=lambda: now)
        host.chunks = [b"one\n"]
        async with host.app:
            host.app.register_environment(
                Environment(
                    EnvironmentSpec(name="local"),
                    workspace=LocalWorkspace(source, workspace_id="source"),
                    binding=SyncBinding(
                        target_workspace=LocalWorkspace(target, workspace_id="target"),
                        max_file_bytes=len(b"fixed"),
                    ),
                ),
                default=True,
            )
            job = await host.submit()
            await host.work()
            assert await host.tool.deliver(job) == "pending"
            stream = DemoModelProvider.stream

            def write(provider, request):
                (target / "result").write_bytes(b"too large" if fail_copy else b"fixed")
                return stream(provider, request)

            with patch.object(DemoModelProvider, "stream", write):
                await host.turn()
            tid = host.agent.task_id(host.updates[0].event_id)
            if fail_copy:
                row = await host.tasks.load_task(tid)
                assert row.status is TaskStatus.PENDING
                assert await host.tool.deliver(job) == "pending"
                now = row.available_at
                (target / "result").write_bytes(b"fixed")
                await host.turn()
                row = await host.tasks.load_task(tid)
                assert row.status is TaskStatus.PENDING
                now = row.available_at
                assert await host.app.drain_environment_cleanups()
                await host.turn()
            row = await host.tasks.load_task(tid)
            assert row.status is (TaskStatus.FAILED if fail_copy else TaskStatus.COMPLETED)
            store = host.app._runtime_session_store
            load = store._load_historical_interaction_settlement_record

            async def missing(sid, event_id, *, terminal=False):
                return None if terminal else await load(sid, event_id)

            with patch.object(store, "_load_historical_interaction_settlement_record", missing):
                assert await host.tool.deliver(job) == "unknown"
            assert not host.finals
            assert await host.tool.deliver(job) == "accepted"
            assert host.finals[0].text.startswith("Output gap") is fail_copy

    asyncio.run(scenario())
