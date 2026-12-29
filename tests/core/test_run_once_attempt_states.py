"""``run_once(attempts=N)``: every state a stored attempt can be in, and what the next call does.

``NEXT`` starts the next attempt, ``SAME`` returns this one without a model call, and
``REFUSED`` raises ``RunOnceSessionNotFinished`` and starts nothing.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from tests.core._run_once_process import perform
from tests.core.test_session_execution_presence import _stores

from cayu import AgentSpec, CayuApp, Message, RunRequest, SessionStatus
from cayu.budgets import RunLimits
from cayu.events import Event, EventType
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    EventQuery,
    InterruptSessionRequest,
    RunOnceSessionDeleted,
    RunOnceSessionNotFinished,
    SessionStore,
    run_once,
    run_once_attempt_id,
    run_to_completion,
)
from cayu.tasks import InMemoryTaskStore, TaskCreate, run_task_worker
from cayu.tools import AlwaysRequireApprovalToolPolicy, SleepUntilTool, UserInputTool
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.subagents import SubagentSpec, SubagentTool

NEXT, SAME, REFUSED = "next", "same", "refused"
BACKENDS = ["memory", "sqlite", "postgres"]


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:run-once-states:{name}", behavior_version="1", implementation_version="1"
    )


def _faulty(base: type) -> type:
    class Store(base):
        """Its connection breaks, or hangs, around one chosen write."""

        invocation_lifecycle_command_version = 1
        refuses = loses = unreadable = hangs = None

        async def append_event(self, session_id, event):
            if event.type == self.refuses:
                raise ConnectionError("append refused")
            await super().append_event(session_id, event)
            if event.type == self.loses:
                self.loses, self.unreadable = None, event.id
                raise ConnectionError("append acknowledgement lost")

        async def query_events(self, query):
            if self.unreadable is not None and query.event_id == self.unreadable:
                self.unreadable = None
                raise TimeoutError("reconciliation unavailable")
            return await super().query_events(query)

        async def publish_interaction_transition(self, *args, **kwargs):
            published = await super().publish_interaction_transition(*args, **kwargs)
            if self.hangs is not None and kwargs["to_status"] is SessionStatus.COMPLETED:
                self.hangs.set()
                await self.released.wait()
            return published

    return Store


class _Post(Tool):
    def __init__(self, effect: str) -> None:
        self.spec = ToolSpec(
            name="post",
            description="Post something outside.",
            input_schema={"type": "object", "properties": {}},
            effect=ToolEffect(effect),
            max_terminal_payload_bytes=4096,
            execution_profile_identity=_identity("post"),
        )
        self.started, self.blocks, self.breaks = asyncio.Event(), False, False

    async def run(self, ctx, args):
        self.started.set()
        if self.blocks:
            await asyncio.Event().wait()
        if self.breaks:
            raise RuntimeError("The tool broke.")
        return ToolResult(content="Posted.")


class _Script(ModelProvider):
    """Plays the planned steps, one per call, and then answers."""

    name = "scripted"
    execution_profile_identity = _identity("provider")

    def __init__(self, steps: list[str]) -> None:
        self.steps, self.calls, self.started = steps, 0, asyncio.Event()

    async def stream(self, request):
        self.calls += 1
        step = self.steps.pop(0) if self.steps else "answer"
        if step == "block":
            self.started.set()
            await asyncio.Event().wait()
        if step == "fail":
            raise RuntimeError("The provider broke.")
        if step == "answer":
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
            return
        tomorrow = (datetime.now(UTC) + timedelta(days=1)).isoformat()
        arguments = {
            "post": {},
            "ask_user": {"question": "Which?"},
            "sleep_until": {"until": tomorrow},
            "subagent": {"agent": "child", "task": "work"},
        }[step]
        yield ModelStreamEvent.tool_call(id=f"call-{self.calls}", name=step, arguments=arguments)
        yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})


class _World:
    def __init__(self, store) -> None:
        self.store = store
        # The tests of a module share one PostgreSQL database.
        self.name = f"verify-{uuid4().hex}"
        self.tasks: list[asyncio.Task] = []
        self.context_policy = None

    def build(
        self, *steps: str, effect="external", policy=None, script=_Script, post=_Post, **app
    ) -> None:
        self.model, self.post = script(list(steps)), post(effect)
        self.app = CayuApp(session_store=self.store, enable_logging=False, **app)
        self.app.register_provider(self.model, default=True)
        extra = []
        if "sleep_until" in steps:
            extra.append(SleepUntilTool())
        if "subagent" in steps:
            child = SubagentSpec(agent_name="child")
            extra.append(
                SubagentTool(
                    self.app,
                    agents={"child": child},
                    execution_profile_identity=_identity("subagent"),
                )
            )
        self.app.register_agent(
            AgentSpec(name="writer", model="scripted-model"),
            tools=[self.post, UserInputTool(), *extra],
            tool_policy=policy,
            context_policy=self.context_policy,
        )
        self.app.register_agent(
            AgentSpec(name="child", model="scripted-model"), tools=[UserInputTool()]
        )

    def request(self, **overrides) -> RunRequest:
        messages = [Message.text("user", "Write it.")]
        return RunRequest(agent_name="writer", session_id=self.name, messages=messages, **overrides)

    async def ask(self, attempts=3, app=None, **overrides):
        return await run_once(app or self.app, self.request(**overrides), attempts=attempts)

    async def start_and_cancel(self, started) -> None:
        running = asyncio.create_task(self.ask(attempts=1))
        await started.wait()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    async def stop(self) -> None:
        stopping = InterruptSessionRequest(session_id=self.name, reason="Not now.")
        async for _ in self.app.interrupt_session(stopping):
            pass

    async def ends(self) -> list[tuple]:
        ended = (
            EventType.SESSION_COMPLETED,
            EventType.SESSION_FAILED,
            EventType.SESSION_INTERRUPTED,
        )
        records = await self.store.query_events(EventQuery(session_id=self.name, event_types=ended))
        return [
            (record.event.type, record.event.payload.get("interruption_type")) for record in records
        ]


async def _running(world) -> None:
    world.build("block")
    world.tasks.append(asyncio.create_task(world.ask(attempts=1)))
    await world.model.started.wait()
    steps = world.model
    world.build()  # Another application asks.
    world.model.calls = steps.calls


async def _completed_unpublished_by_a_live_owner(world) -> None:
    world.build()
    world.store.hangs = asyncio.Event()
    world.tasks.append(asyncio.create_task(world.ask(attempts=1)))
    await world.store.hangs.wait()
    world.store.hangs = None
    calls = world.model.calls
    world.build()
    world.model.calls = calls


async def _completed(world) -> None:
    world.build()
    await world.ask()


async def _failed(world) -> None:
    world.build("fail")
    await world.ask(attempts=1)


async def _waits_for_approval(world) -> None:
    world.build("post", policy=AlwaysRequireApprovalToolPolicy())
    await world.ask()


async def _waits_for_an_answer(world) -> None:
    world.build("ask_user")
    await world.ask()


async def _waits_for_a_wake(world) -> None:
    world.build("sleep_until", task_store=InMemoryTaskStore())
    await world.ask()


async def _waits_for_a_child(world) -> None:
    world.build("subagent", "ask_user")
    await world.ask()


async def _caller_cancelled(world) -> None:
    world.build("block")
    await world.start_and_cancel(world.model.started)


def _cancelled_in_a_call(effect):
    async def arrange(world) -> None:
        world.build("post", effect=effect)
        world.post.blocks = True
        await world.start_and_cancel(world.post.started)
        world.post.blocks = False

    return arrange


async def _app_closed_and_run_cancelled(world) -> None:
    world.build("block")
    running = asyncio.create_task(world.ask(attempts=1))
    await world.model.started.wait()
    await world.app.aclose(timeout_s=0.1)
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    calls = world.model.calls
    world.build()
    world.model.calls = calls


async def _task_cancelled_by_its_queue(world) -> None:
    queue = InMemoryTaskStore()
    world.build("block", task_store=queue)
    await queue.create_task(TaskCreate(task_id="job", type="job"))

    async def handle(app, task, worker_id):
        await world.ask()

    stop = asyncio.Event()
    worker = asyncio.create_task(
        run_task_worker(
            world.app,
            queue,
            handle,
            worker_id="worker",
            lease_seconds=9,
            poll_interval_s=0.05,
            execution_grace_s=0.1,
            stop=stop,
        )
    )
    await world.model.started.wait()
    await queue.cancel_task("job")
    while not await world.ends():
        await asyncio.sleep(0.02)
    stop.set()
    await worker


async def _reached_a_limit(world) -> None:
    world.build("post", "post")
    await world.ask(attempts=1, limits=RunLimits(max_tool_calls=1))


async def _external_call_broke(world) -> None:
    world.build("post")
    world.post.breaks = True
    await world.ask(attempts=1)


def _result_never_stored(effect):
    async def arrange(world) -> None:
        world.build("post", effect=effect)
        world.store.refuses = EventType.TOOL_CALL_COMPLETED
        await world.ask(attempts=1)
        world.store.refuses = None
        assert (await world.store.load(world.name)).status is SessionStatus.FAILED

    return arrange


async def _failed_with_an_unknown_external_call(world) -> None:
    # No run ends this way, so the stored state is made from an interrupted one.
    await _external_call_broke(world)
    await world.store.update_status(world.name, SessionStatus.FAILED)
    records = await world.store.query_events(EventQuery(session_id=world.name))
    stopped = [r.event for r in records if r.event.type == EventType.SESSION_INTERRUPTED][-1]
    await world.store.append_event(
        world.name,
        Event(
            type=EventType.SESSION_FAILED,
            session_id=world.name,
            interaction_id=stopped.interaction_id,
            agent_name=stopped.agent_name,
            payload={
                "error": "The run failed.",
                "error_type": "RuntimeError",
                "failure_evidence": {"session_id": world.name},
            },
        ),
    )


async def _closed_while_waiting(world) -> None:
    await _waits_for_approval(world)
    await world.app.close_session(world.name, reason="Not wanted.")


async def _closed_without_its_event(world) -> None:
    await _waits_for_approval(world)
    world.store.refuses = EventType.SESSION_FAILED
    with pytest.raises(ConnectionError):
        await world.app.close_session(world.name, reason="Not wanted.")
    world.store.refuses = None
    assert (await world.ends())[-1][0] == EventType.SESSION_INTERRUPTED


async def _closed_after_a_cancel(world) -> None:
    await _caller_cancelled(world)
    await world.app.close_session(world.name, reason="Not wanted.")


async def _abandoned_with_an_unknown_call(world) -> None:
    await _cancelled_in_a_call("external")(world)
    await world.app.abandon_session(world.name)


async def _stopped_in_a_model_call(world) -> None:
    world.build("block")
    running = asyncio.create_task(world.ask(attempts=1))
    await world.model.started.wait()
    await world.stop()
    await running


async def _stopped_in_an_external_call(world) -> None:
    world.build("post")
    world.post.blocks = True
    running = asyncio.create_task(world.ask(attempts=1))
    await world.post.started.wait()
    await world.stop()
    await running
    world.post.blocks = False


STATES = [
    ("running", _running, REFUSED),
    ("completed", _completed, SAME),
    ("completed, its owner still publishing", _completed_unpublished_by_a_live_owner, REFUSED),
    ("failed", _failed, NEXT),
    ("waits for an approval", _waits_for_approval, SAME),
    ("waits for an answer", _waits_for_an_answer, SAME),
    ("waits for a wake", _waits_for_a_wake, SAME),
    ("waits for a child session", _waits_for_a_child, SAME),
    ("its caller was cancelled", _caller_cancelled, NEXT),
    ("its app was closed", _app_closed_and_run_cancelled, NEXT),
    ("its task was cancelled", _task_cancelled_by_its_queue, NEXT),
    ("cancelled in a call without effect", _cancelled_in_a_call("none"), NEXT),
    ("cancelled in an idempotent call", _cancelled_in_a_call("idempotent"), NEXT),
    ("cancelled in an external call", _cancelled_in_a_call("external"), SAME),
    ("reached a limit", _reached_a_limit, NEXT),
    ("its external call broke", _external_call_broke, SAME),
    ("failed, result without effect not stored", _result_never_stored("none"), NEXT),
    ("failed, idempotent result not stored", _result_never_stored("idempotent"), NEXT),
    # The effect record says that this one succeeded, so its outcome is known.
    ("failed, external result not published", _result_never_stored("external"), NEXT),
    ("failed, external call unknown", _failed_with_an_unknown_external_call, SAME),
    ("closed while waiting", _closed_while_waiting, SAME),
    ("closed, its event never published", _closed_without_its_event, SAME),
    ("closed after it was cancelled", _closed_after_a_cancel, SAME),
    ("abandoned with an unknown call", _abandoned_with_an_unknown_call, SAME),
    ("stopped in a model call", _stopped_in_a_model_call, SAME),
    ("stopped in an external call", _stopped_in_an_external_call, SAME),
]


@pytest.fixture
def world(request, sqlite_resources):
    """Run one scenario on the parametrized backend, with nothing left behind."""

    def run(scenario, backend):
        async def main():
            async with _stores(backend, request, sqlite_resources) as (store, _):
                store.__class__, store.released = _faulty(type(store)), asyncio.Event()
                made = _World(store)
                try:
                    return await scenario(made)
                finally:
                    store.released.set()
                    for task in made.tasks:
                        task.cancel()
                    await asyncio.gather(*made.tasks, return_exceptions=True)

        # Only ends a scenario that hangs: ten attempts take most of a minute on a busy machine.
        return asyncio.run(asyncio.wait_for(main(), 600))

    return run


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("arrange", "expected"), [pytest.param(*row[1:], id=row[0]) for row in STATES]
)
def test_the_stored_state_decides(arrange, expected, backend, world) -> None:
    async def scenario(world):
        await arrange(world)
        before = world.model.calls
        for _ in range(2):  # Asking again changes nothing.
            if expected is REFUSED:
                with pytest.raises(RunOnceSessionNotFinished) as refused:
                    await world.ask()
                assert refused.value.session_id == world.name
            else:
                outcome = await world.ask()
                assert outcome.session_id == run_once_attempt_id(
                    world.name, 2 if expected is NEXT else 1
                )
                assert outcome.ok or expected is SAME
        assert world.model.calls == before + (expected is NEXT)
        later = [run_once_attempt_id(world.name, 2), run_once_attempt_id(world.name, 3)]
        assert len(await world.store.load_sessions(later)) == (expected is NEXT)

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("steps", "event", "status"),
    [
        (["answer"], EventType.SESSION_COMPLETED, SessionStatus.COMPLETED),
        (["ask_user"], EventType.SESSION_INTERRUPTED, SessionStatus.INTERRUPTED),
    ],
)
def test_a_lost_acknowledgement_does_not_replace_what_the_store_holds(
    steps, event, status, backend, world
) -> None:
    async def scenario(world):
        world.build(*steps, *steps)
        world.store.loses = event
        outcome = await world.ask()
        assert world.store.loses is None  # The append did lose its acknowledgement.
        assert (outcome.session_id, outcome.status) == (world.name, status)
        assert world.model.calls == 1

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_completed_attempt_whose_event_was_refused_is_not_replaced(backend, world) -> None:
    async def scenario(world):
        world.build()
        world.store.refuses = EventType.SESSION_COMPLETED
        with pytest.raises(RunOnceSessionNotFinished) as refused:
            await world.ask()
        # The caller learns what went wrong in the run it started.
        assert "append refused" in refused.value.__notes__[0]
        world.store.refuses = None
        outcome = await world.ask()
        assert outcome.ok and outcome.session_id == world.name and world.model.calls == 1

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("steps", "deleted", "answer", "calls"),
    [
        (["fail", "answer"], [1], 2, 0),  # A completed attempt answers.
        (["fail", "fail"], [1], 3, 1),  # A missing earlier id was used.
        (["fail", "answer"], [2], 2, 1),  # Nothing shows that the newest one existed.
        (["fail", "answer"], [1, 2], 1, 1),  # Deleted together: new work.
    ],
)
def test_attempts_that_were_deleted(steps, deleted, answer, calls, backend, world) -> None:
    async def scenario(world):
        world.build(*steps)
        await world.ask(attempts=2)
        for attempt in deleted:
            await world.store.delete_session(run_once_attempt_id(world.name, attempt))
        before = world.model.calls
        outcome = await world.ask()
        assert outcome.ok and outcome.session_id == run_once_attempt_id(world.name, answer)
        assert world.model.calls == before + calls

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("deleted", [[1], [2], [1, 2]])
def test_the_application_deleted_an_attempt(deleted, backend, world) -> None:
    async def scenario(world):
        world.build("fail", "fail")
        await world.ask(attempts=2)
        for attempt in deleted:
            await world.app.delete_session(
                run_once_attempt_id(world.name, attempt), finished_only=False
            )
        if deleted == [1]:
            # The one after it says that the first was used.
            assert (await world.ask(attempts=2)).session_id == run_once_attempt_id(world.name, 2)
        else:
            with pytest.raises(RunOnceSessionDeleted) as refused:
                await world.ask(attempts=3)
            assert refused.value.session_id == run_once_attempt_id(world.name, deleted[-1])
        assert world.model.calls == 2

    world(scenario, backend)


def test_work_that_is_done_costs_one_load_and_the_events_of_its_attempt(world) -> None:
    async def scenario(world):
        world.build("fail", "fail", "answer")
        await world.ask()
        reads = []
        for name in (
            "last_run_once_attempt",
            "load",
            "load_sessions",
            "is_session_id_retired",
            "load_checkpoint",
            "query_events",
            "query_pending_actions",
        ):
            read = getattr(world.store, name)

            async def counted(*args, _read=read, _name=name, **kwargs):
                reads.append(_name)
                return await _read(*args, **kwargs)

            setattr(world.store, name, counted)
        for attempts in (3, 1500, 1):
            reads.clear()
            assert (await world.ask(attempts=attempts)).ok
            # With one attempt it first looks whether a higher count made more.
            looked = ["last_run_once_attempt"] * (2 if attempts == 1 else 1)
            assert reads == [*looked, "load", "query_events"]

    world(scenario, "sqlite")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("traces", "answer"),
    [
        # What is left of attempts 1, 2, ...: "failed" or "completed" (stored), "retired" (only
        # the deletion's receipt), "gone" (nothing). The number of the attempt that answers.
        (["gone", "completed"], 2),
        (["gone", "failed"], 2),
        (["gone", "retired"], 2),
        (["failed", "retired"], 2),
        (["retired", "completed"], 2),
        (["failed", "gone", "completed"], 3),
        (["failed", "gone", "retired"], 3),
        (["retired", "gone"], 1),
        (["failed", "gone"], 1),
        (["gone", "gone", "gone"], None),
        # The number decides, not the order of the texts.
        (["gone", "failed", *["gone"] * 7, "completed"], 10),
        (["gone", "failed", *["gone"] * 7, "retired"], 10),
    ],
    ids=lambda value: "-".join(value) if isinstance(value, list) else None,
)
def test_the_last_attempt_with_a_trace_decides(traces, answer, backend, world) -> None:
    async def scenario(world):
        done = "completed" in traces
        world.build(*(["fail"] * (len(traces) - 1)), "answer" if done else "fail")
        await world.ask(attempts=len(traces))
        # None of these names an attempt at the work, however it sorts.
        for other in ("~attempt-99x", "~attempt-1", "~attempt-", "~attempt-04", "0"):
            request = world.request().model_copy(update={"session_id": world.name + other})
            assert (await run_to_completion(world.app, request)).ok
        for number, trace in enumerate(traces, 1):
            name = run_once_attempt_id(world.name, number)
            if trace == "retired":
                await world.app.delete_session(name, finished_only=False)
            elif trace == "gone":
                await world.store.delete_session(name)
        last = None if answer is None else (answer, traces[answer - 1] == "retired")
        assert await world.store.last_run_once_attempt(world.name) == last
        before = world.model.calls
        # The count may be lower than it was, or higher.
        for attempts in [] if last is None else [1, answer, *([answer + 5] if done else [])]:
            if last[1]:
                with pytest.raises(RunOnceSessionDeleted) as refused:
                    await world.ask(attempts=attempts)
                assert refused.value.session_id == run_once_attempt_id(world.name, answer)
            else:
                outcome = await world.ask(attempts=attempts)
                assert outcome.session_id == run_once_attempt_id(world.name, answer)
                assert outcome.ok is done
        assert world.model.calls == before
        if last is None or not (done or last[1]):
            following = 1 if last is None else answer + 1
            outcome = await world.ask(attempts=following)
            assert outcome.ok
            assert outcome.session_id == run_once_attempt_id(world.name, following)
            assert world.model.calls == before + 1

    world(scenario, backend)


def test_a_store_that_cannot_find_the_attempts_makes_one(world, monkeypatch) -> None:
    async def scenario(world):
        world.build("fail", "answer")
        monkeypatch.setattr(
            type(world.store), "last_run_once_attempt", SessionStore.last_run_once_attempt
        )
        assert (await world.ask(attempts=1)).status is SessionStatus.FAILED
        with pytest.raises(NotImplementedError, match="Implement last_run_once_attempt"):
            await world.ask(attempts=2)
        assert world.model.calls == 1

    world(scenario, "memory")


@pytest.mark.parametrize("wait", ["RUNNING", "PENDING"])
def test_a_store_that_cannot_attest_an_owner_proves_nothing(wait, world) -> None:
    async def scenario(world):
        await _running(world)
        world.store._execution_owners.pop(world.name)
        stored = world.store._sessions
        stored[world.name] = stored[world.name].model_copy(update={"status": SessionStatus[wait]})
        with pytest.raises(RunOnceSessionNotFinished):
            await world.ask()
        assert world.model.calls == 1

    world(scenario, "memory")


# States only another process can leave behind: its worker was killed, or froze.


@pytest.fixture(params=["sqlite", "postgres"])
def process(request, tmp_path):
    """A worker in a process of its own, and the callers after it in this one."""

    dsn = request.getfixturevalue("postgres_dsn") if request.param == "postgres" else None
    if dsn is not None:
        request.getfixturevalue("migrated_postgres_url")
    session = f"work-{uuid4().hex}"
    started: list[subprocess.Popen] = []

    def ask(folder=tmp_path, **options):
        return asyncio.run(perform(folder=str(folder), session=session, dsn=dsn, **options))

    def start(**options):
        options = {"folder": str(tmp_path), "session": session, "dsn": dsn, **options}
        command = [sys.executable, "-m", "tests.core._run_once_process", json.dumps(options)]
        running = subprocess.Popen(
            command,
            cwd=Path(__file__).parents[2],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        started.append(running)
        return running

    def finish(running):
        out, err = running.communicate(timeout=100)
        assert running.returncode == 0, err
        return json.loads(out.splitlines()[-1])

    def die(**options):
        running = start(**options)
        _, err = running.communicate(timeout=100)
        assert running.returncode == 9, err

    def hold(**options):
        """A worker that reached its point, still alive."""
        running = start(**options)
        deadline = time.monotonic() + 100
        while not (tmp_path / "holding").exists():
            assert running.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        return running

    def writing():
        if dsn is None:
            with closing(sqlite3.connect(tmp_path / "sessions.db", timeout=0)) as database:
                try:
                    database.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError:
                    return True
                database.rollback()
                return False
        with psycopg.connect(dsn) as database:
            open_transactions = database.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
                " AND pid <> pg_backend_pid() AND xact_start IS NOT NULL"
            ).fetchone()
        return open_transactions[0] > 0

    def freeze(running):
        """Stop a worker between two writes: inside one, it would keep the store's lock."""
        deadline = time.monotonic() + 60
        while True:
            os.kill(running.pid, signal.SIGSTOP)
            time.sleep(0.1)  # What it had already sent reaches the store.
            if not writing():
                return
            os.kill(running.pid, signal.SIGCONT)
            assert time.monotonic() < deadline
            time.sleep(0.05)

    yield SimpleNamespace(
        ask=ask,
        die=die,
        hold=hold,
        freeze=freeze,
        finish=finish,
        first=session,
        second=run_once_attempt_id(session, 2),
        folder=tmp_path,
        backend=request.param,
    )
    for running in started:
        if running.poll() is None:
            running.kill()
            running.communicate()


# plan, effect, dies_at, whether its environment is registered only there, expected
# attempt, how the first attempt ends, and what it still asks a person.
LOST = [
    pytest.param("answer", "none", "model", False, NEXT, "interrupted", [], id="model call"),
    pytest.param(
        "answer", "none", "model.completed", False, SAME, "completed", [], id="answer stored"
    ),
    pytest.param("post", "none", "effect", False, NEXT, "interrupted", [], id="no effect"),
    pytest.param("post", "idempotent", "effect", False, NEXT, "interrupted", [], id="idempotent"),
    pytest.param(
        "post",
        "external",
        "effect",
        False,
        SAME,
        "interrupted",
        ["manual_recovery"],
        id="external call",
    ),
    pytest.param(
        "answer", "none", "model", True, NEXT, "failed", [], id="model call, no environment"
    ),
    pytest.param(
        "answer",
        "none",
        "model.completed",
        True,
        NEXT,
        "failed",
        [],
        id="answer stored, no environment",
    ),
    pytest.param("post", "none", "effect", True, NEXT, "failed", [], id="no effect, no env"),
    pytest.param("post", "idempotent", "effect", True, NEXT, "failed", [], id="idempotent, no env"),
    pytest.param("post", "external", "effect", True, SAME, "failed", [], id="external, no env"),
    pytest.param("answer", "none", "ended", False, SAME, "completed", [], id="completed"),
    pytest.param("fail", "none", "ended", False, NEXT, "failed", [], id="failed"),
    pytest.param(
        "approve",
        "external",
        "ended",
        False,
        SAME,
        "interrupted",
        ["tool_approval"],
        id="waits for an approval",
    ),
    pytest.param(
        "question",
        "none",
        "ended",
        False,
        SAME,
        "interrupted",
        ["user_input"],
        id="waits for an answer",
    ),
    pytest.param("stopped", "none", "ended", False, SAME, "interrupted", [], id="stopped"),
]


@pytest.mark.parametrize(
    ("plan", "effect", "dies_at", "environment", "expected", "ends", "pending"), LOST
)
def test_a_lost_worker(
    plan, effect, dies_at, environment, expected, ends, pending, process, tmp_path_factory
) -> None:
    work = {"plan": plan, "effect": effect}
    process.die(**work, dies_at=dies_at, environment=environment)
    if process.backend == "sqlite":
        # Settling one session and the whole sweep leave the same state.
        settled = []
        for how in ("settle", "sweep"):
            copy = tmp_path_factory.mktemp(how) / "copy"
            shutil.copytree(process.folder, copy)
            settled.append(process.ask(copy, do=how, **work))
        assert settled[0] == settled[1]
    answer = process.ask(**work)
    assert answer["session"] == (process.second if expected is NEXT else process.first)
    assert answer["calls"] == (2 if expected is NEXT else 1)
    assert (answer["first"], answer["pending"]) == (ends, pending)


# What the model does, after which record the worker is lost, and which attempt follows: a
# next one only when the sandbox is then known to be gone.
LOST_WITH_A_SANDBOX = [
    ("answer", "environment.factory.started", SAME),
    ("answer", "prepared", NEXT),
    ("answer", "acknowledged", NEXT),
    ("answer", "allocated", NEXT),
    ("answer", "environment.factory.completed", NEXT),
    # The run began, so its sandbox stays for a resume.
    ("answer", "model", SAME),
    # The failure is stored together with what it still owes its sandbox.
    ("fail", "interaction.failed", NEXT),
    ("fail", "turn.completed", NEXT),
    ("fail", "environment.binding.finalize_started", NEXT),
    ("fail", "removing", NEXT),
    ("fail", "removed", NEXT),
    ("fail", "disposed", NEXT),
    ("fail", "environment.binding.finalize_completed", NEXT),
]


@pytest.mark.parametrize(
    ("plan", "dies_at", "expected", "settled_by"),
    [
        *((*lost, "ask") for lost in LOST_WITH_A_SANDBOX),
        *((*lost, "sweep") for lost in LOST_WITH_A_SANDBOX[2:4]),
    ],
)
def test_a_worker_lost_with_a_sandbox(plan, dies_at, expected, settled_by, process) -> None:
    work = {"plan": plan, "sandbox": True}
    process.die(**work, dies_at=dies_at)
    if settled_by == "sweep":
        process.ask(**work, do="sweep")
    answer = process.ask(**work)
    living = _living(process)
    if expected is NEXT:
        assert (answer["session"], answer["status"]) == (process.second, "completed")
        assert living == []
    else:
        assert answer["session"] == process.first
        assert len(living) == (dies_at != "environment.factory.started")


def _living(process) -> list[Path]:
    return [path for path in (process.folder / "containers").iterdir() if path.read_text()]


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")
@pytest.mark.parametrize("holds_at", ["interaction.failed", "environment.binding.finalize_started"])
def test_a_slow_worker_keeps_the_sandbox_of_its_failed_run(holds_at, process) -> None:
    work = {"plan": "fail", "sandbox": True, "attempts": 1}
    worker = process.hold(**work, holds_at=holds_at)
    seen = process.ask(**work, do="sweep")
    # Its failure and what it owes are stored, but the worker is still at it.
    assert (seen["first"], seen["ends"]) == ("failed", [])
    assert len(_living(process)) == 1
    (process.folder / "release").touch()
    answer = process.finish(worker)
    assert (answer["status"], answer["ends"]) == ("failed", [["session.failed", None]])
    assert _living(process) == []
    again = process.ask(**work, do="sweep")
    assert again["ends"] == answer["ends"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")
@pytest.mark.parametrize("holds_at", ["interaction.failed", "environment.binding.finalize_started"])
def test_a_worker_frozen_before_it_removed_its_sandbox(holds_at, process) -> None:
    work = {"plan": "fail", "sandbox": True, "attempts": 1}
    worker = process.hold(**work, holds_at=holds_at, lease_seconds=6)
    process.freeze(worker)
    deadline = time.monotonic() + 600  # Only ends a test that hangs.
    while _living(process) and time.monotonic() < deadline:
        time.sleep(0.2)
        swept = process.ask(**work, do="sweep")
    assert _living(process) == []
    assert (swept["first"], swept["ends"]) == ("failed", [["session.failed", None]])
    (process.folder / "release").touch()
    os.kill(worker.pid, signal.SIGCONT)
    worker.communicate(timeout=100)
    after = process.ask(**work, do="sweep")
    assert (after["first"], after["ends"], after["calls"]) == ("failed", swept["ends"], 1)
    assert _living(process) == []


def test_one_attempt_still_leaves_a_lost_session_alone(process) -> None:
    process.die(dies_at="model")
    refused = process.ask(attempts=1)
    assert (refused["refused"], refused["status"]) == (process.first, "running")
    assert (refused["first"], refused["calls"]) == ("running", 1)


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")
@pytest.mark.parametrize("settled_by", ["ask", "sweep"])
@pytest.mark.parametrize("environment", [False, True], ids=["", "no environment"])
def test_a_worker_stopped_from_elsewhere_and_then_killed(environment, settled_by, process) -> None:
    worker = process.hold(holds_at="model", environment=environment)
    process.freeze(worker)
    assert process.ask(do="stop", environment=environment)["first"] == "interrupting"
    refused = process.ask()
    assert (refused["refused"], refused["status"]) == (process.first, "interrupting")
    worker.kill()
    worker.communicate()
    process.ask(do=settled_by)
    answer = process.ask()
    # Without its environment the session fails, and its record keeps the stop.
    ends = ("failed", None) if environment else ("interrupted", "operator")
    assert (answer["first"], answer["kind"]) == ends
    assert (answer["session"], answer["calls"]) == (process.first, 1)


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")
def test_a_worker_frozen_past_its_lease_does_not_start_another_attempt(process) -> None:
    worker = process.hold(holds_at="ended", lease_seconds=6)
    assert process.ask()["refused"] == process.first  # It is still publishing its answer.
    process.freeze(worker)
    answer = process.ask()
    deadline = time.monotonic() + 60
    while "refused" in answer and time.monotonic() < deadline:
        time.sleep(0.2)
        answer = process.ask()
    assert (answer["session"], answer["status"]) == (process.first, "completed")
    (process.folder / "release").touch()
    os.kill(worker.pid, signal.SIGCONT)
    # Its own write is refused now, and the stored answer is the answer.
    assert process.finish(worker) == answer


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")
def test_a_worker_command_ended_by_sigterm_leaves_a_used_attempt(tmp_path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "deployed:build_app"\n\n'
        '[tool.cayu.workers]\nmain = "deployed:work"\n',
        encoding="utf-8",
    )
    (tmp_path / "deployed.py").write_text(
        """import asyncio
from pathlib import Path

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import run_once
from cayu.storage import SQLiteSessionStore


class Provider(ModelProvider):
    name = "scripted"
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:deployed", behavior_version="1", implementation_version="1"
    )

    async def stream(self, request):
        if not Path("started").exists():
            Path("started").touch()
            await asyncio.sleep(3600)
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def build_app():
    app = CayuApp(session_store=SQLiteSessionStore("sessions.db"), enable_logging=False)
    app.register_provider(Provider(), default=True)
    app.register_agent(AgentSpec(name="writer", model="scripted-model"))
    return app


async def work(app, stop):
    request = RunRequest(
        agent_name="writer", session_id="work", messages=[Message.text("user", "Write it.")]
    )
    outcome = await run_once(app, request, attempts=3)
    Path("answer").write_text(f"{outcome.session_id} {outcome.status.value}")
""",
        encoding="utf-8",
    )
    command = [sys.executable, "-m", "cayu.cli", "worker", "main", "--processes", "1"]
    source = str(Path(__file__).parents[2] / "src")
    environment = {**os.environ, "PYTHONPATH": source}
    worker = subprocess.Popen(
        [*command, "--shutdown-grace-seconds", "0.2"], cwd=tmp_path, env=environment
    )
    try:
        deadline = time.monotonic() + 100
        while not (tmp_path / "started").exists():
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(timeout=60) == 124
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    # The next release's worker. Its own sweep is off: while that settles the session,
    # run_once refuses instead of starting anything.
    command += ["--orphaned-session-reconcile-interval-seconds", "off"]
    subprocess.run(command, cwd=tmp_path, env=environment, check=True, timeout=120)
    assert (tmp_path / "answer").read_text() == "work~attempt-2 completed"
