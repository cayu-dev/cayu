"""Whoever does what the error for an early decision says gets the decision accepted.

Each caller sends its decision too early and then follows the error's text to the letter:
the same call again, or, when a worker has the task, the call with a claim of its
continuation or with that worker's own authority, whichever the worker left.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from tests.core.late_copy_back_support import Gate, Worker
from tests.core.test_early_decision import ask, decision, send
from tests.core.test_ended_run_lets_go import (
    add_agent,
    hold_copy_back,
    stored,
)
from tests.core.test_late_copy_back import backends
from tests.core.test_late_copy_back import workers as workers

from cayu import EventType, SessionStatus
from cayu.runtime._inbox_continuation import controlled_inbox_continuation
from cayu.runtime.human_attention import HumanAttentionRequest
from cayu.sessions import PendingActionQuery, SessionRunEnding
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskQuery,
    run_task_worker,
    run_task_worker_until_idle,
)
from cayu.tasks.worker import TaskHandlerOutcome

JOBS = TaskQuery(type="job")
SAME, WORKER, ORIGINAL = "send the same call again shortly", "which a worker has", None
# Who has the task, the worker that the decision names, what the caller is told, and what is
# accepted once the run has let go. "worker" is `run_task_worker`, which hands the task off.
# "own" is an application that claimed the task itself and keeps it.
CALLERS = {
    "no task": (None, None, SAME, "same"),
    "no task, but a worker named": (None, "first", ORIGINAL, "nothing"),
    "no task, by the inbox": (None, "inbox", SAME, "same"),
    "a task of the run": ("run", None, SAME, "same"),
    "a task of the run, but a worker named": ("run", "first", ORIGINAL, "nothing"),
    "a task of the run, by the inbox": ("run", "inbox", ORIGINAL, "nothing"),
    "a worker's task": ("worker", None, WORKER, "claim"),
    "a worker's task, by that worker": ("worker", "first", WORKER, "claim"),
    "a worker's task, by another worker": ("worker", "wrong", ORIGINAL, "nothing"),
    "a worker's task, by the inbox": ("worker", "inbox", ORIGINAL, "same"),
    "an own worker's task": ("own", None, WORKER, "that worker"),
    "an own worker's task, by that worker": ("own", "first", WORKER, "same"),
    "an own worker's task, by another worker": ("own", "wrong", ORIGINAL, "nothing"),
    "an own worker's task, by the inbox": ("own", "inbox", ORIGINAL, "nothing"),
}


async def _inbox(worker, request) -> list[EventType]:
    """What the server's settle route does with ``task_continuation="claim"``."""

    [waiting] = (
        await worker.store.query_pending_actions(PendingActionQuery(session_id=worker.session_id))
    ).actions
    reference = HumanAttentionRequest.from_pending_action(waiting).reference
    stream = controlled_inbox_continuation(worker.app, request, reference)
    return [event.type async for event in stream]


async def _claim(worker) -> dict[str, str]:
    page = await Worker.tasks.claim_interrupted_task_continuation(
        "claimer", JOBS, handoff_id=str(uuid4())
    )
    assert page.task is not None
    return {"task_worker_id": "claimer", "task_handoff_id": page.task.interrupted_handoff_id}


@pytest.fixture
def tasks(monkeypatch):
    store = InMemoryTaskStore()
    monkeypatch.setattr(Worker, "tasks", store)
    return store


async def _sent_early(worker, runs, names, told):
    """Send it, check that it changed nothing, and return what sends the same call again."""

    async def call(**authority):
        if names == "inbox":
            return await _inbox(worker, request)
        return await send(worker, request.model_copy(update=authority))

    named = {} if names in {None, "inbox"} else {"task_worker_id": names}
    asks = worker.asks
    request = await decision(worker, asks, **named)
    before = await stored(worker)
    recover = runs is not None or before[0] is SessionStatus.INTERRUPTED
    with pytest.raises(Exception) as refused:
        await call()
    assert await stored(worker) == before
    assert isinstance(refused.value, SessionRunEnding) is (told is not ORIGINAL), refused.value
    if told is not ORIGINAL:
        assert told in str(refused.value)
        text = str(refused.value)
        assert ("the call is accepted once" in text) is not recover
        assert ("recover_incomplete_session" in text) is recover
        assert ("recovers interrupted handoffs" in text) is (told is WORKER)
    return call


@backends
@pytest.mark.parametrize("asks", ["approve", "answer"])
@pytest.mark.parametrize("caller", CALLERS)
def test_what_the_error_says_works(workers, tasks, asks, caller):
    runs, names, told, then = CALLERS[caller]

    async def scenario():
        first, second = workers(), workers()
        for worker in (first, second):
            add_agent(worker.app, asks)
            worker.asks = asks
        asked, held = Gate(), hold_copy_back(first)
        job = None
        if runs is not None:
            job = await first.app.create_task(TaskCreate(type="job", assigned_agent_name="writer"))
        if runs == "worker":

            async def handle(_app, mine, worker_id):
                lease = mine.lease_expires_at
                named = {"task_worker_id": worker_id, "task_lease_expires_at": lease}
                await ask(first, asked, task_id=mine.id, **named)
                return TaskHandlerOutcome.SESSION_INTERRUPTED

            options = {"query": JOBS, "max_tasks": 1, "reclaim": False}
            work = run_task_worker(first.app, tasks, handle, worker_id="first", **options)
        else:
            attached = {} if job is None else {"task_id": job.id}
            if runs == "own":
                mine = await tasks.claim_task("first", JOBS, lease_seconds=600)
                attached["task_worker_id"] = "first"
                attached["task_lease_expires_at"] = mine.lease_expires_at
            work = ask(first, asked, **attached)
        running = asyncio.create_task(work)
        await asked.reached.wait()
        # The inbox lists a request once its session is interrupted.
        if names != "inbox":
            await _sent_early(second, runs, names, told)
        asked.opened.set()
        await held.reached.wait()
        assert (await stored(first))[0] is SessionStatus.INTERRUPTED
        again = await _sent_early(second, runs, names, told)
        held.opened.set()
        await running

        if then == "nothing":
            # Nor would the same call have worked now.
            with pytest.raises((ValueError, RuntimeError)):
                await again()
        else:
            if told is WORKER:
                # What the error tells the caller to look at.
                handed_off = (await tasks.load_task(job.id)).worker_id is None
                assert handed_off is (then == "claim")
            authority = {}
            if then == "claim":
                authority = await _claim(second)
            elif then == "that worker":
                authority = {"task_worker_id": "first"}
            assert (await again(**authority))[-1] is EventType.SESSION_COMPLETED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 240))


async def _ask_and_stay(location, root, session_id, jobs, job_id, runs, moment) -> None:
    """The asking process: it says when its decision can be read, and waits to be killed."""

    Worker.tasks = SQLiteTaskStore(jobs)
    worker = Worker(location, root, session_id)
    add_agent(worker.app, "deny")
    held, attached = hold_copy_back(worker), {}
    if runs != "None":
        attached["task_id"] = job_id
    if runs == "worker":
        # Nobody renews this lease: its worker is this process.
        mine = await Worker.tasks.claim_task("first", JOBS, lease_seconds=15)
        attached["task_worker_id"] = "first"
        attached["task_lease_expires_at"] = mine.lease_expires_at

    async def tell():
        if moment == "running":
            print("asked", flush=True)
            await Gate()()

    opened = Gate()
    opened.opened.set()
    asking = asyncio.create_task(ask(worker, opened, inside=tell, **attached))
    if moment == "interrupted":
        await held.reached.wait()
        print("asked", flush=True)
    await asking


@backends
@pytest.mark.parametrize("moment", ["running", "interrupted"])
@pytest.mark.parametrize(
    "caller",
    [
        "no task",
        "a task of the run",
        "a worker's task",
        "a worker's task, by that worker",
    ],
)
def test_what_the_error_says_about_a_lost_process_works(
    workers, tmp_path, monkeypatch, caller, moment
):
    runs, names, told, _then = CALLERS[caller]
    jobs = str(tmp_path / "tasks.sqlite")
    tasks = SQLiteTaskStore(jobs)
    monkeypatch.setattr(Worker, "tasks", tasks)

    async def scenario():
        second = workers()
        add_agent(second.app, "deny")
        second.asks = "deny"  # What an approved call reads may be lost with the process.
        job_id = "none"
        if runs is not None:
            job = TaskCreate(type="job", assigned_agent_name="writer")
            job_id = (await second.app.create_task(job)).id
        command = [sys.executable, "-m", "tests.core.test_early_decision_advice"]
        command += [*workers.arguments, jobs, job_id, str(runs), moment]
        asking = await asyncio.create_subprocess_exec(
            *command, cwd=Path(__file__).parents[2], stdout=asyncio.subprocess.PIPE
        )
        try:
            assert await asking.stdout.readline() == b"asked\n"
            again = await _sent_early(second, runs, names, told)
        finally:
            asking.kill()
            await asking.wait()

        async def let_go() -> bool:
            owner = await second.store._inspect_session_execution_owner(second.session_id)
            return owner.state != "executing"

        while not await let_go():
            await asyncio.sleep(0.1)
        authority = {}
        if runs is not None or moment == "interrupted":
            await second.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=second.session_id)
            )
        if runs == "worker":

            async def nothing_new(*_args):
                raise AssertionError("There is no new task.")

            while (await tasks.load_task(job_id)).worker_id is not None:
                await run_task_worker_until_idle(
                    second.app, tasks, nothing_new, worker_id="recovers", query=JOBS
                )
                await asyncio.sleep(0.5)
            authority = await _claim(second)
        assert (await again(**authority))[-1] is EventType.SESSION_COMPLETED
        await second.close()

    try:
        asyncio.run(asyncio.wait_for(scenario(), 240))
    finally:
        asyncio.run(tasks.close())


if __name__ == "__main__":
    asyncio.run(_ask_and_stay(*sys.argv[1:]))
