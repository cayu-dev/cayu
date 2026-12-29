"""What becomes of a session's task when the files of its last turn are saved first."""

import asyncio
import contextlib
import uuid

import pytest
from tests.core.late_copy_back_support import MARKER, Worker
from tests.core.test_ended_run_lets_go import from_another_process, pause
from tests.core.test_late_copy_back import _files, backends
from tests.core.test_late_copy_back import workers as workers
from tests.core.test_owed_files_before_next_turn import _dispatch, _goes_on, _lose, _turn, _worker
from tests.core.test_owed_files_before_next_turn import source as source
from tests.core.test_owed_files_before_next_turn import tasks as tasks

import cayu.environments.bindings as bindings
from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.sessions.invocation import TaskExecutionSource
from cayu.sessions.requests import ResumeRequest
from cayu.tasks import (
    TaskCreate,
    TaskHandlerOutcome,
    TaskQuery,
    TaskStatus,
    TaskStoreDispatcher,
    run_task_worker,
    session_wakes,
)
from cayu.tasks.creation import task_create_with_runtime_invocation
from cayu.tasks.handoff import TaskInterruptedHandoffConflict
from cayu.tasks.records import TaskClaimLost

GOES_ON, REFUSED = "goes on", "refused"
ELSEWHERE = str(uuid.uuid4())

# The task of the lost turn, as it is once the files are saved. The turn that goes on needs
# it as it was; every way to go on answers the same.
OF_THE_LAST_TURN = {
    "as it was": ({}, GOES_ON),
    "failed": ({"status": TaskStatus.FAILED}, REFUSED),
    "completed": ({"status": TaskStatus.COMPLETED}, REFUSED),
    "cancelled": ({"status": TaskStatus.CANCELLED}, REFUSED),
    "given back": (
        {"status": TaskStatus.PENDING, "session_id": None, "session_instance_id": None},
        REFUSED,
    ),
    "paused": ({"status": TaskStatus.PAUSED}, REFUSED),
    "another worker's": ({"worker_id": "somebody-else"}, REFUSED),
    "another session's": ({"session_id": "elsewhere", "session_instance_id": ELSEWHERE}, REFUSED),
}
# A task that a dispatch names is the new turn's own to start. Saving files changes nothing
# about whether it can, so a session that owes none is asked for the answer.
NAMED_BY_A_DISPATCH = {
    "new": {},
    "paused": {"status": TaskStatus.PAUSED},
    "running elsewhere": {
        "status": TaskStatus.RUNNING,
        "session_id": "elsewhere",
        "session_instance_id": ELSEWHERE,
    },
    "failed": {"status": TaskStatus.FAILED},
}


def _change(task_id, changes):
    task = Worker.tasks._tasks[task_id]
    Worker.tasks._tasks[task_id] = task.model_copy(update=changes)


async def _lost_with_its_task(first, source, monkeypatch, way, task_id):
    if way == "resume":
        await first.interrupt_with_copy_back_owed(task_id=task_id)
        await first.lose_lease()
        from_another_process(monkeypatch)
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        async with asyncio.timeout(30):
            while (
                await first.store._inspect_session_execution_owner(first.session_id)
            ).state == "executing":
                await asyncio.sleep(0.1)
        return
    if way != "wake":
        turn = pause(first, task_id=task_id)
    else:
        # A wake goes on with a task that a worker handed off.
        async def handle(_app, mine, worker_id):
            lease = {"task_worker_id": worker_id, "task_lease_expires_at": mine.lease_expires_at}
            await _turn(first, "sleeper", task_id=mine.id, **lease)
            return TaskHandlerOutcome.SESSION_INTERRUPTED

        options = {"query": TaskQuery(type="job"), "max_tasks": 1, "reclaim": False}
        turn = run_task_worker(first.app, Worker.tasks, handle, worker_id="first", **options)
    await _lose(first, source, monkeypatch, turn)
    if way == "wake":
        await asyncio.sleep(1)


async def _resume(worker):
    request = ResumeRequest(session_id=worker.session_id, messages=[Message.text("user", "go on")])
    return [event.type async for event in worker.app.resume(request)][-1]


@backends
@pytest.mark.parametrize("state", OF_THE_LAST_TURN)
@pytest.mark.parametrize("way", ["resume", "approve", "answer", "wake"])
def test_the_task_of_the_lost_turn(workers, source, monkeypatch, way, state):
    changes, expected = OF_THE_LAST_TURN[state]
    if way == "wake" and state == "another session's":
        # A worker has this task, so only a worker that claimed it can have moved it.
        changes = {**changes, "worker_id": "somebody-else"}

    async def scenario():
        first, second = _worker(workers, way), _worker(workers, way)
        task = await first.app.create_task(TaskCreate(type="job"))
        await _lost_with_its_task(first, source, monkeypatch, way, task.id)
        recovery = second.app._session_recovery
        save, changed = recovery.save_owed_files, []

        async def save_and_change(session, **options):
            saved = await save(session, **options)
            if not changed:
                # A wake asks again once the files are saved.
                assert Worker.tasks._tasks[task.id].status is TaskStatus.RUNNING
                _change(task.id, changes)
                changed.append(state)
            return saved

        monkeypatch.setattr(recovery, "save_owed_files", save_and_change)
        go_on = _resume(second) if way == "resume" else _goes_on(second, way)
        if expected == GOES_ON:
            ended = session_wakes.SessionWakeOutcome.CONTINUED
            assert await go_on is (ended if way == "wake" else EventType.SESSION_COMPLETED)
            assert (await Worker.tasks.load_task(task.id)).status is TaskStatus.COMPLETED
        else:
            before = await second.store.load_transcript(second.session_id)
            if way == "wake":
                with contextlib.suppress(TaskClaimLost, TaskInterruptedHandoffConflict):
                    assert await go_on is session_wakes.SessionWakeOutcome.CLOSED
            else:
                with pytest.raises(TaskClaimLost):
                    await go_on
            assert (await second.store.load(second.session_id)).status is SessionStatus.INTERRUPTED
            assert await second.store.load_transcript(second.session_id) == before
            kept = {"approve": "pending_tool_approval", "answer": "pending_user_input"}
            if way in kept:
                assert kept[way] in await second.store.load_checkpoint(second.session_id)
        name = "answer.txt" if way == "resume" else "draft.txt"
        assert name in _files(second)
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


async def _dispatched(worker, session_id, way, changes):
    """How a dispatch with a task of its own ends, for the caller, the session and the task."""

    # A task for a session that already exists belongs to that session's own work.
    named = task_create_with_runtime_invocation(
        TaskCreate(type="job"),
        source=TaskExecutionSource.TASK_DISPATCH,
        session_invocation=await worker.app.session_invocation_for_dispatch(session_id),
    )
    task = await Worker.tasks.create_task(named)
    _change(task.id, changes)
    dispatch = _dispatch(session_id).model_copy(update={"task_id": task.id})
    said = None
    try:
        if way == "inline":
            said = [event.type async for event in worker.app.dispatch_inline(dispatch)][-1]
        else:
            queue = TaskStoreDispatcher(Worker.tasks)
            await queue.submit(worker.app, dispatch)
            said = (await queue.process_next(worker.app, worker_id="second")).status
    except Exception as error:
        said = type(error)
    return (
        said,
        (await worker.store.load(session_id)).status,
        Worker.tasks._tasks[task.id].status,
    )


@backends
@pytest.mark.parametrize("state", NAMED_BY_A_DISPATCH)
@pytest.mark.parametrize("way", ["inline", "queue"])
def test_a_task_that_the_new_turn_is_to_start(workers, source, monkeypatch, way, state):
    async def scenario():
        first, second = _worker(workers), _worker(workers)
        # A session whose last turn left nothing behind.
        other = f"{second.session_id}-other"
        request = RunRequest(
            agent_name="assistant",
            session_id=other,
            environment_name="plain",
            messages=[Message.text("user", "answer")],
        )
        async for _ in second.app.run(request):
            pass
        await _lose(first, source, monkeypatch, first.run())
        changes = NAMED_BY_A_DISPATCH[state]
        owing = await _dispatched(second, second.session_id, way, changes)
        plain = await _dispatched(second, other, way, changes)
        assert owing[0] == plain[0]
        assert owing[2] == plain[2]
        if state == "new":
            assert owing[1:] == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
            assert _files(second)["answer.txt"] == "saved answer"
        elif "answer.txt" not in _files(second):
            # A dispatch that is refused before it is tried leaves them owed.
            assert MARKER in await second.store.load_checkpoint(second.session_id)
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))
