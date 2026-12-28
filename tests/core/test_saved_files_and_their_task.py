"""Who ends the linked task of a turn whose files are saved late.

The stored marker says ``completed`` for a completed turn, also when a stop came after it or
when its copy-back failed. Only the second one fails the session, and the task with it. Each
way to save the files late is run against each way that a turn can end.
"""

import asyncio

import pytest
from tests.core.late_copy_back_support import MARKER, Gate
from tests.core.test_late_copy_back import SAVED, _edit, _files, _recover
from tests.core.test_late_copy_back import workers as workers
from tests.core.test_late_copy_back_kept_marker import EDITED, JOB, _away, _kept
from tests.core.test_late_copy_back_kept_marker import tasks as tasks

from cayu import EventType, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.runtime import _failure_ownership
from cayu.runtime._session_finalization import SessionFinalization
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tasks import TaskCreate, TaskStatus
from cayu.tasks.records import TaskClaimLost
from cayu.workspaces import LocalWorkspace

sqlite = pytest.mark.parametrize("backend", ["sqlite"])
turns = pytest.mark.parametrize(
    "turn", ["completed", "completed, task not told", "failed", "stopped", "cut short"]
)
linked = pytest.mark.parametrize("task_id", [None, JOB], ids=["no task", "task"])


async def _broken(*_args, **_kwargs):
    raise RuntimeError("broken")
    yield


async def _end_turn(worker, turn, task_id, fault):
    """End a turn whose copy-back fails, or waits for staging when a stop comes after it."""

    if turn == "stopped":
        await worker.interrupt_with_copy_back_owed(task_id=task_id)
        return
    if turn == "failed":
        fault.setattr(ScriptedModelProvider, "stream", _broken)
    if turn == "completed, task not told":
        fault.setattr(SessionFinalization, "fail_task", _away)
    ready = Gate()

    async def while_model_runs():
        fault.setattr(LocalWorkspace, "write_bytes", _away)
        if turn == "cut short":
            await ready()

    run = asyncio.create_task(worker.run(while_model_runs=while_model_runs, task_id=task_id))
    if turn == "cut short":
        await ready.reached.wait()
        request = InterruptSessionRequest(session_id=worker.session_id, reason="stop")
        async for _ in worker.app.interrupt_session(request):
            pass
        ready.opened.set()
    await asyncio.gather(run, return_exceptions=True)


async def _assert_ended(worker, tasks, turn, task_id):
    """The files are saved, and the task has ended if its turn failed, and only then."""

    fails = turn not in ("stopped", "cut short")
    assert _files(worker) == SAVED
    session = await worker.store.load(worker.session_id)
    assert session.status is (SessionStatus.FAILED if fails else SessionStatus.INTERRUPTED)
    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    assert MARKER not in checkpoint
    assert checkpoint["settled_copy_back"]["copied"] is True
    types = [event.type for event in await worker.store.load_events(worker.session_id)]
    assert types.count(EventType.TASK_FAILED) == (fails and task_id is not None)
    if task_id is not None:
        task = await tasks.load_task(task_id)
        assert task.status is (TaskStatus.FAILED if fails else TaskStatus.RUNNING)


async def _recover_once_lost(worker):
    """Recover as soon as the first worker's lease has expired."""

    while True:
        result = await _recover(worker, lease_lost=True)
        if IncompleteSessionRecoveryAction.SKIPPED_ACTIVE not in result.actions:
            return result
        await asyncio.sleep(0.1)


async def _failed_recovery(worker):
    with pytest.MonkeyPatch.context() as fault:
        fault.setattr(LocalWorkspace, "write_bytes", _away)
        result = await _recover_once_lost(worker)
    assert result.actions[-1] is IncompleteSessionRecoveryAction.FAILED, result
    assert _files(worker) == {"kept.txt": "kept"}


@sqlite
@linked
@turns
@pytest.mark.parametrize(
    "saved_by",
    ["its own retry", "shutdown", "another worker", "that worker's retry", "the next turn"],
)
def test_who_ends_the_task(workers, tasks, monkeypatch, turn, saved_by, task_id):
    async def scenario():
        if task_id is not None:
            await tasks.create_task(TaskCreate(task_id=task_id, type="job"))
        first = workers()
        with pytest.MonkeyPatch.context() as fault:
            await _end_turn(first, turn, task_id, fault)
        assert MARKER in await first.store.load_checkpoint(first.session_id)
        second = workers()
        by_the_first = saved_by in ("its own retry", "shutdown")
        if by_the_first:
            if first.transfer is not None:
                first.let_copy_go()
            task_owed = turn == "completed, task not told" and task_id is not None
            if saved_by == "shutdown":
                settled = (await first.close()).settled
            else:
                settled = await first.app.drain_environment_cleanups(timeout_s=20)
            # The files are saved, and the session stays this worker's until the task has ended.
            assert settled is not task_owed
            assert _files(second) == SAVED
            if task_owed:
                assert await _kept(second) == "saved"
                await _recover_once_lost(second)
        else:
            await first.lose_lease()
            # The first worker is in another process: nothing here knows of its cleanup.
            monkeypatch.setattr(
                _failure_ownership, "process_retains_environment_cleanup", lambda *_, **__: False
            )
            if saved_by != "another worker":
                await _failed_recovery(second)
            # A turn may start if the last one ended its cleanup, and owes no task its end.
            goes_on = turn == "stopped" or (turn.startswith("completed") and task_id is None)
            if saved_by == "the next turn" and goes_on:
                events = await second.resume()
                assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
                assert _files(second) == {**SAVED, "next.txt": "next turn"}
                assert MARKER not in await second.store.load_checkpoint(second.session_id)
                if task_id is not None:
                    assert (await tasks.load_task(task_id)).status is TaskStatus.COMPLETED
                return
            if saved_by == "the next turn":
                with pytest.raises((SessionRunFenced, TaskClaimLost)):
                    await second.resume()
            await _recover_once_lost(second)
        await _assert_ended(second, tasks, turn, task_id)
        _edit(second)
        if saved_by != "shutdown":
            await first.close()
        assert (await second.close()).settled
        assert _files(second) == EDITED

    asyncio.run(asyncio.wait_for(scenario(), 60))
