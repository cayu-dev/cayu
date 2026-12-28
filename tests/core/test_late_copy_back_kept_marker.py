"""A marker that stays after its copy-back is done, because the turn's task still has to fail.

Two workers hold files of the same turn. One has saved them, and the marker says so with
``copy_back_ended``. It must not count as owed for the other one.
"""

import asyncio

import pytest
from tests.core.late_copy_back_support import MARKER, Gate, Worker
from tests.core.test_late_copy_back import SAVED, _edit, _files, _recover, backends
from tests.core.test_late_copy_back import workers as workers

import cayu.runtime._environment_lifecycle as lifecycle_module
from cayu import EventType, SessionStatus
from cayu.runtime import _failure_ownership
from cayu.runtime._session_finalization import SessionFinalization
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus
from cayu.workspaces import LocalWorkspace

EDITED = {**SAVED, "answer.txt": "edited since", "later.txt": "later"}
JOB = "job"


async def _away(*_args, **_kwargs):
    raise OSError("away")


@pytest.fixture
def tasks(monkeypatch):
    store = InMemoryTaskStore()
    monkeypatch.setattr(Worker, "tasks", store)
    return store


async def _kept(worker):
    marker = (await worker.store.load_checkpoint(worker.session_id)).get(MARKER)
    return None if marker is None else marker.get("copy_back_ended")


async def _saved_by_the_second(workers, tasks):
    """The first worker still waits to copy, and the second has copied after a failure."""

    await tasks.create_task(TaskCreate(task_id=JOB, type="job"))
    first = workers()

    async def fill_staging():
        first.transfer = await first.capacity._acquire_transfer()

    run = asyncio.create_task(first.run(while_model_runs=fill_staging, task_id=JOB))
    while first.capacity.snapshot().waiting_transfers != 1:
        assert not run.done(), run
        await asyncio.sleep(0.01)
    await first.lose_lease()
    second = workers()
    with pytest.MonkeyPatch.context() as fault:
        fault.setattr(LocalWorkspace, "write_bytes", _away)
        result = await _recover(second, lease_lost=True)
    assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
    assert await second.app.drain_environment_cleanups(timeout_s=20)
    assert _files(second) == SAVED
    assert await _kept(second) == "saved"
    assert (await tasks.load_task(JOB)).status is TaskStatus.RUNNING
    _edit(second)
    return first, run, second


async def _old_owner_ends(first, run):
    first.let_copy_go()
    await asyncio.gather(run, return_exceptions=True)
    assert await first.app.drain_environment_cleanups(timeout_s=20)
    assert not first.lifecycle._active_environment_setups


async def _assert_failed_once(worker, tasks, *, task=TaskStatus.FAILED):
    assert (await worker.store.load(worker.session_id)).status is SessionStatus.FAILED
    assert (await tasks.load_task(JOB)).status is task
    types = [event.type for event in await worker.store.load_events(worker.session_id)]
    assert types.count(EventType.SESSION_FAILED) == 1
    assert types.count(EventType.TASK_FAILED) == (task is TaskStatus.FAILED)
    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    assert MARKER not in checkpoint
    assert checkpoint["settled_copy_back"]["copied"] is True


@backends
@pytest.mark.parametrize("old_owner", ["before the recovery", "after the recovery"])
def test_a_marker_kept_for_its_task_owes_no_copy(workers, tasks, old_owner):
    async def scenario():
        first, run, second = await _saved_by_the_second(workers, tasks)
        # The task is still owed, so no turn may start. It must not touch anything either.
        with pytest.raises(SessionRunFenced):
            await second.resume()
        assert await _kept(second) == "saved"
        assert _files(second) == EDITED
        if old_owner == "before the recovery":
            await _old_owner_ends(first, run)
            assert await _kept(second) == "saved"
        await _recover(second)
        await _assert_failed_once(second, tasks)
        if old_owner == "after the recovery":
            await _old_owner_ends(first, run)
        assert _files(second) == EDITED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("first_ends", [False, True])
def test_a_task_settled_while_its_marker_stands(workers, tasks, first_ends):
    async def scenario():
        first, run, second = await _saved_by_the_second(workers, tasks)
        await tasks.cancel_task(JOB)
        if first_ends:
            await _old_owner_ends(first, run)
        await _recover(second)
        await _assert_failed_once(second, tasks, task=TaskStatus.CANCELLED)
        if not first_ends:
            await _old_owner_ends(first, run)
        assert _files(second) == EDITED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("check", range(1, 7))
def test_recovery_goes_on_when_the_lost_worker_keeps_the_marker(workers, tasks, check, monkeypatch):
    """The first worker saves the files during a recovery, which then fails the task."""

    settle = lifecycle_module.settle_ended_marker

    async def scenario():
        await tasks.create_task(TaskCreate(task_id=JOB, type="job"))
        first, copied = workers(), Gate()

        async def hold(lifecycle, *args, **kwargs):
            if lifecycle is first.lifecycle:
                await copied()
            await settle(lifecycle, *args, **kwargs)

        monkeypatch.setattr(lifecycle_module, "settle_ended_marker", hold)
        # The first worker is in another process, so nothing here says that it still cleans up.
        monkeypatch.setattr(
            _failure_ownership, "process_retains_environment_cleanup", lambda *_, **__: False
        )
        with pytest.MonkeyPatch.context() as fault:

            async def lose_source():
                fault.setattr(LocalWorkspace, "write_bytes", _away)

            fault.setattr(SessionFinalization, "fail_task", _away)
            run = first.run(while_model_runs=lose_source, task_id=JOB)
            await asyncio.gather(run, return_exceptions=True)
        drain = asyncio.create_task(first.app.drain_environment_cleanups(timeout_s=30))
        await asyncio.wait_for(copied.reached.wait(), 20)
        second = workers()
        validate, checks = second.lifecycle._validate_completion_recovery, 0

        async def count(*args, **kwargs):
            nonlocal checks
            checks += 1
            if checks == check:
                copied.opened.set()
                assert await drain
                assert await _kept(second) == "saved"
            await validate(*args, **kwargs)

        second.lifecycle._validate_completion_recovery = count
        result = await _recover(second)
        assert checks == check
        assert "earlier worker finished saving" in result.message
        assert _files(second) == SAVED
        await _assert_failed_once(second, tasks)
        assert not second.lifecycle._active_environment_setups
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())
