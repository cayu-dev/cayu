"""A failed run stores that its files are owed together with the failure.

The worker is held after that and before it copies, and loses the session to a recovery.
"""

import asyncio

import pytest
from tests.core.late_copy_back_support import MARKER, Gate
from tests.core.test_late_copy_back import SAVED, _edit, _files, _recover, backends
from tests.core.test_late_copy_back import workers as workers
from tests.core.test_late_copy_back_kept_marker import EDITED, JOB
from tests.core.test_late_copy_back_kept_marker import tasks as tasks
from tests.core.test_saved_files_and_their_task import _broken

from cayu import EventType, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.runtime import _failure_ownership
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.tasks import TaskCreate, TaskStatus

NEXT = {**SAVED, "next.txt": "next turn"}


@backends
@pytest.mark.parametrize("noted", [True, False], ids=["noted", "cut off before it was noted"])
@pytest.mark.parametrize("held_at", [EventType.INTERACTION_FAILED, EventType.TURN_COMPLETED])
def test_a_failed_run_leaves_files_newer_than_its_recovery(workers, monkeypatch, held_at, noted):
    async def scenario():
        first = workers()
        await first.run()
        before = await first.store.load_checkpoint(first.session_id)
        monkeypatch.setattr(ScriptedModelProvider, "stream", _broken)
        if not noted:
            monkeypatch.setattr(first.lifecycle, "note_completion_marker", lambda *_: None)
        held = Gate()
        turn = asyncio.create_task(first.resume(hold=(held_at, held)))
        await asyncio.wait_for(held.reached.wait(), 20)
        owed = await first.store.load_checkpoint(first.session_id)
        assert owed[MARKER]["outcome"] == "failed"
        # How the turn before ended says nothing about this one.
        assert "settled_copy_back" in before and "settled_copy_back" not in owed

        await first.lose_lease()
        second = workers()
        # The first worker is in another process: nothing here knows that it still runs.
        for name in ("process_retains_environment_cleanup", "process_has_active_session"):
            monkeypatch.setattr(_failure_ownership, name, lambda *_, **__: False)
        while MARKER in await second.store.load_checkpoint(second.session_id):
            result = await _recover(second, lease_lost=True)
            assert IncompleteSessionRecoveryAction.FAILED not in result.actions, result
            await asyncio.sleep(0.1)
        assert _files(second) == NEXT
        _edit(second)

        held.opened.set()
        await asyncio.gather(turn, return_exceptions=True)
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == {**EDITED, "next.txt": "next turn"}
        assert (await second.store.load(second.session_id)).status is SessionStatus.FAILED
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


@backends
@pytest.mark.parametrize("noted", [True, False], ids=["noted", "cut off before it was noted"])
def test_a_linked_tasks_failed_run_leaves_newer_files_too(workers, tasks, monkeypatch, noted):
    """Its marker is stored with the decision that the task's failure keeps its event ids by."""

    async def scenario():
        await tasks.create_task(TaskCreate(task_id=JOB, type="job"))
        first = workers()
        monkeypatch.setattr(ScriptedModelProvider, "stream", _broken)
        if not noted:
            monkeypatch.setattr(first.lifecycle, "note_completion_marker", lambda *_: None)

        async def settle_an_earlier_turn():
            def settle(_session, checkpoint):
                return {**checkpoint, "settled_copy_back": {"bind_id": "earlier", "copied": True}}

            await first.store.transform_checkpoint(first.session_id, settle)

        held = Gate()
        turn = asyncio.create_task(
            first.run(
                while_model_runs=settle_an_earlier_turn,
                task_id=JOB,
                # Its session fails only after the finalization.
                hold=(EventType.TASK_FAILED, held),
            )
        )
        await asyncio.wait_for(held.reached.wait(), 20)
        owed = await first.store.load_checkpoint(first.session_id)
        assert owed[MARKER]["outcome"] == "failed"
        assert "settled_copy_back" not in owed
        owner = first.lifecycle._active_environment_setups[first.session_id]
        assert owner.copy_back_claim.recorded is noted

        await first.lose_lease()
        second = workers()
        for name in ("process_retains_environment_cleanup", "process_has_active_session"):
            monkeypatch.setattr(_failure_ownership, name, lambda *_, **__: False)
        while MARKER in await second.store.load_checkpoint(second.session_id):
            result = await _recover(second, lease_lost=True)
            assert IncompleteSessionRecoveryAction.FAILED not in result.actions, result
            await asyncio.sleep(0.1)
        assert _files(second) == SAVED
        _edit(second)

        held.opened.set()
        await asyncio.gather(turn, return_exceptions=True)
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == EDITED
        assert (await tasks.load_task(JOB)).status is TaskStatus.FAILED
        events = [event.type for event in await second.store.load_events(second.session_id)]
        assert events.count(EventType.TASK_FAILED) == 1
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))
