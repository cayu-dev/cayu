"""A copy-back that something in the source stops, before its first change, is still owed."""

import asyncio

import pytest
from tests.core.late_copy_back_support import MARKER, Worker
from tests.core.test_late_copy_back import EDITED, SAVED, _edit, _files, _recover, backends
from tests.core.test_late_copy_back import workers as workers

from cayu.sessions.recovery import IncompleteSessionRecoveryAction as Action

SETTLED = "settled_copy_back"


async def _record(worker):
    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    return {key: checkpoint[key] for key in (MARKER, SETTLED) if key in checkpoint}


async def _drain(worker):
    for _ in range(3):
        if await worker.app.drain_environment_cleanups(timeout_s=20):
            return True
    return False


def _block(worker):
    (worker.source / "answer.txt").mkdir()
    (worker.source / "answer.txt" / "theirs").write_text("theirs")


def _unblock(worker):
    assert [p.name for p in (worker.source / "answer.txt").iterdir()] == ["theirs"]
    (worker.source / "answer.txt" / "theirs").unlink()
    (worker.source / "answer.txt").rmdir()


@backends
@pytest.mark.parametrize("who", ["recovery", "first worker"])
def test_an_obstacle_leaves_the_files_owed(workers, monkeypatch, who):
    monkeypatch.setattr(Worker, "policy", "writes_win")

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        _block(second)
        assert (await _recover(second)).actions == (Action.FAILED,)
        record = await _record(second)
        assert MARKER in record and SETTLED not in record, record
        first.let_copy_go()
        assert not await first.app.drain_environment_cleanups(timeout_s=20)
        assert MARKER in await _record(second)
        _unblock(second)
        if who == "recovery":
            assert (await _recover(second)).actions == (Action.REPAIRED_WORKSPACE_FINALIZATION,)
        else:
            assert await _drain(first)
        assert _files(second) == SAVED
        record = await _record(second)
        assert MARKER not in record and record[SETTLED]["copied"], record
        _edit(second)
        assert await _drain(first)
        assert _files(second) == EDITED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))
