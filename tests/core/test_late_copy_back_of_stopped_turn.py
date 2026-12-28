"""A stop that waits behind a closed turn copies back once, whoever still holds the files."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from tests.core.late_copy_back_support import Gate
from tests.core.test_closed_turn_stop_recovery import (
    _another_process,
    _copied_back,
    _count,
    _fail_to_copy_back,
    _state,
    _syncing,
    _SyncingFactory,
    _World,
    overwriting,
)
from tests.core.test_recorded_stop_recovery import _recover

from cayu import EventType, SessionStatus
from cayu.runtime import _environment_lifecycle, _stopped_turn_copy_back
from cayu.runtime._copy_back_claim import CopyBackClaim
from cayu.runtime._incomplete_session_recovery import IncompleteSessionRecovery

__all__ = ["overwriting"]

pytestmark = pytest.mark.usefixtures("overwriting")


async def _assert_stopped_once_with(world, session_id, source, text) -> None:
    ending = await _state(world, [], session_id)
    assert ending["status"] is SessionStatus.INTERRUPTED
    assert _count(ending, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
    assert _count(ending, EventType.SESSION_INTERRUPTED) == 1
    assert "pending_completion_finalization" not in ending["checkpoint"]
    assert source.read_text() == text


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_a_late_worker_leaves_an_edit_made_after_the_stop(make, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        source = tmp_path / "source" / "work.txt"
        with _another_process():
            first, session_id = await _fail_to_copy_back(world, tmp_path, make(tmp_path), make)
            world.hours += 1
            with _another_process():
                second, _ = world.app(make(tmp_path))
                await _recover(second, session_id)
                assert _copied_back(tmp_path)
            source.write_text("a later edit")
            assert await first.drain_environment_cleanups(timeout_s=20)
            await _assert_stopped_once_with(world, session_id, source, "a later edit")
            await first.aclose()
            await second.aclose()
            assert source.read_text() == "a later edit"

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_recovery_copies_nothing_once_the_first_worker_finished(make, tmp_path, monkeypatch):
    record = _stopped_turn_copy_back.record_retried_copy_back
    recover = IncompleteSessionRecovery._recover_pending_completion_finalization

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        source = tmp_path / "source" / "work.txt"
        copied = Gate()

        async def hold(*args, **kwargs):
            await copied()
            await record(*args, **kwargs)

        with _another_process():
            first, session_id = await _fail_to_copy_back(world, tmp_path, make(tmp_path), make)
            monkeypatch.setattr(
                _environment_lifecycle.stopped_turn, "record_retried_copy_back", hold
            )
            drain = asyncio.create_task(first.drain_environment_cleanups(timeout_s=60))
            await asyncio.wait_for(copied.reached.wait(), 30)
            assert _copied_back(tmp_path)

            async def recover_after_it(self, **kwargs):
                # Recovery has read the marker. Now the first worker records and clears it.
                copied.opened.set()
                assert await drain
                source.write_text("a later edit")
                return await recover(self, **kwargs)

            monkeypatch.setattr(
                IncompleteSessionRecovery,
                "_recover_pending_completion_finalization",
                recover_after_it,
            )
            world.hours += 1
            with _another_process():
                second, _ = world.app(make(tmp_path))
                await _recover(second, session_id)
            await _assert_stopped_once_with(world, session_id, source, "a later edit")
            await second.aclose()
            await first.aclose()
            assert source.read_text() == "a later edit"

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("saved_elsewhere", [False, True])
def test_an_aborted_setup_records_only_its_own_copy_back(saved_elsewhere, monkeypatch) -> None:
    """A later run's marker must stay owed: a record under its name would end it unsaved."""

    recorded = []

    async def record(*_args, binding_generation_id, **_kwargs):
        recorded.append(binding_generation_id)

    async def load_checkpoint(_session_id):
        return {"binding_generation_id": "own", "bind_id": "later"}

    monkeypatch.setattr(_stopped_turn_copy_back, "record_stopped_turn_copy_back", record)
    monkeypatch.setattr(
        _stopped_turn_copy_back, "pending_completion_finalization_from_checkpoint", lambda c: c
    )
    owner = SimpleNamespace(
        copy_back_claim=CopyBackClaim(settled=saved_elsewhere),
        registered_environment=SimpleNamespace(binding_generation_id="own", bind_id="own bind"),
        execution_profile=None,
        completed_turn=None,
    )
    lifecycle = SimpleNamespace(
        _session_store=SimpleNamespace(load_checkpoint=load_checkpoint), _event_writer=None
    )
    asyncio.run(
        _stopped_turn_copy_back.record_aborted_setup_copy_back(lifecycle, "one", owner, None)
    )
    assert recorded == ([] if saved_elsewhere else ["own"])
