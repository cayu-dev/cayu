"""How one turn's copy-back ended says nothing about that of the next turn.

A static environment keeps its generation in every turn, so each bind has an id of its own.
"""

import asyncio

import pytest
from tests.core.late_copy_back_support import MARKER, Gate, Worker, forget_the_bind
from tests.core.test_late_copy_back import SAVED, _files, _recover, backends
from tests.core.test_late_copy_back import workers as workers

from cayu import SessionStatus
from cayu.runtime import _failure_ownership
from cayu.sessions._completion_finalization import copy_back_finished
from cayu.sessions.checkpoints import UNSAVED_BIND_CHECKPOINT_KEY
from cayu.sessions.requests import InterruptSessionRequest

SETTLED = "settled_copy_back"
kinds = pytest.mark.parametrize("kind", ["static", "factory", "reattached"])


async def _second_turn_without_a_marker(workers, monkeypatch):
    """Stop the second turn while the store refuses to record that its files are owed."""

    first = workers()
    await first.run()
    settled = (await first.store.load_checkpoint(first.session_id))[SETTLED]
    assert settled["copied"] is True
    assert _files(first) == SAVED

    record = first.lifecycle.checkpoint_completion_finalization
    refused = []

    async def refuse(**kwargs):
        refused.append(kwargs["outcome"])
        raise ConnectionError("store unreachable")

    monkeypatch.setattr(first.lifecycle, "checkpoint_completion_finalization", refuse)
    running = Gate()
    turn = asyncio.create_task(first.resume(while_model_runs=running))
    await asyncio.wait_for(running.reached.wait(), 20)
    request = InterruptSessionRequest(session_id=first.session_id, reason="stop")
    async for _ in first.app.interrupt_session(request):
        pass
    await asyncio.gather(turn, return_exceptions=True)
    assert refused
    checkpoint = await first.store.load_checkpoint(first.session_id)
    # The record is still the one of the turn before.
    assert MARKER not in checkpoint and checkpoint[SETTLED] == settled
    monkeypatch.setattr(first.lifecycle, "checkpoint_completion_finalization", record)
    return first


@backends
@kinds
def test_a_turn_whose_marker_was_refused_still_saves_its_files(workers, monkeypatch, kind):
    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = await _second_turn_without_a_marker(workers, monkeypatch)
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(first) == {**SAVED, "next.txt": "next turn"}
        assert (await first.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


@backends
@kinds
def test_a_takeover_without_a_marker_does_not_pass_for_a_save(workers, monkeypatch, kind):
    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = workers()
        await first.run()
        settled = (await first.store.load_checkpoint(first.session_id))[SETTLED]
        running = Gate()
        turn = asyncio.create_task(first.resume(while_model_runs=running))
        await asyncio.wait_for(running.reached.wait(), 20)
        # As a release leaves it that doesn't record its binds.
        await forget_the_bind(first.store, first.session_id)
        await first.lose_lease()
        second = workers()
        for name in ("process_retains_environment_cleanup", "process_has_active_session"):
            monkeypatch.setattr(_failure_ownership, name, lambda *_, **__: False)
        while (await second.store.load(second.session_id)).status is SessionStatus.RUNNING:
            await _recover(second, lease_lost=True)
            await asyncio.sleep(0.1)
        checkpoint = await second.store.load_checkpoint(second.session_id)
        # Nothing was owed as far as the recovery could see, and nothing says otherwise.
        assert MARKER not in checkpoint and checkpoint[SETTLED] == settled

        running.opened.set()
        await asyncio.gather(turn, return_exceptions=True)
        assert not await first.app.drain_environment_cleanups(timeout_s=3)
        assert _files(second) == SAVED
        assert (first.target / "next.txt").read_text() == "next turn"
        # The session's next turn ends the doubt: these files are given up, and said to be.
        await second.resume(writes="third turn")
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == {**SAVED, "next.txt": "third turn"}
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


@backends
@pytest.mark.parametrize("kind", ["static", "reattached"])
def test_a_takeover_saves_the_files_of_the_run_it_ends(workers, monkeypatch, kind):
    """The worker that lost the session wakes up later. Its files are saved, so it copies none."""

    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = workers()
        await first.run()
        settled = (await first.store.load_checkpoint(first.session_id))[SETTLED]
        running = Gate()
        turn = asyncio.create_task(first.resume(while_model_runs=running))
        await asyncio.wait_for(running.reached.wait(), 20)
        await first.lose_lease()
        second = workers()
        for name in ("process_retains_environment_cleanup", "process_has_active_session"):
            monkeypatch.setattr(_failure_ownership, name, lambda *_, **__: False)
        while not (second.source / "next.txt").exists():
            await _recover(second, lease_lost=True)
            await asyncio.sleep(0.1)
        checkpoint = await second.store.load_checkpoint(second.session_id)
        assert MARKER not in checkpoint and UNSAVED_BIND_CHECKPOINT_KEY not in checkpoint
        assert checkpoint[SETTLED]["copied"] is True
        assert checkpoint[SETTLED]["bind_id"] != settled["bind_id"]
        assert _files(second) == {**SAVED, "next.txt": "next turn"}

        (second.source / "next.txt").write_text("edited since")
        running.opened.set()
        await asyncio.gather(turn, return_exceptions=True)
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == {**SAVED, "next.txt": "edited since"}
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


@backends
@kinds
def test_the_binds_of_two_turns_have_ids_of_their_own(workers, monkeypatch, kind):
    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = workers()
        settled = []
        await first.run()
        settled.append((await first.store.load_checkpoint(first.session_id))[SETTLED])
        await first.resume()
        settled.append((await first.store.load_checkpoint(first.session_id))[SETTLED])
        second = workers()
        await second.resume(writes="third turn")
        settled.append((await first.store.load_checkpoint(first.session_id))[SETTLED])
        assert all(item["copied"] is True for item in settled)
        assert len({item["bind_id"] for item in settled}) == 3
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


@backends
@kinds
def test_a_recovery_settles_the_bind_that_the_marker_names(workers, monkeypatch, kind):
    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        owed = (await first.store.load_checkpoint(first.session_id))[MARKER]
        second = workers()
        monkeypatch.setattr(
            _failure_ownership, "process_retains_environment_cleanup", lambda *_, **__: False
        )
        await _recover(second)
        checkpoint = await second.store.load_checkpoint(second.session_id)
        assert checkpoint[SETTLED] == {"bind_id": owed["bind_id"], "copied": True}
        assert _files(second) == SAVED

        # The next turn has a bind of its own, which the late worker takes for nobody's.
        await second.resume()
        latest = (await second.store.load_checkpoint(second.session_id))[SETTLED]
        assert latest["bind_id"] != owed["bind_id"]
        (second.source / "answer.txt").write_text("edited since")
        first.let_copy_go()
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second)["answer.txt"] == "edited since"
        assert (await second.store.load_checkpoint(second.session_id))[SETTLED] == latest
        assert (await second.store.load(second.session_id)).status is SessionStatus.COMPLETED
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


async def _forget_bind(worker, key):
    """Leave the record as a worker of an earlier version writes it."""

    def forget(_session, checkpoint):
        checkpoint[key].pop("bind_id")
        return checkpoint

    await worker.store.transform_checkpoint(worker.session_id, forget)


@backends
@kinds
def test_a_recovery_saves_the_files_of_a_marker_without_a_bind(workers, monkeypatch, kind):
    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        await _forget_bind(first, MARKER)
        generation = (await first.store.load_checkpoint(first.session_id))[MARKER][
            "binding_generation_id"
        ]
        second = workers()
        monkeypatch.setattr(
            _failure_ownership, "process_retains_environment_cleanup", lambda *_, **__: False
        )
        await _recover(second)
        assert _files(second) == SAVED
        checkpoint = await second.store.load_checkpoint(second.session_id)
        assert MARKER not in checkpoint
        assert checkpoint[SETTLED] == {"bind_id": generation, "copied": True}
        await first.close()
        assert (await second.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


@backends
@kinds
def test_a_settled_record_without_a_bind_proves_nothing(workers, monkeypatch, kind):
    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = await _second_turn_without_a_marker(workers, monkeypatch)
        await _forget_bind(first, SETTLED)
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(first) == {**SAVED, "next.txt": "next turn"}
        assert (await first.close()).settled

    asyncio.run(asyncio.wait_for(scenario(), 90))


def test_an_earlier_turns_record_does_not_finish_a_marker_without_a_bind():
    marker = {"binding_generation_id": "static"}
    checkpoint = {SETTLED: {"bind_id": "static", "copied": True}}
    assert not copy_back_finished(checkpoint, marker)
    assert copy_back_finished(checkpoint, {**marker, "bind_id": "static"})
