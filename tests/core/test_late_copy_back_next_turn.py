"""Who may still copy back once the session went on, and that its next turn can always bind."""

import asyncio
import logging

import pytest
from tests.core.late_copy_back_support import MARKER, Gate, forget_the_bind
from tests.core.test_late_copy_back import (
    _after_a_failed_recovery,
    _edit,
    _files,
    _recover,
    backends,
    workers,
)

import cayu.environments.bindings as bindings
from cayu import EventType, SessionStatus
from cayu.runtime import _copy_back_claim
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.requests import InterruptSessionRequest
from cayu.workspaces import LocalWorkspace

__all__ = ["workers"]

SAVED = {"kept.txt": "kept", "answer.txt": "saved answer"}
EDITED = {"kept.txt": "kept", "answer.txt": "edited since", "later.txt": "later"}
NEXT = {**EDITED, "next.txt": "next turn"}


async def _waits_for_staging(worker, task):
    while worker.capacity.snapshot().waiting_transfers != 1:
        assert not task.done(), task
        await asyncio.sleep(0.01)


async def _lose_run_before_a_marker(workers, *, bind_recorded=False):
    """The first worker loses its lease while the model runs, and another one recovers."""
    first, held = workers(), Gate()
    run = asyncio.create_task(first.run(while_model_runs=held))
    await asyncio.wait_for(held.reached.wait(), 30)
    if not bind_recorded:
        await forget_the_bind(first.store, first.session_id)
    renew = first.store._renew_session_execution
    await first.lose_lease()
    second = workers()
    assert (await _recover(second, lease_lost=True)).status is SessionStatus.INTERRUPTED
    held.opened.set()
    with pytest.raises(SessionRunFenced):
        await run
    first.store._renew_session_execution = renew
    return first, second


@backends
@pytest.mark.parametrize("at", ["staging", "the bind"])
def test_recovery_leaves_an_edit_made_after_the_first_worker_finished(workers, monkeypatch, at):
    async def scenario():
        first, about_to_write, checks = workers(), Gate(), 0
        await first.interrupt_with_copy_back_owed()
        check = bindings.require_copy_back_owed

        async def held_after_its_last_check():
            nonlocal checks
            await check()
            checks += 1
            if checks == 2:
                await about_to_write()

        monkeypatch.setattr(bindings, "require_copy_back_owed", held_after_its_last_check)
        first.let_copy_go()
        drain = asyncio.create_task(first.app.drain_environment_cleanups(timeout_s=30))
        await asyncio.wait_for(about_to_write.reached.wait(), 30)

        second = workers()
        if at == "staging":
            second.transfer = await second.capacity._acquire_transfer()
            recovery = asyncio.create_task(_recover(second))
            await _waits_for_staging(second, recovery)
            about_to_write.opened.set()
            assert await drain
            _edit(second)
            second.let_copy_go()
        else:
            binding = second.app._environment_registry.registrations["sync"].environment.binding
            reconnect = binding._recover_completion_finalization

            async def finish_first(*args, **kwargs):
                about_to_write.opened.set()
                assert await drain
                _edit(second)
                return await reconnect(*args, **kwargs)

            binding._recover_completion_finalization = finish_first
            recovery = asyncio.create_task(_recover(second))
        result = await recovery
        assert _files(second) == EDITED
        assert result.status is SessionStatus.INTERRUPTED
        assert "earlier worker finished saving" in result.message
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        types = [event.type for event in await second.store.load_events(second.session_id)]
        assert types.count(EventType.SESSION_INTERRUPTED) == 1
        assert not second.lifecycle._active_environment_setups
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@backends
def test_a_refused_copy_back_is_no_activity(workers, monkeypatch):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second, at_work = workers(), Gate()
        write = LocalWorkspace.write_bytes

        async def held(self, path, content):
            await at_work()
            await write(self, path, content)

        with monkeypatch.context() as pause:
            pause.setattr(LocalWorkspace, "write_bytes", held)
            recovery = asyncio.create_task(_recover(second))
            await asyncio.wait_for(at_work.reached.wait(), 30)
            before = await second.store.load(second.session_id)
            first.let_copy_go()
            assert not await first.app.drain_environment_cleanups(timeout_s=5)
            after = await second.store.load(second.session_id)
            assert after.last_activity_at == before.last_activity_at
            assert after.updated_at == before.updated_at
            at_work.opened.set()
            await recovery
        await first.close()
        await second.close()

    asyncio.run(scenario())


@backends
def test_the_next_turn_binds_where_unsaved_files_were_kept(workers, caplog):
    async def scenario():
        first, second = await _lose_run_before_a_marker(workers)
        _edit(second)
        assert not await first.app.drain_environment_cleanups(timeout_s=5)
        assert (first.target / "answer.txt").read_text() == "saved answer"
        caplog.clear()
        events = await first.resume()
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert _files(first) == NEXT
        [warning] = [r.message for r in caplog.records if "went on without" in r.message]
        assert first.session_id in warning and "in target until" in warning
        third = workers()
        assert (await third.resume(writes="third"))[-1].type is EventType.SESSION_COMPLETED
        assert _files(third) == {**NEXT, "next.txt": "third"}
        for worker in (first, second, third):
            assert (await worker.close()).settled

    asyncio.run(scenario())


@backends
def test_unsaved_files_are_let_go_after_a_turn_on_another_worker(workers, caplog):
    async def scenario():
        first, second = await _lose_run_before_a_marker(workers)
        _edit(second)
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        caplog.clear()
        with caplog.at_level(logging.WARNING, _copy_back_claim.__name__):
            assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == NEXT
        assert "went on without" in caplog.text
        assert (await first.close()).settled
        await second.close()

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("next_turn_on", ["the first worker", "another worker", None])
def test_files_that_a_recovery_saved_are_not_copied_again(workers, next_turn_on):
    """The same loss, when the bind was recorded. The first worker's copy is older by then."""

    async def scenario():
        first, second = await _lose_run_before_a_marker(workers, bind_recorded=True)
        assert _files(second) == SAVED
        _edit(second)
        if next_turn_on == "another worker":
            assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        if next_turn_on == "the first worker":
            assert (await first.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == (EDITED if next_turn_on is None else NEXT)
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("later", ["owes its copy", "has settled its copy"])
@pytest.mark.parametrize("retry", ["has read its marker", "comes only then"])
def test_a_late_retry_meets_the_record_of_a_later_turn(workers, later, retry):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        late = None
        if retry == "has read its marker":
            late = asyncio.create_task(first.app.drain_environment_cleanups(timeout_s=60))
            await _waits_for_staging(first, late)
        await _recover(second)
        _edit(second)

        async def fill_staging():
            second.transfer = await second.capacity._acquire_transfer()

        turn = asyncio.create_task(second.resume(while_model_runs=fill_staging))
        await _waits_for_staging(second, turn)
        own = (await second.store.load_checkpoint(second.session_id))[MARKER]
        if later == "has settled its copy":
            second.let_copy_go()
            await turn
            assert MARKER not in await second.store.load_checkpoint(second.session_id)
        before = _files(second)
        first.let_copy_go()
        if late is None:
            late = asyncio.create_task(first.app.drain_environment_cleanups(timeout_s=60))
        assert await late
        assert _files(second) == before
        assert not first.lifecycle._active_environment_setups
        if later == "owes its copy":
            checkpoint = await second.store.load_checkpoint(second.session_id)
            assert checkpoint[MARKER] == own
            second.let_copy_go()
            await turn
        assert _files(second) == NEXT
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("cleared_by", ["another worker", "nobody known, in the same run"])
def test_a_marker_cleared_without_a_record_proves_nothing(workers, cleared_by, caplog):
    """A worker of 0.35 clears the marker and leaves no record of how the copy-back ended."""

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        if cleared_by == "another worker":
            await _recover(second)

        def clear(_session, checkpoint):
            checkpoint.pop(MARKER, None)
            checkpoint.pop("settled_copy_back", None)
            return checkpoint

        await second.store.transform_checkpoint(second.session_id, clear)
        _edit(second)
        first.let_copy_go()
        assert not await first.app.drain_environment_cleanups(timeout_s=5)
        assert _files(second) == EDITED
        assert "its record is gone" in caplog.text
        if cleared_by == "another worker":
            assert (await first.resume())[-1].type is EventType.SESSION_COMPLETED
            assert _files(second) == NEXT
            assert (await first.close()).settled
        else:
            assert not (await first.close()).settled
        await second.close()

    asyncio.run(scenario())


@backends
def test_the_next_turn_first_saves_what_a_failed_recovery_left(workers):
    async def scenario():
        first, second = await _after_a_failed_recovery(workers)
        assert _files(second) == {"kept.txt": "kept"}
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == {**SAVED, "next.txt": "next turn"}
        _edit(second)
        assert (await first.close()).settled
        assert (await second.close()).settled
        assert _files(second) == NEXT

    asyncio.run(scenario())


@backends
def test_stopping_the_next_turn_ends_its_wait_for_the_earlier_one(workers, monkeypatch):
    async def scenario():
        first, second = await _after_a_failed_recovery(workers)
        hangs = Gate()

        async def hang(_self, _path, _content):
            await hangs()
            raise OSError("sandbox gone")

        with monkeypatch.context() as fault:
            fault.setattr(LocalWorkspace, "write_bytes", hang)
            turn = asyncio.create_task(second.resume())
            await asyncio.wait_for(hangs.reached.wait(), 30)
            await asyncio.sleep(1)
            assert not turn.done()
            request = InterruptSessionRequest(session_id=second.session_id, reason="stop")
            async for _ in second.app.interrupt_session(request):
                pass
            await asyncio.wait({turn}, timeout=30)
            assert turn.done()
            await asyncio.gather(turn, return_exceptions=True)
            session = await second.store.load(second.session_id)
            assert session.status is SessionStatus.INTERRUPTED
            assert MARKER in await second.store.load_checkpoint(second.session_id)
        # The sandbox still doesn't answer, and the session is free for another worker.
        third = workers()
        await _recover(third)
        assert _files(third) == SAVED
        assert (await third.resume())[-1].type is EventType.SESSION_COMPLETED
        _edit(third)
        hangs.opened.set()
        await second.app.drain_environment_cleanups(timeout_s=20)
        assert _files(third) == NEXT
        for worker in (first, second, third):
            await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_the_next_turn_runs_in_an_event_loop_of_its_own(workers):
    """An attempt of the earlier loop is done, and that loop can't be waited on any more."""

    async def leave_an_attempt():
        _first, second = await _after_a_failed_recovery(workers)
        hangs = Gate()

        async def hang(_self, _path, _content):
            await hangs()

        with pytest.MonkeyPatch.context() as fault:
            fault.setattr(LocalWorkspace, "write_bytes", hang)
            assert not await second.app.drain_environment_cleanups(timeout_s=1)
            assert hangs.reached.is_set()
        [owner] = second.lifecycle._active_environment_setups.values()
        assert owner.cleanup_settlement_task is not None
        # A lock that was waited for in this loop belongs to it. The stores aren't tested here.
        second.store._lock = type(second.store._lock)()
        return second

    async def go_on(second):
        [owner] = second.lifecycle._active_environment_setups.values()
        assert owner.cleanup_settlement_task.done()
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        assert _files(second) == {**SAVED, "next.txt": "next turn"}
        assert (await second.close()).settled

    asyncio.run(go_on(asyncio.run(leave_an_attempt())))
