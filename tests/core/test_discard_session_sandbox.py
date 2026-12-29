"""A person gives up the files that a sandbox still owes, and the session goes on or ends."""

from __future__ import annotations

import asyncio
import contextlib

import pytest
from tests.core.late_copy_back_support import MARKER
from tests.core.late_copy_back_support import Worker as Worker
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
from tests.core.test_late_copy_back import _files, _recover, backends
from tests.core.test_late_copy_back import workers as workers
from tests.core.test_late_copy_back_kept_marker import JOB
from tests.core.test_late_copy_back_kept_marker import tasks as tasks
from tests.core.test_late_copy_back_next_turn import _waits_for_staging
from tests.core.test_recorded_stop_recovery import _resume
from tests.core.test_stop_during_copy_back import _environment, _lost

from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.runtime import _sandbox_discard
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionIdentity, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.tasks import TaskCreate, TaskStatus
from cayu.workspaces import LocalWorkspace

__all__ = ["overwriting"]

DISCARDED = IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
HELD = {
    IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
    IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
}
KEPT = {"kept.txt": "kept"}
ADA = ResolutionActor(subject="ada", source=ResolutionActorSource.REQUEST)


async def _discards(store, session_id):
    """The history's records of a discard."""

    records = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=(EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,),
        )
    )
    return [
        record.event.payload
        for record in records
        if record.event.payload.get("error_type") == "SandboxDiscarded"
    ]


async def _assert_given_up(store, session_id):
    checkpoint = await store.load_checkpoint(session_id)
    assert MARKER not in checkpoint
    assert checkpoint["settled_copy_back"]["copied"] is False
    [discard] = await _discards(store, session_id)
    assert discard["reason"] == "the container is gone"
    assert discard["resolved_by"]["subject"] == "ada"


async def _discard(app, session_id):
    return await app.discard_session_sandbox(
        session_id, reason="the container is gone", discarded_by=ADA
    )


async def _discard_after(first, second):
    """``second`` asks until the lease of ``first``, which still tries to copy, is gone."""

    await first.lose_lease()
    while True:
        result = await _discard(second.app, second.session_id)
        if not HELD.intersection(result.actions):
            return result
        await asyncio.sleep(0.1)


@backends
@pytest.mark.parametrize("kind", ["static", "factory", "reattached"])
@pytest.mark.parametrize("then", ["resume", "close"])
def test_a_session_goes_on_or_ends_without_its_files(workers, monkeypatch, kind, then):
    monkeypatch.setattr(Worker, "kind", kind)

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        # It may still save them, so nobody else gives them up.
        held = await _discard(second.app, second.session_id)
        assert DISCARDED not in held.actions
        assert "`cayu session discard-sandbox SESSION_ID --recover-first" in held.message
        assert await _discards(second.store, second.session_id) == []
        result = await _discard_after(first, second)
        assert result.actions == (DISCARDED,)
        assert result.status is SessionStatus.INTERRUPTED
        assert _files(second) == KEPT
        # A factory that can't remove its sandboxes leaves that to a person.
        assert ("may still be running" in result.message) == (kind == "reattached")
        await _assert_given_up(second.store, second.session_id)
        with pytest.raises(SessionStatusConflict, match="nothing to discard"):
            await _discard(second.app, second.session_id)
        if then == "resume":
            assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
            assert "next.txt" in _files(second)
            assert "answer.txt" not in _files(second)
        else:
            closed = await second.app.close_session(second.session_id, reason="done")
            assert closed.status is SessionStatus.FAILED
        after = _files(second)
        # The first worker comes back late and writes nothing.
        first.let_copy_go()
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == after
        assert (await first.close()).settled
        assert (await second.close()).settled

    asyncio.run(scenario())


@backends
def test_the_process_that_still_tries_to_copy_lets_go(workers, monkeypatch):
    """Its retries ask before they need the sandbox, so they end though it is gone."""

    async def gone(*_args, **_kwargs):
        raise OSError("No such container")

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        with monkeypatch.context() as fault:
            fault.setattr(LocalWorkspace, "write_bytes", gone)
            failed = await _recover(second)
            assert failed.actions == (IncompleteSessionRecoveryAction.FAILED,)
            assert second.lifecycle._active_environment_setups
            assert not await second.app.drain_environment_cleanups(timeout_s=1)
            # The failed recovery took the session from the first worker and let it go.
            result = await _discard(second.app, second.session_id)
            assert result.actions == (DISCARDED,)
            assert await second.app.drain_environment_cleanups(timeout_s=20)
            assert not second.lifecycle._active_environment_setups
        await _assert_given_up(second.store, second.session_id)
        assert (await second.resume())[-1].type is EventType.SESSION_COMPLETED
        first.let_copy_go()
        await first.close()
        assert (await second.close()).settled
        assert "answer.txt" not in _files(second)

    asyncio.run(scenario())


@backends
def test_a_live_worker_keeps_its_session(workers):
    async def scenario():
        first = workers()

        async def ask():
            second = workers()
            with pytest.raises(SessionStatusConflict, match="nothing to discard"):
                await _discard(second.app, second.session_id)
            await second.close()

        await first.run(while_model_runs=ask)
        assert _files(first)["answer.txt"] == "saved answer"
        assert await _discards(first.store, first.session_id) == []
        assert (await first.close()).settled

    asyncio.run(scenario())


def _running_copy(first, task_id=None):
    async def fill_staging():
        first.transfer = await first.capacity._acquire_transfer()

    return asyncio.create_task(first.run(while_model_runs=fill_staging, task_id=task_id))


@backends
def test_a_linked_task_fails_once_its_worker_is_gone(workers, tasks):
    async def scenario():
        await tasks.create_task(TaskCreate(task_id=JOB, type="job"))
        first = workers()
        run = _running_copy(first, JOB)
        await _waits_for_staging(first, run)
        second = workers()
        # Its worker is alive and still copies.
        held = await _discard(second.app, second.session_id)
        assert held.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
        assert "Wait until it ends" in held.message and "--recover-first" not in held.message
        with pytest.raises(SessionStatusConflict, match="still runs"):
            await second.app.discard_session_sandbox(
                second.session_id, reason="impatient", recover_first=True
            )
        assert await _discards(second.store, second.session_id) == []
        result = await _discard_after(first, second)
        assert DISCARDED in result.actions
        assert result.status is SessionStatus.FAILED
        assert (await tasks.load_task(JOB)).status is TaskStatus.FAILED
        await _assert_given_up(second.store, second.session_id)
        first.let_copy_go()
        await asyncio.gather(run, return_exceptions=True)
        await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == KEPT
        types = [event.type for event in await second.store.load_events(second.session_id)]
        assert types.count(EventType.SESSION_FAILED) == 1
        assert types.count(EventType.TASK_FAILED) == 1
        await first.close()
        assert (await second.close()).settled

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("step", ["remove_sandbox", "record_discard"])
def test_the_sweep_finishes_a_discard_that_a_task_waits_for(workers, tasks, step):
    """The task is still open, so nothing else about its session is swept."""

    async def died(*_args, **_kwargs):
        raise RuntimeError("the process died")

    async def scenario():
        await tasks.create_task(TaskCreate(task_id=JOB, type="job"))
        first = workers()
        run = _running_copy(first, JOB)
        await _waits_for_staging(first, run)
        second = workers()
        with pytest.MonkeyPatch.context() as fault:
            fault.setattr(_sandbox_discard, step, died)
            with pytest.raises(RuntimeError, match="the process died"):
                await _discard_after(first, second)
        assert (await tasks.load_task(JOB)).status is not TaskStatus.FAILED
        third = workers()
        await third.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert (await tasks.load_task(JOB)).status is TaskStatus.FAILED
        await _assert_given_up(third.store, third.session_id)
        first.let_copy_go()
        await asyncio.gather(run, return_exceptions=True)
        await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(third) == KEPT
        for worker in (first, second, third):
            await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("step", ["record_discard", "remove_sandbox", "clear"])
def test_a_discard_that_was_cut_short_is_finished_by_any_recovery(workers, monkeypatch, step):
    async def died(*_args, **_kwargs):
        raise RuntimeError("the process died")

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        with pytest.MonkeyPatch.context() as fault:
            if step == "clear":
                fault.setattr(EnvironmentLifecycle, "clear_completion_finalization", died)
            else:
                fault.setattr(_sandbox_discard, step, died)
            with pytest.raises(RuntimeError, match="the process died"):
                await _discard_after(first, second)
        # Decided: the first worker writes nothing any more.
        first.let_copy_go()
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == KEPT
        third = workers()
        assert (await _recover(third)).actions == (DISCARDED,)
        await _assert_given_up(third.store, third.session_id)
        assert (await third.resume())[-1].type is EventType.SESSION_COMPLETED
        assert "answer.txt" not in _files(third)
        for worker in (first, second, third):
            await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["static", "deferred"])
@pytest.mark.parametrize("left", ["completed", "interrupted"])
@pytest.mark.parametrize("cut_short", [None, "remove_sandbox", "record_discard"])
def test_a_stop_that_waits_for_the_files_is_published_without_them(left, kind, cut_short, tmp_path):
    """Also by a recovery that finds the decision and nothing that was done about it."""

    async def died(*_args, **_kwargs):
        raise RuntimeError("the process died")

    async def scenario():
        world, session_id = await _lost(tmp_path, left=left, kind=kind, sync_back="always")
        with _another_process():
            app, hook = world.app(_environment(kind, tmp_path, "always"))
            if cut_short is None:
                result = await _discard(app, session_id)
            else:
                with pytest.MonkeyPatch.context() as fault:
                    fault.setattr(_sandbox_discard, cut_short, died)
                    with pytest.raises(RuntimeError, match="the process died"):
                        await _discard(app, session_id)
                result = await app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id)
                )
            assert DISCARDED in result.actions
            assert "was discarded by request" in result.message
            assert result.status is SessionStatus.INTERRUPTED
            assert await app.drain_background_interruptions(timeout_s=10)
            assert not _copied_back(tmp_path)
            await _assert_given_up(world.sessions, session_id)
            ending = await _state(world, [hook], session_id)
            assert _count(ending, EventType.SESSION_INTERRUPTED) == len(hook.stopped) == 1
            assert _count(ending, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 0
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id)
            )
            assert not _copied_back(tmp_path)
            assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
            await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))


@pytest.mark.usefixtures("overwriting")
@pytest.mark.parametrize("cut_short", [False, True])
@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_files_that_only_a_closed_turn_names_do_not_come_back(make, cut_short, tmp_path):
    """The turn's receipt keeps naming them. A stop that is finished later must not copy them."""

    async def scenario():
        world = _World("memory", tmp_path / "world")
        with _another_process():
            app, session_id = await _fail_to_copy_back(world, tmp_path, make(tmp_path), make)

            async def died(*_args, **_kwargs):
                raise RuntimeError("the process died")

            with pytest.MonkeyPatch.context() as fault:
                if cut_short:
                    recovery = app._session_recovery._incomplete_recovery
                    fault.setattr(recovery, "_finalize_interrupting_for_recovery", died)
                    with pytest.raises(RuntimeError, match="the process died"):
                        await _discard(app, session_id)
                else:
                    assert DISCARDED in (await _discard(app, session_id)).actions
            if cut_short:
                await app.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id)
                )
            assert await app.drain_background_interruptions(timeout_s=10)
            ending = await _state(world, [], session_id)
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert _count(ending, EventType.SESSION_INTERRUPTED) == 1
            assert not _copied_back(tmp_path)
            await _assert_given_up(world.sessions, session_id)
            assert await app.drain_environment_cleanups(timeout_s=20)
            assert not _copied_back(tmp_path)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("backend", ["sqlite"])
def test_a_reason_is_required(workers):
    async def scenario():
        worker = workers()
        with pytest.raises(ValueError, match="reason"):
            await worker.app.discard_session_sandbox("any", reason=" ")
        with pytest.raises(KeyError):
            await worker.app.discard_session_sandbox("missing", reason="gone")
        await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("copies", [True, False])
def test_recover_first_gives_up_only_what_it_cannot_copy_back(workers, monkeypatch, copies):
    async def gone(*_args, **_kwargs):
        raise OSError("No such container")

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        with pytest.MonkeyPatch.context() as fault:
            if not copies:
                fault.setattr(LocalWorkspace, "write_bytes", gone)
            # The first worker still holds the session, and is not asked.
            result = await second.app.discard_session_sandbox(
                second.session_id,
                reason="the container is gone",
                discarded_by=ADA,
                recover_first=True,
            )
        if copies:
            assert result.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
            assert _files(second)["answer.txt"]
            assert await _discards(second.store, second.session_id) == []
        else:
            assert result.actions == (DISCARDED,)
            await _assert_given_up(second.store, second.session_id)
            assert _files(second) == KEPT
        saved = _files(second)
        first.let_copy_go()
        await first.close()
        assert _files(second) == saved
        await second.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_recover_first_counts_a_discard_that_it_finishes(workers):
    async def died(*_args, **_kwargs):
        raise RuntimeError("the process died")

    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        with pytest.MonkeyPatch.context() as fault:
            fault.setattr(_sandbox_discard, "remove_sandbox", died)
            with pytest.raises(RuntimeError, match="the process died"):
                await _discard_after(first, second)
        third = workers()
        result = await third.app.discard_session_sandbox(
            third.session_id, reason="asked again", recover_first=True
        )
        assert result.actions == (DISCARDED,)
        await _assert_given_up(third.store, third.session_id)
        for worker in (first, second, third):
            await worker.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("recover_first", [False, True])
def test_only_the_run_that_owes_the_files_is_taken_over(workers, recover_first):
    """A session that owes nothing, or went on since it was read, is left as it is."""

    async def scenario():
        first = workers()
        ask = {"reason": "the container is gone", "recover_first": recover_first}
        await first.store.create(
            RunRequest(
                session_id="untouched",
                agent_name="assistant",
                messages=[Message.text("user", "go")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        with pytest.raises(SessionStatusConflict, match="nothing to discard"):
            await first.app.discard_session_sandbox("untouched", **ask)
        assert (await first.store.load("untouched")).status is SessionStatus.PENDING

        await first.interrupt_with_copy_back_owed()
        second, third = workers(), workers()
        check, checked = _sandbox_discard.require_something_to_discard, []

        async def then_it_goes_on(lifecycle, session):
            owed = await check(lifecycle, session)
            if not checked:
                checked.append(session.id)
                await _recover(third)
                assert (await third.resume())[-1].type is EventType.SESSION_COMPLETED
                checked.append(await third.store.load(session.id))
            return owed

        with pytest.MonkeyPatch.context() as race:
            race.setattr(_sandbox_discard, "require_something_to_discard", then_it_goes_on)
            with contextlib.suppress(SessionStatusConflict):
                result = await second.app.discard_session_sandbox(second.session_id, **ask)
                assert DISCARDED not in result.actions
        session = await second.store.load(second.session_id)
        assert (session.status, session.run_epoch) == (
            SessionStatus.COMPLETED,
            checked[1].run_epoch,
        )
        assert await _discards(second.store, second.session_id) == []
        first.let_copy_go()
        for worker in (first, second, third):
            await worker.close()

    asyncio.run(scenario())
