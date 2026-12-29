"""A worker that lost its session must not copy its old files over newer ones."""

import asyncio
import logging
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.core.late_copy_back_support import MARKER, Gate, Worker, forget_the_bind

import cayu.environments.bindings as bindings
from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.runtime import _copy_back_claim, _owed_copy_back
from cayu.runtime._incomplete_session_recovery import IncompleteSessionRecovery
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.workspaces import LocalWorkspace

backends = pytest.mark.parametrize("backend", ["sqlite", "postgres"])


@pytest.fixture
def workers(request, tmp_path, monkeypatch, backend):
    location = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "sessions.sqlite")
    )
    for name in ("source", "target"):
        (tmp_path / name).mkdir()
    (tmp_path / "source" / "kept.txt").write_text("kept")
    session_id = f"late-{uuid.uuid4().hex}"

    def open_worker():
        # Another process has reservations of its own.
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        return Worker(location, tmp_path, session_id)

    open_worker.arguments = (location, str(tmp_path), session_id)
    return open_worker


async def _recover(worker, *, lease_lost=False):
    """Recover at once, or as a sweep does: once the first worker's lease has expired."""
    while True:
        result = await worker.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=worker.session_id, inactive_for_seconds=0 if lease_lost else None
            )
        )
        if IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER not in result.actions:
            return result
        assert lease_lost, result
        await asyncio.sleep(0.1)


async def _after_a_failed_recovery(workers):
    """The first worker owes its copy, and another worker's recovery could not make it."""
    first = workers()
    await first.interrupt_with_copy_back_owed()
    second = workers()

    async def full(_self, _path, _content):
        raise OSError("disk full")

    with pytest.MonkeyPatch.context() as fault:
        fault.setattr(LocalWorkspace, "write_bytes", full)
        result = await _recover(second)
    assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
    return first, second


def _files(worker):
    return {path.name: path.read_text() for path in worker.source.iterdir()}


SAVED = {"kept.txt": "kept", "answer.txt": "saved answer"}
EDITED = {"kept.txt": "kept", "answer.txt": "edited since", "later.txt": "later"}


def _edit(worker):
    (worker.source / "answer.txt").write_text("edited since")
    (worker.source / "later.txt").write_text("later")


@backends
@pytest.mark.parametrize("trigger", ["drain", "another-session"])
def test_retried_copy_back_leaves_files_newer_than_the_recovery(workers, trigger, caplog):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        result = await _recover(second)
        assert result.actions == (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,)
        assert _files(second) == SAVED
        _edit(second)
        first.let_copy_go()
        with caplog.at_level(logging.WARNING, "cayu.runtime._copy_back_claim"):
            if trigger == "drain":
                assert await first.app.drain_environment_cleanups(timeout_s=20)
            else:
                request = RunRequest(
                    agent_name="assistant",
                    session_id=f"{first.session_id}-other",
                    environment_name="plain",
                    messages=[Message.text("user", "answer")],
                )
                events = [event async for event in first.app.run(request)]
                assert events[-1].type is EventType.SESSION_COMPLETED
                assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == EDITED
        [record] = [item for item in caplog.records if item.name == "cayu.runtime._copy_back_claim"]
        assert first.session_id in record.message and "without being" in record.message
        assert not first.lifecycle._active_environment_setups
        assert (await first.close()).settled
        await second.close()

    asyncio.run(scenario())


@backends
def test_first_copy_back_after_a_recovery_leaves_newer_files(workers):
    async def scenario():
        first, held = workers(), Gate()
        finalize = first.lifecycle._finalize_binding_with_disposal_checkpoint

        async def hold(*args, **kwargs):
            await held()
            return await finalize(*args, **kwargs)

        first.lifecycle._finalize_binding_with_disposal_checkpoint = hold
        run = asyncio.create_task(first.run())
        await asyncio.wait_for(held.reached.wait(), 30)
        await first.lose_lease()
        second = workers()
        assert (await _recover(second, lease_lost=True)).status is SessionStatus.FAILED
        assert _files(second) == SAVED
        _edit(second)
        held.opened.set()
        with pytest.raises(SessionRunFenced):
            await run
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == EDITED
        await first.close()
        await second.close()

    asyncio.run(scenario())


@backends
def test_files_nobody_saved_are_kept_and_reported_at_shutdown(workers, caplog):
    async def scenario():
        first, held = workers(), Gate()
        run = asyncio.create_task(first.run(while_model_runs=held))
        await asyncio.wait_for(held.reached.wait(), 30)
        # Nothing says that a copy-back is owed, so the recovery saves nothing.
        await forget_the_bind(first.store, first.session_id)
        await first.lose_lease()
        second = workers()
        recovered = await _recover(second, lease_lost=True)
        assert recovered.status is SessionStatus.INTERRUPTED
        _edit(second)
        held.opened.set()
        with pytest.raises(SessionRunFenced):
            await run
        assert _files(second) == EDITED
        assert (first.target / "answer.txt").read_text() == "saved answer"
        outcome = await first.close()
        assert not outcome.settled
        assert outcome.step("environment_cleanups").status != "settled"
        assert _files(second) == EDITED
        [warning] = [r.message for r in caplog.records if "may not copy" in r.message]
        assert warning.endswith("Its files stay in target.")
        await second.close()

    asyncio.run(scenario())


@backends
def test_copy_back_waits_while_the_store_cannot_say(workers, monkeypatch):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()

        def unreadable(_checkpoint):
            raise ConnectionError("store unreachable")

        with monkeypatch.context() as outage:
            outage.setattr(
                _copy_back_claim, "pending_completion_finalization_from_checkpoint", unreadable
            )
            first.let_copy_go()
            assert not await first.app.drain_environment_cleanups(timeout_s=5)
        assert _files(first) == {"kept.txt": "kept"}
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(first) == SAVED
        assert (await first.close()).settled

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("check", range(1, 7))
def test_recovery_goes_on_when_the_lost_worker_finishes_first(workers, check):
    async def scenario():
        first, copied = workers(), Gate()
        await first.interrupt_with_copy_back_owed()
        clear = first.lifecycle.clear_completion_finalization

        async def hold(**kwargs):
            await copied()
            await clear(**kwargs)

        first.lifecycle.clear_completion_finalization = hold
        first.let_copy_go()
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
            await validate(*args, **kwargs)

        second.lifecycle._validate_completion_recovery = count
        result = await _recover(second)
        assert checks == check
        assert result.status is SessionStatus.INTERRUPTED
        assert "earlier worker finished saving" in result.message
        assert _files(second) == SAVED
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        types = [event.type for event in await second.store.load_events(second.session_id)]
        assert types.count(EventType.SESSION_INTERRUPTED) == 1
        assert not second.lifecycle._active_environment_setups
        again = await _recover(second)
        assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
        await first.close()
        await second.close()

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize(
    ("replacement", "message"),
    [(None, "no completion marker"), ("another-generation", "another completion marker")],
)
def test_recovery_stops_when_the_marker_went_without_a_finished_copy(workers, replacement, message):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        validate, changed = second.lifecycle._validate_completion_recovery, False

        def change(_session, checkpoint):
            marker = checkpoint.pop(MARKER)
            if replacement is not None:
                checkpoint[MARKER] = {**marker, "binding_generation_id": replacement}
            return checkpoint

        async def change_first(*args, **kwargs):
            nonlocal changed
            if not changed:
                changed = True
                await first.store.transform_checkpoint(first.session_id, change)
            await validate(*args, **kwargs)

        second.lifecycle._validate_completion_recovery = change_first
        with pytest.raises(SessionRunFenced, match=message):
            await _recover(second)
        assert _files(second) == {"kept.txt": "kept"}
        await second.close()
        await first.close()

    asyncio.run(scenario())


@backends
def test_recovery_can_be_tried_again_after_its_bind_failed(workers):
    async def scenario():
        first = workers()
        await first.interrupt_with_copy_back_owed()
        second = workers()
        binding = second.app._environment_registry.registrations["sync"].environment.binding
        restore = binding._recover_completion_finalization

        async def fail(*_args, **_kwargs):
            raise ConnectionError("sandbox unreachable")

        binding._recover_completion_finalization = fail
        with pytest.raises(ConnectionError):
            await _recover(second)
        assert not second.lifecycle._active_environment_setups
        binding._recover_completion_finalization = restore
        result = await _recover(second)
        assert result.actions == (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,)
        assert _files(second) == SAVED
        await first.close()
        await second.close()

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("retried_by", ["the same worker", "a second recovery", "the first worker"])
def test_a_copy_that_failed_in_recovery_is_still_owed(workers, retried_by):
    async def scenario():
        first, second = await _after_a_failed_recovery(workers)
        assert _files(second) == {"kept.txt": "kept"}
        # The failed recovery gave the session up, so whoever still has the files may save them.
        if retried_by == "a second recovery":
            result = await _recover(second)
            assert result.status is SessionStatus.INTERRUPTED
            assert result.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
        else:
            saver = second if retried_by == "the same worker" else first
            if saver is first:
                first.let_copy_go()
            assert await saver.app.drain_environment_cleanups(timeout_s=20)
        assert _files(second) == SAVED
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        # The other one still holds its copy, and must not put it over an edit now.
        (second.source / "answer.txt").write_text("edited")
        assert (await first.close()).settled
        assert (await second.close()).settled
        assert (second.source / "answer.txt").read_text() == "edited"

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("other", ["the same worker", "a second recovery"])
@pytest.mark.parametrize("order", ["together", "the first worker last", "the first worker first"])
def test_two_copies_past_their_last_check_save_the_same_files(workers, monkeypatch, other, order):
    async def scenario():
        first, second = await _after_a_failed_recovery(workers)

        check, checks, about_to_write = bindings.require_copy_back_owed, {}, {}

        async def held_after_the_last_check():
            await check()
            guard = _copy_back_claim.copy_back_guard.get()
            checks[guard] = checks.get(guard, 0) + 1
            if checks[guard] == 2 and len(about_to_write) < 2:
                about_to_write[guard] = gate = Gate()
                await gate()

        monkeypatch.setattr(bindings, "require_copy_back_owed", held_after_the_last_check)

        async def copy_by(run, position):
            task = asyncio.create_task(run)
            while len(about_to_write) <= position:
                assert not task.done(), task
                await asyncio.sleep(0.01)
            return task, list(about_to_write.values())[position]

        first.let_copy_go()
        old = await copy_by(first.app.drain_environment_cleanups(timeout_s=30), 0)
        new = await copy_by(
            _recover(second)
            if other == "a second recovery"
            else second.app.drain_environment_cleanups(timeout_s=30),
            1,
        )
        for task, gate in [new, old] if order == "the first worker last" else [old, new]:
            gate.opened.set()
            if order != "together":
                await task
                assert _files(second) == SAVED
        await asyncio.gather(old[0], new[0])
        assert _files(second) == SAVED
        assert MARKER not in await second.store.load_checkpoint(second.session_id)
        _edit(second)
        assert (await first.close()).settled
        assert (await second.close()).settled
        assert _files(second) == EDITED

    asyncio.run(scenario())


@backends
def test_a_drain_writes_nothing_while_a_recovery_is_at_work(workers, monkeypatch, caplog):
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
            first.let_copy_go()
            assert not await first.app.drain_environment_cleanups(timeout_s=5)
            assert _files(first) == {"kept.txt": "kept"}
            at_work.opened.set()
            await recovery
        assert _files(second) == SAVED
        _edit(second)
        assert (await first.close()).settled
        assert _files(second) == EDITED
        assert any("a recovery of the session has to save it" in r.message for r in caplog.records)
        await second.close()

    asyncio.run(scenario())


@backends
def test_late_deletions_leave_a_file_that_is_back(workers, monkeypatch):
    async def scenario():
        first = workers()
        # Its target must keep one: a recovery takes one that lost them all for another.
        (first.source / "other.txt").write_text("other")
        await first.interrupt_with_copy_back_owed()
        # A run that only deleted: nothing is written before its deletions.
        for name in ("answer.txt", "kept.txt"):
            (first.target / name).unlink()
        second, past_the_first_check = workers(), Gate()
        check = bindings.require_copy_back_owed

        async def held_after_the_first_check():
            await check()
            if not past_the_first_check.reached.is_set():
                await past_the_first_check()

        monkeypatch.setattr(bindings, "require_copy_back_owed", held_after_the_first_check)
        first.let_copy_go()
        late = asyncio.create_task(first.app.drain_environment_cleanups(timeout_s=30))
        await asyncio.wait_for(past_the_first_check.reached.wait(), 30)
        await _recover(second)
        assert _files(second) == {"other.txt": "other"}
        (second.source / "kept.txt").write_text("back")
        past_the_first_check.opened.set()
        assert await late
        assert _files(second) == {"kept.txt": "back", "other.txt": "other"}
        await first.close()
        await second.close()

    asyncio.run(scenario())


@backends
def test_late_copy_back_from_another_process(workers):
    async def scenario():
        second = workers()
        root = Path(__file__).parents[2]
        with subprocess.Popen(
            [sys.executable, "-m", "tests.core.late_copy_back_support", *workers.arguments],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                assert await asyncio.to_thread(process.stdout.readline) == "owed\n"
                await _recover(second)
                assert _files(second) == SAVED
                _edit(second)
                process.stdin.write("go\n")
                process.stdin.flush()
                assert await asyncio.to_thread(process.stdout.readline) == "drained\n"
                assert await asyncio.to_thread(process.wait, 60) == 0
            finally:
                process.kill()
        assert _files(second) == EDITED
        await second.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("left", "files"),
    [
        ({}, True),
        ({"disposal_state": {"container": "one"}}, False),
        ({"copy_back_ended": "saved"}, False),
    ],
    ids=["files", "disposal", "task"],
)
def test_only_a_session_that_owes_files_is_told_to_go_on_without_them(left, files):
    marker = {
        "version": 1,
        "outcome": "completed",
        "environment_name": "sandbox",
        "binding_generation_id": "generation",
        "execution_profile_fingerprint": "fingerprint",
        "binding_state": {},
        **left,
    }
    checkpoint = {MARKER: marker}

    async def load_checkpoint(_session_id):
        return checkpoint

    store = SimpleNamespace(load_checkpoint=load_checkpoint)
    way_on = asyncio.run(_owed_copy_back.way_on_after_failed_recovery(store, "session"))
    assert ("discard_session_sandbox" in way_on) is files
    with pytest.raises(SessionStatusConflict, match="recover it first") as refused:
        IncompleteSessionRecovery._require_no_owed_copy_back(checkpoint)
    assert ("discard_session_sandbox" in str(refused.value)) is files
