"""The files of a run whose worker was killed before the run ended or paused."""

import asyncio
import contextlib
import os
import subprocess
import sys

import pytest
from tests.core._lost_run_process import LOST, equip
from tests.core.late_copy_back_support import MARKER, Gate, Worker
from tests.core.test_ended_run_lets_go import decide
from tests.core.test_late_copy_back import _files, backends
from tests.core.test_late_copy_back import workers as workers
from tests.core.test_owed_files_before_next_turn import Source, _goes_on, _open_work

from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.environments import SyncBinding
from cayu.evals import ScriptedModelProvider
from cayu.runtime._incomplete_session_recovery import IncompleteSessionRecovery
from cayu.sessions import EventQuery, ForkRefusalReason, ForkRefused, SessionOwesFiles
from cayu.sessions._completion_finalization import lost_run_owes_files
from cayu.sessions._operation_records import SessionOperationPublication
from cayu.sessions.checkpoints import UNSAVED_BIND_CHECKPOINT_KEY
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionsRecoveryRequest,
)
from cayu.sessions.requests import ForkSessionRequest, InterruptSessionRequest, ResumeRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import SessionWakeNotDue

PAUSES = ["approve", "deny", "answer", "wake"]
sqlite = pytest.mark.parametrize("backend", ["sqlite"])


@pytest.fixture
def source(monkeypatch):
    return Source(monkeypatch)


@pytest.fixture(autouse=True)
def tasks(monkeypatch):
    monkeypatch.setattr(Worker, "tasks", InMemoryTaskStore())


def _lose(workers, lost_at):
    """Let another process run the turn until ``lost_at`` and die there."""

    lost_at = "approve" if lost_at == "deny" else lost_at
    lost = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.core._lost_run_process",
            lost_at,
            Worker.kind,
            *list(workers.arguments),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )
    assert lost.returncode == 9, lost.stderr[-3000:]
    worker = equip(workers(), lost_at)
    assert _files(worker) == {"kept.txt": "kept"}
    assert (worker.target / "draft.txt").read_text() == LOST["draft.txt"]
    return worker


async def _recover(worker):
    """Recover once the lease of the lost worker has expired."""

    async with asyncio.timeout(60):
        while True:
            result = await worker.app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=worker.session_id, inactive_for_seconds=0
                )
            )
            if IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER not in result.actions:
                return result
            await asyncio.sleep(0.1)


async def _owes(worker):
    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    session = await worker.store.load(worker.session_id)
    return MARKER in checkpoint or lost_run_owes_files(session.status, checkpoint)


async def _once_due(worker, lost_at):
    """Go on from what the run waited for. A wake isn't due at once."""

    async with asyncio.timeout(60):
        while True:
            try:
                return await _goes_on(worker, lost_at)
            except SessionWakeNotDue:
                await asyncio.sleep(0.1)


def _run(scenario):
    asyncio.run(asyncio.wait_for(scenario(), 240))


@pytest.mark.parametrize(
    ("lost_at", "backend"), [*((point, "sqlite") for point in PAUSES), ("approve", "postgres")]
)
def test_recovery_saves_them_and_the_session_keeps_what_it_waits_for(workers, lost_at):
    async def scenario():
        worker = _lose(workers, lost_at)
        waits = _open_work(await worker.store.load_checkpoint(worker.session_id))
        result = await _recover(worker)
        assert result.status is SessionStatus.INTERRUPTED
        assert IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION in result.actions, (
            result
        )
        assert _files(worker) == LOST
        assert not await _owes(worker)
        kept = _open_work(await worker.store.load_checkpoint(worker.session_id))
        assert kept.keys() == waits.keys()

        await _once_due(worker, lost_at)
        written = {"answer.txt": "after of the lost turn"} if lost_at == "approve" else {}
        assert _files(worker) == {**LOST, **written}
        session = await worker.store.load(worker.session_id)
        assert session.status is SessionStatus.COMPLETED
        checkpoint = await worker.store.load_checkpoint(worker.session_id)
        assert UNSAVED_BIND_CHECKPOINT_KEY not in checkpoint
        await worker.close()

    _run(scenario)


@pytest.mark.parametrize(
    ("way", "backend"),
    [("recovery", "sqlite"), ("sweep", "sqlite"), ("message", "sqlite"), ("message", "postgres")],
)
def test_a_run_lost_in_a_model_call_keeps_them(workers, way):
    async def scenario():
        worker = _lose(workers, "model")
        if way == "recovery":
            await _recover(worker)
        elif way == "sweep":
            async with asyncio.timeout(60):
                while (await worker.store.load(worker.session_id)).status is SessionStatus.RUNNING:
                    await worker.app.recover_incomplete_sessions(
                        IncompleteSessionsRecoveryRequest(
                            statuses={SessionStatus.RUNNING}, inactive_for_seconds=0
                        )
                    )
                    await asyncio.sleep(0.1)
        else:
            # The message ends the lost run itself, and saves before it binds.
            async with asyncio.timeout(60):
                while (
                    await worker.store._inspect_session_execution_owner(worker.session_id)
                ).state != "owner_lost":
                    await asyncio.sleep(0.1)
            request = ResumeRequest(
                session_id=worker.session_id, messages=[Message.text("user", "again")]
            )
            async for event in worker.app.resume(request):
                if event.type is EventType.MODEL_STARTED:
                    assert _files(worker) == LOST
        assert _files(worker) == LOST
        assert not await _owes(worker)
        await worker.close()

    _run(scenario)


@backends
def test_a_run_that_recovery_completes_keeps_them(workers):
    """No turn follows it that could still save them, so recovery takes the workspace over."""

    async def scenario():
        worker = _lose(workers, "finish")
        result = await _recover(worker)
        assert result.status is SessionStatus.COMPLETED
        assert _files(worker) == LOST
        checkpoint = await worker.store.load_checkpoint(worker.session_id)
        assert UNSAVED_BIND_CHECKPOINT_KEY not in checkpoint
        assert MARKER not in checkpoint
        await worker.close()

    _run(scenario)


@sqlite
@pytest.mark.parametrize("lost_at", PAUSES)
def test_while_they_cannot_be_saved_nothing_goes_on(workers, source, lost_at):
    async def scenario():
        worker = _lose(workers, lost_at)
        waits = _open_work(await worker.store.load_checkpoint(worker.session_id))
        source.away = True
        result = await _recover(worker)
        assert result.status is SessionStatus.INTERRUPTED
        assert IncompleteSessionRecoveryAction.FAILED in result.actions
        with pytest.raises(SessionOwesFiles, match="recover_incomplete_session") as refused:
            await _once_due(worker, lost_at)
        assert "discard_session_sandbox" in str(refused.value)
        kept = _open_work(await worker.store.load_checkpoint(worker.session_id))
        assert kept.keys() == waits.keys()
        assert (worker.target / "draft.txt").read_text() == LOST["draft.txt"]

        source.away = False
        await _once_due(worker, lost_at)
        assert (worker.source / "draft.txt").read_text() == LOST["draft.txt"]
        await worker.close()

    _run(scenario)


@sqlite
@pytest.mark.parametrize("lost_at", ["deny", "finish"])
def test_an_emptied_target_does_not_empty_the_source(workers, lost_at):
    """The target's disk can go with the lost machine. Its id stays the same."""

    async def scenario():
        worker = _lose(workers, lost_at)
        for path in worker.target.iterdir():
            path.unlink()
        # A completed run whose copy-back fails raises. One that waits says it in its result.
        with contextlib.suppress(RuntimeError):
            await _recover(worker)
        assert _files(worker) == {"kept.txt": "kept"}
        assert await _owes(worker)
        await worker.app.discard_session_sandbox(worker.session_id, reason="Its disk is gone.")
        assert _files(worker) == {"kept.txt": "kept"}
        assert not await _owes(worker)
        if lost_at == "deny":
            await decide(worker, "deny")
            session = await worker.store.load(worker.session_id)
            assert session.status is SessionStatus.COMPLETED
        await worker.close()

    _run(scenario)


@sqlite
def test_a_person_gives_up_a_sandbox_that_nobody_can_reach(workers, monkeypatch):
    """Its factory said nothing to reconnect with, and would make another one."""

    monkeypatch.setattr(Worker, "kind", "factory")

    async def scenario():
        worker = _lose(workers, "deny")
        result = await _recover(worker)
        assert IncompleteSessionRecoveryAction.FAILED in result.actions
        with pytest.raises(SessionOwesFiles, match="discard_session_sandbox"):
            await decide(worker, "deny")
        assert (worker.target / "draft.txt").read_text() == LOST["draft.txt"]
        await worker.app.discard_session_sandbox(worker.session_id, reason="Out of reach.")
        await decide(worker, "deny")
        session = await worker.store.load(worker.session_id)
        assert session.status is SessionStatus.COMPLETED
        assert _files(worker) == {"kept.txt": "kept"}
        await worker.close()

    _run(scenario)


@sqlite
def test_a_key_that_a_later_turn_outlived_says_nothing(workers, monkeypatch):
    """A release that doesn't know the key keeps it while it runs the session's next turns."""

    async def scenario():
        worker = equip(workers(), "deny")
        kept = {}
        request = RunRequest(
            agent_name="assistant",
            session_id=worker.session_id,
            messages=[Message.text("user", "go")],
        )
        async for event in worker.app.run(request):
            if event.type is EventType.MODEL_STARTED:
                kept.update(await worker.store.load_checkpoint(worker.session_id))
        key = kept[UNSAVED_BIND_CHECKPOINT_KEY]
        record = await worker.store.load_session_operation(worker.session_id, key["operation_key"])
        resume = ResumeRequest(
            session_id=worker.session_id, messages=[Message.text("user", "again")]
        )

        async def stop():
            request = InterruptSessionRequest(session_id=worker.session_id, reason="stop")
            return [event async for event in worker.app.interrupt_session(request)]

        async def says_nothing(_provider, _request):
            await asyncio.Event().wait()
            yield

        # The stop then always finds the run waiting for its model.
        monkeypatch.setattr(ScriptedModelProvider, "stream", says_nothing)
        stopping = None
        async for event in worker.app.resume(resume):
            if event.type is EventType.MODEL_STARTED:
                await worker.write("draft.txt", "of the later turn")
                stopping = asyncio.create_task(stop())
        assert stopping is not None
        await stopping
        assert (worker.source / "draft.txt").read_text() == "of the later turn"
        (worker.source / "draft.txt").write_text("edited since")

        def put_back(_session, checkpoint, _previous):
            return SessionOperationPublication(
                checkpoint={**checkpoint, UNSAVED_BIND_CHECKPOINT_KEY: key},
                operation_records={key["operation_key"]: record},
            )

        session = await worker.store.load(worker.session_id)
        assert session.status is SessionStatus.INTERRUPTED
        await worker.store.publish_session_operation(
            worker.session_id,
            idempotency_key=key["operation_key"],
            operation_transform=put_back,
            events=[],
            expected_statuses={session.status},
            expected_run_epoch=session.run_epoch,
        )
        assert await _owes(worker)
        await _recover(worker)
        assert (worker.source / "draft.txt").read_text() == "edited since"
        assert not await _owes(worker)
        await worker.close()

    _run(scenario)


@sqlite
def test_a_clean_up_that_failed_before_it_recorded_anything_leaves_the_key(workers, monkeypatch):
    async def scenario():
        worker = equip(workers(), "deny")

        async def fails(**_options):
            raise RuntimeError("The clean-up broke off.")

        monkeypatch.setattr(worker.lifecycle, "_finalize_terminal_event_once", fails)
        request = RunRequest(
            agent_name="assistant",
            session_id=worker.session_id,
            messages=[Message.text("user", "go")],
        )
        with contextlib.suppress(RuntimeError):
            async for _ in worker.app.run(request):
                pass
        checkpoint = await worker.store.load_checkpoint(worker.session_id)
        assert UNSAVED_BIND_CHECKPOINT_KEY in checkpoint or MARKER in checkpoint
        await worker.close()

    _run(scenario)


@sqlite
def test_a_copy_of_the_session_never_takes_them_along(workers, source):
    async def scenario():
        worker = _lose(workers, "model")
        source.away = True
        await _recover(worker)
        fork = ForkSessionRequest(
            source_session_id=worker.session_id,
            session_id=f"{worker.session_id}-fork",
            copy_checkpoint=True,
        )
        with pytest.raises(ForkRefused) as refused:
            [event async for event in worker.app.fork_session(fork)]
        assert refused.value.reason is ForkRefusalReason.SOURCE_NEEDS_RECOVERY
        source.away = False
        await _recover(worker)
        assert [event async for event in worker.app.fork_session(fork)]
        checkpoint = await worker.store.load_checkpoint(fork.session_id) or {}
        assert UNSAVED_BIND_CHECKPOINT_KEY not in checkpoint
        await worker.close()

    _run(scenario)


@sqlite
@pytest.mark.parametrize("environment", ["sync", "plain"])
@pytest.mark.parametrize("sync_back", ["always", "on_success", "never"])
def test_only_a_bind_that_copies_back_is_recorded(workers, monkeypatch, environment, sync_back):
    async def scenario():
        init, published = SyncBinding.__init__, []

        def configured(self, **options):
            init(self, **{**options, "sync_back": sync_back})

        publish = SQLiteSessionStore.publish_session_operation

        async def noted(store, session_id, **options):
            published.append(options["idempotency_key"])
            return await publish(store, session_id, **options)

        monkeypatch.setattr(SyncBinding, "__init__", configured)
        monkeypatch.setattr(SQLiteSessionStore, "publish_session_operation", noted)
        worker = workers()
        keys = []
        request = RunRequest(
            agent_name="assistant",
            environment_name=environment,
            session_id=worker.session_id,
            messages=[Message.text("user", "go")],
        )
        async for event in worker.app.run(request):
            if event.type is EventType.MODEL_STARTED:
                keys.append(await worker.store.load_checkpoint(worker.session_id) or {})
        unsaved = keys[0].get(UNSAVED_BIND_CHECKPOINT_KEY)
        if environment == "plain" or sync_back == "never":
            assert unsaved is None
            assert not [key for key in published if key.startswith("unsaved-bind")]
        else:
            assert unsaved is not None
            assert unsaved["owed_after_stop"] is (sync_back == "always")
            assert unsaved["operation_key"] in published
        ended = await worker.store.load_checkpoint(worker.session_id)
        assert UNSAVED_BIND_CHECKPOINT_KEY not in (ended or {})
        await worker.close()

    _run(scenario)


@pytest.mark.parametrize("reattaches", [True, False, None])
def test_a_failed_run_owes_only_what_somebody_can_reach(reattaches):
    key = {
        "version": 1,
        "environment_name": "sync",
        "binding_generation_id": "generation",
        "bind_id": "bind",
        "operation_key": "operation",
        "owed_after_stop": True,
        **({} if reattaches is None else {"reattaches": reattaches}),
    }
    checkpoint = {UNSAVED_BIND_CHECKPOINT_KEY: key}
    # Without the field nothing says that the files are out of reach.
    assert lost_run_owes_files(SessionStatus.FAILED, checkpoint) is (reattaches is not False)
    # Whatever an interrupted session goes on with would delete them.
    assert lost_run_owes_files(SessionStatus.INTERRUPTED, checkpoint)


async def _recovery_lost_before_it_saved(worker):
    """End the lost run by a recovery that is itself lost before it copies the files back."""

    async def lost(_self, ended, **_kwargs):
        return ended

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(IncompleteSessionRecovery, "save_files_of_lost_run", lost)
        assert (await _recover(worker)).status is SessionStatus.INTERRUPTED
    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    assert UNSAVED_BIND_CHECKPOINT_KEY in checkpoint and MARKER not in checkpoint
    assert _files(worker) == {"kept.txt": "kept"}


@backends
def test_two_sweeps_at_once_finish_what_a_lost_recovery_began(workers):
    async def scenario():
        worker = _lose(workers, "approve")
        await _recovery_lost_before_it_saved(worker)
        command = [sys.executable, "-m", "tests.core._lost_run_process", "sweep", Worker.kind]
        sweeps = [
            await asyncio.create_subprocess_exec(
                *command,
                *workers.arguments,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
            )
            for _ in range(2)
        ]
        for sweep in sweeps:
            assert await sweep.stdout.readline() == b"ready\n"
        for sweep in sweeps:
            sweep.stdin.write(b"go\n")
            await sweep.stdin.drain()
        assert [await sweep.wait() for sweep in sweeps] == [0, 0]
        # One of them copied, and each file once.
        copied = (worker.source.parent / "copied").read_text().split()
        assert sorted(copied) == ["draft.txt", "kept.txt"]
        assert _files(worker) == LOST
        assert not await _owes(worker)
        # A later pass finds nothing to do, and an edit stays.
        (worker.source / "draft.txt").write_text("edited since")
        assert await worker.app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await decide(worker, "deny")
        assert (worker.source / "draft.txt").read_text() == "edited since"
        await worker.close()

    _run(scenario)


@sqlite
def test_a_sweep_lets_a_turn_go_on_that_began_after_it_looked(workers, monkeypatch):
    async def scenario():
        sweeper = _lose(workers, "model")
        await _recovery_lost_before_it_saved(sweeper)
        looked = Gate()
        recover = sweeper.app._session_recovery.recover_incomplete_session

        async def held(*args, **kwargs):
            await looked()
            return await recover(*args, **kwargs)

        monkeypatch.setattr(sweeper.app._session_recovery, "recover_incomplete_session", held)
        sweep = asyncio.create_task(sweeper.app.reconcile_orphaned_sessions(inactive_for_seconds=0))
        await asyncio.wait_for(looked.reached.wait(), 30)
        person = equip(workers(), "model")
        assert (await person.resume())[-1].type is EventType.SESSION_COMPLETED
        after = {**LOST, "next.txt": "next turn"}
        assert _files(person) == after
        (person.source / "draft.txt").write_text("edited since")
        looked.opened.set()
        await sweep
        assert _files(person) == {**after, "draft.txt": "edited since"}
        session = await person.store.load(person.session_id)
        assert session.status is SessionStatus.COMPLETED
        await person.close()
        await sweeper.close()

    _run(scenario)


@sqlite
def test_a_sweep_tries_files_that_cannot_be_saved_once(workers, source):
    async def scenario():
        worker = _lose(workers, "deny")
        await _recovery_lost_before_it_saved(worker)
        source.away = True
        [tried] = await worker.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert IncompleteSessionRecoveryAction.FAILED in tried.actions
        assert await worker.app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        assert await _owes(worker)
        source.away = False
        await decide(worker, "deny")
        assert _files(worker) == LOST
        await worker.close()

    _run(scenario)


@sqlite
def test_a_sweep_saves_the_files_of_a_run_that_was_ended_where_they_are_not(workers, monkeypatch):
    """A process without the environment ends the run as failed and leaves its files."""

    async def scenario():
        await _lose(workers, "model").close()
        with monkeypatch.context() as patch:
            patch.setattr(Worker, "register_sandbox", lambda self: None)
            elsewhere = equip(workers(), "model")
        async with asyncio.timeout(60):
            while (await elsewhere.store.load(elsewhere.session_id)).status is not (
                SessionStatus.FAILED
            ):
                await elsewhere.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
                await asyncio.sleep(0.1)
        assert await elsewhere.app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        assert _files(elsewhere) == {"kept.txt": "kept"}
        await elsewhere.close()

        worker = equip(workers(), "model")
        await worker.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert _files(worker) == LOST
        assert not await _owes(worker)
        await worker.close()

    _run(scenario)


@sqlite
def test_a_run_failed_where_its_files_are_not_says_that_they_may_be_lost(workers, monkeypatch):
    """Its factory said nothing to reconnect with, and the sweeper doesn't have it at all."""

    monkeypatch.setattr(Worker, "kind", "factory")

    async def said(worker):
        found = await worker.store.query_events(
            EventQuery(
                session_id=worker.session_id,
                event_type=EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
            )
        )
        return [record.event.payload["error_type"] for record in found]

    async def scenario():
        await _lose(workers, "model").close()
        with monkeypatch.context() as patch:
            patch.setattr(Worker, "register_sandbox", lambda self: None)
            elsewhere = equip(workers(), "model")
        failed = ()
        async with asyncio.timeout(60):
            while not failed:
                failed = await elsewhere.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
                await asyncio.sleep(0.1)
        [result] = failed
        assert result.status is SessionStatus.FAILED
        assert "may be lost" in result.message
        assert await said(elsewhere) == ["WorkspaceOutOfReach"]
        await elsewhere.close()

        worker = equip(workers(), "model")
        for _ in range(2):
            await worker.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert await said(worker) == ["WorkspaceOutOfReach"]
        assert not await _owes(worker)
        await worker.close()

    _run(scenario)
