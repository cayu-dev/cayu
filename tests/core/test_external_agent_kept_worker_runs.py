"""A task worker's CLI that outlives it, and the worker that goes on with its run."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import signal
import sqlite3
from typing import Any

import pytest
from tests.core import external_agent_rejoin_support as support
from tests.core.test_external_agent_rejoin import _eventually, _Kept, kept, undisturbed

from cayu import CayuApp
from cayu.external_agents import (
    continue_kept_runs,
    kept_runs,
    recover_external_agent_run,
    rejoin_external_agent_run,
)
from cayu.external_agents._kept import RunClaim
from cayu.sessions._process_liveness import current_process_identity
from cayu.sessions.records import SessionStatus
from cayu.tasks import Task, TaskClaimLost, TaskCreate, TaskQuery, TaskStatus
from cayu.tasks import worker as task_worker
from cayu.tasks.scheduling import TaskScheduleCancelRequest

__all__ = ["kept", "undisturbed"]

# No run outlasts it. A test that needs it over ends it in the store, so that a slow machine
# doesn't end it earlier.
_LEASE = 3600


def _end_lease(run: _Kept) -> None:
    with contextlib.closing(sqlite3.connect(run.root / "tasks.db", timeout=30)) as tasks, tasks:
        ended = tasks.execute(
            "UPDATE cayu_tasks SET lease_expires_at = '2020-01-01T00:00:00+00:00' "
            "WHERE worker_id IS NOT NULL"
        )
        assert ended.rowcount == 1


class _NextWorker:
    """What a service starts beside its worker after a restart."""

    def __init__(self, run: _Kept, **adapter: Any) -> None:
        self.run = run
        self.app: CayuApp = support.open_app(run.root)
        self.adapter = support.adapter(run.root, **adapter)
        self.asked: list[int] = []
        self.handled: list[str] = []
        self.stop = asyncio.Event()

    async def _authorize(self, _name: str, arguments: dict[str, Any], _call: str) -> bool:
        self.asked.append(arguments["n"])
        return True

    async def handler(self, app: CayuApp, task: Task, worker_id: str) -> None:
        assert task.session_id is not None
        self.handled.append(task.session_id)
        await rejoin_external_agent_run(
            app,
            task.session_id,
            self.adapter,
            keep_in=self.run.root / "keep",
            output_schema=support.SCHEMA,
            authorize=self._authorize,
            task_worker_id=worker_id,
            task_lease_expires_at=task.lease_expires_at,
        )

    async def go_on(self, handler: Any = None) -> None:
        await continue_kept_runs(
            self.app,
            handler or self.handler,
            keep_in=self.run.root / "keep",
            worker_id="next",
            lease_seconds=30,
            stop=self.stop,
        )

    @property
    def tasks(self) -> Any:
        assert self.app.task_store is not None
        return self.app.task_store

    async def task(self, session_id: str) -> Task:
        [task] = await self.tasks.list_tasks(TaskQuery(session_id=session_id))
        return task


def _crash(run: _Kept, dies_at: str = "waiting", count: int = 1, **options: Any) -> str:
    session_id = run.crash(dies_at, count, lease=_LEASE, **options)
    _end_lease(run)
    return session_id


@pytest.mark.parametrize(
    ("dies_at", "count"),
    [("waiting", 1), ("emit_event", 8), ("append_transcript_messages", 1)],
)
def test_the_next_worker_goes_on_with_the_run_and_its_task(
    kept: _Kept, undisturbed: list[tuple[str, str]], dies_at: str, count: int
) -> None:
    session_id = _crash(kept, dies_at, count)

    async def scenario() -> None:
        worker = _NextWorker(kept)
        assert (await worker.task(session_id)).worker_id == "first"
        await worker.go_on()
        session, task, record = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert record == undisturbed
        # The CLI ran once, was told to go once, and got each answer once.
        assert len(kept.lines("started")) == 1
        assert kept.lines("prompts") == ["go"]
        assert kept.lines("answers") == ["ask1", "ask2"]
        assert kept.directories() == []

    asyncio.run(scenario())


def test_a_worker_that_still_exists_is_waited_for(kept: _Kept) -> None:
    """Also one that hangs, whose lease has expired: only its end gives the run away."""

    controller = kept.controller("waiting", 1, lease=_LEASE)

    async def scenario() -> None:
        _eventually((kept.root / "waiting").exists)
        controller.send_signal(signal.SIGSTOP)
        worker = _NextWorker(kept)
        waiting = asyncio.create_task(worker.go_on())
        _end_lease(kept)
        await asyncio.sleep(1)
        assert not waiting.done() and worker.handled == []
        controller.kill()
        await waiting
        assert worker.asked == [1, 2]
        assert (await worker.task(worker.handled[0])).status is TaskStatus.COMPLETED

    try:
        asyncio.run(scenario())
    finally:
        controller.kill()
        controller.wait()


def test_a_stop_ends_the_waiting_and_changes_nothing(kept: _Kept) -> None:
    controller = kept.controller("waiting", 1, lease=_LEASE)

    async def scenario() -> None:
        _eventually((kept.root / "waiting").exists)
        session_id = kept.session_id()
        for holder_lives in (True, False):
            worker = _NextWorker(kept)
            before = await worker.task(session_id)
            waiting = asyncio.create_task(worker.go_on())
            await asyncio.sleep(0.5)
            worker.stop.set()
            await asyncio.wait_for(waiting, 5)
            after = await worker.task(session_id)
            assert after.claim_generation == before.claim_generation
            assert worker.handled == [] and kept.cli_runs()
            if holder_lives:
                controller.kill()
                controller.wait()

    try:
        asyncio.run(scenario())
    finally:
        controller.kill()
        controller.wait()


@pytest.mark.parametrize("parked", [False, True], ids=["before-its-lease-ends", "while-parked"])
def test_a_task_that_was_cancelled_while_nobody_had_it_is_settled(
    kept: _Kept, parked: bool
) -> None:
    session_id = _crash(kept)

    async def scenario() -> None:
        worker = _NextWorker(kept)
        if parked:
            await worker.go_on(_does_nothing)
            task = await worker.task(session_id)
            assert task.worker_id is None and task.status is TaskStatus.RUNNING
            await worker.tasks.cancel_task(task.id)
        else:
            task = await worker.task(session_id)
            await worker.tasks.request_claimed_task_cancellation(
                task.id, "first", claim_generation=task.claim_generation
            )
        worker = _NextWorker(kept)
        await worker.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.INTERRUPTED, TaskStatus.CANCELLED)
        assert worker.handled == [] and not kept.cli_runs()
        assert kept.lines("answers") == [] and kept.directories() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("host", ["the same host", "another boot"])
@pytest.mark.parametrize("cancelled", ["no", "with its worker", "once parked"])
@pytest.mark.parametrize("scheduled", [False, True], ids=["plain", "scheduled"])
def test_a_recovery_reaches_the_end_from_wherever_it_stopped(
    kept: _Kept, scheduled: bool, cancelled: str, host: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _crash(kept, scheduled=scheduled)
    rebooted = host == "another boot"
    if rebooted:
        record = kept.root / "keep" / session_id / "run.json"
        record.write_text(json.dumps({**json.loads(record.read_text()), "host": "before"}))

    async def recover(app: CayuApp) -> None:
        # Nobody else can say that the CLI of another boot is gone.
        how: dict[str, Any] = {"keep_in": kept.root / "keep"}
        if rebooted:
            how = {"quiesce": _does_nothing}
        await recover_external_agent_run(app, session_id, evidence_id="stopped", **how)

    async def stopped_at(step: str) -> bool:
        """Recover until ``step`` in a process that ends there. False if it got to the end."""

        app = support.open_app(kept.root)
        reached: list[str] = []
        tasks: Any = app.task_store

        def ends(owner: Any, name: str, *, after: bool = False) -> None:
            original = getattr(owner, name)

            async def call(*args: Any, **options: Any) -> Any:
                if after:
                    await original(*args, **options)
                reached.append(name)
                raise ConnectionError("The process is gone.")

            monkeypatch.setattr(owner, name, call)

        if step == "parked":
            ends(tasks, "recover_interrupted_task_worker", after=True)
        elif step == "session":
            ends(app.session_store, "transition_status")
        else:
            for name in ("cancel_task", "cancel_scheduled_task", "reconcile_task_cancellation"):
                ends(tasks, name)
        with contextlib.suppress(ConnectionError):
            await recover(app)
        return bool(reached)

    async def scenario() -> None:
        worker = _NextWorker(kept)
        task = await worker.task(session_id)
        assert (task.schedule is not None) is scheduled
        if cancelled == "with its worker":
            await worker.tasks.request_claimed_task_cancellation(
                task.id, "first", claim_generation=task.claim_generation
            )
        elif cancelled == "once parked" or rebooted:
            await worker.go_on(_does_nothing)  # It parks the task, and leaves the run.
            assert (await worker.task(session_id)).worker_id is None
        if cancelled == "once parked" and scheduled:
            assert task.schedule is not None
            await worker.tasks.cancel_scheduled_task(
                TaskScheduleCancelRequest(
                    task_id=task.id, operation_id="stop", expected_revision=task.schedule.revision
                )
            )
        elif cancelled == "once parked":
            await worker.tasks.cancel_task(task.id)
        steps = ["session"]
        if cancelled == "no" and not rebooted:
            steps.insert(0, "parked")
        if cancelled != "once parked":
            steps.append("task")
        for step in steps:
            assert await stopped_at(step), step
        if rebooted:
            await recover(support.open_app(kept.root))
        else:
            await _NextWorker(kept).go_on()
            assert kept.directories() == []
            assert not kept.cli_runs()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.INTERRUPTED, TaskStatus.CANCELLED)

    asyncio.run(scenario())


@pytest.mark.parametrize("taken", [False, True], ids=["before-the-takeover", "once-parked"])
def test_a_cancellation_in_the_moment_of_the_takeover_is_settled(
    kept: _Kept, taken: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _crash(kept)

    async def scenario() -> None:
        worker = _NextWorker(kept)
        owner: Any = kept_runs if taken else worker.tasks
        name = "run_under_parked_claim" if taken else "recover_interrupted_task_worker"
        original, done = getattr(owner, name), []

        async def cancelled_first(*args: Any, **options: Any) -> Any:
            if not done:
                done.append(name)
                task = await worker.task(session_id)
                if taken:
                    await worker.tasks.cancel_task(task.id)
                else:
                    await worker.tasks.request_claimed_task_cancellation(
                        task.id, "first", claim_generation=task.claim_generation
                    )
            return await original(*args, **options)

        monkeypatch.setattr(owner, name, cancelled_first)
        await worker.go_on()
        assert done
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.INTERRUPTED, TaskStatus.CANCELLED)
        assert worker.handled == [] and not kept.cli_runs() and kept.directories() == []

    asyncio.run(scenario())


async def _does_nothing(*_: Any) -> None:
    pass


def test_a_run_that_is_not_rejoined_stays_for_the_next_start(
    kept: _Kept, caplog: pytest.LogCaptureFixture
) -> None:
    session_id = _crash(kept)

    async def scenario() -> None:
        changed = _NextWorker(kept, model="another")
        for worker, handler in ((changed, None), (_NextWorker(kept), _does_nothing)):
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                await worker.go_on(handler)
            assert session_id in caplog.text and "recover_external_agent_run(" in caplog.text
            task = await worker.task(session_id)
            assert (task.status, task.worker_id) == (TaskStatus.RUNNING, None)
            assert kept.cli_runs() and kept.lines("answers") == []
            # Parked on its run, it isn't for any other worker, or for a rejoin without one.
            with pytest.raises(ValueError, match="continue_kept_runs rejoins"):
                await kept.rejoin(session_id)
        worker = _NextWorker(kept)
        await worker.go_on()
        assert (await worker.task(session_id)).status is TaskStatus.COMPLETED

    asyncio.run(scenario())


def test_recovery_takes_a_workers_run_once_its_lease_has_expired(kept: _Kept) -> None:
    session_id = kept.crash("waiting", 1, lease=_LEASE)

    async def scenario() -> None:
        with pytest.raises(ValueError, match="lease of the task's worker"):
            await kept.recover(session_id)
        assert kept.cli_runs()
        with pytest.raises(ValueError, match="Worker-owned"):
            await recover_external_agent_run(
                support.open_app(kept.root),
                session_id,
                quiesce=_does_nothing,
                evidence_id="a receipt",
            )
        _end_lease(kept)
        await kept.recover(session_id)
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.INTERRUPTED, TaskStatus.CANCELLED)
        assert not kept.cli_runs() and kept.directories() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("cancelled", [False, True])
def test_after_a_reboot_the_run_is_settled_without_its_files(
    kept: _Kept, cancelled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    session_id = _crash(kept)
    record = kept.root / "keep" / session_id / "run.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "host": "before"}))

    async def scenario() -> None:
        worker = _NextWorker(kept)
        if cancelled:
            task = await worker.task(session_id)
            await worker.tasks.request_claimed_task_cancellation(
                task.id, "first", claim_generation=task.claim_generation
            )
        await worker.go_on()
        assert "another host, boot or container" in caplog.text and "quiesce=" in caplog.text
        assert worker.handled == []
        await recover_external_agent_run(
            worker.app, session_id, quiesce=_does_nothing, evidence_id="the machine restarted"
        )
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.INTERRUPTED, TaskStatus.CANCELLED)

    asyncio.run(scenario())


def test_after_the_deadline_the_task_fails(kept: _Kept) -> None:
    session_id = _crash(kept, seconds=20)

    async def scenario() -> None:
        worker = _NextWorker(kept)
        stored = await worker.app.session_store.load(session_id)
        assert stored is not None and stored.execution_deadline is not None
        await asyncio.sleep(max(0, stored.execution_deadline.remaining_seconds() or 0))
        await worker.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.FAILED, TaskStatus.FAILED)
        assert task.error is not None and "ExecutionDeadlineExceeded" in str(task.error)
        assert worker.asked == [] and kept.directories() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("first", ["old", "next"])
def test_an_old_worker_that_settles_in_the_same_moment(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """Its last writes come right before or right after the next worker takes the task."""

    session_id = _crash(kept)

    async def scenario() -> None:
        worker, old = _NextWorker(kept), support.open_app(kept.root)
        assert old.task_store is not None
        task = await worker.task(session_id)
        # The step before the store's own, which refuses methods that aren't its class's.
        take = task_worker._settle_interrupted_task_handoff_with_retry
        refused: list[str] = []

        async def the_old_worker_settles() -> None:
            assert old.task_store is not None
            if first == "old":
                await old.session_store.transition_status(
                    session_id,
                    from_statuses={SessionStatus.RUNNING},
                    to_status=SessionStatus.COMPLETED,
                )
            with pytest.raises(TaskClaimLost):
                # Its lease has expired, so the store refuses it in either order.
                await old.task_store.complete_task(
                    task.id, {"by": "old"}, worker_id="first", claim_generation=1
                )
            refused.append(task.id)

        async def taken(*given: Any, **options: Any) -> Any:
            if first == "old":
                await the_old_worker_settles()
            receipt = await take(*given, **options)
            if first == "next":
                await the_old_worker_settles()
            return receipt

        monkeypatch.setattr(task_worker, "_settle_interrupted_task_handoff_with_retry", taken)
        await worker.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert kept.directories() == []
        assert refused == [task.id]
        # Nobody goes on with a run that the old worker ended.
        assert len(worker.handled) == (first == "next")

    asyncio.run(scenario())


def test_a_run_held_from_another_container_is_left_and_named(
    kept: _Kept, caplog: pytest.LogCaptureFixture
) -> None:
    session_id = _crash(kept)
    directory = kept.root / "keep" / session_id
    me = current_process_identity()
    assert me is not None

    async def scenario() -> None:
        claim = RunClaim(directory)
        try:
            # A run of this process is its own.
            worker = _NextWorker(kept)
            await asyncio.wait_for(worker.go_on(), 10)
            assert session_id not in caplog.text
            # The same number in another namespace is another process.
            elsewhere = me.model_copy(update={"host_boot_id": "another"})
            (directory / "controller").write_text(elsewhere.model_dump_json())
            await asyncio.wait_for(worker.go_on(), 10)
            assert "can't be watched from here" in caplog.text and session_id in caplog.text
            assert worker.handled == [] and kept.cli_runs()
            assert (await worker.task(session_id)).worker_id == "first"
        finally:
            claim.release()

    asyncio.run(scenario())


def test_a_task_whose_concurrency_key_was_taken_is_left_and_named(
    kept: _Kept, caplog: pytest.LogCaptureFixture
) -> None:
    session_id = _crash(kept)

    async def scenario() -> None:
        worker = _NextWorker(kept)
        other = await worker.app.create_task(TaskCreate(type="review", concurrency_key="checkout"))
        claimed = await worker.tasks.claim_task("other", lease_seconds=60)
        assert claimed is not None and claimed.id == other.id
        await worker.go_on()
        assert "concurrency key" in caplog.text and session_id in caplog.text
        assert worker.handled == [] and kept.cli_runs()
        await worker.tasks.complete_task(other.id, {}, worker_id="other", claim_generation=1)
        await worker.go_on()
        assert (await worker.task(session_id)).status is TaskStatus.COMPLETED

    asyncio.run(scenario())
