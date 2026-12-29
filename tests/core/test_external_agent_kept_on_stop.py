"""A task worker that is asked to stop, and leaves its CLI to the next worker."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
from typing import Any

import pytest
from tests.core import external_agent_rejoin_support as support
from tests.core.test_external_agent_kept_worker_runs import _LEASE, _end_lease, _NextWorker
from tests.core.test_external_agent_rejoin import (
    _eventually,
    _Kept,
    _landlock,
    _paid_steps,
    kept,
    undisturbed,
)

from cayu import CayuApp
from cayu.events import EventType
from cayu.external_agents import _keeper, rejoin, run_external_agent
from cayu.external_agents._kept import Keep
from cayu.external_agents.recording import ExternalAgentRecorder
from cayu.external_agents.recovery import kept_run_wait
from cayu.sessions import InterruptSessionRequest
from cayu.sessions.records import SessionStatus
from cayu.tasks import Task, TaskCreate, TaskStatus, run_task_worker
from cayu.tasks._process_stop import process_stop

__all__ = ["kept", "undisturbed"]


def _stop(run: _Kept, at: str = "waiting", count: int = 1, **options: Any) -> str:
    """Run until the worker is asked to stop, and return once its process has ended."""

    controller = run.controller(at, count, lease=_LEASE, **{"stops": "kept", **options})
    if at == "waiting":
        _eventually((run.root / "waiting").exists)
        controller.terminate()
    assert controller.wait(120) == 0
    return run.session_id()


async def _parked(worker: _NextWorker, session_id: str) -> None:
    task = await worker.task(session_id)
    session = await worker.app.session_store.load(session_id)
    assert session is not None and session.status is SessionStatus.RUNNING
    # Without a lease that could run out: nobody but the kept runs' own worker takes it.
    assert (task.status, task.worker_id, task.lease_expires_at) == (TaskStatus.RUNNING, None, None)
    assert await worker.tasks.claim_task("another", lease_seconds=60) is None
    assert task.interrupted_handoff_id is not None
    receipt = await worker.tasks.load_interrupted_task_handoff_receipt(
        task.id, task.interrupted_handoff_id
    )
    assert receipt.request.parked == kept_run_wait(session)


@pytest.mark.parametrize(
    ("at", "count"),
    [
        ("waiting", 1),
        ("waiting", 2),
        ("before custom.external_agent.text", 1),
        ("custom.external_agent.text", 1),
        ("emit_event", 8),
    ],
)
def test_the_next_worker_goes_on_at_once(
    kept: _Kept,
    undisturbed: list[tuple[str, str]],
    at: str,
    count: int,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The lease of the worker that stopped has an hour to go. Nobody waits for it."""

    session_id = _stop(kept, at, count)
    # Asked for nothing more, the CLI can have finished meanwhile. Its keeper has the answer.
    assert kept.cli_runs() or at != "waiting"

    async def scenario() -> None:
        worker = _NextWorker(kept, on_stop=True)
        await _parked(worker, session_id)
        await worker.go_on()
        session, task, record = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert record == undisturbed
        assert len(kept.lines("started")) == 1
        assert kept.lines("prompts") == ["go"]
        assert kept.lines("answers") == ["ask1", "ask2"]
        assert kept.directories() == []

    asyncio.run(scenario())
    # Nothing failed, so neither worker's log says that anything did.
    assert "Fatal error" not in caplog.text + capfd.readouterr().err


def test_without_the_option_the_task_goes_back_to_the_queue(kept: _Kept) -> None:
    controller = kept.controller("waiting", 1, lease=_LEASE, stops="ended")
    _eventually((kept.root / "waiting").exists)
    controller.terminate()
    assert controller.wait(60) == 0
    assert not kept.cli_runs() and kept.directories() == []

    async def scenario() -> None:
        [task] = await _NextWorker(kept).tasks.list_tasks()
        assert (task.status, task.session_id) == (TaskStatus.PENDING, None)

    asyncio.run(scenario())


def test_a_second_stop_leaves_the_run_again(
    kept: _Kept, undisturbed: list[tuple[str, str]]
) -> None:
    session_id = _stop(kept)

    async def scenario() -> None:
        second = _NextWorker(kept, on_stop=True)
        ends = asyncio.Event()
        asked = asyncio.Event()

        async def waits(*_: Any) -> bool:
            asked.set()
            await asyncio.sleep(600)
            return False

        setattr(second, "_authorize", waits)  # noqa: B010
        with process_stop(ends):
            going_on = asyncio.create_task(second.go_on())
        await asyncio.wait_for(asked.wait(), 30)
        ends.set()
        await asyncio.wait_for(going_on, 30)
        await _parked(second, session_id)
        assert kept.cli_runs() and kept.lines("answers") == []

        third = _NextWorker(kept, on_stop=True)
        await third.go_on()
        session, task, record = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert record == undisturbed
        assert kept.lines("answers") == ["ask1", "ask2"]

    asyncio.run(scenario())


@pytest.mark.parametrize("moment", ["the probe", "the comparison", "the fence", "its start"])
def test_a_stop_during_the_takeover_leaves_the_run_too(
    kept: _Kept,
    undisturbed: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    session_id = _stop(kept)

    async def scenario() -> None:
        second = _NextWorker(kept, on_stop=True)
        stop = asyncio.Event()
        owner: Any = {
            "the fence": type(second.app.session_store),
            "its start": ExternalAgentRecorder,
        }.get(moment, rejoin)
        name = {
            "the probe": "ask_keeper",
            "the comparison": "_compare",
            "the fence": "fence_stalled_run",
            "its start": "emit",
        }[moment]
        original = getattr(owner, name)

        async def stopped_first(*arguments: Any, **options: Any) -> Any:
            stop.set()
            await asyncio.sleep(0.1)  # Whoever waits for the stop has heard of it.
            return await original(*arguments, **options)

        monkeypatch.setattr(owner, name, stopped_first)
        with process_stop(stop):
            await asyncio.wait_for(second.go_on(), 60)
        monkeypatch.undo()
        assert second.handled == [session_id] and second.asked == []
        await _parked(second, session_id)
        assert kept.cli_runs() and kept.lines("answers") == []
        await _NextWorker(kept, on_stop=True).go_on()
        session, task, record = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert record == undisturbed

    asyncio.run(scenario())


def test_a_run_that_is_not_restartable_is_not_cut_short(kept: _Kept) -> None:
    session_id = kept.crash("waiting", 1, lease=_LEASE)
    _end_lease(kept)

    async def scenario() -> None:
        worker = _NextWorker(kept, on_stop=True)
        stop, asked, answer = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def waits(*_: Any) -> bool:
            asked.set()
            await answer.wait()
            return True

        setattr(worker, "_authorize", waits)  # noqa: B010
        with process_stop(stop):
            going_on = asyncio.create_task(worker.go_on())
        await asyncio.wait_for(asked.wait(), 60)
        stop.set()
        await asyncio.sleep(1)
        assert not going_on.done()
        answer.set()
        await asyncio.wait_for(going_on, 60)
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)

    asyncio.run(scenario())


@pytest.mark.parametrize("dies", ["before the takeover", "during the takeover"])
@pytest.mark.parametrize("scheduled", [False, True])
def test_a_cli_that_did_not_survive_the_stop_ends_the_task(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch, scheduled: bool, dies: str
) -> None:
    session_id = _stop(kept, scheduled=scheduled)
    if dies == "before the takeover":
        _kill_the_keeper(kept, session_id)
    else:
        compare = rejoin._compare

        async def compares(*arguments: Any) -> Any:
            _kill_the_keeper(kept, session_id)
            return await compare(*arguments)

        monkeypatch.setattr(rejoin, "_compare", compares)

    async def scenario() -> None:
        worker = _NextWorker(kept, on_stop=True)
        await worker.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.FAILED, TaskStatus.FAILED)
        assert task.error is not None and "keep_on_stop" in task.error["message"]
        assert await _paid_steps(worker.app, session_id) == 1
        assert kept.directories() == []

    asyncio.run(scenario())


def _finished_without_a_word(run: _Kept) -> str:
    """The CLI wrote its whole answer, and its keeper was killed before it wrote the end."""

    (run.root / "work" / "asks-nothing").touch()
    session_id = _stop(run, "custom.external_agent.text")
    log = run.root / "keep" / session_id / "log"

    def end() -> bytes | None:
        with log.open("rb") as file:
            return _keeper.ending(file)

    _eventually(lambda: end() is not None)
    ending = end()
    assert ending is not None
    os.truncate(log, log.stat().st_size - _keeper.FRAME.size - len(ending))
    assert end() is None
    return session_id


def test_an_answer_in_the_log_outlives_its_keeper(kept: _Kept) -> None:
    session_id = _finished_without_a_word(kept)

    async def scenario() -> None:
        worker = _NextWorker(kept, on_stop=True)
        await worker.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert await _paid_steps(worker.app, session_id) == 3
        assert kept.directories() == []

    asyncio.run(scenario())


def test_the_log_stays_until_what_it_holds_is_stored(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _finished_without_a_word(kept)

    async def scenario() -> None:
        worker = _NextWorker(kept, on_stop=True)
        emit = worker.app.emit_event

        async def refuses(event: Any) -> Any:
            if event.type == EventType.MODEL_COMPLETED:
                raise OSError("The store is away.")
            return await emit(event)

        monkeypatch.setattr(worker.app, "emit_event", refuses)
        await worker.go_on()
        await _parked(worker, session_id)
        assert (kept.root / "keep" / session_id / "log").exists()
        again = _NextWorker(kept, on_stop=True)
        await again.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert await _paid_steps(again.app, session_id) == 3

    asyncio.run(scenario())


def test_a_cli_that_ends_during_the_probe_is_found(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _finished_without_a_word(kept)
    directory = kept.root / "keep" / session_id

    def ends_now(_nonce: bytes) -> None:
        with (directory / "log").open("ab") as log:
            log.write(_keeper.FRAME.pack(_keeper.END, 1) + b"0")

    monkeypatch.chdir(directory)  # The probe changes it.
    monkeypatch.setattr(sys, "argv", ["keeper", str(directory), "find", "1"])
    monkeypatch.setattr(_keeper, "connect", lambda _nonce: None)
    assert _keeper.main() == _keeper.LOST
    monkeypatch.setattr(_keeper, "connect", ends_now)
    assert _keeper.main() == 0


def _kill_the_keeper(run: _Kept, session_id: str) -> None:
    """As a service manager does that ends every process of the service."""

    directory = str(run.root / "keep" / session_id).encode()
    for process in os.listdir("/proc"):
        with contextlib.suppress(OSError, ValueError):
            if os.readlink(f"/proc/{int(process)}/cwd").encode() == directory:
                os.kill(int(process), signal.SIGKILL)
    _eventually(lambda: not run.cli_runs())


def test_a_task_cancelled_after_the_stop_ends_the_cli(kept: _Kept) -> None:
    session_id = _stop(kept)

    async def scenario() -> None:
        worker = _NextWorker(kept, on_stop=True)
        task = await worker.task(session_id)
        await worker.tasks.cancel_task(task.id)
        await worker.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.INTERRUPTED, TaskStatus.CANCELLED)
        assert worker.handled == [] and not kept.cli_runs() and kept.directories() == []

    asyncio.run(scenario())


def test_the_deadline_counts_while_nobody_has_the_run(kept: _Kept) -> None:
    session_id = _stop(kept, seconds=12)
    _eventually(lambda: not kept.cli_runs())

    async def scenario() -> None:
        await _NextWorker(kept, on_stop=True).go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.FAILED, TaskStatus.FAILED)
        assert task.error is not None and task.error["error"] == "ExecutionDeadlineExceeded"
        assert kept.directories() == []

    asyncio.run(scenario())


@pytest.mark.skipif(not _landlock(), reason="needs Linux with Landlock ABI 6")
def test_a_run_of_the_linux_launcher_is_left_too(
    kept: _Kept, undisturbed: list[tuple[str, str]]
) -> None:
    session_id = _stop(kept, launcher="linux")
    assert kept.cli_runs()

    async def scenario() -> None:
        await _NextWorker(kept, launcher="linux", on_stop=True).go_on()
        session, task, record = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert record == undisturbed and kept.directories() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("killed", ["killed before parking", "killed after parking"])
def test_a_worker_killed_while_it_gives_the_task_up(
    kept: _Kept, undisturbed: list[tuple[str, str]], killed: str
) -> None:
    controller = kept.controller("waiting", 1, lease=_LEASE, stops=killed)
    _eventually((kept.root / "waiting").exists)
    controller.terminate()
    assert controller.wait(60) == -signal.SIGKILL
    session_id = kept.session_id()
    assert kept.cli_runs()
    if killed == "killed before parking":
        _end_lease(kept)  # The task is still its own, as after a crash.

    async def scenario() -> None:
        await _NextWorker(kept, on_stop=True).go_on()
        session, task, record = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.COMPLETED, TaskStatus.COMPLETED)
        assert record == undisturbed
        assert kept.lines("answers") == ["ask1", "ask2"]

    asyncio.run(scenario())


def test_a_cli_without_its_prompt_is_not_left(kept: _Kept) -> None:
    (kept.root / "work" / "never-ready").touch()
    controller = kept.controller("", lease=_LEASE, stops="kept")
    _eventually(lambda: bool(kept.lines("started")))
    controller.terminate()
    assert controller.wait(60) == 0
    assert not kept.cli_runs() and kept.directories() == []

    async def scenario() -> None:
        [task] = await _NextWorker(kept).tasks.list_tasks()
        assert (task.status, task.session_id) == (TaskStatus.PENDING, None)

    asyncio.run(scenario())


class _FirstWorker:
    """A worker in this process whose CLI waits for an answer."""

    def __init__(self, run: _Kept) -> None:
        self.run = run
        self.app = support.open_app(run.root)
        self.stop = asyncio.Event()
        self.asked = asyncio.Event()
        self.handler: asyncio.Task[Any] | None = None

    @property
    def tasks(self) -> Any:
        return self.app.task_store

    async def _authorize(self, *_: Any) -> bool:
        self.asked.set()
        await asyncio.sleep(600)
        return False

    async def _handle(self, app: CayuApp, task: Task, worker_id: str) -> None:
        self.handler = asyncio.current_task()
        await run_external_agent(
            app,
            support.request(
                task_id=task.id,
                task_worker_id=worker_id,
                task_lease_expires_at=task.lease_expires_at,
            ),
            support.adapter(self.run.root, on_stop=True),
            prompt="go",
            output_schema=support.SCHEMA,
            authorize=self._authorize,
        )

    @contextlib.asynccontextmanager
    async def works(self) -> Any:
        """It works inside, and has stopped afterwards."""

        await self.app.create_task(TaskCreate(type="review", restartable=True))
        with process_stop(self.stop):
            working = asyncio.create_task(
                run_task_worker(
                    self.app,
                    self.tasks,
                    self._handle,
                    worker_id="first",
                    lease_seconds=_LEASE,
                    max_tasks=1,
                    stop=self.stop,
                )
            )
        await asyncio.wait_for(self.asked.wait(), 60)
        yield
        await asyncio.wait_for(asyncio.gather(working, return_exceptions=True), 60)


async def _interrupts(worker: _FirstWorker, session_id: str) -> None:
    request = InterruptSessionRequest(session_id=session_id, reason="Not now.")
    async for _ in worker.app.interrupt_session(request):
        pass


async def _cancels_the_task(worker: _FirstWorker, session_id: str) -> None:
    [task] = await worker.tasks.list_tasks()
    await worker.tasks.request_claimed_task_cancellation(
        task.id, "first", claim_generation=task.claim_generation
    )


async def _cancels_the_handler(worker: _FirstWorker, session_id: str) -> None:
    assert worker.handler is not None
    worker.handler.cancel()


@pytest.mark.parametrize("ends", [_interrupts, _cancels_the_task, _cancels_the_handler])
@pytest.mark.parametrize("order", ["before the stop", "after the stop"])
def test_any_other_end_wins(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch, ends: Any, order: str
) -> None:
    """Also one that comes when the worker has already chosen to leave the run."""

    async def scenario() -> None:
        worker = _FirstWorker(kept)
        async with worker.works():
            session_id = kept.session_id()
            if order == "before the stop":
                ending = asyncio.create_task(ends(worker, session_id))
                await asyncio.sleep(0)
                worker.stop.set()
                await ending
            else:
                close = Keep.close

                async def closes(keep: Keep) -> None:
                    await close(keep)
                    assert keep.kept is not None and keep.kept.left
                    nonlocal ending
                    ending = asyncio.create_task(ends(worker, session_id))
                    await asyncio.sleep(0.5)

                ending = None
                monkeypatch.setattr(Keep, "close", closes)
                worker.stop.set()
        assert ending is not None
        await ending
        session = await worker.app.session_store.load(session_id)
        [task] = await worker.tasks.list_tasks()
        assert session is not None and session.status is SessionStatus.INTERRUPTED
        assert not kept.cli_runs() and kept.directories() == []
        expected = TaskStatus.PENDING if ends is _cancels_the_handler else TaskStatus.CANCELLED
        assert task.status is expected

    asyncio.run(scenario())


def test_a_cancellation_that_comes_once_the_run_is_left_is_settled_by_the_next_worker(
    kept: _Kept,
) -> None:
    session_id = _stop(kept, stops="cancelled before parking")

    async def scenario() -> None:
        worker = _NextWorker(kept, on_stop=True)
        assert (await worker.task(session_id)).status is TaskStatus.CANCELLED and kept.cli_runs()
        await worker.go_on()
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.INTERRUPTED, TaskStatus.CANCELLED)
        assert worker.handled == [] and not kept.cli_runs() and kept.directories() == []

    asyncio.run(scenario())
