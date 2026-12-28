"""A rejoin that is disturbed at any moment leaves its CLI and its budget accounted for.

The CLI, its keeper and the stores run in this process, so that a cancellation, the deadline
or a store that fails can be put at every event-loop turn and every store call of a rejoin.
``test_external_agent_rejoin`` has the real processes.
"""

from __future__ import annotations

import asyncio
import copy
import copyreg
import inspect
import os
import shutil
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

if os.name != "posix":
    pytest.skip("keep_in is POSIX only", allow_module_level=True)

from tests.core.external_agent_rejoin_support import dollar_steps, request
from tests.core.test_task_deferral import _hold_handler_clock
from tests.runtime.test_live_budget_amount import Channel, Cloud

from cayu import CayuApp
from cayu.budgets import default_price_book, estimate_session_cost
from cayu.budgets.base import BudgetLimit, InMemoryBudgetStore, SessionBudgetStore
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.events import Event, EventType
from cayu.external_agents import (
    ClaudeAgentAdapter,
    ExternalAgentBudgetExceeded,
    ExternalAgentError,
    _keeper,
    _kept,
    local_agent_launch,
    recording,
    recover_external_agent_run,
    rejoin,
    rejoin_external_agent_run,
    run_external_agent,
)
from cayu.external_agents._kept import CliEnd, RunClaim, RunLog, RunRecord
from cayu.external_agents.base import ExternalAgentEvent
from cayu.managed_settings import ManagedSettings
from cayu.observability.events import EventSink
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskQuery, TaskStatus, run_task_worker

_RUN_S = 1000.0
_LIMIT = "notify=1.5"  # Each of the three model steps costs a dollar.


def _limits() -> tuple[BudgetLimit, ...]:
    """The run's own limit, read from its session, and the agent's, from the budget store."""

    [limit] = dollar_steps(_LIMIT)
    return limit, limit.model_copy(update={"scope": "agent", "key": "vendor"})


class _Cli:
    """The CLI and its keeper: what the log holds, what is still to come, and who stops it."""

    model = "chosen"

    def __init__(self, *, ended: bool) -> None:
        said = ExternalAgentEvent
        first, second, third = (
            said("usage", {"input_tokens": 3, "output_tokens": 2}, f"m{number}:usage")
            for number in (1, 2, 3)
        )
        # Each step ends with its usage. Between them there is one of every other kind.
        self.says = [
            [
                said("model", {"model": self.model}, "init"),
                said("text", {"text": "one"}, "t1"),
                first,
            ],
            [
                said("tool_call", {"name": "Read", "call_id": "c"}, "c"),
                said("tool_result", {"call_id": "c", "is_error": False}, "r"),
                said("raw", {"event": {"type": "assistant"}}, "raw:1"),
                said("text", {"text": "two"}, "t2"),
                second,
            ],
            [said("text", {"text": "three"}, "t3"), third],
            [said("result", {"output": "answer"}, "result")],
        ]
        # Two steps are in the log when the first controller dies: it stored only one.
        self.logged = len(self.says) if ended else 2
        self.runs, self.end = not ended, CliEnd.ITSELF if ended else None

    def log(self) -> RunLog:
        return RunLog("go", answered=self.logged == len(self.says), ended=self.end)

    async def ask(self, _directory: Path, command: str, _epoch: int, *_: Any) -> int:
        await asyncio.sleep(0)
        if command == "stop" and self.runs:
            self.runs, self.end = False, CliEnd.KILLED
        await asyncio.sleep(0)
        return 0


class _Adapter(ClaudeAgentAdapter):
    cli: _Cli
    first_step_stored: asyncio.Event

    never_lost = False

    async def stream(self, context: Any) -> AsyncIterator[ExternalAgentEvent]:
        assert context.kept is not None
        if context.kept.joins is None:
            if self.never_lost:
                for step in self.cli.says:
                    for said in step:
                        yield said
                return
            async with self.launch(context) as launch:
                launch.keep.begin(context, self.kept_settings(context.output_schema))
                for said in self.cli.says[0]:
                    yield said
                self.first_step_stored.set()
                await asyncio.Event().wait()
        async with context.kept.rejoin() as launch:
            await asyncio.sleep(0)
            directory = Path(launch.executable).parent
            if context.kept.reading:
                for step in self.cli.says[: self.cli.logged]:
                    await asyncio.sleep(0)
                    for said in step:
                        yield said
                # The exit of the program that reads, which says nothing about the CLI.
                yield ExternalAgentEvent("process_exit", {"exit_code": 125}, "exit")
                (directory / _keeper.was_read(context.kept.session.run_epoch)).touch()
                raise OSError("The program that read the log has ended.")
            (directory / _keeper.joined(context.kept.session.run_epoch)).touch()
            for number, step in enumerate(self.cli.says, 1):
                await asyncio.sleep(0)
                if number > self.cli.logged:
                    if not self.cli.runs:
                        raise ExternalAgentError("The CLI ended without a result.")
                    self.cli.logged = number
                for said in step:
                    yield said
            self.cli.runs, self.cli.end = False, CliEnd.ITSELF


class _Disturbance:
    """Which store calls fail, counted from the start of a rejoin."""

    calls = 0
    first = 0
    fails = "once"
    hit = died = False
    # The kind of record that the session store refuses or fails on, and what it raises.
    spoils: tuple[str, type[Exception]] | None = None
    # Or what comes after the store has it.
    spoils_late = False

    def __init__(self) -> None:
        self.over = asyncio.Event()  # The test has seen what the dead process left.

    def spoil(self, given: Any, *, late: bool) -> None:
        if self.spoils is not None and late == self.spoils_late:
            kind, error = self.spoils
            if any(_is_a(kind, event) for event in _events_in(given)):
                self.hit = True
                raise error("Not this one.")

    async def before(self) -> None:
        self.calls += 1
        self._fail("once", "from then on")
        await self._dies("before it", self.calls)

    async def after(self, call: int) -> None:
        await self._dies("after it", call)
        if call == self.first:
            self._fail("after it was stored", number=call)

    async def _dies(self, way: str, number: int) -> None:
        """The process goes no further, and nobody in it hears of anything."""

        if self.fails == way and number >= self.first > 0:
            self.hit = self.died = True
            await self.over.wait()
            raise OSError("This process died.")

    def _fail(self, *ways: str, number: int | None = None) -> None:
        number = self.calls if number is None else number
        lasting = self.fails == "from then on" and number > self.first
        if self.first and self.fails in ways and (number == self.first or lasting):
            self.hit = True
            raise OSError("The store is away.")


def _events_in(values: Any) -> Iterator[Event]:
    for value in values:
        if isinstance(value, Event):
            yield value
        elif isinstance(value, (list, tuple)):
            yield from _events_in(value)


def _is_a(kind: str, event: Event) -> bool:
    if kind == "usage":
        return bool(event.payload.get("usage", {}).get("output_tokens"))
    return event.type == f"custom.external_agent.{kind}"


class _Sink(EventSink):
    """Hears of each event after it was stored, and takes its time."""

    async def emit(self, event: Event) -> None:
        for _ in range(3):
            await asyncio.sleep(0)


def _yields(store: Any, disturbance: Callable[[], _Disturbance]) -> None:
    """Put an event-loop turn before and after each call of the store."""

    def wrap(method: Any, appends: bool) -> Any:
        async def call(*arguments: Any, **options: Any) -> Any:
            await asyncio.sleep(0)
            disturbed = disturbance()
            await disturbed.before()
            number = disturbed.calls
            given = (*arguments, *options.values()) if appends else ()
            disturbed.spoil(given, late=False)
            result = await method(*arguments, **options)
            disturbed.spoil(given, late=True)
            await disturbed.after(number)
            await asyncio.sleep(0)
            return result

        return call

    for name, method in inspect.getmembers(store, inspect.iscoroutinefunction):
        if not name.startswith("_"):
            appends = isinstance(store, InMemorySessionStore) and name.startswith("append_event")
            setattr(store, name, wrap(method, appends))


async def _spent(store: Any, budget: Any, session_id: str) -> list[dict[str, Any]]:
    """The usage of each paid step, the same in the session and in the budget store."""

    stored, charged = (
        [
            event.payload["usage"]
            for event in events
            if event.session_id == session_id
            and event.payload.get("usage", {}).get("output_tokens")
        ]
        for events in (await store.load_events(session_id), budget._events)
    )
    assert stored == charged
    return stored


async def _heard(store: Any, session_id: str) -> list[tuple[str, str, Any]]:
    """What the CLI said, as it is stored, in its order."""

    return [
        (str(event.type), event.payload["model"], event.payload.get("usage") or event.payload)
        for event in await store.load_events(session_id)
        if str(event.type).removeprefix("custom.external_agent.")
        in {"model", "text", "tool_call", "tool_result", "raw", "result"}
        or event.payload.get("usage", {}).get("output_tokens")
    ]


class _Crashed:
    """A run whose first controller died, as often as a test wants to go on from there."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.adapter = _Adapter(
            model="test",
            launch=lambda _context: local_agent_launch(
                cli="/bin/true", cwd=root, keep_in=root / "keep"
            ),
        )

    async def crash(self) -> None:
        self.adapter.never_lost = True
        self.adapter.cli = _Cli(ended=False)
        sessions, budget = InMemorySessionStore(), InMemoryBudgetStore()
        ended = await run_external_agent(
            CayuApp(
                session_store=sessions,
                task_store=InMemoryTaskStore(),
                budget_store=budget,
                enable_logging=False,
            ),
            request(_RUN_S, budget_limits=_limits()),
            self.adapter,
            prompt="go",
        )
        self.whole = await _spent(sessions, budget, ended.session_id)
        assert len(self.whole) == 3
        self.heard = await _heard(sessions, ended.session_id)
        assert len(self.heard) == sum(map(len, self.adapter.cli.says))
        self.adapter.never_lost = False
        sessions, tasks, budget = InMemorySessionStore(), InMemoryTaskStore(), InMemoryBudgetStore()
        self.adapter.cli = _Cli(ended=False)
        self.adapter.first_step_stored = asyncio.Event()
        running = asyncio.create_task(
            run_external_agent(
                CayuApp(
                    session_store=sessions,
                    task_store=tasks,
                    budget_store=budget,
                    enable_logging=False,
                ),
                request(_RUN_S, budget_limits=_limits()),
                self.adapter,
                prompt="go",
            )
        )
        waiting = asyncio.create_task(self.adapter.first_step_stored.wait())
        await asyncio.wait({running, waiting}, return_when=asyncio.FIRST_COMPLETED)
        assert not running.done(), running.exception()
        self.left_stores = self.stores = copy.deepcopy((sessions, tasks, budget))
        self.left_files = self.files = self.root / "crashed"
        shutil.copytree(self.root / "keep", self.files)
        [directory] = [path for path in (self.root / "keep").iterdir() if len(path.name) == 36]
        self.session_id = directory.name
        session = await self.stores[0].load(self.session_id)
        assert session is not None
        self.first_epoch = session.run_epoch
        self.left_running = 0  # How often a rejoin took the run over and left it as it was.
        running.cancel()
        await asyncio.wait({running})

    def again(self, *, ended: bool | None = None) -> CayuApp:
        """The state after the first crash, or after ``dies`` when nothing is said of the CLI."""

        stores, files = self.left_stores, self.left_files
        if ended is not None:
            stores, files = self.stores, self.files
            self.adapter.cli = _Cli(ended=ended)
        shutil.rmtree(self.root / "keep", ignore_errors=True)
        shutil.copytree(files, self.root / "keep")
        self.disturbance = _Disturbance()
        sessions, tasks, budget = copy.deepcopy(stores)
        clock = sessions._ownership_clock
        # The dead controller's lease has lapsed.
        self.hours = 1
        sessions._ownership_clock = lambda: clock() + timedelta(hours=self.hours)
        for store in (sessions, tasks, budget):
            _yields(store, lambda: self.disturbance)
        self.app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            budget_store=budget,
            event_sinks=[_Sink()],
            enable_logging=False,
        )
        return self.app

    def dies(self) -> None:
        """Let ``again`` go on from what is stored now. The CLI and its keeper have not died."""

        stores = (self.app.session_store, self.app.task_store, self.app.budget_store)
        wrappers = [
            {
                name: vars(store).pop(name)
                for name, value in list(vars(store).items())
                if inspect.iscoroutinefunction(value)
            }
            for store in stores
        ]
        self.left_stores = copy.deepcopy(stores)
        for store, wrapped in zip(stores, wrappers, strict=True):
            vars(store).update(wrapped)
        self.left_files = self.root / "died"
        shutil.rmtree(self.left_files, ignore_errors=True)
        shutil.copytree(self.root / "keep", self.left_files)

    def rejoin(self) -> asyncio.Task[Any]:
        self.returned = False
        return asyncio.create_task(self._serve())

    async def _serve(self) -> Any:
        """A caller that goes on after a rejoin, as one with a timeout of its own does."""

        service = asyncio.current_task()
        assert service is not None
        self.cancellations = 0
        try:
            return await rejoin_external_agent_run(
                self.app, self.session_id, self.adapter, keep_in=self.root / "keep"
            )
        except asyncio.CancelledError:
            self.cancellations += 1
            raise
        finally:
            self.returned = True
            assert bool(service.cancelling()) == bool(self.cancellations)
            for _ in range(3):
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError:
                    self.cancellations += 1

    async def left(self) -> tuple[Any, Any, list[str], int]:
        """The session, its task, its events' types and how many paid steps are stored."""

        self.disturbance.first = 0
        store, tasks = self.app.session_store, self.app.task_store
        assert tasks is not None
        session = await store.load(self.session_id)
        [task] = await tasks.list_tasks(TaskQuery(session_id=self.session_id))
        events = await store.load_events(self.session_id)
        steps = [event for event in events if event.payload.get("usage", {}).get("output_tokens")]
        return session, task, [str(event.type) for event in events], len(steps)

    async def check(self, run: asyncio.Task[Any], *, faulty: bool = False) -> None:
        """Nothing is left running or unsaid, now or once somebody comes back for the run."""

        cli, files = self.adapter.cli, self.root / "keep"
        session, task, kinds, steps = await self.left()
        taken = session.run_epoch > self.first_epoch
        recovered = False
        if session.status is SessionStatus.RUNNING:
            self.hours += 1  # So has the lease of a rejoin that couldn't give it back.
            RunClaim(files / self.session_id).release()  # Nobody has it.
            # Whoever stopped the rejoin stopped the CLI, unless the run never was the rejoin's.
            assert faulty or not taken
            if cli.runs and taken:
                self.left_running += 1
                if not run.cancelled():
                    # An OSError is the takeover's own: stored, but nobody here heard so.
                    assert isinstance(run.exception(), (ValueError, OSError)), run.exception()
            if cli.runs or cli.logged == len(cli.says):
                await self.rejoin()
            else:
                with pytest.raises((ExternalAgentError, ExecutionDeadlineExceeded)):
                    await self.rejoin()
        elif faulty and list(files.iterdir()):
            # The session's end was stored, and not all that follows it.
            assert not cli.runs
            recovered = True
            await recover_external_agent_run(
                self.app, self.session_id, keep_in=files, evidence_id="the keeper's own"
            )
        session, task, kinds, steps = await self.left()
        assert not cli.runs and list(files.iterdir()) == []
        # Each step the CLI got to is stored, and none twice. Recovery alone can't read them.
        assert recovered or steps == min(cli.logged, 3)
        # And they are charged as in a run that was never lost.
        store, budget = self.app.session_store, self.app.budget_store
        assert await _spent(store, budget, self.session_id) == self.whole[:steps]
        # So is everything else it said, once and in its order.
        heard = await _heard(store, self.session_id)
        told = sum(map(len, cli.says[: cli.logged]))
        assert heard == self.heard[: len(heard) if recovered else told]
        assert session.status is not SessionStatus.RUNNING
        assert task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
        assert kinds.count(str(EventType.BUDGET_LIMIT_REACHED)) == (2 if steps >= 2 else 0)
        ends = ("session.completed", "session.failed", "session.interrupted")
        assert sum(kinds.count(end) for end in ends) == 1


@pytest.fixture
def crashed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Crashed]:
    run = _Crashed(tmp_path)

    async def delete(directories: Any) -> None:
        await asyncio.sleep(0)
        for directory in directories:
            shutil.rmtree(directory, ignore_errors=True)

    # A copy of a store gets locks of its own.
    for lock in (threading.Lock, threading.RLock):
        monkeypatch.setitem(copyreg.dispatch_table, type(lock()), lambda _, new=lock: (new, ()))
    modules: tuple[ModuleType, ...] = (_kept, rejoin)
    for module in modules:
        monkeypatch.setattr(module, "ask_keeper", lambda *given: run.adapter.cli.ask(*given))
    monkeypatch.setattr(_kept, "_delete", delete)
    monkeypatch.setattr(RunRecord, "log", lambda _record: run.adapter.cli.log())
    assert recording.stop_kept_run is _kept.stop_kept_run
    yield run


def _close_loop() -> None:
    """Cancel every task once, as ``asyncio.run`` does at its end."""

    for task in asyncio.all_tasks() - {asyncio.current_task()}:
        task.cancel()


async def _turns(count: int) -> None:
    for _ in range(count):
        await asyncio.sleep(0)


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
@pytest.mark.parametrize("comes", ["cancel", "deadline", "closing loop"])
def test_a_rejoin_stopped_at_any_turn(
    crashed: _Crashed, monkeypatch: pytest.MonkeyPatch, comes: str, ended: bool
) -> None:
    async def stopped_at(turn: int) -> bool:
        with monkeypatch.context() as patch:
            advance = _hold_handler_clock(patch) if comes == "deadline" else None
            crashed.again(ended=ended)
            run = crashed.rejoin()
            await _turns(turn)
            if crashed.returned:
                await asyncio.wait({run})
                return False
            if advance is not None:
                advance(2 * _RUN_S)
            elif comes == "cancel":
                run.cancel()
            else:
                _close_loop()
            await asyncio.wait({run})
            assert (run.cancelled(), crashed.cancellations) == (
                (False, 0) if comes == "deadline" else (True, 1)
            )
            await crashed.check(run, faulty=comes == "closing loop")
        return True

    async def scenario() -> None:
        await crashed.crash()
        turn = 1  # Its first turn starts the rejoin.
        while await stopped_at(turn):
            turn += 1
        assert turn > 100
        # A loop that closes may cancel the write that takes the run over just after it was
        # stored. Any other stop of a run that was taken over stops its CLI.
        assert crashed.left_running <= (1 if comes == "closing loop" else 0)

    asyncio.run(scenario())


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
@pytest.mark.parametrize("fails", ["once", "from then on", "after it was stored"])
def test_a_rejoin_whose_store_fails_at_any_call(crashed: _Crashed, fails: str, ended: bool) -> None:
    async def scenario() -> None:
        await crashed.crash()
        call = 0
        while True:
            call += 1
            crashed.again(ended=ended)
            crashed.disturbance.first, crashed.disturbance.fails = call, fails
            run = crashed.rejoin()
            await asyncio.wait({run})
            await crashed.check(run, faulty=True)
            if not crashed.disturbance.hit:
                break
        assert call > 30

    asyncio.run(scenario())


@pytest.mark.parametrize("answers", [True, False])
def test_a_cli_that_ends_at_any_turn_of_a_rejoin(crashed: _Crashed, answers: bool) -> None:
    """Also between the reading of its log and the moment the rejoin follows it."""

    async def ends_at(turn: int) -> bool:
        crashed.again(ended=False)
        run = crashed.rejoin()
        await _turns(turn)
        cli = crashed.adapter.cli
        if crashed.returned or not cli.runs:
            await asyncio.wait({run})
            return False
        cli.runs, cli.end = False, CliEnd.ITSELF
        if answers:
            cli.logged = len(cli.says)
        if cli.logged == len(cli.says):
            assert (await run).output == "answer"
        else:
            with pytest.raises(ExternalAgentError):
                await run
        await crashed.check(run)
        return True

    async def scenario() -> None:
        await crashed.crash()
        turn = 1
        while await ends_at(turn):
            turn += 1
        assert turn > 50

    asyncio.run(scenario())


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
def test_what_no_store_takes_does_not_hide_what_the_cli_did_after_it(
    crashed: _Crashed, ended: bool
) -> None:
    """The run ends with it, as one that was never lost does, and the rest is stored."""

    async def scenario() -> None:
        await crashed.crash()
        crashed.again(ended=ended)
        cli = crashed.adapter.cli
        cli.says[1][3] = ExternalAgentEvent("text", {"text": "a\0b"}, "t2")
        with pytest.raises(ExternalAgentError, match="The CLI's text can't be stored") as failed:
            await crashed.rejoin()
        reason = failed.value.codes["reason"]
        events = await crashed.app.session_store.load_events(crashed.session_id)
        # Whoever reads the session sees what is missing, where it was, and why.
        [missing] = [event for event in events if event.type.endswith(".not_stored")]
        assert missing.payload["id"] == "t2" and missing.payload["reason"] == reason
        before, after = (events[events.index(missing) + step] for step in (-1, 1))
        assert before.type.endswith(".raw") and after.payload["usage"]
        assert events[-1].payload["codes"] == {"observation": "text", "reason": reason}
        session, task, kinds, steps = await crashed.left()
        assert session.status is SessionStatus.FAILED and task.status is TaskStatus.FAILED
        assert steps == (3 if ended else 2) and not cli.runs
        assert kinds.count("custom.external_agent.tool_result") == 1
        assert list((crashed.root / "keep").iterdir()) == []

    asyncio.run(scenario())


def test_a_process_that_dies_after_usage_was_refused_leaves_it_to_the_next(
    crashed: _Crashed,
) -> None:
    """A refusal isn't stored as such: the next process reads the log and tries again."""

    async def scenario() -> None:
        await crashed.crash()
        call = refused = left = 0
        while True:
            call += 1
            crashed.again(ended=False)
            disturbed = crashed.disturbance
            disturbed.spoils = "usage", ValueError
            disturbed.first, disturbed.fails = call, "before it"
            first = crashed.rejoin()
            while not (disturbed.died or crashed.returned):
                await asyncio.sleep(0)
            await _turns(20)
            if crashed.returned:
                await asyncio.wait({first})
                break
            crashed.dies()
            crashed.again()
            session, _, kinds, _ = await crashed.left()
            refused += "custom.external_agent.not_stored" in kinds
            if session.status is SessionStatus.RUNNING:
                left += 1
                with suppress(ExternalAgentError):
                    await crashed.rejoin()
            # This store takes the usage, so it is all counted after all.
            await crashed.check(first, faulty=True)
            disturbed.over.set()
            await asyncio.gather(first, return_exceptions=True)
        assert call > 20 and refused and left

    asyncio.run(scenario())


def test_a_loop_that_closes_while_nobody_can_say_what_is_stored(crashed: _Crashed) -> None:
    """The write of a record is cancelled, and then the store can't tell whether it has it."""

    asked = 0

    async def closed_at(turn: int) -> bool:
        nonlocal asked
        store = crashed.again(ended=False).session_store
        exists, away = store.event_exists, True

        async def event_exists(query: Any) -> bool:
            nonlocal asked
            if away and query.event_id is not None:
                asked += 1
                raise OSError("The store is away.")
            return await exists(query)

        store.event_exists = event_exists
        run = crashed.rejoin()
        await _turns(turn)
        if crashed.returned:
            await asyncio.wait({run})
            return False
        cli = crashed.adapter.cli
        _close_loop()
        await asyncio.wait({run})
        session, _, _, steps = await crashed.left()
        away = False
        if session.status is SessionStatus.RUNNING:
            # The rejoin hadn't begun, or it is usage that nobody could store or ask for.
            began = "custom.external_agent.rejoined" in (await crashed.left())[2]
            assert not began or steps <= min(cli.logged, 3), turn
            crashed.hours += 1
            with suppress(ExternalAgentError):
                await crashed.rejoin()
        session, _, _, steps = await crashed.left()
        assert session.status is not SessionStatus.RUNNING, turn
        assert steps == min(cli.logged, 3), turn
        assert await _spent(store, crashed.app.budget_store, crashed.session_id)
        return True

    async def scenario() -> None:
        await crashed.crash()
        turn = 1
        while await closed_at(turn):
            turn += 1
        assert turn > 100 and asked

    asyncio.run(scenario())


_KINDS = ["text", "tool_call", "tool_result", "raw", "result", "usage"]


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
@pytest.mark.parametrize("kind", _KINDS)
def test_a_record_the_store_refuses_never_keeps_the_session_running(
    crashed: _Crashed, kind: str, ended: bool
) -> None:
    async def scenario() -> None:
        await crashed.crash()
        crashed.again(ended=ended)
        crashed.disturbance.spoils = kind, ValueError
        with pytest.raises(ExternalAgentError) as failed:
            await crashed.rejoin()
        assert crashed.disturbance.hit
        assert failed.value.codes == {"observation": kind, "reason": "refused_by_store"}
        session, task, kinds, steps = await crashed.left()
        assert session.status is SessionStatus.FAILED and task.status is TaskStatus.FAILED
        assert "custom.external_agent.not_stored" in kinds
        assert not crashed.adapter.cli.runs and list((crashed.root / "keep").iterdir()) == []
        assert kinds.count(str(EventType.BUDGET_LIMIT_REACHED)) == (0 if kind == "usage" else 2)
        # The refused usage is unknown, and is said to be.
        events = await crashed.app.session_store.load_events(crashed.session_id)
        unknown = [event for event in events if "usage_outcome" in event.payload]
        assert steps == 1 and unknown if kind == "usage" else steps >= 2

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", _KINDS)
def test_a_record_that_is_stored_does_not_count_as_refused(crashed: _Crashed, kind: str) -> None:
    """What comes after the store, such as a sink's claim, may refuse it."""

    async def scenario() -> None:
        await crashed.crash()
        crashed.again(ended=False)
        crashed.disturbance.spoils, crashed.disturbance.spoils_late = (kind, ValueError), True
        run = crashed.rejoin()
        assert (await run).output == "answer" and crashed.disturbance.hit
        crashed.disturbance.spoils = None
        await crashed.check(run)

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", _KINDS)
def test_a_stopped_rejoin_ends_without_a_record_its_store_keeps_failing_on(
    crashed: _Crashed, kind: str
) -> None:
    """Only usage is waited for: the next process still finds it in the log."""

    async def stopped_at(turn: int) -> bool:
        crashed.again(ended=False)
        cli = crashed.adapter.cli
        run = crashed.rejoin()
        await _turns(turn)
        if crashed.returned:
            await asyncio.wait({run})
            return False
        crashed.disturbance.spoils = kind, OSError
        cli.logged = len(cli.says)
        run.cancel()
        await asyncio.wait({run})
        crashed.disturbance.spoils = None
        session, _, kinds, steps = await crashed.left()
        if session.run_epoch == crashed.first_epoch:
            return True  # It was stopped before it had the run.
        assert not cli.runs
        if session.status is SessionStatus.RUNNING:
            assert kind == "usage" and steps < 3
            assert (await crashed.rejoin()).output == "answer"
            *_, steps = await crashed.left()
        else:
            stored = f"custom.external_agent.{kind}" in kinds
            missing = "custom.external_agent.not_stored" in kinds
            assert kind == "usage" or stored or missing
        assert steps == 3 and list((crashed.root / "keep").iterdir()) == []
        return True

    async def scenario() -> None:
        await crashed.crash()
        turn = 1
        while await stopped_at(turn):
            turn += 7
        assert turn > 100

    asyncio.run(scenario())


@pytest.mark.parametrize("answered", [True, False])
def test_an_answer_given_before_the_deadline_counts_after_it(
    crashed: _Crashed, monkeypatch: pytest.MonkeyPatch, answered: bool
) -> None:
    """As in a run that was never lost, which reads the answer and not why the CLI ended."""

    async def scenario() -> None:
        await crashed.crash()
        advance = _hold_handler_clock(monkeypatch)
        crashed.again(ended=answered)
        cli = crashed.adapter.cli
        cli.runs, cli.end = False, CliEnd.DEADLINE
        advance(2 * _RUN_S)
        run = crashed.rejoin()
        if answered:
            assert (await run).output == "answer"
        else:
            with pytest.raises(ExecutionDeadlineExceeded):
                await run
        await crashed.check(run)

    asyncio.run(scenario())


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
@pytest.mark.parametrize("dies", ["before it", "after it"])
def test_a_second_rejoin_goes_on_where_the_first_one_died(
    crashed: _Crashed, dies: str, ended: bool
) -> None:
    """The process of the first is gone at any store call, so also at each step it stores."""

    async def scenario() -> None:
        await crashed.crash()
        call = paid = 0
        while True:
            call += 1
            crashed.again(ended=ended)
            disturbed = crashed.disturbance
            disturbed.first, disturbed.fails = call, dies
            first = crashed.rejoin()
            while not (crashed.disturbance.hit or crashed.returned):
                await asyncio.sleep(0)
            await _turns(20)
            if crashed.returned:
                await first
                break
            crashed.dies()
            crashed.again()
            session, _task, _kinds, steps = await crashed.left()
            paid = max(paid, steps)
            if session.status is SessionStatus.RUNNING:
                await crashed.rejoin()
            await crashed.check(first, faulty=True)
            disturbed.over.set()
            await asyncio.wait({first})
        assert call > 30 and paid == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("fails", ["once", "from then on"])
def test_a_rejoin_cancelled_at_any_turn_after_its_store_failed(
    crashed: _Crashed, fails: str
) -> None:
    """Up to the first word to the CLI, where a failure alone would leave the run as it is."""

    async def cancelled_at(call: int, turn: int) -> bool:
        crashed.again(ended=False)
        crashed.disturbance.first, crashed.disturbance.fails = call, fails
        run = crashed.rejoin()
        while not (crashed.disturbance.hit or crashed.returned):
            await asyncio.sleep(0)
        await _turns(turn)
        if crashed.returned:
            await asyncio.wait({run})
            return False
        run.cancel()
        await asyncio.wait({run})
        assert run.cancelled() and crashed.cancellations == 1
        await crashed.check(run, faulty=True)
        return True

    async def scenario() -> None:
        await crashed.crash()
        call = turns = 0
        while True:
            call += 1
            turn = 0
            while await cancelled_at(call, turn):
                turn += 1
            turns += turn
            assert crashed.disturbance.hit
            if list((crashed.root / "keep").rglob("joined-*")) or not crashed.adapter.cli.runs:
                break
        assert call > 5 and turns > 50
        # A rejoin that failed by itself has left the run alone. Its caller hears of that four
        # turns later, and a cancel in between finds nothing to stop.
        assert crashed.left_running <= 4 * call

    asyncio.run(scenario())


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
def test_a_loop_that_closes_at_any_turn_while_a_stopped_rejoin_ends(
    crashed: _Crashed, ended: bool
) -> None:
    """What stops the CLI, settles the run and deletes its files is cancelled itself."""

    async def closed_at(turn: int) -> bool:
        crashed.again(ended=ended)
        run = crashed.rejoin()
        while not list((crashed.root / "keep").rglob("joined-*")):
            await asyncio.sleep(0)
        run.cancel()
        await _turns(turn)
        if crashed.returned:
            await asyncio.wait({run})
            return False
        _close_loop()
        await asyncio.wait({run})
        assert run.cancelled() and crashed.cancellations == 1
        await crashed.check(run, faulty=True)
        return True

    async def scenario() -> None:
        await crashed.crash()
        turn = 1
        while await closed_at(turn):
            turn += 1
        assert turn > 30 and crashed.left_running == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("ended", [False, True], ids=["live", "ended"])
@pytest.mark.parametrize("order", ["limit", "limit, deadline", "deadline, limit"])
def test_a_worker_whose_time_limit_comes_while_its_handler_rejoins(
    crashed: _Crashed, monkeypatch: pytest.MonkeyPatch, order: str, ended: bool
) -> None:
    """The one cancellation a worker sends its handler is heard, and heard once."""

    limit_s = _RUN_S * (2 if order.startswith("deadline") else 0.5)

    async def limited_at(turn: int) -> bool:
        with monkeypatch.context() as patch:
            loop, moved = asyncio.get_running_loop(), 0.0
            start, wall = loop.time(), datetime.now(UTC)
            patch.setattr(loop, "time", lambda: start + moved)
            patch.setattr("cayu.deadlines.time", SimpleNamespace(monotonic=loop.time))
            patch.setattr(
                "cayu.deadlines.datetime",
                SimpleNamespace(now=lambda tz: wall + timedelta(seconds=moved)),
            )
            app, jobs = crashed.again(ended=ended), InMemoryTaskStore()
            crashed.returned, entered = False, asyncio.Event()

            async def handler(*_: Any) -> None:
                entered.set()
                crashed.cancellations = 0
                try:
                    try:
                        await rejoin_external_agent_run(
                            app, crashed.session_id, crashed.adapter, keep_in=crashed.root / "keep"
                        )
                    except Exception:
                        pass  # It goes on after a run that failed.
                    finally:
                        crashed.returned = True
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    crashed.cancellations += 1
                    for _ in range(3):
                        try:
                            await asyncio.sleep(0)
                        except asyncio.CancelledError:
                            crashed.cancellations += 1
                    raise

            await jobs.create_task(TaskCreate(type="job"))
            worker = asyncio.create_task(
                run_task_worker(
                    app,
                    jobs,
                    handler,
                    worker_id="w",
                    max_tasks=1,
                    execution_timeout_s=limit_s,
                    execution_grace_s=0,
                )
            )
            await entered.wait()
            await _turns(turn)
            walked = not crashed.returned
            for moment in order.split(", "):
                moved = 1 + (limit_s if moment == "limit" else _RUN_S)
                loop.call_soon(lambda: None)
                await _turns(2)
            for _ in range(20_000):
                if worker.done():
                    break
                moved += 0.001  # What ends has timers of its own, and the worker waits a second.
                await asyncio.sleep(0)
            assert worker.done(), f"The handler never heard of its limit ({turn})."
            worker.result()
            assert crashed.cancellations == 1, turn
            [job] = await jobs.list_tasks(TaskQuery())
            assert job.status is TaskStatus.FAILED and job.error is not None
            assert job.error["scope"] == "task_handler"
        await crashed.check(worker)
        return walked

    async def scenario() -> None:
        await crashed.crash()
        turn = 1
        while await limited_at(turn):
            turn += 3  # Each one is a whole rejoin.
        assert turn > 100 and crashed.left_running == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("budget_store", ["the session's", "its own", "a new one"])
@pytest.mark.parametrize(
    ("steps", "then", "exceeded"),
    [
        (2.5, 2.5, True),  # What the dead process stored counts,
        (3.5, 3.5, False),  # and once: the run has three steps.
        (3.5, 2.5, True),
        (2.5, None, False),
    ],
)
def test_a_rejoined_run_is_checked_at_the_spending_ceiling_set_now(
    crashed: _Crashed,
    monkeypatch: pytest.MonkeyPatch,
    budget_store: str,
    steps: float,
    then: float | None,
    exceeded: bool,
) -> None:
    """A ceiling worth so many of the CLI's steps is set, and changed before the third."""

    # The run has no limit of its own, and a model that the ceiling has a price for.
    monkeypatch.setattr(_Cli, "model", "claude-sonnet-4-6")
    monkeypatch.setitem(globals(), "_limits", tuple)

    async def scenario() -> None:
        await crashed.crash()
        left = crashed.again(ended=False)
        [stored] = [
            event
            for event in await left.session_store.load_events(crashed.session_id)
            if event.payload.get("usage", {}).get("output_tokens")
        ]
        step = estimate_session_cost(
            session_id=crashed.session_id, events=[stored], pricing=default_price_book()
        ).total_cost
        assert step

        def ceiling(worth: float | None) -> dict[str, float]:
            return {} if worth is None else {"budget.ceiling.app-month": float(step) * worth}

        cloud = Cloud(values=ceiling(steps))

        class Change(EventSink):
            async def emit(self, event: Event) -> None:
                if event.payload.get("text") == "three":
                    cloud.values = ceiling(then)
                    cloud.revision += 1
                    await crashed.app.managed_settings_controller.poll_once()

        crashed.app = CayuApp(
            session_store=left.session_store,
            task_store=left.task_store,
            budget_store={
                "the session's": SessionBudgetStore(left.session_store),
                "its own": left.budget_store,
                "a new one": InMemoryBudgetStore(),
            }[budget_store],
            managed_settings=ManagedSettings(Channel(cloud)),
            event_sinks=[Change()],
            enable_logging=False,
        )
        if exceeded:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await crashed.rejoin()
        else:
            await crashed.rejoin()
        session, _, _, paid = await crashed.left()
        assert session.status is (SessionStatus.FAILED if exceeded else SessionStatus.COMPLETED)
        assert paid == 3

    asyncio.run(scenario())
