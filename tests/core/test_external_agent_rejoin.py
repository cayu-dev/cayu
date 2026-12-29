"""A CLI that outlives its controller, and the process that goes on with its run."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("claude_agent_sdk")
if os.name != "posix":
    pytest.skip("keep_in is POSIX only", allow_module_level=True)

from tests.core import external_agent_rejoin_support as support

from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.events import EventType
from cayu.external_agents import (
    CodexAgentAdapter,
    ExternalAgentBudgetExceeded,
    ExternalAgentError,
    local_agent_launch,
    recover_external_agent_run,
    rejoin_external_agent_run,
    run_external_agent,
)
from cayu.external_agents._kept import Keep, stop_kept_run
from cayu.external_agents.recording import ExternalAgentRecorder
from cayu.sessions import InterruptSessionRequest
from cayu.sessions.records import SessionStatus
from cayu.tasks import TaskQuery, TaskStatus

_REPOSITORY = Path(__file__).parents[2]


def _eventually(check: Callable[[], Any]) -> Any:
    # A generous wait for a loaded machine; it only runs out when the test fails.
    limit = time.monotonic() + 90
    while not (found := check()):
        assert time.monotonic() < limit, "It didn't happen."
        time.sleep(0.05)
    return found


class _Kept:
    def __init__(self, root: Path) -> None:
        self.root = root
        support.prepare(root)

    def controller(
        self,
        dies_at: str,
        count: int = 1,
        *,
        launcher: str = "local",
        seconds: float = 300.0,
        cap: str = "",
        lease: int = 0,
        scheduled: bool = False,
        stops: str = "",
    ) -> subprocess.Popen[bytes]:
        module = "tests.core.external_agent_rejoin_support"
        arguments = [str(self.root), launcher, dies_at, str(count), str(seconds), cap, str(lease)]
        arguments += [str(scheduled), stops]
        return subprocess.Popen(
            [sys.executable, "-m", module, *arguments], cwd=_REPOSITORY, stdin=subprocess.DEVNULL
        )

    def crash(self, dies_at: str, count: int = 1, **options: Any) -> str:
        """Run until the controller kills itself, or until it's killed while it waits."""

        controller = self.controller(dies_at, count, **options)
        if dies_at == "waiting":
            _eventually((self.root / "waiting").exists)
            controller.kill()
        assert controller.wait(120) == -signal.SIGKILL
        return self.session_id()

    def session_id(self) -> str:
        found = [path.name for path in self.directories() if not path.name.startswith("state-")]
        assert len(found) == 1
        return found[0]

    def directories(self) -> list[Path]:
        return sorted((self.root / "keep").iterdir())

    def lines(self, name: str) -> list[str]:
        file = self.root / "work" / name
        return file.read_text().split() if file.exists() else []

    def steps_in_log(self, session_id: str) -> int:
        file = self.root / "keep" / session_id / "log"
        log = file.read_bytes() if file.exists() else b""
        return sum(b'"uuid": "e%dmessage_delta"' % step in log for step in range(1, 9))

    def cli_runs(self) -> bool:
        try:
            os.kill(int(self.lines("started")[0]), 0)
        except ProcessLookupError:
            return False
        return True

    async def rejoin(self, session_id: str, *, app: Any = None, **options: Any) -> Any:
        asked: list[int] = []

        async def authorize(_name: str, arguments: dict[str, Any], _call: str) -> bool:
            asked.append(arguments["n"])
            return True

        settings = {
            "adapter": support.adapter(self.root, options.pop("launcher", "local")),
            "output_schema": support.SCHEMA,
            "authorize": authorize,
            "keep_in": self.root / "keep",
            **options,
        }
        result = await rejoin_external_agent_run(
            app or support.open_app(self.root), session_id, settings.pop("adapter"), **settings
        )
        return result, asked

    async def recover(self, session_id: str) -> Any:
        return await recover_external_agent_run(
            support.open_app(self.root),
            session_id,
            keep_in=self.root / "keep",
            evidence_id="the keeper's own receipt",
        )

    async def record(self, session_id: str) -> tuple[Any, Any, list[tuple[str, str]]]:
        """The session, its task, and what its events say, without what differs per run."""

        app = support.open_app(self.root)
        session = await app.session_store.load(session_id)
        assert session is not None and app.task_store is not None
        events = await app.session_store.load_events(session_id)
        (task,) = await app.task_store.list_tasks(TaskQuery(session_id=session_id))
        said = [
            (str(event.type), json.dumps(event.payload, sort_keys=True))
            for event in events
            if str(event.type).startswith("custom.external_agent.")
            and event.type != "custom.external_agent.rejoined"
        ]
        usage = [
            (str(event.type), json.dumps(event.payload.get("usage"), sort_keys=True))
            for event in events
            if event.type == EventType.MODEL_COMPLETED
        ]
        return session, task, sorted(said) + sorted(usage)


@pytest.fixture
def kept(tmp_path: Path) -> Iterator[_Kept]:
    # A socket's name is short, so the tests' own long paths don't matter.
    run = _Kept(tmp_path)
    yield run
    for started in run.lines("started"):
        if run.cli_runs():
            os.kill(int(started), signal.SIGKILL)


@pytest.fixture(scope="module")
def undisturbed(tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, str]]:
    run = _Kept(tmp_path_factory.mktemp("undisturbed"))
    app = support.open_app(run.root)

    async def scenario() -> Any:
        async def authorize(*_: Any) -> bool:
            return True

        result = await run_external_agent(
            app,
            support.request(),
            support.adapter(run.root),
            prompt="go",
            output_schema=support.SCHEMA,
            authorize=authorize,
        )
        assert result.output == "answer"
        return await run.record(result.session_id)

    session, task, record = asyncio.run(scenario())
    assert session.status is SessionStatus.COMPLETED and task.status is TaskStatus.COMPLETED
    # What a finished run leaves in keep_in: nothing.
    assert run.directories() == []
    assert len(record) > 6
    return record


# Every write between the CLI's prompt and its last event, and each decision.
_CRASHES = [
    *(("emit_event", count) for count in range(3, 13)),
    ("append_transcript_messages", 1),
    ("transition_status", 2),
    ("authorize", 1),
    ("authorize", 2),
    ("waiting", 1),
    ("waiting", 2),
]


@pytest.mark.parametrize(("dies_at", "count"), _CRASHES)
def test_a_controller_killed_after_any_write_leaves_a_run_that_ends_the_same(
    kept: _Kept, undisturbed: list[tuple[str, str]], dies_at: str, count: int
) -> None:
    session_id = kept.crash(dies_at, count)

    async def scenario() -> None:
        try:
            result, asked = await kept.rejoin(session_id)
        except ValueError as error:
            # The controller died before the CLI had its prompt, or after the run's end.
            ended = SessionStatus.COMPLETED, TaskStatus.COMPLETED
            if "session is completed" not in str(error):
                assert "never given its prompt" in str(error)
                assert kept.lines("prompts") == []
                ended = SessionStatus.INTERRUPTED, TaskStatus.CANCELLED
            await kept.recover(session_id)
            session, task, _ = await kept.record(session_id)
            assert (session.status, task.status) == ended
            events = await support.open_app(kept.root).session_store.load_events(session_id)
            assert [event.type for event in events].count(f"session.{ended[0]}") == 1
            assert not kept.lines("started") or not kept.cli_runs()
            assert kept.directories() == []
            return
        assert result.output == "answer"
        session, task, record = await kept.record(session_id)
        assert session.status is SessionStatus.COMPLETED
        assert task.status is TaskStatus.COMPLETED
        assert record == undisturbed
        transcript = await support.open_app(kept.root).session_store.load_transcript(session_id)
        assert [message.role for message in transcript] == ["assistant"]
        if dies_at in ("authorize", "waiting"):
            # Nobody had answered it, so it's asked again.
            assert asked == list(range(count, 3))
        # The CLI ran once, was told to go once, and got each answer once.
        assert len(kept.lines("started")) == 1
        assert kept.lines("prompts") == ["go"]
        assert kept.lines("answers") == ["ask1", "ask2"]
        assert kept.directories() == []

    asyncio.run(scenario())


def _landlock() -> bool:
    if os.environ.get("CAYU_REQUIRE_LANDLOCK") == "1":
        return True  # Where it has to work, a kernel without it fails the test.
    return sys.platform == "linux" and ctypes.CDLL(None).syscall(444, 0, 0, 1) >= 6


@pytest.mark.skipif(not _landlock(), reason="needs Linux with Landlock ABI 6")
def test_a_run_of_the_linux_launcher_is_rejoined(
    kept: _Kept, undisturbed: list[tuple[str, str]]
) -> None:
    session_id = kept.crash("waiting", 2, launcher="linux")

    async def scenario() -> None:
        result, asked = await kept.rejoin(session_id, launcher="linux")
        assert (result.output, asked) == ("answer", [2])
        assert (await kept.record(session_id))[2] == undisturbed
        assert kept.directories() == []

    asyncio.run(scenario())


def test_only_one_of_two_processes_takes_a_run_over(kept: _Kept) -> None:
    session_id = kept.crash("waiting", 1)

    async def scenario() -> None:
        results = await asyncio.gather(
            *(kept.rejoin(session_id) for _ in range(2)), return_exceptions=True
        )
        refused = [result for result in results if isinstance(result, ValueError)]
        assert len(refused) == 1, results
        assert kept.lines("answers") == ["ask1", "ask2"]
        assert (await kept.record(session_id))[0].status is SessionStatus.COMPLETED

    asyncio.run(scenario())


def test_a_run_whose_controller_lives_is_not_taken_over(kept: _Kept) -> None:
    controller = kept.controller("waiting", 1)
    try:
        _eventually((kept.root / "waiting").exists)
        session_id = kept.session_id()
        # Also one that hangs: only its end gives the run away.
        controller.send_signal(signal.SIGSTOP)
        named = rf"Another process still has this run \(process {controller.pid}\)"
        with pytest.raises(ValueError, match=named):
            asyncio.run(kept.rejoin(session_id))
        with pytest.raises(ValueError, match=named):
            asyncio.run(kept.recover(session_id))
        assert kept.cli_runs() and kept.lines("answers") == []
    finally:
        controller.kill()
        controller.wait()
    result, _ = asyncio.run(kept.rejoin(session_id))
    assert result.output == "answer"


def test_what_does_not_match_is_refused_and_changes_nothing(kept: _Kept, tmp_path: Path) -> None:
    (tmp_path / "token").write_text("the-first-token")
    session_id = kept.crash("waiting", 1)
    file = tmp_path / "keep" / session_id / "run.json"
    stored = json.loads(file.read_text())
    codex = CodexAgentAdapter(model=None, launch=lambda _: local_agent_launch(cli="x", cwd="."))
    app = support.open_app(kept.root)

    async def refused(match: str, **options: Any) -> None:
        with pytest.raises(ValueError, match=match):
            await kept.rejoin(session_id, app=app, **options)

    async def scenario() -> None:
        await refused("of codex can't be rejoined", adapter=codex)
        await refused("something else for: output_schema", output_schema={"type": "object"})
        for change in ({"model": "other"}, {"raw_events": True}, {"fail_on_nonzero_exit": True}):
            (name,) = change
            adapter = support.adapter(kept.root, **change)
            await refused(f"something else for: {name}\\.", adapter=adapter)
        for keep in ({}, {"keep_in": tmp_path / "other"}):
            adapter = support.adapter(
                kept.root,
                launch=lambda _, keep=keep: local_agent_launch(
                    cli=str(tmp_path / "cli"), cwd=tmp_path / "work", **keep
                ),
            )
            await refused("launcher doesn't have the keep_in", adapter=adapter)
        (tmp_path / "token").write_text("the-second-token")
        await refused("something else for: secrets")
        (tmp_path / "token").write_text("the-first-token")
        assert b"-token" not in file.read_bytes()
        await refused("holds no run of this session", keep_in=tmp_path)
        for change, match in (
            ({"host": "another"}, "another host"),
            ({"instance_id": "another"}, "another session of this name"),
        ):
            file.write_text(json.dumps({**stored, **change}))
            await refused(match)
        file.write_text(json.dumps(stored))
        file.parent.chmod(0o755)
        await refused("must belong to this user")
        file.parent.chmod(0o700)
        session = await app.session_store.load(session_id)
        assert session is not None and session.status is SessionStatus.RUNNING
        result, _ = await kept.rejoin(session_id, app=app)
        assert result.output == "answer"
        # None of the refused ones started a CLI, or spoke to the one that runs.
        assert len(kept.lines("started")) == 1
        assert kept.lines("prompts") == ["go"]

    asyncio.run(scenario())


def test_a_budget_is_checked_when_its_controller_died_before_it_could(kept: _Kept) -> None:
    session_id = kept.crash("model.completed", 3, cap="2.5")

    async def scenario() -> None:
        with pytest.raises(ExternalAgentBudgetExceeded):
            await kept.rejoin(session_id)
        session, task, _ = await kept.record(session_id)
        assert session.status is SessionStatus.FAILED and task.status is TaskStatus.FAILED

    asyncio.run(scenario())


def test_all_that_an_ended_cli_used_is_recorded_before_its_budget_is_judged(kept: _Kept) -> None:
    (kept.root / "work" / "asks-nothing").touch()
    session_id = kept.crash("model.completed", 1, cap="1.5")
    _eventually(lambda: not kept.cli_runs())

    async def scenario() -> None:
        with pytest.raises(ExternalAgentBudgetExceeded):
            await kept.rejoin(session_id)
        _, _, record = await kept.record(session_id)
        used = [json.loads(said) for kind, said in record if kind == str(EventType.MODEL_COMPLETED)]
        # The CLI's closing report adds the cost, and no tokens to those of its three steps.
        assert [step["output_tokens"] for step in used] == [2, 2, 2, 0]
        # What it said on the way is kept too: the log goes with the run.
        said = [json.loads(said) for kind, said in record if kind == "custom.external_agent.text"]
        assert {text["text"] for text in said} == {"one", "two", "three"}
        # All of it is known, so nothing is said to be unknown.
        assert {} not in used

    asyncio.run(scenario())


# How a run whose CLI has ended already can end, and what is stored of it.
_ENDS = {
    "the CLI's error": (ExternalAgentError, "failed", "ExternalAgentError"),
    "no result": (ExternalAgentError, "failed", "ProcessError"),
    "the deadline": (ExecutionDeadlineExceeded, "failed", "ExecutionDeadlineExceeded"),
    "a cancel": (asyncio.CancelledError, "interrupted", "CancelledError"),
    "an operator": (ExternalAgentError, "interrupted", "CancelledError"),
}


@pytest.mark.parametrize("way", _ENDS)
def test_a_limit_crossed_while_nobody_was_connected_is_reported_however_the_run_ends(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    raised, status, error = _ENDS[way]
    ends = {"the CLI's error": "in an error", "no result": "without a result"}.get(way, "")
    (kept.root / "work" / "ends").write_text(ends)
    if way == "the deadline":
        # It waits for a second answer until the keeper stops it.
        session_id = kept.crash("waiting", 2, seconds=15, cap="1.5 notify=1.75")
    else:
        (kept.root / "work" / "asks-nothing").touch()
        session_id = kept.crash("model.completed", 1, cap="1.5 notify=1.75")
    _eventually(lambda: not kept.cli_runs())
    app = support.open_app(kept.root)

    async def scenario() -> None:
        all_read = _hold_at_the_end(monkeypatch) if way in ("a cancel", "an operator") else None
        running = asyncio.create_task(kept.rejoin(session_id, app=app))
        if all_read is not None:
            await asyncio.wait_for(all_read.wait(), 60)
            if way == "a cancel":
                running.cancel()
            else:
                async for _ in app.interrupt_session(
                    InterruptSessionRequest(session_id=session_id)
                ):
                    pass
        with pytest.raises(raised) as failure:
            await running
        # The limit that ends a run doesn't replace why this one ended, nor hide the other.
        assert not isinstance(failure.value, ExternalAgentBudgetExceeded)
        events = await app.session_store.load_events(session_id)
        kinds = [str(event.type) for event in events]
        assert kinds.count("budget.limit_reached") == 1
        assert kinds.index("budget.limit_reached") < kinds.index(f"session.{status}")
        assert events[kinds.index(f"session.{status}")].payload["error"] == error
        used = [e.payload["usage"].get("output_tokens") for e in events if "usage" in e.payload]
        assert used.count(2) == (2 if way == "the deadline" else 3)
        assert kept.directories() == []

    asyncio.run(scenario())


def _hold_at_the_end(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Stop a rejoined run once it has read the whole log, before the budget is judged."""

    reached = asyncio.Event()

    async def hold(_recorder: ExternalAgentRecorder) -> None:
        reached.set()
        await asyncio.sleep(600)

    monkeypatch.setattr(ExternalAgentRecorder, "finish_text", hold)
    return reached


def test_a_run_that_was_taken_away_while_its_log_was_read_keeps_the_log(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    (kept.root / "work" / "asks-nothing").touch()
    session_id = kept.crash("model.completed", 1, cap="notify=1.5")
    _eventually(lambda: not kept.cli_runs())

    async def scenario() -> None:
        with monkeypatch.context() as patched:
            all_read = _hold_at_the_end(patched)
            running = asyncio.create_task(kept.rejoin(session_id))
            await asyncio.wait_for(all_read.wait(), 60)
            # Something that ignores the claim acts on the session.
            with sqlite3.connect(kept.root / "sessions.db") as database:
                database.execute("UPDATE cayu_sessions SET run_epoch = run_epoch + 1")
            with pytest.raises((asyncio.CancelledError, ExternalAgentError)):
                await running
        store = support.open_app(kept.root).session_store
        events = await store.load_events(session_id)
        assert "budget.limit_reached" not in [event.type for event in events]
        # The next one reads the log again, stores nothing twice and reports the limit.
        result, _ = await kept.rejoin(session_id)
        assert result.output == "answer"
        events = await store.load_events(session_id)
        assert [event.type for event in events].count("budget.limit_reached") == 1
        used = [e.payload["usage"].get("output_tokens") for e in events if "usage" in e.payload]
        assert used.count(2) == 3

    asyncio.run(scenario())


def test_a_check_that_could_not_be_stored_is_made_by_the_next_process(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    (kept.root / "work" / "asks-nothing").touch()
    (kept.root / "work" / "ends").write_text("in an error")
    session_id = kept.crash("model.completed", 1, cap="notify=1.5")
    _eventually(lambda: not kept.cli_runs())

    async def scenario() -> None:
        app = support.open_app(kept.root)
        emit = app.emit_event

        async def refuses(event: Any) -> Any:
            if str(event.type).startswith("budget."):
                raise OSError("The store is away.")
            return await emit(event)

        monkeypatch.setattr(app, "emit_event", refuses)
        with pytest.raises(ExternalAgentError, match="cleanup failed"):
            await kept.rejoin(session_id, app=app)
        assert (await kept.record(session_id))[0].status is SessionStatus.RUNNING
        with pytest.raises(ExternalAgentError, match="returned an error result"):
            await kept.rejoin(session_id)
        events = await app.session_store.load_events(session_id)
        assert [event.type for event in events].count("budget.limit_reached") == 1
        assert kept.directories() == []

    asyncio.run(scenario())


def test_a_waiting_request_is_not_answered_once_paid_usage_was_refused(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The budget can't know what the refused step cost, so no other try may find it low."""

    session_id = kept.crash("before model.completed", 1)
    log = kept.root / "keep" / session_id / "log"
    # One request more than answers: the CLI waits.
    _eventually(
        lambda: (
            log.read_bytes().count(b'"control_request", "request_id": "ask')
            > len(kept.lines("answers"))
        )
    )
    answers = kept.lines("answers")

    async def scenario() -> None:
        app = support.open_app(kept.root)
        emit, asked = app.emit_event, []

        async def refuses(event: Any) -> Any:
            if event.payload.get("usage", {}).get("output_tokens"):
                raise ValueError("Not this one.")
            return await emit(event)

        async def authorize(*_: Any) -> bool:
            asked.append("a tool")
            return True

        monkeypatch.setattr(app, "emit_event", refuses)
        with pytest.raises(ExternalAgentError, match="usage can't be stored") as failed:
            await kept.rejoin(session_id, app=app, authorize=authorize)
        assert failed.value.codes == {"observation": "usage", "reason": "refused_by_store"}
        assert asked == [] and kept.lines("answers") == answers
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) == (SessionStatus.FAILED, TaskStatus.FAILED)
        events = await app.session_store.load_events(session_id)
        assert [e for e in events if "usage_outcome" in e.payload]
        assert not kept.cli_runs() and kept.directories() == []

    asyncio.run(scenario())


async def _paid_steps(app: Any, session_id: str) -> int:
    events = await app.session_store.load_events(session_id)
    return sum(bool(event.payload.get("usage", {}).get("output_tokens")) for event in events)


@pytest.mark.parametrize("why", ["the store is away", "the budget is used up"])
def test_a_request_that_waited_for_the_check_that_ends_the_run_gets_no_answer(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """An error is an answer too: the CLI goes on with it, and pays for its next step."""

    (kept.root / "work" / "asks-often").touch()
    away = why == "the store is away"
    cap = "" if away else "2.5"
    session_id = kept.crash("waiting", 1, cap=cap)

    async def scenario() -> None:
        app = support.open_app(kept.root)
        emit, asked = app.emit_event, []
        check, writes, waits = ExternalAgentRecorder.check_budget, asyncio.Event(), asyncio.Event()
        run: list[Any] = []  # The run checks by itself before it lets anything ask.
        requests, steps = 0, await _paid_steps(app, session_id)

        async def authorize(_name: str, arguments: dict[str, Any], _call: str) -> bool:
            asked.append(arguments["n"])
            return True

        async def checks(recorder: ExternalAgentRecorder) -> None:
            nonlocal requests
            run.append(asyncio.current_task())
            requests += run[-1] is not run[0]
            if run[-1] is not run[0] and requests == 3:
                await writes.wait()
                assert recorder.usage_lock.locked()
                waits.set()
            await check(recorder)

        async def last_step(event: Any) -> Any:
            nonlocal steps
            paid = event.type == EventType.MODEL_COMPLETED and "usage_outcome" not in event.payload
            steps += paid
            if not paid or steps < 3:
                return await emit(event)
            writes.set()
            # The CLI's next request is there, and waits for this write.
            await waits.wait()
            if away:
                raise OSError("The store is away.")
            return await emit(event)

        monkeypatch.setattr(ExternalAgentRecorder, "check_budget", checks)
        monkeypatch.setattr(app, "emit_event", last_step)
        # Well before the run's own deadline: nothing waits for the answer.
        ends_as = "cleanup failed" if away else "budget cannot admit"
        with pytest.raises(ExternalAgentError, match=ends_as):
            await asyncio.wait_for(kept.rejoin(session_id, app=app, authorize=authorize), 120)
        assert waits.is_set()
        assert asked == [1, 2]
        assert kept.lines("answers") == ["ask1", "ask2"]
        assert not kept.cli_runs() and kept.steps_in_log(session_id) == (3 if away else 0)
        monkeypatch.undo()
        if away:
            with pytest.raises(ExternalAgentError):
                await kept.rejoin(session_id, app=app)
        assert await _paid_steps(app, session_id) == 3
        assert (await kept.record(session_id))[0].status is SessionStatus.FAILED
        assert kept.directories() == []
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("comes_back", ["the next process", "the same process"])
def test_usage_that_could_not_be_stored_is_counted_by_whoever_comes_back(
    kept: _Kept,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    comes_back: str,
) -> None:
    (kept.root / "work" / "asks-often").touch()
    session_id = kept.crash("model.completed", 1)
    failures: list[str] = []

    async def outage() -> tuple[int, int]:
        app = support.open_app(kept.root)
        emit, away = app.emit_event, False
        asked = [int(name.removeprefix("ask")) for name in kept.lines("answers")]

        async def authorize(_name: str, arguments: dict[str, Any], _call: str) -> bool:
            nonlocal away  # From here on the CLI is live, and its next step is paid for.
            away = True
            assert not failures, "Nothing is admitted once usage couldn't be stored."
            asked.append(arguments["n"])
            return True

        async def refuses(event: Any) -> Any:
            if away and event.type == EventType.MODEL_COMPLETED:
                failures.append(event.id)
                raise OSError("The store is away.")
            return await emit(event)

        monkeypatch.setattr(app, "emit_event", refuses)
        with pytest.raises(ExternalAgentError, match="cleanup failed"):
            await kept.rejoin(session_id, app=app, authorize=authorize)
        assert "nothing tries again by itself" in caplog.text and session_id in caplog.text
        # The sweeps know nothing of the log, so they must not end the session.
        assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        [refused] = await app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert refused.message is not None and "External sessions require" in refused.message
        assert (await kept.record(session_id))[0].status is SessionStatus.RUNNING
        assert kept.session_id() == session_id
        # The CLI asks beside its output, so more than one request can have been answered before
        # the write failed. Each buys one step, and nothing does after that.
        counted, taken = await _paid_steps(app, session_id), kept.steps_in_log(session_id)
        assert failures and counted < taken <= max(asked) + 1
        away = False
        if comes_back == "the same process":
            with suppress(ExternalAgentError):  # Unless the CLI got as far as its answer.
                await kept.rejoin(session_id, app=app)
        await app.aclose()
        return counted, taken

    async def after() -> None:
        session, task, _ = await kept.record(session_id)
        assert (session.status, task.status) in (
            (SessionStatus.FAILED, TaskStatus.FAILED),
            (SessionStatus.COMPLETED, TaskStatus.COMPLETED),
        )
        assert await _paid_steps(support.open_app(kept.root), session_id) == taken
        assert kept.directories() == []

    _, taken = asyncio.run(outage())
    if comes_back == "the next process":
        # It sweeps nothing and is told no session: it looks in the directory as it starts.
        module = "tests.core.external_agent_rejoin_support"
        command = [sys.executable, "-m", module, str(kept.root), "serve"]
        assert subprocess.run(command, cwd=_REPOSITORY, timeout=120).returncode == 0
    asyncio.run(after())


@pytest.mark.parametrize("cli_ended", [False, True])
@pytest.mark.parametrize("fault", ["store", "program", "sdk"])
def test_a_rejoin_that_never_reached_the_cli_costs_neither_it_nor_its_log(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch, fault: str, cli_ended: bool
) -> None:
    if cli_ended:
        (kept.root / "work" / "asks-nothing").touch()
        session_id = kept.crash("model.completed", 1)
        _eventually(lambda: not kept.cli_runs())
    else:
        session_id = kept.crash("waiting", 1)
    app = support.open_app(kept.root)

    async def away(_session_id: str) -> Any:
        raise OSError("The store is away.")

    async def scenario() -> None:
        with monkeypatch.context() as patched:
            if fault == "store":
                patched.setattr(app.session_store, "load_events", away)
            elif fault == "program":
                patched.setattr(Keep, "join", lambda *_: str(kept.root / "missing"))
            else:
                patched.setitem(sys.modules, "claude_agent_sdk", None)
            with pytest.raises(ValueError, match="CLI and log were left alone"):
                await kept.rejoin(session_id, app=app)
        assert cli_ended or kept.cli_runs()
        result, _ = await kept.rejoin(session_id, app=app)
        assert result.output == "answer"
        assert len(kept.lines("started")) == 1
        assert kept.directories() == []

    asyncio.run(scenario())


def test_a_rejoin_cancelled_before_it_reached_the_cli_ends_the_run(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = kept.crash("waiting", 1, cap="notify=0.5")
    app = support.open_app(kept.root)
    load_events = app.session_store.load_events
    reading = asyncio.Event()

    async def slow(*arguments: Any, **options: Any) -> Any:
        if not reading.is_set():
            reading.set()
            await asyncio.sleep(600)
        return await load_events(*arguments, **options)

    async def scenario() -> None:
        monkeypatch.setattr(app.session_store, "load_events", slow)
        running = asyncio.create_task(kept.rejoin(session_id, app=app))
        await reading.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        events = await load_events(session_id)
        assert "unknown_after_interruption" in [e.payload.get("usage_outcome") for e in events]
        assert not kept.cli_runs() and kept.directories() == []

    asyncio.run(scenario())


def test_a_launcher_whose_checkout_is_gone_once_it_closed_can_rejoin(kept: _Kept) -> None:
    session_id = kept.crash("waiting", 1)

    @asynccontextmanager
    async def launch(_context: object) -> AsyncIterator[Any]:
        with TemporaryDirectory(dir=kept.root) as checkout:
            async with local_agent_launch(
                cli=str(kept.root / "cli"), cwd=checkout, keep_in=kept.root / "keep"
            ) as prepared:
                yield prepared

    async def scenario() -> None:
        adapter = support.adapter(kept.root, launch=launch)
        result, _ = await kept.rejoin(session_id, adapter=adapter)
        assert result.output == "answer"

    asyncio.run(scenario())


def test_a_session_that_changed_under_the_claim_can_still_be_taken_over(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = kept.crash("waiting", 1)
    app = support.open_app(kept.root)
    fence = app.session_store.fence_stalled_run

    async def fenced_twice(*arguments: Any, **options: Any) -> Any:
        await fence(*arguments, **options)
        return await fence(*arguments, **options)

    async def scenario() -> None:
        with monkeypatch.context() as patched:
            patched.setattr(app.session_store, "fence_stalled_run", fenced_twice)
            with pytest.raises(ValueError, match="changed while it was taken over"):
                await kept.rejoin(session_id, app=app)
        assert kept.cli_runs() and kept.lines("answers") == []
        # It gave the claim back, and the run has no owner that would keep others out.
        result, _ = await kept.rejoin(session_id, app=app)
        assert result.output == "answer"

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_nothing_the_run_started_holds_its_claim(kept: _Kept) -> None:
    controller = kept.controller("waiting", 1)
    try:
        _eventually((kept.root / "waiting").exists)
        claim = str(kept.root / "keep" / kept.session_id() / "controller")
        cli = int(kept.lines("started")[0])
        guard = _parent(cli)

        def holds(pid: int) -> bool:
            files = Path(f"/proc/{pid}/fd").iterdir()
            return claim in [os.readlink(file) for file in files]

        assert holds(controller.pid)
        assert not any(holds(pid) for pid in (cli, guard, _parent(guard)))
    finally:
        controller.kill()
        controller.wait()


@pytest.mark.parametrize("by", ["a rejoin", "a recovery"])
def test_a_run_without_its_keeper_is_ended(kept: _Kept, by: str) -> None:
    session_id = kept.crash("waiting", 1)
    guard = _parent(int(kept.lines("started")[0]))
    os.kill(_parent(guard), signal.SIGKILL)
    _eventually(lambda: not kept.cli_runs())

    async def scenario() -> None:
        if by == "a recovery":
            assert (await kept.recover(session_id)).status is SessionStatus.INTERRUPTED
        else:
            with pytest.raises(ExternalAgentError, match="The CLI is gone"):
                await kept.rejoin(session_id)
            session, task, _ = await kept.record(session_id)
            assert (session.status, task.status) == (SessionStatus.FAILED, TaskStatus.FAILED)
            assert await _paid_steps(support.open_app(kept.root), session_id) == 1
        assert kept.directories() == []

    asyncio.run(scenario())


def _parent(pid: int) -> int:
    return int(subprocess.check_output(["ps", "-o", "ppid=", "-p", str(pid)]))


def test_recovery_stops_a_kept_cli_and_deletes_its_files(kept: _Kept) -> None:
    session_id = kept.crash("waiting", 1)
    assert kept.cli_runs()

    async def scenario() -> None:
        session = await kept.recover(session_id)
        assert session.status is SessionStatus.INTERRUPTED
        assert not kept.cli_runs()
        assert kept.directories() == []
        _, task, _ = await kept.record(session_id)
        assert task.status is TaskStatus.CANCELLED

    asyncio.run(scenario())


def test_an_application_can_recover_the_run_it_has_itself(
    kept: _Kept, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stop(*given: Any) -> None:
        await stop_kept_run(*given)
        await asyncio.sleep(1)  # Long enough for the run to see that its CLI has ended.

    monkeypatch.setattr("cayu.external_agents.recovery.stop_kept_run", stop)
    app = support.open_app(kept.root)
    waiting = asyncio.Event()

    async def scenario() -> None:
        async def authorize(*_: Any) -> bool:
            waiting.set()
            await asyncio.sleep(600)
            return True

        running = asyncio.create_task(
            run_external_agent(
                app, support.request(), support.adapter(kept.root), prompt="go", authorize=authorize
            )
        )
        await waiting.wait()
        session_id = kept.session_id()
        session = await recover_external_agent_run(
            app, session_id, keep_in=kept.root / "keep", evidence_id="the keeper's own receipt"
        )
        assert session.status is SessionStatus.INTERRUPTED
        with pytest.raises(ExternalAgentError, match="quiesced for recovery"):
            await running
        assert not kept.cli_runs() and kept.directories() == []

    asyncio.run(scenario())


def test_recovery_takes_one_way_to_know_that_the_cli_stopped(kept: _Kept) -> None:
    async def scenario() -> None:
        with pytest.raises(ValueError, match="either quiesce or keep_in"):
            await recover_external_agent_run(
                support.open_app(kept.root), "session", evidence_id="none"
            )

    asyncio.run(scenario())


def test_after_the_deadline_only_what_the_cli_did_is_recorded(kept: _Kept) -> None:
    session_id = kept.crash("waiting", 2, seconds=15)
    _eventually(lambda: not kept.cli_runs())

    async def scenario() -> None:
        with pytest.raises(ExecutionDeadlineExceeded):
            await kept.rejoin(session_id)
        session, task, record = await kept.record(session_id)
        assert session.status is SessionStatus.FAILED and task.status is TaskStatus.FAILED
        # Both model steps before the deadline are there.
        assert sum(kind == str(EventType.MODEL_COMPLETED) for kind, _ in record) >= 2
        assert kept.lines("answers") == ["ask1"]
        assert kept.directories() == []

    asyncio.run(scenario())


def test_codex_is_told_that_it_cannot_be_kept(kept: _Kept, monkeypatch: pytest.MonkeyPatch) -> None:
    # It is refused before anything of the SDK is used.
    monkeypatch.setitem(sys.modules, "openai_codex.client", ModuleType("openai_codex.client"))
    codex = CodexAgentAdapter(
        model="test",
        launch=lambda _: local_agent_launch(
            cli=str(kept.root / "cli"), cwd=kept.root / "work", keep_in=kept.root / "keep"
        ),
    )

    async def scenario() -> None:
        with pytest.raises(ExternalAgentError, match="Codex run can't be kept and rejoined yet"):
            await run_external_agent(
                support.open_app(kept.root), support.request(), codex, prompt="go"
            )
        assert kept.lines("started") == [] and kept.directories() == []

    asyncio.run(scenario())


def test_a_directory_others_can_write_is_refused(kept: _Kept) -> None:
    (kept.root / "keep").mkdir()
    (kept.root / "keep").chmod(0o777)

    async def scenario() -> None:
        with pytest.raises(ExternalAgentError, match="only the current user can write"):
            await run_external_agent(
                support.open_app(kept.root),
                support.request(),
                support.adapter(kept.root),
                prompt="go",
            )

    asyncio.run(scenario())
