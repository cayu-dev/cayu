"""The files `cayu guide long-running` adds to a default project work there as printed."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.cli.scaffold import project_files

_FILES = {
    "operations/timers.py",
    "policies/budgets.py",
    "tests/test_restart.py",
    "tests/test_spend_cap.py",
}


def _run(project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    for name in (
        "CAYU_PROVIDER",
        "CAYU_MODEL",
        "CAYU_DATABASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        environment.pop(name, None)
    environment["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.fixture
def project(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """A default project with the guide's files, following only what the guide says."""

    assert main(["new", "waiting", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["guide", "long-running#add-timers-and-a-spend-cap-to-a-project"]) == 0
    section = capsys.readouterr().out
    root = tmp_path / "waiting"
    files = dict(re.findall(r"```python\n# ([a-z_/]+\.py)\n(.*?)```", section, re.DOTALL))
    assert files.keys() == _FILES
    for relative, source in files.items():
        (root / relative).write_text(source, encoding="utf-8")
    diffs = re.findall(r"```diff\n--- (\S+)\n\+\+\+ \S+\n(.*?)```", section, re.DOTALL)
    assert [relative for relative, _ in diffs] == ["policies/tools.py", "app.py"]
    for relative, diff in diffs:
        source = (root / relative).read_text(encoding="utf-8")
        for hunk in diff.split(" ...\n"):
            lines = hunk.splitlines(keepends=True)
            before = "".join(line[1:] for line in lines if not line.startswith("+"))
            assert source.count(before) == 1, before
            source = source.replace(before, "".join(line[1:] for line in lines))
        (root / relative).write_text(source, encoding="utf-8")
    [toml] = re.findall(r"```toml\n(.*?)```", section, re.DOTALL)
    with (root / "pyproject.toml").open("a", encoding="utf-8") as pyproject:
        pyproject.write("\n" + toml)
    return root


_LATE_APPROVAL = """
import asyncio
from datetime import timedelta

import policies.tools

policies.tools.PENDING_FOR = timedelta(seconds=1)

from cayu import Message, RunRequest
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent

from app import build_app
from operations.timers import pending_actions

SCRIPT = [
    [
        ModelStreamEvent.tool_call(name="send_notice", arguments={"input": "Hello."}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ],
    [ModelStreamEvent.text_delta("Not sent."), ModelStreamEvent.completed()],
]


async def main():
    async with build_app(provider=ScriptedModelProvider(SCRIPT)) as app:
        request = RunRequest(
            agent_name="waiting", session_id="late", messages=[Message.text("user", "Tell them.")]
        )
        async for _ in app.run(request):
            pass
        [action] = await pending_actions(app.session_store, "late")
        await asyncio.sleep(1.1)  # Past the deadline, and no worker is running.
        async for _ in app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id="late",
                approval_id=action.approval_id,
                tool_round_id=action.round_id,
                tool_call_id=action.tool_call_id,
                decision=ToolApprovalDecision.APPROVE,
            )
        ):
            pass
        events = [event.type.value for event in await app.session_store.load_events("late")]
        assert "tool.call.approval_expired" in events, events
        assert "tool.call.approval_denied" in events
        assert "tool.call.started" not in events


asyncio.run(main())
"""


# Pauses on a question while the hook cannot write its tasks. `queue_example` then
# queues the reminder of the guide's own #timers example, due now.
_FAILED_HOOK = """
import asyncio
from datetime import timedelta

import operations.timers as timers
from cayu import EventType, Message, RunRequest
from cayu.evals import ScriptedModelProvider
from cayu.observability import RuntimeHookContext
from cayu.providers import ModelStreamEvent
from cayu.sessions import EventQuery
from cayu.tasks import TaskQuery

from app import build_app
from timers_example import reminder_task

ASK = [
    ModelStreamEvent.tool_call(name="ask_user", arguments={"question": "Which order?"}),
    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
]


async def fail(self, request):
    raise RuntimeError("the task store is away")


RuntimeHookContext.create_task = fail


async def pause(app, session_id):
    request = RunRequest(
        agent_name="waiting", session_id=session_id, messages=[Message.text("user", "Check.")]
    )
    async for _ in app.run(request):
        pass
    failed = await app.session_store.query_events(
        EventQuery(session_id=session_id, event_type=EventType.HOOK_FAILED)
    )
    assert len(failed) == 1, failed


async def names(app):
    tasks = await app.task_store.list_tasks(TaskQuery(type=timers.TIMER))
    return sorted((task.input["session_id"], task.input["timer"]) for task in tasks)


async def watched(app):
    timers.CHECK_EVERY = timedelta(seconds=2)
    reads, passes = [], []
    pending, query = app.session_store.query_pending_actions, app.session_store.query_events

    async def pending_reads(request):
        reads.append(request.session_id)
        return await pending(request)

    async def event_reads(request):
        if request.since is not None:
            passes.append(request)
        return await query(request)

    app.session_store.query_pending_actions = pending_reads
    app.session_store.query_events = event_reads
    stop = asyncio.Event()
    worker = asyncio.create_task(timers.run_timer_worker(app, stop))
    while len(passes) < 2:
        await asyncio.sleep(0.05)
    # Every open pause was read once, at the start; an idle pass reads no pause.
    assert reads == [None], reads
    await pause(app, "watched")
    async with asyncio.timeout(60):
        while await names(app) != [("watched", "deadline"), ("watched", "reminder")]:
            await asyncio.sleep(0.05)
    assert None not in reads[1:], reads
    stop.set()
    await worker


async def queue_example(app):
    await pause(app, "example")
    [action] = await timers.pending_actions(app.session_store, "example")
    await app.create_task(reminder_task(action, remind_after=timedelta(0)))


async def main(scenario):
    async with build_app(provider=ScriptedModelProvider([ASK])) as app:
        await scenario(app)
"""


_APPROVAL = """
import asyncio
from datetime import UTC, datetime

from cayu import Message, RunRequest
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.tasks import TaskQuery, TaskRescheduleRequest, TaskSchedulePolicy, run_task_worker

from app import build_app
from operations.timers import TIMER, handle_timer

SEND = [
    ModelStreamEvent.tool_call(name="send_notice", arguments={"input": "Hello."}),
    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
]
SCRIPT = [SEND, [ModelStreamEvent.text_delta("Not sent."), ModelStreamEvent.completed()], SEND]


async def main():
    async with build_app(provider=ScriptedModelProvider(SCRIPT)) as app:
        request = RunRequest(
            agent_name="waiting", session_id="notice", messages=[Message.text("user", "Tell them.")]
        )
        async for _ in app.run(request):
            pass
        timers = {
            task.input["timer"]: task
            for task in await app.task_store.list_tasks(TaskQuery(type=TIMER))
        }
        assert sorted(timers) == ["deadline", "reminder"]
        for name, outcome in (("reminder", "reminded"), ("deadline", "closed")):
            schedule = timers[name].schedule
            await app.reschedule_task(
                TaskRescheduleRequest(
                    task_id=timers[name].id,
                    operation_id=f"now-{name}",
                    expected_revision=schedule.revision,
                    available_at=datetime.now(UTC),
                    policy=TaskSchedulePolicy(),
                )
            )
            await run_task_worker(
                app,
                app.task_store,
                handle_timer,
                worker_id="test",
                query=TaskQuery(type=TIMER),
                max_tasks=1,
            )
            settled = await app.task_store.load_task(timers[name].id)
            assert settled.result == {"outcome": outcome}, settled
        session = await app.session_store.load("notice")
        assert session.status.value == "completed"
        events = [event.type.value for event in await app.session_store.load_events("notice")]
        assert "tool.call.approval_denied" in events
        assert "tool.call.started" not in events

        # A second pause, left for the worker to report.
        async for _ in app.run(request.model_copy(update={"session_id": "waiting"})):
            pass


asyncio.run(main())
"""


def test_the_guides_files_pass_in_a_default_project(project: Path) -> None:
    tests = _run(
        project,
        *("-m", "pytest", "-q", "-p", "no:cacheprovider"),
        *("tests/test_restart.py", "tests/test_spend_cap.py", "tests/test_architecture.py"),
    )
    summary = tests.stdout.strip().splitlines()[-1]
    assert " passed" in summary and "skipped" not in summary, summary

    checked = _run(project, "-m", "cayu", "check", "--fail-on", "warning", "--json")
    assert json.loads(checked.stdout)["diagnostics"] == []
    _run(project, "-m", "ruff", "check", "--no-cache", ".")
    _run(project, "-m", "ruff", "format", "--check", "--no-cache", ".")


def test_the_guides_timers_deny_an_approval_at_its_deadline(project: Path) -> None:
    _run(
        project,
        *("-m", "cayu", "generate", "tool", "send_notice"),
        *("--effect", "external", "--agent", "waiting"),
    )
    (project / "approval.py").write_text(_APPROVAL, encoding="utf-8")
    _run(project, "approval.py")

    worker = _run(project, "-m", "cayu", "worker", "timers", "--until-idle")
    result = json.loads(worker.stdout.strip().splitlines()[-1])
    # Nothing is due yet; Cloud starts the worker again when the reminder is.
    assert result["handled"] == 0 and result["idle"] is True
    assert result["next_available_at"] is not None


def test_an_approval_after_the_deadline_is_denied_while_no_worker_runs(project: Path) -> None:
    _run(
        project,
        *("-m", "cayu", "generate", "tool", "send_notice"),
        *("--effect", "external", "--agent", "waiting"),
    )
    (project / "late.py").write_text(_LATE_APPROVAL, encoding="utf-8")
    _run(project, "late.py")


@pytest.fixture
def failing_hook(project: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    assert main(["guide", "long-running#timers"]) == 0
    example = re.findall(r"```python\n(.*?)```", capsys.readouterr().out, re.DOTALL)[0]
    (project / "timers_example.py").write_text(example, encoding="utf-8")
    (project / "failed_hook.py").write_text(_FAILED_HOOK, encoding="utf-8")
    return project


def test_a_worker_that_starts_adds_the_timers_a_failed_hook_left_out(failing_hook: Path) -> None:
    scenario = "import asyncio, failed_hook as f; asyncio.run(f.main(f.queue_example))"
    _run(failing_hook, "-c", scenario)

    worker = _run(failing_hook, "-m", "cayu", "worker", "timers", "--until-idle")

    # It sent the reminder that the guide's #timers example queued, which has no "timer"
    # in its input, and added the deadline that nothing had created.
    result = json.loads(worker.stdout.strip().splitlines()[-1])
    assert result["handled"] == 1 and result["idle"] is True
    assert result["next_available_at"] is not None
    listed = _run(failing_hook, "-m", "cayu", "task", "list", "--json").stdout
    assert "deadline-" in listed and '"failed"' not in listed


def test_a_running_worker_adds_the_timers_of_a_pause_whose_hook_failed(failing_hook: Path) -> None:
    _run(failing_hook, "-c", "import asyncio, failed_hook as f; asyncio.run(f.main(f.watched))")


def test_cloud_init_starts_the_guides_timer_worker_only_when_a_timer_is_due(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace('name = "waiting"', 'name = "waiting-desk"'),
        encoding="utf-8",
    )
    assert main(["cloud", "init", str(project)]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["worker"] == {"command": "cayu worker timers --until-idle"}


@pytest.mark.parametrize("preset", ["agent", "service", "coding"])
def test_every_preset_points_waiting_and_spending_jobs_to_the_guide(preset: str) -> None:
    agents = project_files("probe", preset=preset)["AGENTS.md"]
    assert "uv run --no-sync cayu guide long-running" in agents
    assert "`cayu guide long-running#timers`" in agents
