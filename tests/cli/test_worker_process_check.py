"""`cayu check --deploy` refuses a `[worker]` command that would start more processes than
its worker accepts, as `cayu worker` would at startup."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.cli._worker_process_check import (
    until_idle_fit,
    worker_command_findings,
    worker_supports_until_idle,
    worker_wake_findings,
)
from cayu.runtime._process_workers import single_process_worker_requirement

_MODULE = "worker_process_check_app"

# As an Agent's worker may pass it: through an options dictionary.
_RECONCILING_WORKER = """\
from cayu import AgentSpec, CayuApp
from cayu.evals import ScriptedModelProvider
from cayu.tasks import run_task_worker


def build_app():
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"))
    return app


async def run_keeper(app, stop):
    options = {"reconcile_abandoned_after_s": 120, "restart_abandoned": True, "stop": stop}
    return await run_task_worker(app, app.task_store, None, **options)
"""


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # Only the worker's own environment counts, never this shell's.
    monkeypatch.setenv("CAYU_WORKER_PROCESSES", "1")
    monkeypatch.setenv("CAYU_WORKER_RECONCILE_ABANDONED_AFTER_S", "60")
    sys.modules.pop(_MODULE, None)
    yield
    sys.modules.pop(_MODULE, None)


def _project(root: Path, *, source: str = _RECONCILING_WORKER, extra: str = "") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "worker-check"\nversion = "0.1.0"\ndependencies = ["cayu"]\n\n'
        f'[tool.cayu]\nfactory = "{_MODULE}:build_app"\n\n'
        f'[tool.cayu.workers]\nkeeper = "{_MODULE}:run_keeper"\n{extra}',
        encoding="utf-8",
    )
    (root / f"{_MODULE}.py").write_text(source, encoding="utf-8")
    return root


def _codes(root: Path, command: str, environment: dict[str, str] | None = None) -> list[str]:
    return [item.code for item in worker_command_findings(root, command, environment or {})]


def test_the_default_of_one_process_per_cpu_fails_a_single_process_worker(
    tmp_path: Path,
) -> None:
    (finding,) = worker_command_findings(_project(tmp_path), "cayu worker keeper", {})
    assert finding.code == "WORKER_SINGLE_PROCESS_REQUIRED"
    assert finding.severity.value == "error"
    assert finding.path == "cayu-cloud.toml:[worker].command"
    assert "deploy" in finding.tags
    assert f"in {_MODULE}.py" in finding.message
    assert "one process per CPU" in finding.message
    # The rule cayu worker enforces at startup, with both fixes.
    assert single_process_worker_requirement("reconcile_abandoned_after_s") in finding.message
    assert finding.hint is not None
    assert "cayu worker keeper --processes 1" in finding.hint
    assert "keeper = 1 in [tool.cayu.worker_processes]" in finding.hint
    assert finding.documentation_anchor == "cayu guide diagnostics#worker-single-process-required"


@pytest.mark.parametrize(
    "command,extra,environment",
    [
        ("cayu worker keeper --processes 1", "", {}),
        ("cayu worker keeper", "\n[tool.cayu.worker_processes]\nkeeper = 1\n", {}),
        ("cayu worker keeper", "", {"CAYU_WORKER_PROCESSES": "1"}),
        ("cayu worker keeper --reconcile-abandoned-after-seconds 60", "", {}),
        ("cayu worker keeper", "", {"CAYU_WORKER_RECONCILE_ABANDONED_AFTER_S": "60"}),
        ("cayu worker keeper --until-idle", "", {}),
    ],
)
def test_a_command_that_starts_one_process_passes(
    tmp_path: Path, command: str, extra: str, environment: dict[str, str]
) -> None:
    assert _codes(_project(tmp_path, extra=extra), command, environment) == []


@pytest.mark.parametrize(
    "command,extra,environment,started,fix",
    [
        (
            "cayu worker keeper --processes 3",
            "",
            {},
            "3 processes (from --processes)",
            "Set --processes 1 in the command (`cayu worker keeper --processes 1`).",
        ),
        (
            "cayu worker keeper",
            "",
            {"CAYU_WORKER_PROCESSES": "4"},
            "4 processes (from CAYU_WORKER_PROCESSES)",
            "or set CAYU_WORKER_PROCESSES to 1.",
        ),
        (
            "cayu worker keeper",
            '\n[tool.cayu.worker_processes]\nkeeper = "auto"\n',
            {},
            "one process per CPU",
            "or set keeper = 1 in [tool.cayu.worker_processes] in pyproject.toml.",
        ),
        (
            "cayu worker keeper",
            "\n[tool.cayu.worker_processes]\nkeeper = 2\n",
            {},
            "2 processes (from [tool.cayu.worker_processes])",
            "or set keeper = 1 in [tool.cayu.worker_processes] in pyproject.toml.",
        ),
    ],
)
def test_the_fix_named_is_the_one_that_takes_effect(
    tmp_path: Path,
    command: str,
    extra: str,
    environment: dict[str, str],
    started: str,
    fix: str,
) -> None:
    (finding,) = worker_command_findings(_project(tmp_path, extra=extra), command, environment)
    assert finding.code == "WORKER_SINGLE_PROCESS_REQUIRED"
    assert started in finding.message
    assert finding.hint is not None and finding.hint.endswith(fix)


@pytest.mark.parametrize(
    "source,expected",
    [
        # A keyword passed by a helper in the same module, which the entrypoint calls.
        (
            "from cayu.tasks import run_task_worker\n"
            "def _serve(app, stop):\n"
            "    return run_task_worker(app, app.task_store, None, stop=stop,\n"
            "                           reconcile_abandoned_after_s=30)\n"
            "async def run_keeper(app, stop):\n"
            "    return await _serve(app, stop)\n",
            ["WORKER_SINGLE_PROCESS_REQUIRED"],
        ),
        # A module constant, and arithmetic on one.
        (
            "from cayu.tasks import run_task_worker\n"
            "_AFTER_MINUTES = 2\n"
            "_AFTER_SECONDS: float = _AFTER_MINUTES * 60\n"
            "async def run_keeper(app, stop):\n"
            "    options = {'reconcile_abandoned_after_s': _AFTER_SECONDS, 'stop': stop}\n"
            "    return await run_task_worker(app, app.task_store, None, **options)\n",
            ["WORKER_SINGLE_PROCESS_REQUIRED"],
        ),
        (
            "from cayu.tasks import run_task_worker\n"
            "async def run_keeper(app, stop):\n"
            "    return await run_task_worker(app, app.task_store, None, stop=stop,\n"
            "                                 reconcile_abandoned_after_s=None)\n",
            [],
        ),
        # A value only known at run time may be None, which turns recovery off.
        (
            "from cayu.tasks import run_task_worker\n"
            "def _serve(app, stop, after=None):\n"
            "    return run_task_worker(app, app.task_store, None, stop=stop,\n"
            "                           reconcile_abandoned_after_s=after)\n"
            "async def run_keeper(app, stop):\n"
            "    return await _serve(app, stop)\n",
            [],
        ),
        (
            "from cayu.tasks import run_task_worker\n"
            "_AFTER = None\n"
            "async def run_keeper(app, stop):\n"
            "    options = {'reconcile_abandoned_after_s': _AFTER, 'stop': stop}\n"
            "    return await run_task_worker(app, app.task_store, None, **options)\n",
            [],
        ),
        (
            "from cayu.tasks import run_task_worker\n"
            "async def run_keeper(app, stop):\n"
            "    return await run_task_worker(app, app.task_store, None, stop=stop)\n",
            [],
        ),
        # Another worker in the same module reconciles; this one doesn't.
        (
            "from cayu.tasks import run_task_worker\n"
            "async def run_recovery(app, stop):\n"
            "    return await run_task_worker(app, app.task_store, None, stop=stop,\n"
            "                                 reconcile_abandoned_after_s=30)\n"
            "async def run_keeper(app, stop):\n"
            "    return await run_task_worker(app, app.task_store, None, stop=stop)\n",
            [],
        ),
    ],
)
def test_only_what_the_entrypoint_runs_counts(
    tmp_path: Path, source: str, expected: list[str]
) -> None:
    assert _codes(_project(tmp_path, source=source), "cayu worker keeper") == expected


@pytest.mark.parametrize(
    "command,extra",
    [
        ("cayu worker missing", ""),
        ("cayu worker keeper --unknown-option", ""),
        ("cayu worker keeper --processes 2 --reconcile-abandoned-after-seconds 60", ""),
        ("cayu worker keeper", "\n[tool.cayu.worker_processes]\nkeeper = 0\n"),
        ("cayu worker keeper --processes 1 --restart-abandoned", ""),
        ("cayu worker keeper --processes 1 --max-abandoned-restarts 3", ""),
    ],
)
def test_a_command_cayu_worker_refuses_is_reported(
    tmp_path: Path, command: str, extra: str
) -> None:
    (finding,) = worker_command_findings(_project(tmp_path, extra=extra), command, {})
    assert finding.code == "WORKER_COMMAND_INVALID"
    assert finding.message.startswith(f"`{command}` would refuse to start: ")


def test_other_commands_are_not_checked(tmp_path: Path) -> None:
    project = _project(tmp_path)
    assert _codes(project, "python -m keeper run") == []
    assert _codes(project, "cayu serve --host 0.0.0.0") == []


def _write_manifest(project: Path, worker_command: str) -> None:
    (project / "cayu-cloud.toml").write_text(
        "\n".join(
            (
                "schema_version = 2",
                'application = "worker-check"',
                'name = "Worker Check"',
                'version = "0.1.0"',
                'entrypoint = "cayu worker keeper"',
                'capabilities = ["model.generate"]',
                "cpu_millis = 1000",
                "memory_mb = 2048",
                "timeout_seconds = 900",
                'environment = "python"',
                'compatibility = "cayu>=0.1,<1"',
                'policy_version = "cayu-egress-v1"',
                "",
                "[worker]",
                f"command = {json.dumps(worker_command)}",
                "",
            )
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("pinned", [False, True])
def test_check_deploy_fails_on_the_cloud_worker_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pinned: bool,
) -> None:
    project = _project(tmp_path / "agent")
    _write_manifest(project, "cayu worker keeper" + (" --processes 1" if pinned else ""))
    monkeypatch.chdir(project)

    code = main(["check", "--deploy", "--fail-on", "warning", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert "error" not in report
    codes = [item["code"] for item in report["diagnostics"]]
    if pinned:
        assert "WORKER_SINGLE_PROCESS_REQUIRED" not in codes
        return
    assert code == 1
    assert "WORKER_SINGLE_PROCESS_REQUIRED" in codes
    # A check outside --deploy doesn't read the Cloud manifest.
    main(["check", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert all(item["code"] != "WORKER_SINGLE_PROCESS_REQUIRED" for item in report["diagnostics"])


# Answers --until-idle through a helper of its module, as `cayu guide long-running` does.
_UNTIL_IDLE_WORKER = """\
from cayu import AgentSpec, CayuApp
from cayu.evals import ScriptedModelProvider
from cayu.tasks import run_task_worker, run_task_worker_until_idle, worker_until_idle_requested


def build_app():
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"))
    return app


def _run(app, stop):
    if worker_until_idle_requested():
        return run_task_worker_until_idle(app, app.task_store, None, stop=stop)
    return run_task_worker(app, app.task_store, None, stop=stop)


async def run_keeper(app, stop):
    return await _run(app, stop)
"""


def _wake_codes(root: Path, command: str) -> list[tuple[str, str]]:
    return [(item.code, item.severity.value) for item in worker_wake_findings(root, command)]


def test_a_worker_that_supports_until_idle_is_asked_to_use_it(tmp_path: Path) -> None:
    project = _project(tmp_path, source=_UNTIL_IDLE_WORKER)
    assert worker_supports_until_idle(project, f"{_MODULE}:run_keeper")
    assert _wake_codes(project, "cayu worker keeper") == [("WORKER_RUNS_CONTINUOUSLY", "info")]
    assert _wake_codes(project, "cayu worker keeper --until-idle") == []
    (finding,) = worker_wake_findings(project, "cayu worker keeper --processes 1")
    assert "(`cayu worker keeper --until-idle`)" in finding.hint


def test_until_idle_for_a_worker_that_does_not_support_it_is_a_warning(tmp_path: Path) -> None:
    project = _project(tmp_path)
    assert not worker_supports_until_idle(project, f"{_MODULE}:run_keeper")
    # A worker that must keep running is left alone.
    assert _wake_codes(project, "cayu worker keeper") == []
    assert _wake_codes(project, "cayu worker keeper --until-idle") == [
        ("WORKER_UNTIL_IDLE_UNSUPPORTED", "warning")
    ]
    # An entrypoint outside the project can't be read, so the check can't tell.
    (project / "pyproject.toml").write_text(
        (project / "pyproject.toml")
        .read_text()
        .replace(f'"{_MODULE}:run_keeper"', '"cayu.tasks:run_task_worker"'),
        encoding="utf-8",
    )
    assert worker_supports_until_idle(project, "cayu.tasks:run_task_worker") is None
    assert _wake_codes(project, "cayu worker keeper --until-idle") == [
        ("WORKER_UNTIL_IDLE_UNVERIFIED", "info")
    ]
    assert _wake_codes(project, "cayu worker keeper") == []


def test_check_deploy_reports_a_worker_cloud_could_start_only_when_work_is_due(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = _project(tmp_path / "agent", source=_UNTIL_IDLE_WORKER)
    _write_manifest(project, "cayu worker keeper --processes 1")
    monkeypatch.chdir(project)

    main(["check", "--deploy", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert "WORKER_RUNS_CONTINUOUSLY" in [item["code"] for item in report["diagnostics"]]


def test_an_entrypoint_found_only_by_another_name_does_not_count_as_supporting(
    tmp_path: Path,
) -> None:
    # run_polling is imported, so the module's own until-idle run_timers says nothing
    # about it.
    (tmp_path / "polling.py").write_text(
        "async def run_polling(app, stop):\n    await stop.wait()\n", encoding="utf-8"
    )
    (tmp_path / "workers.py").write_text(
        "from polling import run_polling\n"
        "from cayu.tasks import run_task_worker_until_idle, worker_until_idle_requested\n\n\n"
        "async def run_timers(app, stop):\n"
        "    if worker_until_idle_requested():\n"
        "        return await run_task_worker_until_idle(app, app.task_store, None, stop=stop)\n",
        encoding="utf-8",
    )
    assert worker_supports_until_idle(tmp_path, "workers:run_timers")
    assert not worker_supports_until_idle(tmp_path, "workers:run_polling")
    assert until_idle_fit(tmp_path, None, "workers:run_polling") == "unsupported"


# Answers --until-idle, but its sweep creates the timers of the pauses it finds.
_SWEEPING_WORKER = (
    _UNTIL_IDLE_WORKER.replace("from cayu.tasks import ", "from cayu.tasks import TaskCreate, ")
    .replace(
        "def _run(app, stop):\n",
        "async def _sweep(app):\n"
        "    await app.create_task(TaskCreate(type='timer', payload={}))\n\n\n"
        "def _run(app, stop):\n",
    )
    .replace(
        "    return await _run(app, stop)",
        "    await _sweep(app)\n    return await _run(app, stop)",
    )
)

_PAUSE_HOOK = """

class PauseTimers:
    async def after_session_interrupted(self, context):
        await context.create_task(TaskCreate(type='timer', payload={}))
"""


def test_a_worker_that_creates_its_own_tasks_fits_until_idle_only_with_a_pause_hook(
    tmp_path: Path,
) -> None:
    target = f"{_MODULE}:run_keeper"
    factory = f"{_MODULE}:build_app"
    project = _project(tmp_path / "sweeps", source=_SWEEPING_WORKER)
    assert worker_supports_until_idle(project, target)
    assert until_idle_fit(project, factory, target) == "creates-own-tasks"
    # Neither suggested nor flagged: the plain command is right for it.
    assert _wake_codes(project, "cayu worker keeper") == []

    # A hook class that the factory never builds creates nothing.
    unused = _project(tmp_path / "unused", source=_SWEEPING_WORKER + _PAUSE_HOOK)
    assert until_idle_fit(unused, factory, target) == "creates-own-tasks"

    registered = _project(
        tmp_path / "registered",
        source=(_SWEEPING_WORKER + _PAUSE_HOOK).replace(
            "    return app\n", "    app.hooks = (PauseTimers(),)\n    return app\n"
        ),
    )
    assert until_idle_fit(registered, factory, target) == "fits"
    assert until_idle_fit(registered, None, target) == "creates-own-tasks"
    assert _wake_codes(registered, "cayu worker keeper") == [("WORKER_RUNS_CONTINUOUSLY", "info")]

    # The factory may import the hook from another module of the project.
    imported = _project(tmp_path / "imported", source=_SWEEPING_WORKER)
    (imported / "hooks.py").write_text(
        "from cayu.tasks import TaskCreate\n" + _PAUSE_HOOK, encoding="utf-8"
    )
    (imported / "app.py").write_text(
        f"from hooks import PauseTimers\nfrom {_MODULE} import build_app as _build\n\n\n"
        "def build_app():\n    app = _build()\n    app.hooks = (PauseTimers(),)\n    return app\n",
        encoding="utf-8",
    )
    assert until_idle_fit(imported, "app:build_app", target) == "fits"


_FOLLOW_UP = "await app.create_task(TaskCreate(type='timer', payload={}))"
_HANDLER = f"async def handle(task, context):\n        {_FOLLOW_UP}\n"


@pytest.mark.parametrize(
    ("body", "helpers", "fit"),
    [
        pytest.param(
            f"    {_HANDLER}    return await loop(app, None, handle)\n", "", "fits", id="name"
        ),
        pytest.param(
            f"    {_HANDLER}    return await loop(app, None, handler=handle)\n",
            "",
            "fits",
            id="keyword",
        ),
        pytest.param(
            "    return await loop(app, None, lambda task, context: app.create_task("
            "TaskCreate(type='timer', payload={})))\n",
            "",
            "fits",
            id="lambda",
        ),
        pytest.param(
            "    handler = build_handler(app)\n    return await loop(app, None, handler)\n",
            f"def build_handler(app):\n    {_HANDLER}    return handle\n",
            "fits",
            id="built-by-a-function",
        ),
        pytest.param(
            f"    {_HANDLER}    return await run(app, handle)\n",
            "async def run(app, handler):\n    return await loop(app, None, handler)\n",
            "fits",
            id="through-a-parameter",
        ),
        pytest.param(
            f"    {_HANDLER}    {_FOLLOW_UP}\n    return await loop(app, None, handle)\n",
            "",
            "creates-own-tasks",
            id="also-outside-the-handler",
        ),
        pytest.param(
            f"    {_HANDLER}    await handle(None, None)\n    return await loop(app, None, handle)\n",
            "",
            "creates-own-tasks",
            id="called-by-the-entrypoint",
        ),
        pytest.param(
            f"    {_HANDLER.replace('handle', 'sweep')}    every(60, sweep)\n"
            "    return await loop(app, None, None)\n",
            "",
            "creates-own-tasks",
            id="another-function-inside",
        ),
        pytest.param(
            "    run = run_task_worker_until_idle if worker_until_idle_requested()"
            f" else run_task_worker\n    {_HANDLER}    return await run(app, None, handle)\n",
            "",
            "fits",
            id="the-loop-in-a-variable",
        ),
        pytest.param(
            f"    run = every\n    {_HANDLER}    await run(app, None, handle)\n"
            "    return await loop(app, None, None)\n",
            "",
            "creates-own-tasks",
            id="a-variable-that-is-no-loop",
        ),
        pytest.param(
            f"    {_HANDLER}    if stop:\n        return await loop(app, None, handle)\n"
            "    return await run_task_worker(app, None, handle)\n",
            "",
            "fits",
            id="in-two-loops",
        ),
        pytest.param(
            "    handler = build_handler(app)\n    await handler(None, None)\n"
            "    return await loop(app, None, handler)\n",
            f"def build_handler(app):\n    {_HANDLER}    return handle\n",
            "creates-own-tasks",
            id="a-built-one-called-at-the-start",
        ),
        pytest.param(
            "    await build_handler(app)(None, None)\n"
            "    return await loop(app, None, build_handler(app))\n",
            f"def build_handler(app):\n    {_HANDLER}    return handle\n",
            "creates-own-tasks",
            id="built-again-and-called",
        ),
        pytest.param(
            f"    {_HANDLER}    first = handle\n    await first(None, None)\n"
            "    return await loop(app, None, handle)\n",
            "",
            "creates-own-tasks",
            id="called-by-another-name",
        ),
        pytest.param(
            f"    {_HANDLER}    return await run(app, handle)\n",
            "async def run(app, handler):\n    await handler(None, None)\n"
            "    return await loop(app, None, handler)\n",
            "creates-own-tasks",
            id="called-where-it-is-a-parameter",
        ),
        pytest.param(
            f"    {_HANDLER}        await handle(task, context)\n"
            "    return await loop(app, None, handle)\n",
            "",
            "fits",
            id="calling-itself",
        ),
    ],
)
def test_a_follow_up_the_task_handler_creates_is_not_stranded(
    tmp_path: Path, body: str, helpers: str, fit: str
) -> None:
    source = (
        "from cayu.tasks import (\n    TaskCreate, run_task_worker, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n\n\n"
        f"{helpers}\n\nasync def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        f"{body}"
    ).replace("loop(", "run_task_worker_until_idle(")
    project = _project(tmp_path, source=source)
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == fit


@pytest.mark.parametrize(
    ("query", "follow_up", "helpers", "fit"),
    [
        ("None", "'timer'", "", "fits"),
        ("TaskQuery()", "'timer'", "", "fits"),
        ("TaskQuery(type='timer')", "'timer'", "", "fits"),
        ("TaskQuery(types=('job', 'timer'))", "'timer'", "", "fits"),
        ("TaskQuery(types=['job'])", "'timer'", "", "creates-own-tasks"),
        ("TaskQuery(type=JOB)", "JOB", "JOB = 'job'\n", "fits"),
        ("TaskQuery(type=JOB)", "'timer'", "JOB = 'job'\n", "creates-own-tasks"),
        ("TaskQuery(types=CLAIMED)", "'job'", "CLAIMED = ('job', 'timer')\n", "fits"),
        ("QUERY", "'timer'", "QUERY = TaskQuery(type='job')\n", "creates-own-tasks"),
        ("claims()", "'job'", "def claims():\n    return TaskQuery(type='job')\n", "fits"),
        ("TaskQuery(type=kinds.JOB)", "'job'", "from pack import kinds\n", "fits"),
        ("TaskQuery(type='job')", "task.type", "", "fits"),
        ("TaskQuery(type='job'), **stop.options", "'job'", "", "fits"),
        ("TaskQuery(type='job'), **stop.options", "'timer'", "", "creates-own-tasks"),
        ("None, **stop.options", "'timer'", "", "fits"),
        # What the check can't read, it says so.
        ("TaskQuery(type=stop.kind)", "'timer'", "", "unread-follow-ups"),
        # Written the same way, but each `stop` or `kind` can be another value.
        ("TaskQuery(type=stop.kind)", "stop.kind", "", "unread-follow-ups"),
        (
            "claims('job')",
            "kind",
            "def claims(kind):\n    return TaskQuery(type=kind)\n",
            "unread-follow-ups",
        ),
        ("TaskQuery(type='job')", "stop.kind", "", "unread-follow-ups"),
        ("TaskQuery(type='timer', session_id='s')", "'timer'", "", "unread-follow-ups"),
        ("stop", "'timer'", "", "unread-follow-ups"),
        ("claims()", "'timer'", "def claims():\n    return claims()\n", "unread-follow-ups"),
    ],
)
def test_a_follow_up_is_stranded_unless_the_worker_claims_its_type(
    tmp_path: Path, query: str, follow_up: str, helpers: str, fit: str
) -> None:
    source = (
        "from cayu.tasks import (\n    TaskCreate, TaskQuery, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n"
        f"{helpers}\n\nasync def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        "    async def handle(app, task, worker_id):\n"
        f""
        f"        await app.create_task(TaskCreate(type={follow_up}, payload={{}}))\n"
        f"    return await run_task_worker_until_idle(app, None, handle, query={query})\n"
    )
    project = _project(tmp_path, source=source)
    (project / "pack").mkdir()
    (project / "pack" / "__init__.py").write_text("", encoding="utf-8")
    (project / "pack" / "kinds.py").write_text("JOB = 'job'\n", encoding="utf-8")
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == fit


def test_a_follow_up_the_handler_leaves_to_a_project_function_is_read_too(tmp_path: Path) -> None:
    source = (
        "from cayu.tasks import (\n    TaskCreate, TaskQuery, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n\n\n"
        f"async def queue(app):\n    {_FOLLOW_UP}\n\n\n"
        "async def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        "    async def handle(app, task, worker_id):\n        await queue(app)\n"
        "    return await run_task_worker_until_idle(\n"
        "        app, None, handle, query=TaskQuery(type='job')\n    )\n"
    )
    project = _project(tmp_path, source=source)
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == "creates-own-tasks"
    claimed = _project(tmp_path / "claimed", source=source.replace("type='job'", "type='timer'"))
    assert until_idle_fit(claimed, None, f"{_MODULE}:run_keeper") == "fits"


def test_a_follow_up_is_found_through_an_import_of_the_entrypoint(tmp_path: Path) -> None:
    source = (
        "from cayu.tasks import (\n    TaskQuery, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n\n\n"
        "async def run_keeper(app, stop):\n    from jobs import queue\n"
        "    assert worker_until_idle_requested()\n"
        "    async def handle(app, task, worker_id):\n        await queue(app)\n"
        "    return await run_task_worker_until_idle(\n"
        "        app, None, handle, query=TaskQuery(type='job'), **stop.options\n    )\n"
    )
    project = _project(tmp_path, source=source)
    (project / "jobs.py").write_text(
        f"from cayu.tasks import TaskCreate\n\n\nasync def queue(app):\n    {_FOLLOW_UP}\n",
        encoding="utf-8",
    )
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == "creates-own-tasks"


@pytest.mark.parametrize(
    ("before", "handled", "fit"),
    [
        ("", "    await add(app, TaskCreate(type=task.type))", "fits"),
        ("", "    for task in stop.failed: await add(app, TaskCreate(type=task.type))", None),
        ("", "    await add(app, *[TaskCreate(type=task.type) for task in stop.failed])", None),
        ("", "    with stop.other as task: await add(app, TaskCreate(type=task.type))", None),
        ("", "    each = lambda task: TaskCreate(type=task.type)", None),
        # A module's constant, hidden by a name of the function's own.
        ("JOB = 'job'\n", "    await add(app, TaskCreate(type=JOB))", "fits"),
        ("JOB = 'job'\n", "    for JOB in stop.kinds: await add(app, TaskCreate(type=JOB))", None),
        ("JOB = 'job'\n", "    each = lambda JOB: TaskCreate(type=JOB)", None),
    ],
)
def test_a_name_bound_again_is_not_read_as_the_first(
    tmp_path: Path, before: str, handled: str, fit: str | None
) -> None:
    source = (
        "from cayu.tasks import (\n    TaskCreate, TaskQuery, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n"
        f"{before}\n\nasync def run_keeper(app, stop):\n"
        "    assert worker_until_idle_requested()\n"
        f"    async def handle(app, task, worker_id):\n    {handled}\n"
        "    return await run_task_worker_until_idle(\n"
        "        app, None, handle, query=TaskQuery(type='job')\n    )\n"
    )
    project = _project(tmp_path, source=source)
    expected = fit or "unread-follow-ups"
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == expected


_IMPORTS = (
    "from cayu.tasks import (\n    TaskCreate, TaskQuery, run_task_worker_until_idle,"
    " worker_until_idle_requested\n)\n"
)


@pytest.mark.parametrize(
    ("query", "inside"),
    [
        ("QUERY", "from config import QUERY"),
        ("asked", "from config import QUERY as asked"),
        ("TaskQuery(types=CLAIMED)", "from config import CLAIMED"),
        ("TaskQuery(type=TIMER)", "from config import TIMER"),
        ("TaskQuery(type=config.TIMER)", "from project import config"),
        ("asked", "asked = TaskQuery(type='timer')"),
        ("asked()", "def asked(): return TaskQuery(type='timer')"),
    ],
)
def test_a_query_bound_inside_the_entrypoint_is_read(
    tmp_path: Path, query: str, inside: str
) -> None:
    config = (
        "from cayu.tasks import TaskQuery\nTIMER = 'timer'\nCLAIMED = ('job', 'timer')\n"
        "QUERY = TaskQuery(types=('job', 'timer'))\n"
    )

    def fit(statement: str) -> str:
        source = (
            f"{_IMPORTS}\n\nasync def run_keeper(app, stop):\n"
            f"    assert worker_until_idle_requested()\n    {statement}\n"
            "    async def handle(app, task, worker_id): await app.add(TaskCreate(type='timer'))\n"
            f"    return await run_task_worker_until_idle(app, None, handle, query={query})\n"
        )
        project = _project(tmp_path, source=source)
        (project / "project").mkdir(exist_ok=True)
        (project / "project" / "__init__.py").write_text("", encoding="utf-8")
        for path in (project / "config.py", project / "project" / "config.py"):
            path.write_text(config, encoding="utf-8")
        return until_idle_fit(project, None, f"{_MODULE}:run_keeper")

    assert fit(inside) == "fits"
    # Bound twice, it may be either.
    name = query.partition("types=")[2] or query.partition("type=")[2] or query
    name = name.strip("()").partition(".")[0]
    assert fit(f"{inside}\n    {name} = stop.other") == "unread-follow-ups"


def test_another_functions_names_do_not_hide_a_modules_constant(tmp_path: Path) -> None:
    """Startup work of one type isn't covered by a pause hook that creates another, though
    each is written `TASK_TYPE` where it is created."""

    source = (
        f"{_IMPORTS}from timers import Hook\n\nTASK_TYPE = 'sweep'\n\n\n"
        "def unrelated():\n    from timers import TASK_TYPE\n    return TASK_TYPE\n\n\n"
        "def build_app():\n    return CayuApp(runtime_hooks=[Hook()])\n\n\n"
        "async def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        "    await app.add(TaskCreate(type=TASK_TYPE))\n"
        "    return await run_task_worker_until_idle(app, None, app.handle)\n"
    )
    project = _project(tmp_path, source=source)
    (project / "kinds.py").write_text("TASK_TYPE = 'timer'\n", encoding="utf-8")
    hook = (
        "from cayu.tasks import TaskCreate\n\n\nclass Hook:\n"
        "    async def after_session_interrupted(self, context):\n"
        "        from kinds import TASK_TYPE\n"
        "        await context.create_task(TaskCreate(type=TASK_TYPE))\n"
    )
    (project / "timers.py").write_text(hook + "\n\nTASK_TYPE = 'timer'\n", encoding="utf-8")
    factory, target = f"{_MODULE}:build_app", f"{_MODULE}:run_keeper"
    assert until_idle_fit(project, factory, target) == "creates-own-tasks"
    # A hook that creates that type covers it.
    (project / "kinds.py").write_text("TASK_TYPE = 'sweep'\n", encoding="utf-8")
    assert until_idle_fit(project, factory, target) == "fits"


@pytest.mark.parametrize(
    ("handled", "fit"),
    [
        # A name of a comprehension stays in it.
        ("    rows = [task for task in stop]; await app.add(TaskCreate(type=task.type))", "fits"),
        # A default is read outside the function that takes it.
        ("    def ask(JOB=TaskCreate(type=JOB)): return JOB", "fits"),
        ("    rows = [(JOB := row) for row in stop]; TaskCreate(type=JOB)", None),
        ("    global JOB; JOB = stop.kind; TaskCreate(type=JOB)", None),
        (
            "    def swap():\n            nonlocal task\n            task = stop.other\n"
            "        swap(); TaskCreate(type=task.type)",
            None,
        ),
    ],
)
def test_a_name_is_read_from_the_scope_it_is_used_in(
    tmp_path: Path, handled: str, fit: str | None
) -> None:
    source = (
        f"{_IMPORTS}JOB = 'job'\n\n\nasync def run_keeper(app, stop):\n"
        "    assert worker_until_idle_requested()\n"
        f"    async def handle(app, task, worker_id):\n    {handled}\n"
        "    return await run_task_worker_until_idle(\n"
        "        app, None, handle, query=TaskQuery(type='job')\n    )\n"
    )
    project = _project(tmp_path, source=source)
    expected = fit or "unread-follow-ups"
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == expected


@pytest.mark.parametrize(
    ("before", "query"),
    [
        ("kinds = []; kinds.append('job')", "TaskQuery(types=kinds)"),
        ("kinds = ['timer']; kinds.remove('timer')", "TaskQuery(types=kinds)"),
        ("kinds = ()", "TaskQuery(types=kinds)"),
        ("asked = TaskQuery(type='timer'); asked.type = 'job'", "asked"),
    ],
)
def test_a_query_that_can_change_after_it_is_set_is_not_read(
    tmp_path: Path, before: str, query: str
) -> None:
    source = (
        f"{_IMPORTS}\n\nasync def run_keeper(app, stop):\n"
        f"    assert worker_until_idle_requested()\n    {before}\n"
        "    async def handle(app, task, worker_id): await app.add(TaskCreate(type='timer'))\n"
        f"    return await run_task_worker_until_idle(app, None, handle, query={query})\n"
    )
    project = _project(tmp_path, source=source)
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == "unread-follow-ups"


@pytest.mark.parametrize(
    ("hook_imports", "value", "fit"),
    [
        # The same words from another module are another type, read or not.
        ("from timers import config", "'timer'", "creates-own-tasks"),
        ("from timers import config", "read_kind()", "creates-own-tasks"),
        ("from jobs import config", "'sweep'", "fits"),
        ("from jobs import config", "read_kind()", "fits"),
    ],
)
def test_a_pause_hook_covers_a_type_only_from_the_same_place(
    tmp_path: Path, hook_imports: str, value: str, fit: str
) -> None:
    source = (
        f"{_IMPORTS}from hooks import Hook\nfrom jobs import config\n\n\n"
        "def build_app():\n    return CayuApp(runtime_hooks=[Hook()])\n\n\n"
        "async def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        "    kind = config.TASK_TYPE\n    await app.add(TaskCreate(type=kind))\n"
        "    return await run_task_worker_until_idle(app, None, app.handle)\n"
    )
    project = _project(tmp_path, source=source)
    (project / "hooks.py").write_text(
        f"from cayu.tasks import TaskCreate\n{hook_imports}\n\n\nclass Hook:\n"
        "    async def after_session_interrupted(self, context):\n"
        "        kind = config.TASK_TYPE\n"
        "        await context.create_task(TaskCreate(type=kind))\n",
        encoding="utf-8",
    )
    for package, kind in (("jobs", "'sweep'" if "'" in value else value), ("timers", value)):
        (project / package).mkdir()
        (project / package / "__init__.py").write_text("", encoding="utf-8")
        (project / package / "config.py").write_text(f"TASK_TYPE = {kind}\n", encoding="utf-8")
    factory = f"{_MODULE}:build_app"
    assert until_idle_fit(project, factory, f"{_MODULE}:run_keeper") == fit


@pytest.mark.parametrize("value", ["'sweep'", "read_kind()"])
@pytest.mark.parametrize(
    ("worker", "hook", "fit"),
    [
        ("import kinds|kinds.SWEEP", "import kinds|kinds.SWEEP", "fits"),
        ("import kinds|kinds.SWEEP", "import others as kinds|kinds.SWEEP", "creates-own-tasks"),
        ("import jobs.kinds|jobs.kinds.SWEEP", "import jobs.kinds|jobs.kinds.SWEEP", "fits"),
        (
            "import jobs.kinds as kinds|kinds.SWEEP",
            "from jobs import kinds|kinds.SWEEP",
            "fits",
        ),
    ],
)
def test_a_module_imported_whole_is_the_same_module_everywhere(
    tmp_path: Path, worker: str, hook: str, fit: str, value: str
) -> None:
    imports, name = worker.split("|")
    source = (
        f"{_IMPORTS}from hooks import Hook\n{imports}\n\n\n"
        "def build_app():\n    return CayuApp(runtime_hooks=[Hook()])\n\n\n"
        "async def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        f"    await app.add(TaskCreate(type={name}))\n"
        "    return await run_task_worker_until_idle(app, None, app.handle)\n"
    )
    project = _project(tmp_path, source=source)
    imports, name = hook.split("|")
    # Imported inside the hook, which binds it there.
    (project / "hooks.py").write_text(
        "from cayu.tasks import TaskCreate\n\n\nclass Hook:\n"
        "    async def after_session_interrupted(self, context):\n"
        f"        {imports}\n"
        f"        await context.create_task(TaskCreate(type={name}))\n",
        encoding="utf-8",
    )
    (project / "jobs").mkdir()
    for path, kind in (
        ("kinds.py", value),
        ("others.py", "'timer'" if "'" in value else value),
        ("jobs/__init__.py", None),
        ("jobs/kinds.py", value),
    ):
        text = "" if kind is None else f"SWEEP = {kind}\n"
        (project / path).write_text(text, encoding="utf-8")
    assert until_idle_fit(project, f"{_MODULE}:build_app", f"{_MODULE}:run_keeper") == fit


@pytest.mark.parametrize(
    ("imports", "module"),
    [
        ("from project import settings", "settings"),
        ("import project.settings", "project.settings"),
        ("import project.settings as settings", "settings"),
    ],
)
def test_a_setting_the_worker_overrides_is_not_read_as_first_written(
    tmp_path: Path, imports: str, module: str
) -> None:
    def fit(name: str, override: str) -> str | None:
        source = (
            f"{_IMPORTS}{imports}\n\n\nasync def run_keeper(app, stop):\n"
            f"    assert worker_until_idle_requested()\n    {override}\n"
            f"    kind = {module}.KIND\n"
            "    async def handle(app, task, worker_id): await app.add(TaskCreate(type='timer'))\n"
            "    return await run_task_worker_until_idle(\n"
            "        app, None, handle, query=TaskQuery(type=kind)\n    )\n"
        )
        project = _project(tmp_path / name, source=source)
        (project / "project").mkdir()
        (project / "project" / "__init__.py").write_text("", encoding="utf-8")
        (project / "project" / "settings.py").write_text("KIND = 'timer'\n", encoding="utf-8")
        return until_idle_fit(project, None, f"{_MODULE}:run_keeper")

    assert fit("kept", "pass") == "fits"
    assert fit("changed", f"{module}.KIND = 'job'") != "fits"


@pytest.mark.parametrize(
    "name",
    [
        "if LOCAL:\n    import near as config\nelse:\n    import far as config\n|config.KIND",
        "if LOCAL:\n    from near import KIND\nelse:\n    from far import KIND\n|KIND",
        "try:\n    from near import KIND\nexcept ImportError:\n    KIND = 'job'\n|KIND",
        "if LOCAL:\n    import near as config\nelse:\n    from project import config\n|config.KIND",
        "from settings import KIND\n|KIND",
    ],
)
def test_a_name_imported_from_one_of_two_places_is_not_read(tmp_path: Path, name: str) -> None:
    def fit(folder: str, imports: str, kind: str) -> str | None:
        source = (
            f"{_IMPORTS}{imports}\n\nasync def run_keeper(app, stop):\n"
            "    assert worker_until_idle_requested()\n"
            "    async def handle(app, task, worker_id): await app.add(TaskCreate(type='timer'))\n"
            "    return await run_task_worker_until_idle(\n"
            f"        app, None, handle, query=TaskQuery(type={kind})\n    )\n"
        )
        project = _project(tmp_path / folder, source=source)
        for module, text in (
            ("near", "KIND = 'timer'\n"),
            ("far", "KIND = 'job'\n"),
            (
                "settings",
                "try:\n    from near import KIND\nexcept ImportError:\n    KIND = 'job'\n",
            ),
        ):
            (project / f"{module}.py").write_text(text, encoding="utf-8")
        return until_idle_fit(project, None, f"{_MODULE}:run_keeper")

    imports, kind = name.split("|")
    assert fit("either", imports, kind) == "unread-follow-ups"
    # The same import in both places is one place.
    same = "try:\n    import near\nexcept ImportError:\n    import near\n"
    assert fit("same", same, "near.KIND") == "fits"


def test_a_query_parameter_is_not_the_modules_query(tmp_path: Path) -> None:
    source = (
        "from cayu.tasks import (\n    TaskCreate, TaskQuery, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n\nQUERY = TaskQuery(type='timer')\n\n\n"
        "async def run_keeper(app, stop, QUERY=None):\n"
        f"    assert worker_until_idle_requested()\n    {_HANDLER}"
        "    return await run_task_worker_until_idle(app, None, handle, query=QUERY)\n"
    )
    project = _project(tmp_path, source=source)
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == "unread-follow-ups"


def test_a_helpers_own_task_argument_is_not_the_handled_task(tmp_path: Path) -> None:
    source = (
        "from cayu.tasks import (\n    TaskCreate, TaskQuery, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n\n\n"
        "async def queue(app, task):\n"
        "    await app.create_task(TaskCreate(type=task.type, payload={}))\n\n\n"
        "async def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        "    async def handle(app, task, worker_id):\n        await queue(app, stop.next)\n"
        "    return await run_task_worker_until_idle(\n"
        "        app, None, handle, query=TaskQuery(type='job')\n    )\n"
    )
    project = _project(tmp_path, source=source)
    assert until_idle_fit(project, None, f"{_MODULE}:run_keeper") == "unread-follow-ups"


def test_the_warning_says_when_the_check_cannot_tell(tmp_path: Path) -> None:
    source = (
        "from cayu.tasks import (\n    TaskCreate, run_task_worker_until_idle,"
        " worker_until_idle_requested\n)\n\n\n"
        "async def run_keeper(app, stop):\n    assert worker_until_idle_requested()\n"
        f"    {_HANDLER}"
        "    return await run_task_worker_until_idle(app, None, handle, query=stop.query)\n"
    )
    project = _project(tmp_path, source=source)
    [finding] = worker_wake_findings(project, "cayu worker keeper --until-idle")
    assert finding.code == "WORKER_UNTIL_IDLE_STRANDS_WORK"
    assert "can't tell whether this worker claims them" in finding.message


def test_a_hand_set_flag_on_a_worker_whose_tasks_no_pause_creates_is_a_warning(
    tmp_path: Path,
) -> None:
    project = _project(tmp_path / "sweeps", source=_SWEEPING_WORKER)
    assert _wake_codes(project, "cayu worker keeper --until-idle") == [
        ("WORKER_UNTIL_IDLE_STRANDS_WORK", "warning")
    ]
    # A pause hook that creates tasks of another type doesn't create these.
    other = _project(
        tmp_path / "other",
        source=(_SWEEPING_WORKER + _PAUSE_HOOK.replace("type='timer'", "type='notice'")).replace(
            "    return app\n", "    app.hooks = (PauseTimers(),)\n    return app\n"
        ),
    )
    assert until_idle_fit(other, f"{_MODULE}:build_app", f"{_MODULE}:run_keeper") == (
        "creates-own-tasks"
    )
    assert _wake_codes(other, "cayu worker keeper --until-idle") == [
        ("WORKER_UNTIL_IDLE_STRANDS_WORK", "warning")
    ]


def test_a_declared_until_idle_without_the_flag_is_a_warning(tmp_path: Path) -> None:
    # `[worker] until_idle = true` changes how Cloud runs the worker, not the process: only
    # the flag makes the entrypoint run until idle and print its result.
    fits = _project(tmp_path / "fits", source=_UNTIL_IDLE_WORKER)
    for command in (
        "cayu worker keeper",
        "/app/.venv/bin/cayu worker keeper",
        "python -m cayu worker keeper",
        "/usr/bin/python3.12 -m cayu worker keeper",
    ):
        (finding,) = worker_wake_findings(fits, command, until_idle=True)
        assert finding.code == "WORKER_UNTIL_IDLE_FLAG_MISSING"
        assert finding.severity.value == "warning"
        assert finding.hint == (
            "Add --until-idle to the command (`cayu worker keeper --until-idle`), or remove "
            "[worker] until_idle so the worker keeps running."
        )
    for command in ("cayu worker keeper --until-idle", "python -m cayu worker keeper --until"):
        assert worker_wake_findings(fits, command, until_idle=True) == ()
    # A wrapper isn't a form Cloud reads, so nothing is said about it.
    assert worker_wake_findings(fits, "uv run cayu worker keeper", until_idle=True) == ()


def test_the_missing_flag_fix_follows_what_the_entrypoint_can_do(tmp_path: Path) -> None:
    # An entrypoint that doesn't answer the flag would fail with it: the flag alone is no fix.
    unsupported = _project(tmp_path / "unsupported")
    (finding,) = worker_wake_findings(unsupported, "cayu worker keeper", until_idle=True)
    assert finding.code == "WORKER_UNTIL_IDLE_FLAG_MISSING"
    assert finding.hint.startswith("Remove [worker] until_idle so the worker keeps running.")
    assert "worker_until_idle_requested() is true" in finding.hint
    # One that creates its own tasks would leave them waiting if it ran only when woken.
    sweeps = _project(tmp_path / "sweeps", source=_SWEEPING_WORKER)
    (finding,) = worker_wake_findings(sweeps, "cayu worker keeper", until_idle=True)
    assert finding.code == "WORKER_UNTIL_IDLE_FLAG_MISSING"
    assert finding.hint.startswith("Remove [worker] until_idle so the worker keeps running:")
    assert "--until-idle to the command" not in finding.hint


def test_with_until_idle_declared_the_fix_that_keeps_the_worker_running_names_the_key(
    tmp_path: Path,
) -> None:
    sweeps = _project(tmp_path / "sweeps", source=_SWEEPING_WORKER)
    (finding,) = worker_wake_findings(sweeps, "cayu worker keeper --until-idle", until_idle=True)
    assert finding.code == "WORKER_UNTIL_IDLE_STRANDS_WORK"
    assert "remove --until-idle and [worker] until_idle so" in finding.hint
    unsupported = _project(tmp_path / "unsupported")
    (finding,) = worker_wake_findings(
        unsupported, "cayu worker keeper --until-idle", until_idle=True
    )
    assert finding.code == "WORKER_UNTIL_IDLE_UNSUPPORTED"
    assert finding.hint.endswith("or remove --until-idle and [worker] until_idle.")


def test_the_keep_running_fix_also_names_a_declared_woken_only_by_cloud(tmp_path: Path) -> None:
    # Cloud refuses woken_only_by_cloud on a worker that doesn't run until idle, so removing
    # only the other key or the flag would leave a manifest the next deploy refuses.
    sweeps = _project(tmp_path / "sweeps", source=_SWEEPING_WORKER)
    (finding,) = worker_wake_findings(
        sweeps, "cayu worker keeper", until_idle=True, woken_only_by_cloud=True
    )
    assert finding.code == "WORKER_UNTIL_IDLE_FLAG_MISSING"
    assert finding.hint.startswith(
        "Remove [worker] until_idle and woken_only_by_cloud so the worker keeps running:"
    )
    (finding,) = worker_wake_findings(
        sweeps, "cayu worker keeper --until-idle", until_idle=True, woken_only_by_cloud=True
    )
    assert finding.code == "WORKER_UNTIL_IDLE_STRANDS_WORK"
    assert (
        "remove --until-idle, [worker] until_idle and woken_only_by_cloud so the worker keeps"
        in finding.hint
    )
    unsupported = _project(tmp_path / "unsupported")
    (finding,) = worker_wake_findings(
        unsupported, "cayu worker keeper --until-idle", woken_only_by_cloud=True
    )
    assert finding.code == "WORKER_UNTIL_IDLE_UNSUPPORTED"
    assert finding.hint.endswith("or remove --until-idle and [worker] woken_only_by_cloud.")


def test_the_types_compared_are_the_values_module_constants_bind(tmp_path: Path) -> None:
    # The sweep and the hook name the type through constants of different modules.
    project = _project(
        tmp_path,
        source=_SWEEPING_WORKER.replace("type='timer'", "type=TIMER").replace(
            "from cayu.tasks import ", "from kinds import TIMER\nfrom cayu.tasks import "
        ),
    )
    (project / "kinds.py").write_text("TIMER = 'timer'\n", encoding="utf-8")
    (project / "hooks.py").write_text(
        "from cayu.tasks import TaskCreate\n" + _PAUSE_HOOK, encoding="utf-8"
    )
    (project / "app.py").write_text(
        f"from hooks import PauseTimers\nfrom {_MODULE} import build_app as _build\n\n\n"
        "def build_app():\n    app = _build()\n    app.hooks = (PauseTimers(),)\n    return app\n",
        encoding="utf-8",
    )
    assert until_idle_fit(project, "app:build_app", f"{_MODULE}:run_keeper") == "fits"


def test_an_entrypoint_bound_under_another_name_is_followed(tmp_path: Path) -> None:
    project = _project(tmp_path, source=_UNTIL_IDLE_WORKER)
    (project / "pyproject.toml").write_text(
        (project / "pyproject.toml")
        .read_text()
        .replace(f'"{_MODULE}:run_keeper"', '"workers.entry:run"'),
        encoding="utf-8",
    )
    package = project / "workers"
    package.mkdir()
    (package / "__init__.py").write_text(
        f"from {_MODULE} import run_keeper as run_all\n", encoding="utf-8"
    )
    # A relative import of the package, then a top-level alias.
    (package / "entry.py").write_text("from . import run_all\n\nrun = run_all\n", encoding="utf-8")
    assert worker_supports_until_idle(project, "workers.entry:run")
    assert until_idle_fit(project, None, "workers.entry:run") == "fits"
    assert _wake_codes(project, "cayu worker keeper --until-idle") == []
    assert _wake_codes(project, "cayu worker keeper") == [("WORKER_RUNS_CONTINUOUSLY", "info")]

    # One a call builds can't be read: the check says it can't tell.
    (package / "entry.py").write_text(
        "from . import run_all\n\nrun = make(run_all)\n", encoding="utf-8"
    )
    assert worker_supports_until_idle(project, "workers.entry:run") is None
    assert until_idle_fit(project, None, "workers.entry:run") == "unknown"
    (finding,) = worker_wake_findings(project, "cayu worker keeper --until-idle")
    assert finding.code == "WORKER_UNTIL_IDLE_UNVERIFIED"
    assert finding.message.startswith("Can't tell whether worker 'keeper'")


def test_a_hook_whose_task_types_cant_be_read_counts_as_creating_them(tmp_path: Path) -> None:
    hook = (
        "\n\nclass PauseTimers:\n"
        "    async def after_session_interrupted(self, context):\n"
        "        for request in self._requests():\n"
        "            await context.create_task(request)\n\n"
        "    def _requests(self):\n"
        "        return [TaskCreate(type='timer', payload={})]\n"
    )
    project = _project(
        tmp_path,
        source=(_SWEEPING_WORKER + hook).replace(
            "    return app\n", "    app.hooks = (PauseTimers(),)\n    return app\n"
        ),
    )
    assert until_idle_fit(project, f"{_MODULE}:build_app", f"{_MODULE}:run_keeper") == "fits"


def test_a_function_local_import_does_not_rebind_the_module_name(tmp_path: Path) -> None:
    (tmp_path / "continuous.py").write_text(
        "async def run(app, stop):\n    await stop.wait()\n", encoding="utf-8"
    )
    (tmp_path / "timers.py").write_text(
        "from cayu.tasks import run_task_worker_until_idle, worker_until_idle_requested\n\n\n"
        "async def run(app, stop):\n"
        "    if worker_until_idle_requested():\n"
        "        return await run_task_worker_until_idle(app, app.task_store, None, stop=stop)\n",
        encoding="utf-8",
    )
    (tmp_path / "entry.py").write_text(
        "from continuous import run\n\n\ndef other():\n    from timers import run\n    return run\n",
        encoding="utf-8",
    )
    assert worker_supports_until_idle(tmp_path, "entry:run") is False
    assert until_idle_fit(tmp_path, None, "entry:run") == "unsupported"


def test_the_definition_python_binds_is_read_after_overload_stubs(tmp_path: Path) -> None:
    (tmp_path / "w.py").write_text(
        "from typing import overload\n"
        "from cayu.tasks import run_task_worker_until_idle, worker_until_idle_requested\n\n\n"
        "@overload\ndef helper(app: int, stop: int) -> int: ...\n"
        "@overload\ndef helper(app: str, stop: str) -> str: ...\n"
        "def helper(app, stop):\n"
        "    if worker_until_idle_requested():\n"
        "        return run_task_worker_until_idle(app, app.task_store, None, stop=stop)\n\n\n"
        "async def run(app, stop):\n    return await helper(app, stop)\n",
        encoding="utf-8",
    )
    assert worker_supports_until_idle(tmp_path, "w:run")
    assert until_idle_fit(tmp_path, None, "w:run") == "fits"
