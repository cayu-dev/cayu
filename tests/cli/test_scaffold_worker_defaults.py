"""Generated workers and services leave room for agent work, and say where to change it."""

from __future__ import annotations

import ast
import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace

from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files


def _write_project(root: Path, files: dict[str, str]) -> Path:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _keyword(source: str, function: str, keyword: str) -> ast.expr:
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == function
        ):
            for item in node.keywords:
                if item.arg == keyword:
                    return item.value
    raise AssertionError(f"{function}({keyword}=...) not found")


def test_the_generated_service_gives_an_operation_an_hour() -> None:
    service = project_files("svc", preset="service")["service.py"]
    value = _keyword(service, "create_agent_service", "execution_timeout_s")
    assert isinstance(value, ast.Constant) and value.value == 3600
    # The author sees why the figure is what it is, and how to change it.
    assert "Raise it for longer jobs" in service


def test_the_generated_timer_worker_runs_several_timers_at_once(
    tmp_path: Path, monkeypatch
) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_REQUIRE_POSTGRES", "CAYU_DATABASE_DIRECT_URL"):
        monkeypatch.delenv(name, raising=False)
    project = _write_project(tmp_path / "jobs", project_files("jobs", preset="long-running"))
    calls: list[dict[str, object]] = []

    async def fake_worker(app, store, handler, **options):
        calls.append(options)

    with project_context(project):
        timers = importlib.import_module("operations.timers")
        monkeypatch.setattr(timers, "run_task_worker", fake_worker)
        monkeypatch.setattr(timers, "worker_until_idle_requested", lambda: False)
        stop = asyncio.Event()
        stop.set()  # Skip the sweep; only the worker's options matter here.
        asyncio.run(timers.run_timer_worker(SimpleNamespace(task_store=object()), stop))

    [options] = calls
    assert options["concurrency"] == timers.TIMER_CONCURRENCY > 1
