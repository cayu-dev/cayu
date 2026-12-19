"""`cayu --version`, `cayu --help` and every command's `--help` stay quick to start.

Building the `cayu` parser must not import the runtime itself: the application, its
stores, the control plane and the server build thousands of models on import, which
once made every command, even `--version`, take seconds before it did anything. A
command imports what it needs when it runs. These tests read `sys.modules` in a fresh
interpreter rather than timing anything.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cayu.cli import _COMMANDS, _build_parser

# Modules that pull in most of the runtime's models; none of them is needed to parse.
HEAVY_MODULES = frozenset(
    {
        "cayu.applications",
        "cayu.project_control_plane",
        "cayu.sessions.store",
        "cayu.storage.sqlite",
        "cayu.support_bundles",
        "cayu.server",
    }
)


def _modules_loaded_by(code: str) -> set[str]:
    script = (
        "import contextlib, io, json, sys\n"
        "with contextlib.redirect_stdout(io.StringIO()), "
        "contextlib.redirect_stderr(io.StringIO()):\n"
        "    try:\n"
        + "".join(f"        {line}\n" for line in code.splitlines())
        + "    except SystemExit:\n"
        "        pass\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "CAYU_NO_VERSION_CHECK": "1"},
        timeout=120,
    )
    return set(json.loads(completed.stdout.splitlines()[-1]))


@pytest.mark.parametrize("arguments", [["--version"], ["--help"], [], ["version"]])
def test_version_and_top_level_help_import_no_command(arguments: list[str]) -> None:
    loaded = _modules_loaded_by(f"from cayu.cli import main\nmain({arguments!r})")

    assert not loaded & {command.module for command in _COMMANDS.values()}
    assert not loaded & HEAVY_MODULES


def test_every_command_parser_builds_without_the_runtime() -> None:
    # Building every command's parser at once loads the union of what each
    # `cayu <command> --help` loads, so this covers each of them.
    loaded = _modules_loaded_by("from cayu.cli import _build_parser\n_build_parser()")

    assert {command.module for command in _COMMANDS.values()} <= loaded
    assert not loaded & HEAVY_MODULES


def test_a_command_imports_only_its_own_parser() -> None:
    loaded = _modules_loaded_by("from cayu.cli import main\nmain(['knowledge', 'list', '--help'])")

    assert "cayu.cli.knowledge" in loaded
    assert "cayu.cli.worker" not in loaded
    assert not loaded & HEAVY_MODULES


def test_the_application_leaves_out_what_only_its_method_annotations_name() -> None:
    # `cayu serve` and `cayu worker` import the application before they listen. These
    # modules hold models its methods only name in annotations; each method that
    # needs one at runtime imports it when called.
    loaded = _modules_loaded_by("import cayu.applications")

    assert "cayu.applications" in loaded
    assert not loaded & {
        "cayu.collaboration._clarification_recovery_types",
        "cayu.collaboration._clarification_reply_api",
        "cayu.collaboration._planning_records",
        "cayu.collaboration._wait_discovery",
    }


def test_top_level_help_lists_each_command_as_its_own_parser_does() -> None:
    full = _build_parser()
    subparsers = next(
        action for action in full._actions if isinstance(action, argparse._SubParsersAction)
    )
    helps = {choice.dest: choice.help for choice in subparsers._choices_actions}

    assert _build_parser(()).format_help() == full.format_help()
    assert {name: command.help for name, command in _COMMANDS.items()} == {
        name: help for name, help in helps.items() if name != "version"
    }


def test_values_written_out_for_the_parser_match_the_runtime() -> None:
    from cayu.cli._session_forks import HELP_MAX_COMPARED_FORKS
    from cayu.cli.check import SEVERITY_CHOICES
    from cayu.runtime.checks import DiagnosticSeverity
    from cayu.sessions.fork_comparison import MAX_COMPARED_FORKS

    assert tuple(severity.value for severity in DiagnosticSeverity) == SEVERITY_CHOICES
    assert HELP_MAX_COMPARED_FORKS == MAX_COMPARED_FORKS


def test_top_level_options_take_no_values() -> None:
    # `_selected_command` takes the first token that is not an option for the command;
    # that holds only while no top-level option takes a value.
    parser = _build_parser()
    options = [action for action in parser._actions if action.option_strings]
    positionals = [action for action in parser._actions if not action.option_strings]

    assert options
    assert all(action.nargs == 0 for action in options)
    assert len(positionals) == 1
    assert isinstance(positionals[0], argparse._SubParsersAction)


def test_project_named_like_a_standard_library_module_keeps_the_runtime_copy(
    tmp_path: Path,
) -> None:
    # A project folder goes first on sys.path while its factory loads, and on exit its
    # standard-library-named modules are dropped. Standard-library modules the runtime
    # needs must already be loaded by then, or the runtime keeps a copy that is reloaded.
    project = tmp_path / "project"
    (project / "http").mkdir(parents=True)
    (project / "http" / "__init__.py").write_text("MARKER = 'project'\n", encoding="utf-8")
    (project / "app.py").write_text(
        "from cayu import CayuApp\n\n\ndef build_app():\n    return CayuApp()\n",
        encoding="utf-8",
    )
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from cayu.cli.project import build_project_app, project_context\n"
        "with project_context(Path(sys.argv[1])):\n"
        "    build_project_app('app:build_app')\n"
        "    inside = {n: m for n, m in sys.modules.items() if n.partition('.')[0] == 'http'}\n"
        "after = {n: m for n, m in sys.modules.items() if n.partition('.')[0] == 'http'}\n"
        "print(json.dumps({\n"
        "    'inside': sorted(inside),\n"
        "    'replaced': sorted(n for n, m in inside.items() if after.get(n) is not m),\n"
        "    'project_copy': hasattr(sys.modules.get('http'), 'MARKER'),\n"
        "}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(project)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "CAYU_NO_VERSION_CHECK": "1"},
        timeout=120,
    )
    result = json.loads(completed.stdout.splitlines()[-1])

    assert "http" in result["inside"]
    assert result["replaced"] == []
    assert result["project_copy"] is False
