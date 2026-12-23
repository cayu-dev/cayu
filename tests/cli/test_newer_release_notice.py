"""Tests for the newer-release notice every `cayu` command prints on stderr."""

from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import cayu.cli as cli
from cayu.cli import _release_check as release_check
from cayu.cli import main
from cayu.cli import scaffold as scaffold_cli
from cayu.cli._output import note_output_kind

DAY = 24 * 60 * 60
NOTICE = "cayu 0.14.0 is available; you're running 0.8.1."


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def pypi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, object]:
    """An installed 0.8.1 uv tool, a stubbed PyPI answer, a temp cache and a terminal."""

    state: dict[str, object] = {"latest": "0.14.0", "fetches": 0, "now": 1_000_000.0}

    def fetch(etag: str | None) -> release_check.ReleaseAnswer | None:
        state["fetches"] = int(state["fetches"]) + 1
        latest = state["latest"]
        return release_check.ReleaseAnswer(latest) if isinstance(latest, str) else None

    cache = tmp_path / "cache" / "release-check.json"
    monkeypatch.delenv(release_check.NO_VERSION_CHECK_VARIABLE, raising=False)
    monkeypatch.delenv("CI", raising=False)
    for variable in release_check.AGENT_SESSION_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    # A command an earlier test ran may have noted its own output.
    monkeypatch.setattr("cayu.cli._output._noted_output", [])
    monkeypatch.setattr(release_check, "fetch_latest_release", fetch)
    monkeypatch.setattr(release_check, "release_cache_path", lambda: cache)
    monkeypatch.setattr(release_check, "installed_release", lambda: "0.8.1")
    monkeypatch.setattr(release_check, "install_method", lambda: "uv-tool")
    monkeypatch.setattr(release_check, "time", SimpleNamespace(time=lambda: float(state["now"])))
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    state["stderr"] = _Terminal()
    state["monkeypatch"] = monkeypatch
    return state


def _run(state: dict[str, object], arguments: list[str]) -> int:
    """Run `cayu` with ``state["stderr"]`` as stderr.

    Pytest's own capture replaces ``sys.stderr`` when the test body starts, so the
    stream is attached here rather than in the fixture.
    """

    monkeypatch = state["monkeypatch"]
    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    monkeypatch.setattr(sys, "stderr", state["stderr"])
    return main(arguments)


def _stderr(state: dict[str, object]) -> str:
    stream = state["stderr"]
    assert isinstance(stream, io.StringIO)
    return stream.getvalue()


def test_notice_follows_the_command_once_a_day_in_one_session(
    pypi: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == f"{NOTICE}\nTo update, run `uv tool upgrade cayu`.\n"
    assert _run(pypi, ["version"]) == 0
    assert pypi["fetches"] == 1
    pypi["now"] = float(pypi["now"]) + DAY - 1
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi).count(NOTICE) == 1

    pypi["now"] = float(pypi["now"]) + 1
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi).count(NOTICE) == 2
    assert "available" not in capsys.readouterr().out


@pytest.mark.parametrize("variable", release_check.AGENT_SESSION_VARIABLES)
def test_every_agent_session_is_told(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variable: str
) -> None:
    for told, session in enumerate(["session-one", "session-two", "session-three"], start=1):
        monkeypatch.setenv(variable, session)
        for _ in range(2):
            assert _run(pypi, ["version"]) == 0
        assert _stderr(pypi).count(NOTICE) == told
    monkeypatch.setenv(variable, "session-one")
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi).count(NOTICE) == 3
    # Every session read the one cached answer, and none left its id behind.
    assert pypi["fetches"] == 1
    assert "session-one" not in (tmp_path / "cache" / "release-notices.json").read_text()


def test_a_session_hears_of_a_release_that_comes_out_while_it_runs(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "session-one")
    assert _run(pypi, ["version"]) == 0
    pypi["latest"] = "0.15.0"
    pypi["now"] = float(pypi["now"]) + release_check._PYPI_MAX_AGE_S
    for _ in range(2):
        assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi).count("cayu 0.15.0 is available") == 1


def test_a_session_without_an_id_is_its_terminal_or_its_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def session(
        stream: io.StringIO, environ: dict[str, str], *, terminal: int = 7, directory: str = "a"
    ) -> str:
        (tmp_path / directory).mkdir(exist_ok=True)
        monkeypatch.chdir(tmp_path / directory)
        monkeypatch.setattr(os, "getsid", lambda pid: terminal, raising=False)
        return release_check.notice_session(environ, stream=stream)

    screen, pipe = _Terminal(), io.StringIO()
    assert session(screen, {}) == session(screen, {}, directory="b")
    assert session(screen, {}) != session(screen, {}, terminal=8)
    # A harness may start each command in a session of its own, so off a terminal the
    # process session says nothing and the directory decides.
    assert session(pipe, {}) == session(pipe, {}, terminal=8)
    assert session(pipe, {}) != session(pipe, {}, directory="b")
    # An agent's id wins over both, and an agent run by another is a session of its own.
    outer = {"CLAUDE_CODE_SESSION_ID": "one"}
    assert session(pipe, outer) == session(screen, outer, terminal=8, directory="b")
    assert session(pipe, outer) != session(pipe, {**outer, "CODEX_THREAD_ID": "two"})
    monkeypatch.delattr(os, "getsid", raising=False)
    assert release_check.notice_session({}, stream=screen) == release_check.notice_session(
        {}, stream=pipe
    )


def test_notice_never_goes_to_stdout(
    pypi: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(pypi, ["version"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("cayu ")
    assert "available" not in out
    assert NOTICE in _stderr(pypi)


def test_notice_comes_after_the_command_output(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = _Terminal()
    monkeypatch.setattr(sys, "stdout", shared)
    pypi["stderr"] = shared
    assert _run(pypi, ["version"]) == 0
    output, notice = shared.getvalue().split(NOTICE)
    assert output.startswith("cayu ")
    assert notice == "\nTo update, run `uv tool upgrade cayu`.\n"


@pytest.mark.parametrize(
    "variable", [(release_check.NO_VERSION_CHECK_VARIABLE, "1"), ("CI", "true"), ("CI", "1")]
)
@pytest.mark.parametrize("terminal", [True, False])
def test_disabled_and_ci_do_not_ask_pypi(
    pypi: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    variable: tuple[str, str],
    terminal: bool,
) -> None:
    monkeypatch.setenv(*variable)
    pypi["stderr"] = _Terminal() if terminal else io.StringIO()
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == ""
    assert pypi["fetches"] == 0


def test_ci_false_still_checks(pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI", "false")
    assert _run(pypi, ["version"]) == 0
    assert NOTICE in _stderr(pypi)


def test_text_command_off_a_terminal_gets_the_sentence_on_stderr_once_a_day(
    pypi: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    pypi["stderr"] = io.StringIO()
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == f"{NOTICE}\nTo update, run `uv tool upgrade cayu`.\n"
    out = capsys.readouterr().out
    assert out.startswith("cayu ")
    assert "available" not in out
    # A second command the same day is silent and reads the cached answer.
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi).count(NOTICE) == 1
    assert "available" not in capsys.readouterr().out
    assert pypi["fetches"] == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ["serve"],
        ["serve", "--deployment-kind", "cloud", "--host", "0.0.0.0", "--port", "8000"],
        ["worker", "default"],
        ["worker", "default", "--until-idle"],
    ],
)
@pytest.mark.parametrize("terminal", [True, False])
def test_application_processes_get_no_notice_and_no_lookup(
    pypi: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    terminal: bool,
) -> None:
    stream = _Terminal() if terminal else io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    cache = release_check.release_cache_path()
    assert cache is not None
    cli._newer_release_notice(arguments)
    assert stream.getvalue() == ""
    assert pypi["fetches"] == 0
    # Skipped before the cache folder is even created.
    assert not cache.parent.exists()


@pytest.mark.parametrize("terminal", [True, False])
def test_an_operating_text_command_still_gets_the_notice(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    stream = _Terminal() if terminal else io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    cli._newer_release_notice(["task", "list"])
    assert stream.getvalue() == f"{NOTICE}\nTo update, run `uv tool upgrade cayu`.\n"
    assert pypi["fetches"] == 1


@pytest.mark.parametrize(
    ("arguments", "module", "runner", "form"),
    [
        # JSON Lines by default, with no flag on the command line.
        (["knowledge", "export"], "cayu.cli.knowledge", "run_knowledge", None),
        # JSON by default through the shared output options.
        (["session", "list"], "cayu.cli.session", "run_session", "json"),
        (["task", "list"], "cayu.cli.task", "run_task", "text"),
        (["task", "list", "--json"], "cayu.cli.task", "run_task", "json"),
        (["task", "list", "--jsonl"], "cayu.cli.task", "run_task", None),
        # JSON by declaration, with no output option at all.
        (
            ["agent", "bundle", "pack", "src", "--output", "out.cayu"],
            "cayu.cli.agent",
            "run_agent",
            "json",
        ),
        (["keys", "generate", "--keys-only"], "cayu.cli.keys", "run_keys", "json"),
        (["keys", "generate"], "cayu.cli.keys", "run_keys", "text"),
    ],
)
@pytest.mark.parametrize("terminal", [True, False])
def test_the_notice_follows_what_the_command_writes(
    pypi: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    module: str,
    runner: str,
    form: str | None,
    terminal: bool,
) -> None:
    monkeypatch.setattr(importlib.import_module(module), runner, lambda _args: 0)
    pypi["stderr"] = _Terminal() if terminal else io.StringIO()
    assert _run(pypi, arguments) == 0
    if form is None:
        assert _stderr(pypi) == ""
        assert pypi["fetches"] == 0
    elif form == "json":
        assert json.loads(_stderr(pypi))["cayu_notice"]["message"] == NOTICE
    else:
        assert _stderr(pypi) == f"{NOTICE}\nTo update, run `uv tool upgrade cayu`.\n"


@pytest.mark.parametrize(
    ("result", "form"),
    [
        ({"operation": "example"}, "json"),
        ({"operation": "example", "_cloud_streamed": True}, None),
    ],
)
def test_a_cloud_command_gets_the_notice_for_what_it_printed(
    pypi: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    result: dict[str, object],
    form: str | None,
) -> None:
    from cayu.cli import cloud as cloud_cli

    def execute(_arguments: object) -> dict[str, object]:
        answer = dict(result)
        if answer.pop("_cloud_streamed", False):
            note_output_kind("jsonl")
            print('{"line": 1}')
        return answer

    monkeypatch.setattr(cloud_cli, "_execute", execute)
    pypi["stderr"] = io.StringIO()
    assert _run(pypi, ["cloud", "whoami"]) == 0
    assert "available" not in capsys.readouterr().out
    if form is None:
        assert _stderr(pypi) == ""
        assert pypi["fetches"] == 0
    else:
        assert json.loads(_stderr(pypi))["cayu_notice"]["message"] == NOTICE


# Commands with no output option of their own that print text. A command that prints
# JSON or JSON Lines without one declares it with `set_defaults(_output_kind=...)`.
_TEXT_WITHOUT_AN_OUTPUT_OPTION = {
    "auth openai login",
    "auth openai logout",
    "auth openai status",
    "console",
    "dashboard eject",
    "dashboard parts",
    "dev postgres down",
    "dev postgres scratch",
    "eval cancel",
    "eval export",
    "eval package init",
    "eval rescore",
    "lambda-microvm sidecar export",
    "serve",
    "storage reset-aliases",
    "worker",
}


def _leaf_commands(
    parser: argparse.ArgumentParser, path: tuple[str, ...] = ()
) -> list[tuple[str, argparse.ArgumentParser]]:
    groups = [
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    ]
    if not groups:
        return [(" ".join(path), parser)]
    found: list[tuple[str, argparse.ArgumentParser]] = []
    for group in groups:
        seen: set[int] = set()
        for name, child in group.choices.items():
            if id(child) not in seen:
                seen.add(id(child))
                found.extend(_leaf_commands(child, (*path, name)))
    return found


def test_every_command_says_what_it_writes() -> None:
    # `cayu cloud` notes what it printed as it prints, so it is left out here.
    undeclared = set()
    for name, parser in _leaf_commands(cli._build_parser()):
        if name.split()[0] == "cloud":
            continue
        options = {option for action in parser._actions for option in action.option_strings}
        if (
            "--format" in options
            or "--json" in options
            or parser.get_default("_output_kind") is not None
        ):
            continue
        undeclared.add(name)
    assert undeclared == _TEXT_WITHOUT_AN_OUTPUT_OPTION


_CLOSED_READER = """
import sys
from types import SimpleNamespace

from cayu.cli import _release_check as release_check

release_check.install_method = lambda: "uv-tool"
release_check.notice_cache_path = lambda: SimpleNamespace(parent=None)
release_check._recent_notices = lambda path, now: {}
release_check._writable_directory = lambda directory: True
release_check.newer_release = lambda installed, environ: release_check.NewerRelease(
    installed="0.8.1", latest="0.14.0"
)
release_check.claim_notice = lambda path, session, latest: True
print("output", flush=True)
sys.stdin.readline()  # The reader closes stderr before this line arrives.
printed = release_check.print_newer_release_notice(["task", "list"], environ={})
print("printed" if printed else "not printed", flush=True)
"""


def test_a_reader_gone_from_stderr_keeps_the_exit_status(tmp_path: Path) -> None:
    script = tmp_path / "closed_reader.py"
    script.write_text(_CLOSED_READER)
    process = subprocess.Popen(
        [sys.executable, str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
    )
    assert process.stdin is not None and process.stdout is not None
    assert process.stderr is not None
    assert process.stdout.readline() == "output\n"
    process.stderr.close()
    process.stdin.write("go\n")
    process.stdin.close()
    assert process.stdout.read() == "not printed\n"
    assert process.wait(timeout=60) == 0


class _BrokenPipe(io.StringIO):
    def write(self, text: str) -> int:
        raise BrokenPipeError

    def flush(self) -> None:
        raise BrokenPipeError


def test_a_broken_stream_is_not_an_error(pypi: dict[str, object]) -> None:
    pypi["stderr"] = _BrokenPipe()
    assert _run(pypi, ["version"]) == 0
    assert pypi["fetches"] == 1


def test_missing_stderr_gets_nothing(
    pypi: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    pypi["stderr"] = None
    assert _run(pypi, ["version"]) == 0
    assert "available" not in capsys.readouterr().out
    assert pypi["fetches"] == 0


@pytest.mark.parametrize("latest", [None, "0.8.1", "0.8.0", "0.15.0rc1"])
def test_offline_or_on_the_latest_release_is_silent_and_retried_tomorrow(
    pypi: dict[str, object], latest: str | None
) -> None:
    pypi["latest"] = latest
    assert _run(pypi, ["version"]) == 0
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == ""
    assert pypi["fetches"] == 1

    pypi["latest"] = "0.14.0"
    pypi["now"] = float(pypi["now"]) + DAY
    assert _run(pypi, ["version"]) == 0
    assert NOTICE in _stderr(pypi)


def test_a_failing_lookup_never_breaks_the_command(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(etag: str | None) -> release_check.ReleaseAnswer | None:
        raise RuntimeError("boom")

    monkeypatch.setattr(release_check, "fetch_latest_release", broken)
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == ""


@pytest.mark.parametrize(
    "arguments",
    [
        ["session", "list", "--json"],
        ["session", "list", "--format", "json"],
        ["cloud", "service", "status", "--json"],
        ["check", "--json=true"],
    ],
)
@pytest.mark.parametrize("terminal", [True, False])
def test_json_output_gets_one_machine_readable_notice_on_stderr(
    pypi: dict[str, object], arguments: list[str], terminal: bool
) -> None:
    stream = _Terminal() if terminal else io.StringIO()
    assert release_check.print_newer_release_notice(arguments, stream=stream) is True
    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "cayu_notice": {
            "kind": "newer_release",
            "installed": "0.8.1",
            "latest": "0.14.0",
            "install_method": "uv-tool",
            "message": NOTICE,
            "upgrade": "To update, run `uv tool upgrade cayu`.",
        }
    }
    # Once a day, like the terminal notice.
    assert release_check.print_newer_release_notice(arguments, stream=stream) is False
    assert pypi["fetches"] == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ["session", "events", "--jsonl"],
        ["session", "list", "--format=jsonl"],
        ["session", "list", "--format", "jsonl"],
    ],
)
def test_a_stream_of_json_records_gets_no_notice(
    pypi: dict[str, object], arguments: list[str]
) -> None:
    stream = io.StringIO()
    assert release_check.print_newer_release_notice(arguments, stream=stream) is False
    assert stream.getvalue() == ""
    assert pypi["fetches"] == 0


@pytest.mark.parametrize(
    "variable", [(release_check.NO_VERSION_CHECK_VARIABLE, "1"), ("CI", "true")]
)
def test_json_output_notice_is_off_when_disabled_or_in_ci(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch, variable: tuple[str, str]
) -> None:
    monkeypatch.setenv(*variable)
    stream = io.StringIO()
    assert (
        release_check.print_newer_release_notice(["session", "list", "--json"], stream=stream)
        is False
    )
    assert stream.getvalue() == ""
    assert pypi["fetches"] == 0


@pytest.mark.parametrize(
    "arguments",
    [
        ["session", "list"],
        ["session", "list", "--format", "table"],
        ["agent", "run", "--", "--json"],
        ["knowledge", "add", "notes.json"],
    ],
)
def test_other_output_is_not_mistaken_for_json(arguments: list[str]) -> None:
    assert release_check.requests_json_output(arguments) is False


def test_version_json_always_reports_a_newer_release(
    pypi: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    for _ in range(2):
        assert _run(pypi, ["version", "--json"]) == 0
        document = json.loads(capsys.readouterr().out)
        assert document["schema_version"] == "1"
        assert document["install_method"] == "uv-tool"
        assert document["newer_release"]["latest"] == "0.14.0"
    # Both answers came from one lookup and the cached answer, and nothing went to stderr.
    assert pypi["fetches"] == 1
    assert _stderr(pypi) == ""


def test_version_json_on_the_latest_release_says_none(
    pypi: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    pypi["latest"] = "0.8.1"
    assert _run(pypi, ["version", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["newer_release"] is None


def test_version_json_never_fails_on_a_broken_lookup(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(etag: str | None) -> release_check.ReleaseAnswer | None:
        raise RuntimeError("boom")

    monkeypatch.setattr(release_check, "fetch_latest_release", broken)
    assert _run(pypi, ["version", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["newer_release"] is None


def test_cayu_new_prints_only_its_own_notice(
    pypi: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scaffold_cli, "_cayu_source_checkout", lambda: None)
    monkeypatch.setattr(scaffold_cli, "_installed_cayu_version", lambda: "0.8.1")
    assert _run(pypi, ["new", "proj", "--dir", str(tmp_path), "--dry-run"]) == 0
    assert _stderr(pypi).count("0.14.0 is available") == 1
    assert f"cayu new: {NOTICE}" in _stderr(pypi)


@pytest.mark.parametrize(
    ("method", "hint"),
    [
        (
            "project",
            "This project's cayu requirement decides its version. To move it to the new "
            "release, allow it in pyproject.toml if the requirement excludes it, then run "
            "`uv lock --upgrade-package cayu` and `uv sync`.",
        ),
        ("uv-tool", "To update, run `uv tool upgrade cayu`."),
        ("uvx", "To run the latest release, use `uvx cayu@latest`."),
        ("unknown", "To update, upgrade the cayu package the way you installed it."),
    ],
)
def test_each_install_method_gets_its_own_hint(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch, method: str, hint: str
) -> None:
    monkeypatch.setattr(release_check, "install_method", lambda: method)
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == f"{NOTICE}\n{hint}\n"


def test_a_source_checkout_does_not_ask_pypi(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(release_check, "install_method", lambda: "source")
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == ""
    assert pypi["fetches"] == 0


def test_another_command_holding_the_claim_wins(pypi: dict[str, object], tmp_path: Path) -> None:
    lock = tmp_path / "cache" / "release-notices.json.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == ""
    assert lock.exists()


def test_a_stale_claim_is_cleared_for_the_next_command(
    pypi: dict[str, object], tmp_path: Path
) -> None:
    lock = tmp_path / "cache" / "release-notices.json.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()
    os.utime(lock, (0, 0))
    pypi["now"] = 10_000.0
    assert _run(pypi, ["version"]) == 0
    assert not lock.exists()
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi).count(NOTICE) == 1


def test_racing_commands_win_one_claim(tmp_path: Path) -> None:
    path = tmp_path / "release-notices.json"
    racers = 16
    barrier = threading.Barrier(racers)
    won: list[bool] = []

    def claim() -> None:
        barrier.wait()
        won.append(release_check.claim_notice(path, session="s", latest="0.14.0", now=100.0))

    threads = [threading.Thread(target=claim) for _ in range(racers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert won.count(True) == 1
    assert not path.with_name("release-notices.json.lock").exists()


def test_a_claim_is_won_once_a_day_for_each_session_and_release(tmp_path: Path) -> None:
    path = tmp_path / "release-notices.json"

    def claim(session: str, latest: str, now: float) -> bool:
        return release_check.claim_notice(path, session=session, latest=latest, now=now)

    assert claim("one", "0.14.0", 100.0) is True
    assert claim("two", "0.14.0", 200.0) is True
    assert claim("one", "0.14.0", 100.0 + DAY - 1) is False
    assert claim("one", "0.15.0", 100.0 + DAY - 1) is True
    assert claim("two", "0.14.0", 200.0 + DAY) is True
    # A notice older than a day is dropped, so the record doesn't grow with old sessions.
    assert claim("three", "0.15.0", 300.0 + 2 * DAY) is True
    assert list(json.loads(path.read_text())["sessions"]) == ["three"]
    path.write_text("not json")
    assert claim("three", "0.15.0", 400.0 + 2 * DAY) is True
    assert not path.with_name("release-notices.json.lock").exists()


def test_an_unwritable_cache_shows_nothing(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("")
    monkeypatch.setattr(release_check, "release_cache_path", lambda: blocker / "release-check.json")
    assert _run(pypi, ["version"]) == 0
    assert _stderr(pypi) == ""
    # Nothing could be cached, so asking PyPI would repeat on every command.
    assert pypi["fetches"] == 0


# Exit codes ---------------------------------------------------------------


def test_a_failing_command_keeps_its_exit_code(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_run_version", lambda _args: 3)
    assert _run(pypi, ["version"]) == 3
    assert NOTICE in _stderr(pypi)


@pytest.mark.parametrize("code", [0, 4, "stopped"])
def test_a_command_exiting_through_system_exit_keeps_its_code(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch, code: int | str
) -> None:
    def exits(_args: object) -> int:
        raise SystemExit(code)

    monkeypatch.setattr(cli, "_run_version", exits)
    with pytest.raises(SystemExit) as exited:
        _run(pypi, ["version"])
    assert exited.value.code == code
    assert NOTICE in _stderr(pypi)


def test_a_usage_error_keeps_exit_code_two(pypi: dict[str, object]) -> None:
    with pytest.raises(SystemExit) as exited:
        _run(pypi, ["no-such-command"])
    assert exited.value.code == 2


def test_a_crash_propagates_without_waiting_for_pypi(
    pypi: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    def crashes(_args: object) -> int:
        raise RuntimeError("crash")

    monkeypatch.setattr(cli, "_run_version", crashes)
    with pytest.raises(RuntimeError, match="crash"):
        _run(pypi, ["version"])
    assert pypi["fetches"] == 0


# Install method detection --------------------------------------------------


@pytest.fixture
def site_package(tmp_path: Path) -> Path:
    package = tmp_path / "lib" / "python3.12" / "site-packages" / "cayu"
    package.mkdir(parents=True)
    return package


def _environment(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "pyvenv.cfg").write_text("home = /usr/bin\nuv = 0.9.0\n")
    return path


def test_detects_a_uv_tool_install(tmp_path: Path, site_package: Path) -> None:
    prefix = _environment(tmp_path / "share" / "uv" / "tools" / "cayu")
    (prefix / "uv-receipt.toml").write_text('[tool]\nrequirements = [{ name = "cayu" }]\n')
    assert release_check.install_method(prefix=prefix, package_dir=site_package) == "uv-tool"


def test_a_uv_tool_for_another_package_is_not_cayus(tmp_path: Path, site_package: Path) -> None:
    prefix = _environment(tmp_path / "share" / "uv" / "tools" / "other")
    (prefix / "uv-receipt.toml").write_text('[tool]\nrequirements = [{ name = "other" }]\n')
    assert release_check.install_method(prefix=prefix, package_dir=site_package) == "unknown"


def test_detects_uvx(tmp_path: Path, site_package: Path) -> None:
    prefix = _environment(tmp_path / "cache" / "uv" / "archive-v0" / "Xy3kQ9")
    assert release_check.install_method(prefix=prefix, package_dir=site_package) == "uvx"


@pytest.mark.parametrize(
    "pyproject",
    [
        '[project]\nname = "app"\ndependencies = ["cayu[postgres,server]==0.16.1"]\n',
        '[project]\nname = "app"\ndependencies = ["Cayu>=0.16"]\n',
        '[project]\nname = "app"\n[dependency-groups]\ndev = ["cayu==0.16.1"]\n',
        '[project]\nname = "app"\n[project.optional-dependencies]\nagents = ["cayu"]\n',
        "[tool.uv]\ndev-dependencies = [\"cayu ; python_version >= '3.11'\"]\n",
    ],
)
def test_detects_a_uv_project_dependency(
    tmp_path: Path, site_package: Path, pyproject: str
) -> None:
    project = tmp_path / "app"
    prefix = _environment(project / ".venv")
    (project / "pyproject.toml").write_text(pyproject)
    (project / "uv.lock").write_text("")
    assert release_check.install_method(prefix=prefix, package_dir=site_package) == "project"


@pytest.mark.parametrize(
    ("pyproject", "lock"),
    [
        ('[project]\nname = "app"\ndependencies = ["cayu==0.16.1"]\n', False),
        ('[project]\nname = "app"\ndependencies = ["cayu-extras"]\n', True),
        ("not toml [", True),
    ],
)
def test_other_projects_fall_back_to_the_generic_hint(
    tmp_path: Path, site_package: Path, pyproject: str, lock: bool
) -> None:
    project = tmp_path / "app"
    prefix = _environment(project / ".venv")
    (project / "pyproject.toml").write_text(pyproject)
    if lock:
        (project / "uv.lock").write_text("")
    assert release_check.install_method(prefix=prefix, package_dir=site_package) == "unknown"


def test_a_package_outside_site_packages_is_a_source_checkout(tmp_path: Path) -> None:
    package = tmp_path / "src" / "cayu"
    package.mkdir(parents=True)
    prefix = _environment(tmp_path / ".venv")
    assert release_check.install_method(prefix=prefix, package_dir=package) == "source"


def test_a_claim_reads_the_clock_once_it_holds_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A command whose lookup started first but finished last must not record an
    # earlier time than the command that already showed the notice.
    path = tmp_path / "release-notices.json"
    clock = [100.1]
    monkeypatch.setattr(release_check, "time", SimpleNamespace(time=lambda: clock[0]))
    assert release_check.claim_notice(path, session="s", latest="0.14.0") is True
    clock[0] = 100.2
    assert release_check.claim_notice(path, session="s", latest="0.14.0") is False
