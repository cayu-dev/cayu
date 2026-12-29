"""An `--application` command never writes its answer over a file it signs in with."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_auth import CloudAuthError

_CHANGED = ["knowledge", "changed", "file", "docs/returns.md", "--deadline-seconds", "1"]
_DROPPED = ["knowledge", "drop-duplicates", "k", "--of", "j", "--operation-id", "drop-1"]
_COMMANDS = {
    "opens its output itself": _CHANGED,
    "has no check of its own": ["inbox", "list"],
    "changes something": ["task", "delete", "task-1"],
    "checks the login first": ["task", "list"],
}


@pytest.fixture
def sign_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A context chosen with `cayu cloud context use`, and the files beside it."""

    folder = tmp_path / "cloud"
    folder.mkdir()
    files = {
        "chosen context": tmp_path / "context.json",
        "key file": tmp_path / "key",
        "selection": folder / "config.json",
        "saved login": folder / "auth.json",
    }
    context = {"schema_version": 1, "status": "ready", "api_key_file": "key"}
    # Nothing listens there, so a command that isn't refused fails without a server.
    files["chosen context"].write_text(json.dumps({**context, "api_url": "http://127.0.0.1:9"}))
    files["key file"].write_text("fake")
    files["saved login"].write_text("{}")
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(files["selection"]))
    for name in ("CAYU_CLOUD_AUTH", "CAYU_CLOUD_CONTEXT", "CAYU_CLOUD_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    assert main(["cloud", "context", "use", str(files["chosen context"])]) == 0
    return files


def _refused(command: list[str], output: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = output.read_bytes()
    capsys.readouterr()
    assert main([*command, "--application", "my-agent", "--output", str(output)]) == 1
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == before


@pytest.mark.parametrize("command", _COMMANDS.values(), ids=_COMMANDS)
def test_no_file_of_the_sign_in_is_written(
    command: list[str],
    sign_in: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for file in sign_in.values():
        _refused(command, file, capsys)
    link = tmp_path / "link.json"
    link.symlink_to(sign_in["chosen context"])
    _refused(command, link, capsys)


@pytest.mark.parametrize("command", _COMMANDS.values(), ids=_COMMANDS)
def test_the_context_and_key_file_the_environment_names_are_kept(
    command: list[str],
    sign_in: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    named = tmp_path / "named.json"
    named.write_bytes(sign_in["chosen context"].read_bytes())
    monkeypatch.setenv("CAYU_CLOUD_CONTEXT", str(named))
    _refused(command, named, capsys)
    key = tmp_path / "named-key"
    key.write_text("fake")
    monkeypatch.setenv("CAYU_CLOUD_API_KEY_FILE", str(key))
    _refused(command, key, capsys)


@pytest.mark.parametrize("command", _COMMANDS.values(), ids=_COMMANDS)
def test_a_sign_in_through_the_portal_is_kept(
    command: list[str],
    sign_in: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # What `cayu cloud login --api-url` writes: the login it names stays absent.
    context = json.loads(sign_in["chosen context"].read_text())
    del context["api_key_file"]
    context |= {"login_file": "auth.json", "cli_session_file": "cli-session.json"}
    sign_in["chosen context"].write_text(json.dumps(context))
    session = tmp_path / "cli-session.json"
    session.write_text('{"kept": true}')
    _refused(command, session, capsys)


def _piped(text: str) -> str:
    """The path of a pipe that holds ``text`` and can be read once."""

    reading, writing = os.pipe()
    os.write(writing, text.encode())
    os.close(writing)
    return f"/dev/fd/{reading}"


@pytest.mark.skipif(not Path("/dev/fd").is_dir(), reason="needs /dev/fd")
@pytest.mark.parametrize("command", _COMMANDS.values(), ids=_COMMANDS)
def test_the_key_file_of_a_piped_context_is_kept(
    command: list[str],
    sign_in: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    context = json.loads(sign_in["chosen context"].read_text())
    context["api_key_file"] = str(sign_in["key file"])
    _refused([*command, "--context", _piped(json.dumps(context))], sign_in["key file"], capsys)

    # Another output leaves the pipe's text for signing in, which would find it empty.
    signed_in = []
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, context, **_kwargs: signed_in.append(context) or _no_cloud(),
    )
    report = tmp_path / "report.json"
    piped = ["--context", _piped(json.dumps(context)), "--output", str(report)]
    assert main([*command, "--application", "my-agent", *piped]) == 1
    assert signed_in == [context]


def _no_cloud() -> None:
    raise CloudAuthError("login_required", "No Cloud here.")


def test_an_output_may_begin_with_a_tilde(
    sign_in: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for command in _COMMANDS.values():
        Path("~report.json").unlink(missing_ok=True)
        assert main([*command, "--application", "my-agent", "--output", "~report.json"]) == 1
        assert Path("~report.json").exists()


def test_the_refusal_says_why_and_another_file_is_written(
    sign_in: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    changing = (["task", "delete", "t"], ["knowledge", "confirm", "k", "--revision", "1"])
    for refused in (_CHANGED, *changing, _DROPPED):
        output = ["--application", "my-agent", "--output", str(sign_in["chosen context"])]
        assert main([*refused, *output]) == 1
        assert "output must not refer to an input file" in capsys.readouterr().err

    command = [*_CHANGED, "--application", "my-agent", "--json", "--output"]

    report = tmp_path / "report.json"
    assert main([*command, str(report)]) == 1
    assert "error" in json.loads(report.read_text(encoding="utf-8"))
