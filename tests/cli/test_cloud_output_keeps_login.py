"""`cayu cloud` never writes a download or report over a file it signs in with."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import _cloud_login_files, main

cloud = _cloud

_AGENT = ("--application", "my-agent")
_COMMANDS = {
    "console source": ["console", "source", "stp_1"],
    "data get": ["data", "get", "report.json", *_AGENT, "--force"],
    "database dump": ["database", "dump", *_AGENT, "--force"],
    "email messages save": ["email", "messages", "save", "mail-1", "text", *_AGENT, "--force"],
    "eval run": ["eval", "run", *_AGENT],
    "eval run on the live Agent": ["eval", "run", *_AGENT, "--on", "live", "--corpus", "c.json"],
}


@pytest.fixture
def sign_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Each file signing in reads, by what a refusal calls it."""

    folder = tmp_path / "cloud"
    folder.mkdir()
    files = {
        "the Cloud selection": folder / "config.json",
        "the Cloud context": tmp_path / "context.json",
        "the Cloud API key file": tmp_path / "key",
        "the Cloud sign-in": tmp_path / "portal.json",
        "the Cloud login": folder / "auth.json",
    }
    context = {
        "schema_version": 1,
        "status": "ready",
        # Nothing listens there, so a command that isn't refused fails without a server.
        "api_url": "http://127.0.0.1:9",
        "api_key_file": "key",
        "cli_session_file": "portal.json",
    }
    for file in files.values():
        file.write_text("{}")
    files["the Cloud context"].write_text(json.dumps(context))
    selection = {"schema_version": 1, "active_context": str(files["the Cloud context"])}
    files["the Cloud selection"].write_text(json.dumps(selection))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(files["the Cloud selection"]))
    for name in ("CAYU_CLOUD_API_KEY", "CAYU_CLOUD_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    return files


def _refused(
    command: list[str], output: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = output.read_bytes()
    capsys.readouterr()
    assert main(["cloud", *command, "--output", str(output)]) == 2
    printed = capsys.readouterr()
    assert f"--output and {name} name the same file." in printed.out + printed.err
    assert output.read_bytes() == before


@pytest.mark.parametrize("command", _COMMANDS.values(), ids=_COMMANDS)
def test_no_file_of_the_sign_in_is_replaced(
    command: list[str], sign_in: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    for name, file in sign_in.items():
        _refused(command, file, name, capsys)


def test_the_context_and_key_file_named_for_one_command_are_kept(
    sign_in: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = ["console", "source", "stp_1"]
    named = tmp_path / "named.json"
    named.write_bytes(sign_in["the Cloud context"].read_bytes())
    _refused(["--context", str(named), *source], named, "the Cloud context", capsys)
    monkeypatch.setenv("CAYU_CLOUD_CONTEXT", str(named))
    _refused(source, named, "the Cloud context", capsys)
    key = tmp_path / "named-key"
    key.write_text("fake")
    _refused(["--api-key-file", str(key), *source], key, "the Cloud API key file", capsys)


@pytest.mark.skipif(not Path("/dev/fd").is_dir(), reason="needs /dev/fd")
def test_the_key_file_of_a_piped_context_is_kept(
    cloud, sign_in: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", "/v1/console/projects/stp_1/source"): httpx.Response(200, content=b"archive")})
    key = sign_in["the Cloud API key file"]
    context = json.loads(sign_in["the Cloud context"].read_text())
    context["api_key_file"] = str(key)

    def source() -> list[str]:
        reading, writing = os.pipe()
        os.write(writing, json.dumps(context).encode())
        os.close(writing)
        return ["--context", f"/dev/fd/{reading}", "console", "source", "stp_1"]

    _refused(source(), key, "the Cloud API key file", capsys)
    # The check leaves the pipe's text for signing in, which would find it empty.
    other = tmp_path / "source.tar.gz"
    assert main(["cloud", *source(), "--output", str(other)]) == 0
    assert other.read_bytes() == b"archive"


@pytest.mark.parametrize(
    "command",
    [
        ["deployment", "source", "dep_1", *_AGENT],
        ["deployment", "sbom", "dep_1", *_AGENT],
        ["bundle", "no-project"],
    ],
    ids=["deployment source", "deployment sbom", "bundle"],
)
def test_a_command_that_only_makes_a_new_file_looks_for_no_login(
    command: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def looked(*_args: object) -> None:
        raise AssertionError("looked for the login")

    monkeypatch.setattr(_cloud_login_files, "cloud_login_files", looked)
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "none.json"))
    # Without a login or a project they fail, after the check.
    assert main(["cloud", *command, "--output", str(tmp_path / "new")]) == 2


def test_an_output_is_read_as_the_command_opens_it(
    sign_in: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No user has this name: only a command that expands `~` could mind.
    get = ["cloud", *_COMMANDS["data get"], "--output", "~no such user.csv"]
    assert main(get) == 2
    printed = capsys.readouterr()
    assert "name the same file" not in printed.out + printed.err

    monkeypatch.setenv("HOME", str(tmp_path))
    assert main(["cloud", *_COMMANDS["console source"], "--output", "~/key"]) == 2
    printed = capsys.readouterr()
    assert "--output and the Cloud API key file name the same file." in printed.out + printed.err


def test_a_download_leaves_the_context_and_writes_another_file(
    cloud, sign_in: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {("GET", "/v1/console/projects/stp_1/source"): httpx.Response(200, content=b"archive")}
    )
    # The fixture has a configuration of its own; choose the context for these commands.
    chosen = sign_in["the Cloud context"]
    source = ["--context", str(chosen), "console", "source", "stp_1"]
    _refused(source, chosen, "the Cloud context", capsys)
    assert fake.requests == []

    other = tmp_path / "source.tar.gz"
    other.write_bytes(b"older")
    assert main(["cloud", *source, "--output", str(other)]) == 0
    assert other.read_bytes() == b"archive"
