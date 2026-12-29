"""A command's output never replaces a SQLite database."""

from __future__ import annotations

import asyncio
import errno
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from cayu.cli import _doctor_publisher, _eval_run_summaries, main
from cayu.cli._eval_output import prepare_output_files, write_results
from cayu.cli._output import OutputIsDatabase, output_destination, refuse_database_output
from cayu.cli.evals import _write_or_print
from cayu.storage.sqlite import SQLiteSessionStore

SAID = "is a SQLite database or one of its files"


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "cayu.db"

    async def create() -> None:
        store = SQLiteSessionStore(path)
        try:
            await store.list_sessions()
        finally:
            await store.close()

    asyncio.run(create())
    assert path.read_bytes().startswith(b"SQLite format 3")
    return path


@pytest.mark.parametrize(
    "command",
    [
        ["session", "list"],
        ["storage", "status"],
        ["storage", "export"],
        ["storage", "watchers"],
        ["storage", "migrate"],
    ],
    ids=" ".join,
)
def test_a_command_leaves_the_database_it_reads_as_it_was(database, capsys, command) -> None:
    before = database.read_bytes()
    assert main([*command, "--sqlite", str(database), "--output", str(database)]) == 1
    assert SAID in "".join(capsys.readouterr())
    assert database.read_bytes() == before


def test_a_database_the_command_does_not_read_is_kept_too(database, tmp_path, capsys) -> None:
    other = tmp_path / "other.db"
    other.write_bytes(database.read_bytes())
    before = other.read_bytes()
    assert main(["session", "list", "--sqlite", str(database), "-o", str(other)]) == 1
    assert SAID in capsys.readouterr().err
    assert other.read_bytes() == before


@pytest.mark.parametrize("header", ["present", "zeroed"])
@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
@pytest.mark.parametrize("form", ["name", "link", "link to a link", "folder link", "hard link"])
def test_every_file_and_name_of_a_database_is_refused(
    database, tmp_path, suffix, form, header
) -> None:
    if form == "hard link" and header == "zeroed":
        pytest.skip("Neither its name nor what it holds says what it is.")
    kept = {
        "": database.read_bytes(),
        "-wal": bytes.fromhex("377f0682") + b"pages",
        "-shm": (3007000).to_bytes(4, sys.byteorder) + bytes(4) + b"index",
        "-journal": bytes.fromhex("d9d505f920a163d7") + b"pages",
    }
    path = Path(f"{database}{suffix}")
    content = kept[suffix] if header == "present" else bytes(16) + kept[suffix][16:]
    path.write_bytes(content)
    named = path
    if form == "folder link":
        folder = tmp_path / "folder"
        folder.symlink_to(tmp_path, target_is_directory=True)
        named = folder / path.name
    elif form != "name":
        named = tmp_path / "report.json"
        if form == "hard link":
            os.link(path, named)
        elif form == "link":
            named.symlink_to(path.name)
        else:
            (tmp_path / "between").symlink_to(path)
            named.symlink_to("between")
    # Only the command that uses it can tell a database that lost its header.
    known = database if suffix == "" and header == "zeroed" else None
    with (
        pytest.raises(OutputIsDatabase, match=SAID),
        output_destination(str(named), database=known),
    ):
        pass
    assert path.read_bytes() == content


def test_a_name_sqlite_would_use_is_refused_before_the_file_exists(database, tmp_path) -> None:
    journal = Path(f"{database}-journal")
    link = tmp_path / "report.json"
    link.symlink_to(journal)
    for named in (journal, link):
        with pytest.raises(OutputIsDatabase):
            refuse_database_output(named)
    assert not journal.exists()


@pytest.mark.parametrize("command", [["objectives", "validate"], ["metrics", "list"]])
def test_a_project_report_does_not_replace_a_journal(database, tmp_path, capsys, command) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "example"\nversion = "1"\n')
    journal = Path(f"{database}-journal")
    journal.write_bytes(bytes(16))
    link = tmp_path / "report.json"
    link.symlink_to(journal)
    assert main([*command, str(project), "--output", str(link)]) == 2
    assert SAID in capsys.readouterr().err
    assert journal.read_bytes() == bytes(16)
    # Nor one that isn't there yet.
    journal.unlink()
    assert main([*command, str(project), "--output", str(link)]) == 2
    assert SAID in capsys.readouterr().err
    assert not journal.exists()


@pytest.mark.parametrize("command", [["objectives", "validate"], ["metrics", "list"]])
def test_a_project_report_is_not_written_past_a_missing_folder(tmp_path, capsys, command) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "example"\nversion = "1"\n')
    report = tmp_path / "report.json"
    report.write_text("older")
    link = tmp_path / "link"
    link.symlink_to("missing/../report.json")
    for output in (f"{tmp_path}/missing/../report.json", str(link)):
        assert main([*command, str(project), "--output", output]) == 2
        assert "could not write output" in capsys.readouterr().err
        assert report.read_text() == "older"


@pytest.mark.parametrize("failure", ["unreadable link", "loop"])
def test_a_link_that_cannot_be_followed_is_not_written(tmp_path, monkeypatch, failure) -> None:
    report = tmp_path / "report.json"
    report.write_text("older")
    link = tmp_path / "link"
    link.symlink_to(report if failure == "unreadable link" else link)
    if failure == "unreadable link":

        def deny(*_args, **_kwargs):
            raise PermissionError("cannot read the link")

        monkeypatch.setattr(os, "readlink", deny)
    with pytest.raises(OSError), output_destination(str(link)):
        pass
    assert report.read_text() == "older"


@pytest.mark.parametrize("name", ["report.json", "notes-wal", "new.json"])
def test_any_other_file_is_written(database, tmp_path, name) -> None:
    output = tmp_path / name
    if name != "new.json":
        output.write_text("older")
    assert main(["session", "list", "--sqlite", str(database), "-o", str(output)]) == 0
    assert "older" not in output.read_text()


def test_an_output_that_can_only_be_written_is_written(tmp_path) -> None:
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    report = tmp_path / "report.json"
    report.write_text("older")
    report.chmod(0o200)
    try:
        for named in (pipe, report, Path("/dev/null")):
            with output_destination(str(named)):
                print("{}")
        assert os.read(reader, 100) == b"{}\n"
    finally:
        os.close(reader)
    report.chmod(0o600)
    assert report.read_text() == "{}\n"


@pytest.mark.parametrize("kind", ["pipe", "file"])
def test_the_standard_output_can_be_named(tmp_path, kind) -> None:
    code = (
        "from cayu.cli._output import output_destination\n"
        "with output_destination('/dev/stdout'): print('{}')"
    )
    report = tmp_path / "report.json"
    with report.open("wb") as stream:
        stdout = subprocess.PIPE if kind == "pipe" else stream
        ran = subprocess.run([sys.executable, "-c", code], stdout=stdout, check=True)
    assert (ran.stdout if kind == "pipe" else report.read_bytes()) == b"{}\n"


#: How each output below is named: the file it leads to, and whether the command knows the
#: database.
LOOKS = {
    "a database": ("cayu.db", False),
    "a link to one": ("cayu.db", False),
    "a journal": ("cayu.db-journal", False),
    "a link to a journal": ("cayu.db-journal", False),
    "the damaged database of the command": ("damaged.db", True),
    "a hard link to its journal": ("damaged.db-journal", True),
    "a report": ("report.json", True),
    "a link to a report": ("report.json", True),
}


@pytest.mark.parametrize("error", [errno.EIO, errno.EACCES, errno.ENOTDIR])
@pytest.mark.parametrize("look", LOOKS)
def test_nothing_is_written_when_any_part_of_the_look_fails(
    database, tmp_path, monkeypatch, look, error
) -> None:
    name, known = LOOKS[look]
    file = tmp_path / name
    if name != "cayu.db":
        file.write_bytes(bytes(100))
    damaged = tmp_path / "damaged.db"
    damaged.write_bytes(bytes(100))
    before = file.read_bytes()
    named = file
    if "link" in look:
        named = tmp_path / "output"
        os.link(file, named) if "hard" in look else named.symlink_to(file)
    calls: list[str] = []
    fail_at = None

    def fails(owner, name):
        real = getattr(owner, name)

        def call(*args, **kwargs):
            if name == "open" and args[1:2] == ("w",):
                return real(*args, **kwargs)
            calls.append(name)
            if len(calls) == fail_at:
                raise OSError(error, os.strerror(error))
            found = real(*args, **kwargs)
            if name == "open":
                read = found.read

                def reads(*size):
                    calls.append("read")
                    if len(calls) == fail_at:
                        raise OSError(error, os.strerror(error))
                    return read(*size)

                return closing(SimpleNamespace(read=reads, close=found.close))
            return found

        monkeypatch.setattr(owner, name, call)

    for owner, attribute in (
        (Path, "stat"),
        (Path, "open"),
        (os, "readlink"),
        (os.path, "realpath"),
    ):
        fails(owner, attribute)

    def write() -> None:
        with output_destination(str(named), database=damaged if known else None):
            print("{}")

    if "report" not in look:
        with pytest.raises(OutputIsDatabase):
            write()
    else:
        refuse_database_output(named, damaged)
    made = calls.copy()
    assert {"stat", "open", "read", "realpath"} <= set(made) or look != "a report"
    for fail_at in range(1, len(made) + 1):
        calls.clear()
        with pytest.raises(OSError) as raised:
            write()
        assert raised.value.errno == error, made[fail_at - 1]
        assert calls == made[:fail_at]
        assert file.read_bytes() == before, made[fail_at - 1]
    refuse_database_output("/dev/null")


def test_eval_result_files_are_checked_before_a_trial_and_when_written(database) -> None:
    before = database.read_bytes()
    for option in ("--output", "--html-output"):
        with pytest.raises(ValueError, match=f"{option} can't be written: .*{SAID}"):
            prepare_output_files((option, str(database)))
    with pytest.raises(OutputIsDatabase):
        _write_or_print("{}", str(database))
    assert database.read_bytes() == before


def test_a_support_bundle_does_not_replace_a_database(database, monkeypatch) -> None:
    before = database.read_bytes()
    monkeypatch.setattr(_doctor_publisher, "_silence_worker_side_channels", lambda: None)
    monkeypatch.setattr(
        _doctor_publisher,
        "write_support_bundle_atomic",
        lambda *_args, **_kwargs: pytest.fail("the database would be replaced"),
    )
    with pytest.raises(SystemExit):
        _doctor_publisher._doctor_publisher_entry(str(database), b"bundle", "staging")
    assert database.read_bytes() == before


def test_the_files_sqlite_writes_are_recognized_by_what_they_hold(tmp_path) -> None:
    path = tmp_path / "live.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE notes (text)")
        for number, suffix in enumerate(("", "-wal", "-shm")):
            link = tmp_path / f"report-{number}.json"
            os.link(f"{path}{suffix}", link)
            with pytest.raises(OutputIsDatabase):
                refuse_database_output(link)


@pytest.mark.parametrize(
    "command", [["storage", "watchers"], ["storage", "status"], ["session", "list"]]
)
@pytest.mark.parametrize("suffix", ["", "-shm"])
def test_the_database_a_command_names_is_kept_whatever_it_holds(
    tmp_path, capsys, command, suffix
) -> None:
    damaged = tmp_path / "damaged.db"
    damaged.write_bytes(b"no header any more")
    file = Path(f"{damaged}{suffix}")
    file.write_bytes(b"no header any more")
    link = tmp_path / "report.json"
    os.link(file, link)
    assert main([*command, "--sqlite", str(damaged), "-o", str(link)]) == 1
    assert SAID in "".join(capsys.readouterr())
    assert file.read_bytes() == b"no header any more"


def test_a_store_made_during_an_eval_run_is_kept(database, tmp_path, capsys) -> None:
    before = database.read_bytes()
    written = write_results(
        "{}",
        output=str(tmp_path / "result.json"),
        html_output=str(database),
        render_html=lambda: "<html></html>",
        write=_write_or_print,
    )
    assert not written
    assert SAID in capsys.readouterr().err
    assert database.read_bytes() == before


def test_summaries_are_not_rebuilt_for_an_output_that_is_refused(database, monkeypatch) -> None:
    before = database.read_bytes()
    monkeypatch.setattr(
        _eval_run_summaries, "_open_store", lambda *_args, **_kwargs: pytest.fail("opened")
    )
    command = ["eval", "runs", "rebuild-summaries", "--write", "--sqlite", str(database)]
    with pytest.raises(SystemExit, match=SAID):
        main([*command, "-o", str(database)])
    assert database.read_bytes() == before
