"""`cayu data-move run` and `settle` with a whole data move, and the record they keep."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest

from cayu._whole_data_move_runs import WholeRun, WholeRunFiles, redacted
from cayu.app_database import AppDatabase, AppRevision
from cayu.app_database.revisions import scalars
from cayu.cli import main
from cayu.whole_data_moves import same_database, settle_whole_data_move

pytestmark = pytest.mark.store_semantics

KEPT, UNDONE, NOT_KNOWN = 0, 3, 4
PASSWORD = "not/a@real-pass"

MOVE = """
import contextlib, os, signal
from cayu.app_database import AppDatabase
from cayu.whole_data_moves import WholeDataMove

DATABASE = None
HOOKS = {}

def target():
    global DATABASE
    HOOKS.get("target", lambda: None)()
    if DATABASE is None:
        DATABASE = AppDatabase(os.environ["MOVE_TEST_URL"])
    return DATABASE

def step(name):
    if os.environ.get("MOVE_TEST_DIES") == name:
        os.kill(os.getpid(), signal.SIGKILL)
    HOOKS.get(name, lambda: None)()

@contextlib.contextmanager
def source():
    step("source")
    yield None
    step("closing")

def copy(_source, connection):
    connection.execute("INSERT INTO app.notes VALUES (1)")
    step("copy")
    if "connection" in HOOKS:
        HOOKS["connection"](connection)

def verify(_source, connection):
    step("verify")
    return HOOKS.get("problems", [])

MOVE = WholeDataMove("library", target, ("notes",), source, copy, verify)

def __getattr__(name):
    if name.startswith("//"):
        return MOVE
    raise AttributeError(name)
"""


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def url(backend: str, request: pytest.FixtureRequest, tmp_path: Path) -> str:
    if backend == "sqlite":
        return f"sqlite://{tmp_path}/app.db"
    conninfo = pytest.importorskip("psycopg.conninfo")
    dsn = request.getfixturevalue("postgres_test_dsn")
    return f"postgresql:///?{urlencode(conninfo.conninfo_to_dict(dsn))}"


@pytest.fixture
def db(url: str) -> Iterator[AppDatabase]:
    with AppDatabase(url) as database:
        database.migrate(
            [AppRevision(lambda c: c.execute("CREATE TABLE app.notes (id integer PRIMARY KEY)"))]
        )
        yield database


@pytest.fixture
def module(
    db: AppDatabase, url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Any]:
    (tmp_path / "library_move.py").write_text(MOVE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MOVE_TEST_URL", url)
    monkeypatch.delenv("CAYU_DATA_VOLUME", raising=False)
    sys.modules.pop("library_move", None)
    import library_move  # ty: ignore[unresolved-import]

    yield library_move
    if library_move.DATABASE is not None:
        library_move.DATABASE.close()
    sys.modules.pop("library_move", None)


def _cli(*arguments: str) -> int:
    return main(["data-move", *arguments])


def _run(*arguments: str, target: str = "library_move:MOVE") -> int:
    return _cli("run", target, "--run-id", "run-1", *arguments)


def _settle(*arguments: str) -> int:
    return _cli("settle", "library_move:MOVE", "--run-id", "run-1", *arguments)


def _files() -> WholeRunFiles:
    return WholeRunFiles(Path("data/data-moves"))


def _record() -> dict[str, Any]:
    run = _files().get("run-1")
    assert run is not None
    return run.to_json()


def _forget_the_end() -> None:
    """The record as it is when the process died before its last save."""

    run = _files().get("run-1")
    assert run is not None
    _files().save({**run.data, "status": "started", "outcome": None, "clean": False})


def _notes(db: AppDatabase) -> int:
    with db.transaction() as connection:
        return scalars(connection, "SELECT count(*) FROM app.notes")[0]


def _markers(db: AppDatabase) -> int:
    from cayu.whole_data_moves import _has_marker_table

    with db.transaction() as connection:
        if not _has_marker_table(connection, "app"):
            return 0
        return scalars(connection, "SELECT count(*) FROM app.cayu_data_moves")[0]


def test_a_run_is_recorded_and_its_exit_code_says_what_was_kept(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str], url: str
) -> None:
    assert _run("--dry-run") == KEPT
    assert (_notes(db), _record()["outcome"], _record()["clean"]) == (0, "undone", True)
    assert _cli("run", "library_move:MOVE", "--run-id", "run-2", "--json") == KEPT
    out = capsys.readouterr().out
    answer = json.loads(out[out.index("{\n") :])
    assert (_notes(db), answer["outcome"], answer["rows"]) == (1, "kept", {"notes": 1})
    # Neither the address nor its password, only which database it was.
    assert url not in json.dumps(answer) and answer["database"]["schema"] == "app"

    module.HOOKS["problems"] = ["one is missing"]
    assert _cli("run", "library_move:MOVE", "--replace", "--run-id", "run-3") == UNDONE
    assert "verify: one is missing" in capsys.readouterr().out
    assert _notes(db) == 1


@pytest.mark.parametrize("step", ["source", "copy", "verify", "closing"])
def test_a_run_whose_process_died_is_shown_as_open_and_settled(
    db: AppDatabase, module: Any, url: str, step: str, capsys: pytest.CaptureFixture[str]
) -> None:
    died = subprocess.run(
        [
            sys.executable,
            "-m",
            "cayu.cli",
            "data-move",
            "run",
            "library_move:MOVE",
            "--run-id",
            "run-1",
        ],
        env={**os.environ, "MOVE_TEST_DIES": step},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert died.returncode == -9, died.stderr
    assert "run run-1" in died.stderr  # Known before it began.
    assert _cli("runs") == 0
    listed = capsys.readouterr().out
    assert "no outcome recorded; it may still be running" in listed
    assert "cayu data-move settle library_move:MOVE --run-id run-1" in listed
    assert "failed" not in listed

    kept = step == "closing"  # The source closes after the commit.
    assert _settle() == (KEPT if kept else UNDONE)
    assert _notes(db) == int(kept)
    assert _record()["outcome"] == ("kept" if kept else "undone")
    assert _settle() == (KEPT if kept else UNDONE)
    if not kept:
        assert _run() == 2  # That id is used up.
        assert _cli("run", "library_move:MOVE", "--run-id", "run-2") == KEPT


def test_a_run_that_settle_closed_before_its_database_was_known_can_not_begin(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    module.HOOKS["source"] = lambda: module.HOOKS.update(settled=_settle())
    assert _run() == UNDONE
    assert module.HOOKS["settled"] == UNDONE
    assert "settled as undone before it began" in capsys.readouterr().out
    assert _notes(db) == 0


def test_settle_waits_for_a_run_that_is_alive_also_before_its_last_save(
    db: AppDatabase, module: Any, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its last write is done, its last record isn't: `settle` and the run agree."""

    answers = []
    module.HOOKS["closing"] = lambda: answers.append(_settle())
    assert _run() == KEPT
    assert answers == [KEPT]
    assert (_record()["outcome"], _record()["rows"]) == ("kept", {"notes": 1})

    if backend == "postgres":
        from cayu import _whole_data_move_runs as runs

        inside, go_on, waits = threading.Event(), threading.Event(), threading.Event()
        module.HOOKS.clear()
        module.HOOKS["copy"] = lambda: (inside.set(), go_on.wait(30))
        ended: list[Any] = []
        arguments = {"target": "x:y", "run_id": "run-2", "dry_run": False, "replace": True}
        run = threading.Thread(
            target=lambda: ended.append(
                runs.run_with_record(module.MOVE, _files(), waiting=lambda: None, **arguments)
            )
        )
        run.start()
        assert inside.wait(30)
        settled: list[Any] = []

        def settle() -> None:
            found = runs.settle_from_record(
                module.MOVE, _files(), "run-2", this_database=False, waiting=waits.set
            )
            settled.append(found.outcome)

        asks = threading.Thread(target=settle)
        asks.start()
        assert waits.wait(30)
        assert settled == []
        go_on.set()
        run.join(30)
        asks.join(30)
        assert settled == ["kept"] == [ended[0][0].outcome]


def test_of_two_commands_with_one_run_id_one_runs(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    # The second comes while the first is open. With its own folder only the database can tell.
    second: list[int] = []
    module.HOOKS["source"] = lambda: (
        module.HOOKS.pop("source"),
        second.append(_run()),
        second.append(_run("--runs-dir", "elsewhere")),
    )
    assert _run() == UNDONE
    assert second == [2, KEPT]
    said = capsys.readouterr()
    assert "'run-1' was used before" in said.err
    assert "'run-1' was used before in this database" in said.out
    assert _notes(db) == 1


def test_only_the_database_that_the_run_wrote_to_can_say_undone(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    module.HOOKS["problems"] = ["no"]
    assert _run() == UNDONE
    _forget_the_end()
    data = _record()
    other = {**data["database"], "file": "/other/app.db", "system": "1", "name": "other"}
    data.pop("settled")
    _files().save({**data, "database": other})
    before = _markers(db)

    assert _settle() == NOT_KNOWN
    said = capsys.readouterr().out
    assert "not known" in said and "--this-database" in said and "other" in said
    assert (_markers(db), _record()["settled"]) == (before, None)

    assert _settle("--this-database") == UNDONE
    said = capsys.readouterr().out
    assert "other" in said and "You said that it is" in said
    override = _record()["settled"]["override"]
    assert override["recorded"] == other and override["answered"] != other
    assert _markers(db) == before + 1


def test_a_database_that_does_not_say_which_one_it_is_proves_only_what_was_kept(
    db: AppDatabase, module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cayu.whole_data_moves._identity", lambda *_: None)
    assert _run() == KEPT
    _forget_the_end()
    assert _settle() == KEPT

    module.HOOKS["problems"] = ["no"]
    assert _cli("run", "library_move:MOVE", "--run-id", "run-2", "--replace") == UNDONE
    run = _files().get("run-2")
    assert run is not None and run.data["reached"]
    _files().save({**run.data, "outcome": None, "clean": False})
    settle = ("settle", "library_move:MOVE", "--run-id", "run-2")
    assert _cli(*settle) == NOT_KNOWN
    assert _cli(*settle, "--this-database") == UNDONE


def test_without_a_record_only_the_marker_answers(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run() == KEPT
    for path in _files().directory.iterdir():
        path.unlink()
    markers = _markers(db)
    assert _settle() == KEPT
    for more in ([], ["--this-database"]):
        assert _cli("settle", "library_move:MOVE", "--run-id", "run-9", *more) == NOT_KNOWN
    assert "no readable record" in capsys.readouterr().out
    assert _markers(db) == markers
    assert list(_files().directory.iterdir()) == []


def test_what_can_not_be_asked_is_not_known(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run() == KEPT
    _forget_the_end()

    def unreachable() -> None:
        raise OSError(f"no answer from postgresql://me:{PASSWORD}@db.example.com/app")

    module.HOOKS["target"] = unreachable
    assert _settle() == NOT_KNOWN
    said = capsys.readouterr().out
    assert "couldn't be asked" in said and "real-pass" not in said
    assert _record()["settled"] is None


def test_nothing_runs_without_a_first_record_and_a_lost_last_one_is_said(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str], monkeypatch: Any
) -> None:
    Path("blocked").write_text("a file, where the folder should be")
    assert _run("--runs-dir", "blocked") == 2
    assert "nothing ran" in capsys.readouterr().err
    assert _notes(db) == 0

    save = WholeRunFiles.save

    def full(files: WholeRunFiles, data: Any) -> None:
        if data["status"] == "ended":
            raise OSError("No space left on device")
        save(files, data)

    monkeypatch.setattr(WholeRunFiles, "save", full)
    assert _run() == KEPT
    said = capsys.readouterr()
    assert "couldn't be recorded: No space left" in said.err and "kept." in said.out
    assert _settle() == KEPT

    def full_at_once(files: WholeRunFiles, data: Any) -> None:
        if data["reached"]:
            raise OSError("No space left on device")
        save(files, data)

    monkeypatch.setattr(WholeRunFiles, "save", full_at_once)
    assert _cli("run", "library_move:MOVE", "--replace", "--run-id", "run-2") == UNDONE
    assert _notes(db) == 1


def test_ctrl_c_leaves_the_record_open_and_says_how_to_settle(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt() -> None:
        raise KeyboardInterrupt

    module.HOOKS["copy"] = interrupt
    with pytest.raises(KeyboardInterrupt):
        _run()
    assert "settle library_move:MOVE --run-id run-1" in capsys.readouterr().err
    assert (_record()["status"], _record()["outcome"]) == ("started", None)
    # The next run mentions it, and doesn't wait for anybody to settle it.
    module.HOOKS.clear()
    assert _cli("run", "library_move:MOVE", "--run-id", "run-2") == KEPT
    assert "earlier run run-1 isn't known" in capsys.readouterr().err
    assert _settle() == UNDONE


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_step_that_ended_the_transaction_is_never_called_undone(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    module.HOOKS["connection"] = lambda connection: connection.execute("ROLLBACK")
    assert _run() == NOT_KNOWN
    assert _settle() == NOT_KNOWN
    assert "ended the transaction itself" in capsys.readouterr().out
    assert _record()["settled"] is None


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_settle_beside_a_step_that_ended_the_transaction_does_not_hide_it(
    db: AppDatabase, module: Any
) -> None:
    def alone(connection: Any) -> None:
        connection.execute("ROLLBACK")
        connection.autocommit = True
        connection.execute("INSERT INTO app.notes VALUES (2)")

    # While the source closes, the record doesn't say yet what the step did.
    answers: list[int] = []
    module.HOOKS.update(connection=alone, closing=lambda: answers.append(_settle()))
    assert _run() == NOT_KNOWN
    assert answers == [UNDONE]
    assert _settle() == NOT_KNOWN
    assert (_record()["outcome"], _notes(db)) == ("unknown", 1)


@pytest.mark.parametrize("backend", ["sqlite"])
def test_another_file_at_the_same_path_can_not_say_undone(
    db: AppDatabase, module: Any, url: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run() == KEPT
    _forget_the_end()
    file, aside = tmp_path / "app.db", tmp_path / "aside.db"
    file.rename(aside)
    with AppDatabase(url) as other:
        assert _settle() == NOT_KNOWN
        assert _markers(other) == 0
    assert "inode" in capsys.readouterr().out
    aside.replace(file)
    assert _settle() == KEPT


@pytest.mark.parametrize(
    ("own", "ended_itself", "settled", "outcome"),
    [
        (None, False, "no file", None),
        (None, False, None, None),
        (None, False, "undone", "undone"),
        (None, False, "kept", "kept"),
        ("kept", False, "no file", "kept"),
        ("kept", False, None, "kept"),
        ("kept", False, "undone", "kept"),
        ("kept", False, "kept", "kept"),
        ("undone", False, "no file", "undone"),
        ("undone", False, None, "undone"),
        ("undone", False, "undone", "undone"),
        ("undone", False, "kept", "undone"),
        ("unknown", False, "no file", "unknown"),
        ("unknown", False, None, "unknown"),
        ("unknown", False, "undone", "undone"),
        ("unknown", False, "kept", "kept"),
        ("unknown", True, "no file", "unknown"),
        ("unknown", True, None, "unknown"),
        ("unknown", True, "undone", "unknown"),
        ("unknown", True, "kept", "unknown"),
    ],
)
def test_what_a_run_says_of_itself_and_what_settle_found(
    own: str | None, ended_itself: bool, settled: str | None, outcome: str | None
) -> None:
    data = {"outcome": own, "ended_itself": ended_itself, "clean": own == "kept"}
    run = WholeRun(data, {} if settled == "no file" else {"outcome": settled})
    assert run.outcome == outcome
    assert run.clean is (outcome == "kept")
    assert run.is_open is (outcome in (None, "unknown"))
    assert run.can_settle is (run.is_open and not ended_itself)


def test_no_password_and_no_quoted_row_reaches_the_record_or_the_output(
    db: AppDatabase, module: Any, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    address = f"postgresql://me:{PASSWORD}@db"
    module.HOOKS["problems"] = [f"{address} has more", "password=hunter-not-real is wrong"]
    assert _run(target=f"library_move:{address.partition(':')[2]}") == UNDONE
    module.HOOKS.clear()

    def twice(connection: Any) -> None:
        connection.execute("CREATE TABLE app.people (email text PRIMARY KEY)")
        for _ in range(2):
            connection.execute("INSERT INTO app.people VALUES ('jo@example.com')")

    module.HOOKS["connection"] = twice
    assert _cli("run", "library_move:MOVE", "--run-id", "run-2") == UNDONE
    if backend == "postgres":
        module.HOOKS["connection"] = lambda c: c.execute("SELECT CAST('jo@example.com' AS integer)")
        assert _cli("run", "library_move:MOVE", "--run-id", "run-3") == UNDONE

    def refused() -> None:
        raise OSError(f"{address} refused the login")

    module.HOOKS["source"] = refused
    assert _cli("run", "library_move:MOVE", "--run-id", "run-4") == UNDONE
    assert _cli("runs", "--run-id", "run-4") == 0
    assert _cli("runs") == _cli("runs", "--json") == _cli("runs", "--run-id", "run-1") == 0
    assert _cli("run", f"nowhere:{address}") == 2
    assert _cli("run", f"library_move:x.{address}") == 2
    said = "".join(capsys.readouterr())
    kept = "".join(path.read_text() for path in _files().directory.iterdir())
    for text in (said, kept):
        assert "has more" in text and "[REDACTED]" in text
        for secret in ("real-pass", "not/a", "hunter", "jo@example"):
            assert secret not in text


@pytest.mark.parametrize("backend", ["sqlite"])
def test_runs_lists_whole_runs_beside_the_others(
    db: AppDatabase, module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run() == KEPT
    capsys.readouterr()
    assert _cli("runs", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["runs"] == []
    assert [run["run_id"] for run in listed["whole_runs"]] == ["run-1"]
    # One limit and one order for both kinds.
    Path("paged_move.py").write_text(
        "from cayu.data_moves import DataMove, SourcePage\n"
        "MOVE = DataMove('paged', lambda *_: SourcePage([], None), None, None)\n"
    )
    assert _cli("run", "paged_move:MOVE") == 0
    capsys.readouterr()
    assert _cli("runs", "--limit", "1") == 0
    assert "library" not in capsys.readouterr().out
    assert _cli("run", "library_move:MOVE", "--run-id", "run-2", "--replace") == KEPT
    capsys.readouterr()
    assert _cli("runs") == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines] == ["library", "paged", "library"]
    assert _cli("runs", "--limit", "1", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert (listed["runs"], len(listed["whole_runs"])) == ([], 1)
    assert _cli("runs", "--move", "another") == 0
    assert "No data-move runs" in capsys.readouterr().out
    assert _cli("runs", "--run-id", "run-1", "--json") == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "kept"


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        (["resume", "library_move:MOVE"], "cayu data-move settle"),
        (["run", "library_move:MOVE", "--max-items", "3"], "has no pages"),
        (["run", "library_move:MOVE", "--no-record"], "always keeps a record"),
        (["run", "library_move:MOVE", "--run-id", "../up"], "a run id is"),
        (["settle", "library_move:MOVE", "--run-id", "../up"], "a run id is"),
        (["run", "library_move:MOVE", "--run-id", ""], "a run id is"),
        (["run", "paged_move:MOVE", "--replace"], "for a WholeDataMove"),
        (["settle", "paged_move:MOVE", "--run-id", "run-1"], "only a WholeDataMove"),
    ],
)
def test_what_does_not_fit_the_kind_of_move_is_refused(
    db: AppDatabase,
    module: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    said: str,
) -> None:
    (tmp_path / "paged_move.py").write_text(
        "from cayu.data_moves import DataMove\nMOVE = DataMove('paged', None, None, None)\n"
    )
    assert _cli(*arguments) == 2
    assert said in capsys.readouterr().err
    assert _notes(db) == 0


def test_the_library_does_not_take_another_databases_word(db: AppDatabase, module: Any) -> None:
    before = _markers(db)
    # None is what a report has when its server didn't say which database it is.
    for database in ({"kind": "other"}, None):
        assert settle_whole_data_move(module.MOVE, "run-1", database=database) == "unknown"
    assert _markers(db) == before


def test_one_function_says_whether_it_is_the_same_database() -> None:
    one, two = {"file": "/app.db", "inode": 1}, {"file": "/app.db", "inode": 2}
    assert same_database(one, dict(one)) == "same"
    assert same_database(one, two) == "another"
    assert {same_database(one, None), same_database(None, one), same_database(None, None)} == {
        "can't tell"
    }


def test_settle_says_in_its_help_that_it_writes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _cli("settle", "--help")
    assert "WRITES" in capsys.readouterr().out


def test_a_login_is_removed_whole_whatever_its_password_holds() -> None:
    assert redacted(f"x postgresql://me:{PASSWORD}@db/app y") == (
        "x postgresql://[REDACTED]@db/app y"
    )
