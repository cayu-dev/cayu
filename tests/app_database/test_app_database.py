"""The application database on PostgreSQL and SQLite, across threads and real processes."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import contextlib
import gc
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

from cayu.app_database import (
    AppDatabase,
    AppDatabaseError,
    AppRevision,
    CommitOutcomeUnknown,
    SharedDatabase,
    TransactionBroken,
    app_database_url,
    lock,
    try_lock,
)
from cayu.app_database._marker import UNMARK
from cayu.app_database._sqlite import _commit
from cayu.storage import SQLiteSessionStore
from cayu.storage.migrations import SchemaTooNew
from cayu.storage.targets import (
    PostgresRequiredError,
    SessionStoreTargetError,
    application_store_target,
    configured_database_url,
)

# Both databases are the point here: neither variant stands in for the other.
pytestmark = pytest.mark.store_semantics

NOTES = AppRevision("CREATE TABLE app.notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
ON_BOTH = pytest.mark.parametrize("backend", ["sqlite", "postgres"])
NEEDS_FORK = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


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
        yield database


def _bodies(db: AppDatabase) -> list[str]:
    with db.transaction() as connection:
        rows = connection.execute("SELECT body FROM app.notes ORDER BY id").fetchall()
    return [row["body"] for row in rows]


def _add(connection: Any, number: int, body: str = "x") -> None:
    connection.execute(f"INSERT INTO app.notes (id, body) VALUES ({number}, '{body}')")


def _start(source: str, *arguments: str) -> subprocess.Popen[str]:
    program = (
        "import os, sys, time\n"
        "from cayu.app_database import AppDatabase, AppRevision, lock\n"
        "db = AppDatabase(sys.argv[1])\n" + source
    )
    return subprocess.Popen(
        [sys.executable, "-c", program, *arguments],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _finish(process: subprocess.Popen[str]) -> str:
    output, errors = process.communicate(timeout=60)
    assert process.returncode == 0, errors
    return output


def _line(process: subprocess.Popen[str]) -> str:
    assert process.stdout is not None
    return process.stdout.readline().strip()


def _drop_connections(url: str) -> None:
    import psycopg

    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )


# Transactions


@ON_BOTH
def test_a_block_commits_and_an_error_undoes_it(db: AppDatabase) -> None:
    db.migrate([NOTES])
    with db.transaction() as connection:
        _add(connection, 1, "kept")
    with pytest.raises(LookupError), db.transaction() as connection:
        _add(connection, 2, "undone")
        raise LookupError
    assert _bodies(db) == ["kept"]


@ON_BOTH
def test_a_block_that_ends_its_own_transaction_is_told(db: AppDatabase) -> None:
    db.migrate([NOTES])
    with pytest.raises(TransactionBroken, match="ended its own"), db.transaction() as connection:
        _add(connection, 1, "its own commit")
        connection.execute("COMMIT")
    assert _bodies(db) == ["its own commit"]


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_swallowed_failure_is_not_a_silent_rollback(db: AppDatabase) -> None:
    import psycopg

    db.migrate([NOTES])
    with (
        pytest.raises(TransactionBroken, match="Nothing was kept"),
        db.transaction() as connection,
    ):
        _add(connection, 1)
        with pytest.raises(psycopg.errors.UniqueViolation):
            _add(connection, 1)
    assert _bodies(db) == []
    with db.transaction() as connection:
        _add(connection, 1)
        with pytest.raises(psycopg.errors.UniqueViolation), connection.transaction():
            _add(connection, 1)
    assert _bodies(db) == ["x"]


@ON_BOTH
def test_a_second_transaction_on_one_thread_is_refused(db: AppDatabase, url: str) -> None:
    db.migrate([NOTES])
    other = AppDatabase(url, schema="other")
    ways_to_end: list[Callable[[Any], None]] = [
        lambda _connection: None,
        lambda connection: connection.execute("not sql"),
        lambda connection: connection.execute("COMMIT"),
        lambda _connection: (_ for _ in ()).throw(KeyboardInterrupt()),
    ]
    for end in ways_to_end:
        try:
            with db.transaction() as connection:
                for database in (db, other):
                    with (
                        pytest.raises(AppDatabaseError, match="already has a transaction"),
                        database.transaction(),
                    ):
                        pass
                    with pytest.raises(AppDatabaseError, match="already has a transaction"):
                        asyncio.run(database.run(lambda _connection: None))
                end(connection)
        except BaseException:
            pass
        assert _bodies(db) == []
    other.close()


@ON_BOTH
def test_close_lets_a_running_transaction_finish(db: AppDatabase, url: str) -> None:
    db.migrate([NOTES])
    with db.transaction() as connection:
        _add(connection, 1, "finished")
        db.close()
        _add(connection, 2, "after close")
    db.close()
    with pytest.raises(AppDatabaseError, match="closed"), db.transaction():
        pass
    with AppDatabase(url) as again:
        assert _bodies(again) == ["finished", "after close"]


@ON_BOTH
def test_threads_take_turns(db: AppDatabase) -> None:
    db.migrate([NOTES])
    with db.transaction() as connection:
        _add(connection, 1, "0")

    def count(connection: Any) -> None:
        lock(connection, "count")
        body = connection.execute("SELECT body FROM app.notes").fetchone()["body"]
        connection.execute(f"UPDATE app.notes SET body = '{int(body) + 1}'")

    async def many() -> None:
        await asyncio.gather(*(db.run(count) for _ in range(60)))

    asyncio.run(many())
    assert _bodies(db) == ["60"]


@ON_BOTH
def test_cancelling_run_waits_and_notes_the_outcome(db: AppDatabase) -> None:
    db.migrate([NOTES])

    async def cancelled(fails: bool) -> asyncio.CancelledError:
        started, go_on = threading.Event(), threading.Event()

        def work(connection: Any) -> None:
            _add(connection, 2 if fails else 1)
            started.set()
            assert go_on.wait(30)
            if fails:
                raise LookupError("late")

        task = asyncio.create_task(db.run(work))
        await asyncio.to_thread(started.wait, 30)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        go_on.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        return caught.value

    assert "committed before" in asyncio.run(cancelled(fails=False)).__notes__[0]
    assert "LookupError" in asyncio.run(cancelled(fails=True)).__notes__[0]
    assert _bodies(db) == ["x"]


@pytest.mark.parametrize("backend", ["postgres"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_run_never_says_that_work_was_kept_which_asked_for_a_rollback(
    db: AppDatabase, cancelled: bool
) -> None:
    import psycopg

    db.migrate([NOTES])
    started, go_on = threading.Event(), threading.Event()

    def work(connection: Any) -> str:
        _add(connection, 1)
        started.set()
        assert go_on.wait(30)
        raise psycopg.Rollback

    async def call() -> None:
        task = asyncio.create_task(db.run(work))
        await asyncio.to_thread(started.wait, 30)
        if cancelled:
            task.cancel()
            await asyncio.sleep(0.05)
        go_on.set()
        await task

    if cancelled:
        with pytest.raises(asyncio.CancelledError) as caught:
            asyncio.run(call())
        (note,) = caught.value.__notes__
        assert "nothing was kept" in note
        assert "committed" not in note
    else:
        with pytest.raises(AppDatabaseError, match="nothing was kept"):
            asyncio.run(call())
    assert _bodies(db) == []


def test_run_takes_a_plain_function(tmp_path: Path) -> None:
    async def work(connection: Any) -> None: ...

    with pytest.raises(TypeError, match="synchronous"):
        asyncio.run(AppDatabase(f"sqlite://{tmp_path}/app.db").run(work))


# How a block can end, and who holds what afterwards


class _Ending:
    """One way out of a block: what it does, what leaves the block, and what is kept."""

    def __init__(
        self, act: Callable[[Any], object], raises: type[BaseException] | None, kept: int = 0
    ) -> None:
        self.act, self.raises, self.kept = act, raises, kept


def _raises(error: BaseException) -> Callable[[Any], object]:
    def act(_connection: Any) -> None:
        raise error

    return act


def _says(*statements: str) -> Callable[[Any], object]:
    return lambda connection: [connection.execute(statement) for statement in statements]


def _swallows(connection: Any) -> None:
    with pytest.raises(Exception, match=r"division|syntax"):
        connection.execute("SELECT 1/0" if hasattr(connection, "closed") else "not sql")


def _drops_itself(connection: Any) -> None:
    with pytest.raises(Exception, match="terminat|closed|lost"):
        connection.execute("SELECT pg_terminate_backend(pg_backend_pid())")


def _rolls_back(_connection: Any) -> None:
    import psycopg

    raise psycopg.Rollback


def _is_undone_by_sqlite(connection: Any) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("INSERT OR ROLLBACK INTO app.notes VALUES (1, 'again')")


def _streams(connection: Any) -> object:
    rows = connection.cursor().stream("SELECT 1 UNION SELECT 2")
    assert len([next(rows), next(rows)]) == 2
    return rows


def _streams_and_fails(connection: Any) -> None:
    raise LookupError(_streams(connection))


BOTH_ENDINGS = {
    "it returns": _Ending(_says(), None, kept=1),
    "an error": _Ending(_raises(LookupError()), LookupError),
    "KeyboardInterrupt": _Ending(_raises(KeyboardInterrupt()), KeyboardInterrupt),
    "SystemExit": _Ending(_raises(SystemExit()), SystemExit),
    "GeneratorExit": _Ending(_raises(GeneratorExit()), GeneratorExit),
    "StopIteration": _Ending(_raises(StopIteration()), StopIteration),
    "a refused commit": _Ending(_says("INSERT INTO app.child VALUES (7)"), Exception),
    "COMMIT": _Ending(_says("COMMIT"), TransactionBroken, kept=1),
    "ROLLBACK": _Ending(_says("ROLLBACK"), TransactionBroken),
    "COMMIT, BEGIN": _Ending(_says("COMMIT", "BEGIN"), TransactionBroken, kept=1),
    "ROLLBACK, BEGIN": _Ending(_says("ROLLBACK", "BEGIN"), TransactionBroken),
}
ENDINGS = {
    "sqlite": {
        **BOTH_ENDINGS,
        "executescript": _Ending(
            lambda connection: connection.executescript("BEGIN; SELECT 1;"),
            TransactionBroken,
            kept=1,
        ),
        "commit()": _Ending(lambda connection: connection.commit(), TransactionBroken, kept=1),
        "OR ROLLBACK": _Ending(
            _is_undone_by_sqlite,
            TransactionBroken,
        ),
        "a write left unread": _Ending(
            lambda connection: connection.execute(
                "INSERT INTO app.notes VALUES (8, ''), (9, '') RETURNING id"
            ),
            sqlite3.OperationalError,
        ),
        "a swallowed failure": _Ending(_swallows, None, kept=1),
    },
    "postgres": {
        **BOTH_ENDINGS,
        "COMMIT AND CHAIN": _Ending(_says("COMMIT AND CHAIN"), TransactionBroken, kept=1),
        "ROLLBACK AND CHAIN": _Ending(_says("ROLLBACK AND CHAIN"), TransactionBroken),
        "commit()": _Ending(lambda connection: connection.commit(), TransactionBroken, kept=1),
        "a swallowed failure": _Ending(_swallows, TransactionBroken),
        "a swallowed loss": _Ending(_drops_itself, TransactionBroken),
        "Rollback": _Ending(_rolls_back, None),
        "a stream left open": _Ending(_streams, AppDatabaseError),
        "an error in a stream": _Ending(_streams_and_fails, LookupError),
    },
}


@pytest.mark.parametrize(
    ("backend", "ending"),
    [(backend, ending) for backend, endings in ENDINGS.items() for ending in endings],
)
def test_however_a_block_ends_nothing_is_still_held(
    db: AppDatabase, url: str, backend: str, ending: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cayu.app_database._sqlite._SQLITE_BUSY_TIMEOUT_MS", 200)
    way = ENDINGS[backend][ending]
    parent = "app.notes" if backend == "postgres" else "notes"
    child = (
        f"CREATE TABLE app.child (note INTEGER REFERENCES {parent} (id) "
        "DEFERRABLE INITIALLY DEFERRED)"
    )
    db.migrate([NOTES, AppRevision(child)])
    kept_alive: list[object] = []

    def block(database: AppDatabase) -> None:
        with database.transaction() as connection:
            lock(connection, "key")
            _add(connection, 1)
            # Still referred to, and not read to its end.
            cursor = connection.execute("SELECT 1 UNION SELECT 2 UNION SELECT 3")
            cursor.fetchone()
            kept_alive.append(cursor)
            if backend == "postgres":
                for hold in (False, True):
                    named = connection.cursor(f"named {hold}", withhold=hold)
                    named.execute("SELECT 1 UNION SELECT 2").fetchone()
                    kept_alive.append(named)
            kept_alive.append(way.act(connection))

    def check(database: AppDatabase) -> None:
        if way.raises is None:
            block(database)
        else:
            with pytest.raises(way.raises) as caught:
                block(database)
            kept_alive.append(caught)
        # Another connection gets the lock and may write at once, and this thread may begin.
        with AppDatabase(url) as other, other.transaction() as connection:
            assert try_lock(connection, "key")
            rows = connection.execute("SELECT id FROM app.notes").fetchall()
            assert len(rows) == way.kept
            connection.execute("DELETE FROM app.notes")
        with database.transaction() as connection:
            _add(connection, 5)
            connection.execute("DELETE FROM app.notes")

    check(db)
    if backend == "sqlite":
        return
    from psycopg import IsolationLevel
    from psycopg.pq import TransactionStatus
    from psycopg_pool import ConnectionPool

    def configure(connection: Any) -> None:
        connection.isolation_level = IsolationLevel.READ_COMMITTED
        connection.prepare_threshold = 0

    with ConnectionPool(url, min_size=1, max_size=1, open=True, configure=configure) as pool:
        check(AppDatabase(pool=pool))
        with pool.connection() as connection:
            assert connection.info.transaction_status == TransactionStatus.IDLE
            assert not connection.autocommit
            assert connection.isolation_level == IsolationLevel.READ_COMMITTED


@ON_BOTH
def test_an_abandoned_block_holds_nothing(db: AppDatabase) -> None:
    db.migrate([NOTES])

    def rows() -> Iterator[Any]:
        with db.transaction() as connection:
            _add(connection, 1)
            yield connection.execute("SELECT 1 UNION SELECT 2")

    unfinished = rows()
    cursor = next(unfinished)
    unfinished.close()  # type: ignore[attr-defined]
    assert _bodies(db) == []
    del cursor


@pytest.mark.parametrize("backend", ["sqlite"])
def test_a_failure_while_beginning_holds_nothing(
    db: AppDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.migrate([NOTES])
    with monkeypatch.context() as patch:
        patch.setattr("cayu.app_database._sqlite.MARK", "not sql")
        with pytest.raises(sqlite3.OperationalError, match="syntax") as caught, db.transaction():
            pass
    assert _bodies(db) == []
    del caught


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_failure_while_beginning_gives_the_connection_back(
    db: AppDatabase, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from psycopg_pool import ConnectionPool

    db.migrate([NOTES])
    with ConnectionPool(url, min_size=1, max_size=1, open=True) as pool:
        borrowed = AppDatabase(pool=pool)
        with monkeypatch.context() as patch:
            patch.setattr("cayu.app_database._postgres.MARK", "not sql")
            with pytest.raises(psycopg.errors.SyntaxError), borrowed.transaction():
                pass
        assert _count(borrowed) == 0
        with pool.connection() as connection:
            assert not connection.autocommit


def _count(db: AppDatabase) -> int:
    with db.transaction() as connection:
        return len(connection.execute("SELECT id FROM app.notes").fetchall())


@ON_BOTH
@pytest.mark.parametrize(
    "error",
    [
        StopIteration(),
        StopAsyncIteration(),
        asyncio.CancelledError(),
        concurrent.futures.CancelledError(),
        concurrent.futures.InvalidStateError(),
        GeneratorExit(),
        TimeoutError(),
    ],
    ids=lambda error: f"{type(error).__module__}.{type(error).__name__}",
)
def test_run_ends_whatever_its_work_raises(db: AppDatabase, error: BaseException) -> None:
    db.migrate([NOTES])

    def work(connection: Any) -> None:
        _add(connection, 1)
        raise error

    async def call() -> BaseException:
        try:
            await asyncio.wait_for(db.run(work), 20)
        except BaseException as raised:
            return raised
        raise AssertionError("run returned")

    raised = asyncio.run(call())
    # A coroutine can't raise StopIteration: Python makes it the cause of a RuntimeError.
    assert raised is error or raised.__cause__ is error
    assert _bodies(db) == []


@ON_BOTH
def test_a_block_may_use_savepoints_of_its_own(db: AppDatabase, backend: str) -> None:
    db.migrate([NOTES])
    with db.transaction() as connection:
        for statement in ("SAVEPOINT mine", "SAVEPOINT left_open"):
            connection.execute(statement)
            _add(connection, len(statement))
        connection.execute("ROLLBACK TO mine")
        _add(connection, 1)
        if backend == "postgres":
            import psycopg

            with connection.transaction():
                _add(connection, 2)
                with connection.transaction():
                    _add(connection, 3)
                    raise psycopg.Rollback
            with connection.cursor().copy("COPY app.notes FROM STDIN") as copy:
                copy.write_row((4, "copied"))
            with connection.pipeline():
                _add(connection, 5)
    assert _count(db) == (4 if backend == "postgres" else 1)


@pytest.mark.parametrize("backend", ["postgres"])
@pytest.mark.parametrize("level", ["repeatable read", "serializable"])
@pytest.mark.parametrize("set_by", ["the database", "the pool"])
def test_a_lock_never_reads_the_state_from_before_it(
    db: AppDatabase, url: str, level: str, set_by: str
) -> None:
    import psycopg
    from psycopg_pool import ConnectionPool

    db.migrate([NOTES])
    chosen = psycopg.IsolationLevel[level.replace(" ", "_").upper()]
    if set_by == "the database":
        with psycopg.connect(url, autocommit=True) as admin:
            admin.execute(
                "DO $$ BEGIN EXECUTE format('ALTER DATABASE %I SET default_transaction_isolation "
                f"= %L', current_database(), '{level}'); END $$"
            )

    def configure(connection: Any) -> None:
        if set_by == "the pool":
            connection.isolation_level = chosen

    # A pool of our own begins at READ COMMITTED, so the second caller sees the first one's row.
    with AppDatabase(url) as own:
        waiting = threading.Event()
        seen: list[int] = []

        def second(connection: Any) -> None:
            waiting.set()
            lock(connection, "key")
            seen.append(len(connection.execute("SELECT id FROM app.notes").fetchall()))

        with own.transaction() as connection:
            lock(connection, "key")
            thread = threading.Thread(target=lambda: asyncio.run(own.run(second)))
            thread.start()
            assert waiting.wait(30)
            _add(connection, 1)
        thread.join(30)
        assert seen == [1]

    # A caller's pool keeps the level it chose, where a lock would not help: it is refused.
    with ConnectionPool(url, min_size=1, max_size=1, open=True, configure=configure) as pool:
        borrowed = AppDatabase(pool=pool)
        with borrowed.transaction() as connection:
            (current,) = connection.execute("SHOW transaction_isolation").fetchone()
            assert current == level
        for take in (lock, try_lock):
            with (
                pytest.raises(AppDatabaseError, match="needs READ COMMITTED"),
                borrowed.transaction() as connection,
            ):
                take(connection, "key")
        assert borrowed.migrate([NOTES, AppRevision("")]) == (2,)
        with pool.connection() as connection:
            assert not connection.autocommit
            assert connection.isolation_level == (chosen if set_by == "the pool" else None)
            assert connection.execute("SHOW transaction_isolation").fetchone() == (level,)


# Processes and connections that go away


@ON_BOTH
def test_a_killed_process_leaves_nothing_and_frees_its_lock(db: AppDatabase, url: str) -> None:
    db.migrate([NOTES])
    process = _start(
        "with db.transaction() as c:\n"
        "    lock(c, 'job')\n"
        "    c.execute(\"INSERT INTO app.notes (id, body) VALUES (1, 'lost')\")\n"
        "    print('holding', flush=True)\n"
        "    time.sleep(60)\n",
        url,
    )
    try:
        assert _line(process) == "holding"
    finally:
        process.send_signal(signal.SIGKILL)
        process.communicate()
    with db.transaction() as connection:
        lock(connection, "job")
        assert connection.execute("SELECT * FROM app.notes").fetchall() == []


@ON_BOTH
def test_two_processes_starting_at_once_apply_each_revision_once(db: AppDatabase, url: str) -> None:
    source = (
        "print('ready', flush=True)\n"
        "sys.stdin.readline()\n"
        "print(db.migrate([AppRevision('CREATE TABLE app.a (i INTEGER)'),\n"
        "    AppRevision('INSERT INTO app.a VALUES (1)')]), flush=True)\n"
    )
    processes = [_start(source, url) for _ in range(4)]
    for process in processes:
        assert _line(process) == "ready"
    for process in processes:
        assert process.stdin is not None
        process.stdin.write("\n")
        process.stdin.flush()
    applied = [number for process in processes for number in eval(_finish(process))]
    assert sorted(applied) == [1, 2]
    with db.transaction() as connection:
        assert len(connection.execute("SELECT i FROM app.a").fetchall()) == 1


@ON_BOTH
def test_a_process_killed_inside_a_revision_leaves_the_earlier_ones(
    db: AppDatabase, url: str
) -> None:
    process = _start(
        "def stuck(c):\n"
        "    c.execute('CREATE TABLE app.half (i INTEGER)')\n"
        "    print('inside', flush=True)\n"
        "    time.sleep(60)\n"
        "db.migrate([AppRevision('CREATE TABLE app.a (i INTEGER)'), AppRevision(stuck)])\n",
        url,
    )
    try:
        assert _line(process) == "inside"
    finally:
        process.send_signal(signal.SIGKILL)
        process.communicate()
    revisions = [
        AppRevision("CREATE TABLE app.a (i INTEGER)"),
        AppRevision("CREATE TABLE app.half (i INTEGER)"),
    ]
    assert db.migrate(revisions) == (2,)


@pytest.mark.parametrize("backend", ["postgres"])
def test_connections_that_died_while_idle_are_not_handed_out(db: AppDatabase, url: str) -> None:
    from psycopg_pool import ConnectionPool

    db.migrate([NOTES])
    with ConnectionPool(url, min_size=3, max_size=3, open=True) as pool:
        pool.wait()
        borrowed = AppDatabase(pool=pool)
        for database in (db, borrowed):
            _drop_connections(url)
            with database.transaction() as connection:
                connection.execute("SELECT 1")
        assert borrowed.migrate([NOTES, AppRevision("")]) == (2,)
        borrowed.close()
        # The caller's pool is as it was: open, with its own settings.
        with pool.connection() as connection:
            assert not connection.autocommit
            assert connection.execute("SELECT 1").fetchone() == (1,)


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_connection_lost_in_a_block_is_raised_and_undone(db: AppDatabase, url: str) -> None:
    import psycopg

    db.migrate([NOTES])
    with pytest.raises(psycopg.OperationalError), db.transaction() as connection:
        _add(connection, 1)
        _drop_connections(url)
        _add(connection, 2)
    with pytest.raises(TransactionBroken, match="lost"), db.transaction() as connection:
        _drop_connections(url)
        with pytest.raises(psycopg.OperationalError):
            _add(connection, 1)
    assert _bodies(db) == []


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_connection_lost_during_commit_has_an_unknown_outcome(db: AppDatabase) -> None:
    db.migrate(
        [
            NOTES,
            AppRevision(
                """
                CREATE FUNCTION app.die() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    PERFORM pg_terminate_backend(pg_backend_pid()); RETURN NULL;
                END $$;
                CREATE CONSTRAINT TRIGGER die AFTER INSERT ON app.notes
                DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION app.die();
                """
            ),
        ]
    )
    with pytest.raises(CommitOutcomeUnknown) as caught, db.transaction() as connection:
        _add(connection, 1)
    assert caught.value.__cause__ is not None
    assert _bodies(db) == []


def test_a_failed_sqlite_commit_is_unknown_only_when_the_transaction_is_gone() -> None:
    class Failing:
        in_transaction = True

        def __init__(self, gone: bool) -> None:
            self.gone = gone

        def execute(self, statement: str) -> None:
            if statement == UNMARK:
                return
            self.in_transaction = not self.gone
            raise sqlite3.OperationalError("disk I/O error")

    with pytest.raises(CommitOutcomeUnknown):
        _commit(Failing(gone=True))  # type: ignore[arg-type]
    with pytest.raises(sqlite3.OperationalError):
        _commit(Failing(gone=False))  # type: ignore[arg-type]


@ON_BOTH
def test_a_commit_the_database_refuses_is_its_own_error(db: AppDatabase) -> None:
    db.migrate(
        [
            AppRevision(
                "CREATE TABLE app.p (id INTEGER PRIMARY KEY);"
                "CREATE TABLE app.c (p INTEGER REFERENCES app.p (id) DEFERRABLE INITIALLY DEFERRED)",
                sqlite="CREATE TABLE app.p (id INTEGER PRIMARY KEY);"
                "CREATE TABLE app.c (p INTEGER REFERENCES p (id) DEFERRABLE INITIALLY DEFERRED)",
            )
        ]
    )
    with pytest.raises(Exception) as caught, db.transaction() as connection:
        connection.execute("INSERT INTO app.c VALUES (7)")
    assert type(caught.value).__name__ in {"IntegrityError", "ForeignKeyViolation"}
    with db.transaction() as connection:
        assert connection.execute("SELECT * FROM app.c").fetchall() == []


# Locks


@ON_BOTH
def test_a_lock_needs_an_open_transaction(url: str, backend: str) -> None:
    if backend == "sqlite":
        connection: Any = sqlite3.connect(":memory:")
    else:
        import psycopg

        connection = psycopg.connect(url, autocommit=True)
    with pytest.raises(AppDatabaseError, match="open transaction"):
        lock(connection, "key")
    connection.close()
    with pytest.raises(TypeError, match="connection must be"):
        lock(object(), "key")


@pytest.mark.parametrize("backend", ["postgres"])
def test_try_lock_says_whether_another_transaction_holds_the_key(db: AppDatabase) -> None:
    def held(connection: Any) -> list[bool]:
        return [
            try_lock(connection, "job"),
            try_lock(connection, "other"),
            try_lock(connection, "job", schema="elsewhere"),
        ]

    with db.transaction() as connection:
        assert try_lock(connection, "job")
        results: list[bool] = []
        thread = threading.Thread(target=lambda: results.extend(asyncio.run(db.run(held))))
        thread.start()
        thread.join(30)
    assert results == [False, True, True]
    assert asyncio.run(db.run(held)) == [True, True, True]


# Revisions


@ON_BOTH
def test_a_failing_revision_is_undone_and_earlier_ones_stay(db: AppDatabase) -> None:
    def fails(connection: Any) -> None:
        connection.execute("CREATE TABLE app.half (i INTEGER)")
        raise LookupError

    with pytest.raises(LookupError):
        db.migrate([NOTES, AppRevision(fails)])
    assert db.migrate([NOTES, AppRevision("CREATE TABLE app.half (i INTEGER)")]) == (2,)
    assert db.migrate([NOTES, AppRevision("")]) == ()


@pytest.mark.parametrize("backend", ["postgres"])
def test_asking_to_roll_back_ends_a_block_quietly_but_fails_a_revision(db: AppDatabase) -> None:
    import psycopg

    def gives_up(connection: Any) -> None:
        _add(connection, 1)
        raise psycopg.Rollback

    db.migrate([NOTES])
    with db.transaction() as connection:
        gives_up(connection)
    assert _bodies(db) == []
    with pytest.raises(psycopg.Rollback):
        db.migrate([NOTES, AppRevision(gives_up)])
    assert db.migrate([NOTES, AppRevision("")]) == (2,)


@ON_BOTH
@pytest.mark.parametrize(
    "step",
    [
        "CREATE TABLE app.z (i INTEGER); COMMIT;",
        "CREATE TABLE app.z (i INTEGER); COMMIT; BEGIN;",
        lambda connection: connection.execute("COMMIT"),
        lambda connection: (connection.execute("COMMIT"), connection.execute("BEGIN")),
    ],
)
def test_a_revision_may_not_end_its_transaction(db: AppDatabase, step: Any) -> None:
    with pytest.raises(TransactionBroken, match="Revision 2 ended"):
        db.migrate([NOTES, AppRevision(step)])
    assert db.migrate([NOTES]) == ()


@ON_BOTH
def test_scripts_hold_several_statements_comments_and_bodies(db: AppDatabase) -> None:
    script = AppRevision(
        postgres="""
        -- a comment; with a semicolon
        CREATE TABLE app.log (body TEXT DEFAULT 'a;b%s');
        /* another; one */
        CREATE FUNCTION app.note() RETURNS trigger LANGUAGE plpgsql AS $body$
        BEGIN INSERT INTO app.log VALUES ('one;'); INSERT INTO app.log VALUES ('two'); RETURN NULL;
        END $body$;
        CREATE TRIGGER note AFTER INSERT ON app.notes FOR EACH ROW EXECUTE FUNCTION app.note()
        """,
        sqlite="""
        -- a comment; with a semicolon
        CREATE TABLE app.log (body TEXT DEFAULT 'a;b%s');
        /* another; one */
        CREATE TRIGGER app.note AFTER INSERT ON notes BEGIN
            INSERT INTO log VALUES ('one;');
            INSERT INTO log VALUES ('two');
        END;
        -- the end
        """,
    )
    assert db.migrate([NOTES, script]) == (1, 2)
    with db.transaction() as connection:
        _add(connection, 1)
        rows = connection.execute("SELECT body FROM app.log ORDER BY body").fetchall()
    assert [row["body"] for row in rows] == ["one;", "two"]


@ON_BOTH
def test_a_newer_database_and_a_damaged_history_are_refused(db: AppDatabase) -> None:
    db.migrate([NOTES, AppRevision(""), AppRevision("")])
    with pytest.raises(SchemaTooNew, match="revision 3 .* knows 1"):
        db.migrate([NOTES])
    assert db.migrate([NOTES], allow_newer=True) == ()
    with db.transaction() as connection:
        connection.execute("DELETE FROM app.schema_revisions WHERE revision = 2")
    for allow_newer in (False, True):
        with pytest.raises(AppDatabaseError, match="damaged"):
            db.migrate([NOTES, AppRevision(""), AppRevision("")], allow_newer=allow_newer)


@ON_BOTH
def test_histories_are_separate_and_a_step_is_needed_for_each_database(db: AppDatabase) -> None:
    assert db.migrate([NOTES]) == (1,)
    assert db.migrate([AppRevision("")], history="other_revisions") == (1,)
    with pytest.raises(ValueError, match="Revision 1 has no step"):
        db.migrate([AppRevision()], history="third")


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_role_that_may_not_create_schemas_can_use_one_it_was_given(
    url: str,
) -> None:
    import psycopg

    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute("DROP ROLE IF EXISTS app_database_guest")
        admin.execute("CREATE ROLE app_database_guest LOGIN PASSWORD 'guest'")
        admin.execute("CREATE SCHEMA app AUTHORIZATION app_database_guest")
        try:
            with AppDatabase(f"{url}&options=-crole%3Dapp_database_guest") as guest:
                assert guest.migrate([NOTES]) == (1,)
        finally:
            admin.execute("DROP OWNED BY app_database_guest")
            admin.execute("DROP ROLE app_database_guest")


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_new_schema_may_not_become_the_default_one(url: str) -> None:
    import psycopg

    role = "app_database_named"
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(f"DROP ROLE IF EXISTS {role}")
        admin.execute(f"CREATE ROLE {role}")
        admin.execute(
            f"DO $$ BEGIN EXECUTE format('GRANT CREATE ON DATABASE %I TO {role}', "
            "current_database()); END $$"
        )
        exists = "SELECT count(*) FROM pg_namespace WHERE nspname = %s"
        try:
            with AppDatabase(f"{url}&options=-crole%3D{role}", schema=role) as named:
                with pytest.raises(AppDatabaseError, match="default schema"):
                    named.migrate([AppRevision("")])
                assert admin.execute(exists, (role,)).fetchone() == (0,)
                # One that is there already was the default before, so nothing changes.
                admin.execute(f"CREATE SCHEMA {role} AUTHORIZATION {role}")
                assert named.migrate([AppRevision("")]) == (1,)
        finally:
            admin.execute(f"DROP OWNED BY {role}")
            admin.execute(f"DROP ROLE {role}")
    with AppDatabase(url, schema="public") as shared:
        assert shared.migrate([AppRevision("")]) == (1,)


# SQLite only


@pytest.fixture
def sqlite_db(tmp_path: Path) -> AppDatabase:
    return AppDatabase(f"sqlite://{tmp_path}/new/folder/app.db")


def test_sqlite_locks_are_the_transaction(sqlite_db: AppDatabase) -> None:
    with sqlite_db.transaction() as connection:
        lock(connection, "job")
        assert try_lock(connection, "job")


def test_sqlite_refuses_a_table_without_the_schema(sqlite_db: AppDatabase) -> None:
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        sqlite_db.migrate([AppRevision("CREATE TABLE notes (id INTEGER)")])


def test_sqlite_rebuilds_a_table_others_refer_to(sqlite_db: AppDatabase) -> None:
    tables = AppRevision(
        "CREATE TABLE app.p (id INTEGER PRIMARY KEY);"
        "CREATE TABLE app.c (p INTEGER REFERENCES p (id) ON DELETE CASCADE);"
        "INSERT INTO app.p VALUES (1); INSERT INTO app.c VALUES (1);"
    )
    rebuild = AppRevision(
        "CREATE TABLE app.new_p (id INTEGER PRIMARY KEY, name TEXT);"
        "INSERT INTO app.new_p (id) SELECT id FROM app.p;"
        "DROP TABLE app.p; ALTER TABLE app.new_p RENAME TO p;"
    )
    sqlite_db.migrate([tables, rebuild])
    with pytest.raises(AppDatabaseError, match="Revision 3 leaves rows"):
        sqlite_db.migrate([tables, rebuild, AppRevision("DELETE FROM app.p")])
    with sqlite_db.transaction() as connection:
        assert len(connection.execute("SELECT * FROM app.c").fetchall()) == 1
        connection.execute("DELETE FROM app.p")
        assert connection.execute("SELECT * FROM app.c").fetchall() == []


PARENTS = """CREATE TABLE app.notes (id INTEGER PRIMARY KEY, code TEXT UNIQUE COLLATE NOCASE);
INSERT INTO app.notes VALUES (1, 'a'), (2, 'B');"""
# In each, rows 'one' and 'two' point nowhere and 'fine' does not.
WITH_ROW_IDS = """CREATE TABLE app.tags (id TEXT PRIMARY KEY, note_id INTEGER REFERENCES notes (id));
INSERT INTO app.tags VALUES ('gap', 1), ('one', 8), ('two', 9), ('fine', 2);"""
WITHOUT_ROW_IDS = WITH_ROW_IDS.replace("(id));", "(id)) WITHOUT ROWID;")
WITHOUT_A_KEY = WITH_ROW_IDS.replace("TEXT PRIMARY KEY", "TEXT")
TWO_COLUMNS = """CREATE TABLE app.pairs (a INTEGER, b TEXT, PRIMARY KEY (b, a));
INSERT INTO app.pairs VALUES (1, 'x'), (2, 'x');
CREATE TABLE app.tags (id TEXT PRIMARY KEY, a INTEGER, note_id TEXT,
    FOREIGN KEY (note_id, a) REFERENCES pairs) WITHOUT ROWID;
INSERT INTO app.tags VALUES ('one', 8, 'x'), ('two', 9, 'x'), ('fine', 1, 'x'), ('null', 7, NULL);"""
REBUILD = """DELETE FROM app.tags WHERE id = 'gap';
CREATE TABLE app.fresh (added TEXT, id TEXT PRIMARY KEY, other INTEGER REFERENCES notes (id),
    note_id INTEGER REFERENCES notes (id));
INSERT INTO app.fresh (id, note_id) SELECT id, note_id FROM app.tags ORDER BY id DESC;
DROP TABLE app.tags; ALTER TABLE app.fresh RENAME TO tags;"""


def _damaged(db: AppDatabase, tables: str) -> list[AppRevision]:
    """Rows that point nowhere, from a writer that didn't enforce foreign keys."""

    revisions = [AppRevision("")]
    db.migrate(revisions)
    with db.transaction() as connection:
        files = {row[1]: row[2] for row in connection.execute("PRAGMA database_list")}
    with contextlib.closing(sqlite3.connect(":memory:", isolation_level=None)) as other:
        other.execute("ATTACH ? AS app", (files["app"],))
        other.executescript(PARENTS + tables)
    return revisions


@pytest.mark.parametrize("tables", [WITH_ROW_IDS, WITHOUT_ROW_IDS, WITHOUT_A_KEY, TWO_COLUMNS])
def test_sqlite_a_repaired_reference_does_not_hide_a_broken_one(
    sqlite_db: AppDatabase, tables: str
) -> None:
    before = _damaged(sqlite_db, tables)
    repair = "DELETE FROM app.tags WHERE id IN ('one', 'two');"
    column = "a" if tables == TWO_COLUMNS else "note_id"
    broken = AppRevision(f"{repair} UPDATE app.tags SET {column} = 77 WHERE id = 'fine'")
    with pytest.raises(AppDatabaseError, match=r"tags\..*: 1, the first with .*77"):
        sqlite_db.migrate([*before, broken])
    with sqlite_db.transaction() as connection:
        assert connection.execute("SELECT 1 FROM app.tags WHERE id = 'one'").fetchall()
    # Only repairing passes, and so does leaving some as they are.
    some = AppRevision("DELETE FROM app.tags WHERE id = 'one'")
    assert sqlite_db.migrate([*before, some, AppRevision(""), AppRevision(repair)]) == (2, 3, 4)


@pytest.mark.parametrize("tables", [WITH_ROW_IDS, WITHOUT_ROW_IDS])
def test_sqlite_a_rebuilt_table_keeps_its_rows_that_point_nowhere(
    sqlite_db: AppDatabase, tables: str
) -> None:
    before = _damaged(sqlite_db, tables)
    # New row ids, a new column before the others and another number for the foreign key.
    assert sqlite_db.migrate([*before, AppRevision(REBUILD)]) == (2,)
    broken = AppRevision(REBUILD.replace("gap", "one") + "UPDATE app.tags SET other = 77;")
    with pytest.raises(AppDatabaseError, match=r"tags\.other to notes \(id\): 2, the first with"):
        sqlite_db.migrate([*before, AppRevision(REBUILD), broken])


@pytest.mark.parametrize(
    ("tables", "change"),
    [
        (WITH_ROW_IDS, "ALTER TABLE app.tags RENAME TO labels"),
        (WITHOUT_ROW_IDS, "ALTER TABLE app.tags RENAME TO labels"),
        (WITH_ROW_IDS, "ALTER TABLE app.tags RENAME COLUMN note_id TO note"),
        (WITH_ROW_IDS, "ALTER TABLE app.notes RENAME TO pages"),
        (WITH_ROW_IDS, "UPDATE app.tags SET note_id = note_id + 10 WHERE id = 'one'"),
        (WITHOUT_A_KEY, REBUILD),
    ],
)
def test_sqlite_refuses_references_it_cannot_tell_from_new_ones(
    sqlite_db: AppDatabase, tables: str, change: str
) -> None:
    before = _damaged(sqlite_db, tables)
    with pytest.raises(AppDatabaseError, match=r"can't be told") as refused:
        sqlite_db.migrate([*before, AppRevision(change)])
    # Both sides are described, and what to do about it.
    assert str(refused.value).count("the first with") == 2
    assert "Before it there were others: tags.note_id to notes" in str(refused.value)
    repair = AppRevision("DELETE FROM app.tags WHERE id IN ('one', 'two')")
    assert sqlite_db.migrate([*before, repair, AppRevision(change)]) == (2, 3)


@pytest.mark.parametrize("tables", [WITH_ROW_IDS, WITHOUT_ROW_IDS])
def test_sqlite_a_parent_that_is_gone_breaks_every_row(sqlite_db: AppDatabase, tables: str) -> None:
    before = _damaged(sqlite_db, tables)
    with pytest.raises(
        AppDatabaseError, match=r"tags\.note_id to notes \(id\): 2, the first"
    ) as refused:
        sqlite_db.migrate([*before, AppRevision("DROP TABLE app.notes")])
    assert "can't be told" not in str(refused.value)  # The earlier two are all still there.


@pytest.mark.parametrize("without", ["", " WITHOUT ROWID"])
def test_sqlite_a_parent_that_comes_back_repairs_only_some_rows(
    sqlite_db: AppDatabase, without: str
) -> None:
    child = (
        f"CREATE TABLE app.tags (id TEXT PRIMARY KEY, page_id INTEGER REFERENCES pages){without};"
    )
    before = _damaged(sqlite_db, child + "INSERT INTO app.tags VALUES ('one', 1), ('two', 3);")
    back = "CREATE TABLE app.pages (id INTEGER PRIMARY KEY); INSERT INTO app.pages VALUES (1);"
    assert sqlite_db.migrate([*before, AppRevision(back)]) == (2,)
    gone = AppRevision("DROP TABLE app.pages")
    with pytest.raises(AppDatabaseError, match=r"tags\.page_id to pages: 1, .*id='one'"):
        sqlite_db.migrate([*before, AppRevision(back), gone])


def test_sqlite_knows_rows_whose_row_id_no_name_reaches(sqlite_db: AppDatabase) -> None:
    table = """CREATE TABLE app.tags (rowid TEXT, _rowid_ TEXT, oid TEXT,
        note_id INTEGER REFERENCES notes (id));
    CREATE INDEX app.backwards ON tags (note_id DESC, rowid);
    INSERT INTO app.tags VALUES ('a', '', '', 8), ('b', '', '', 1), ('c', '', '', 9);"""
    before = _damaged(sqlite_db, table)
    swap = "UPDATE app.tags SET note_id = CASE rowid WHEN 'a' THEN 1 WHEN 'b' THEN 8 ELSE 9 END"
    with pytest.raises(AppDatabaseError, match=r"1, the first with row id=2, note_id=8\..*id=1,"):
        sqlite_db.migrate([*before, AppRevision(swap)])
    repair = AppRevision("UPDATE app.tags SET note_id = 1 WHERE rowid = 'a'")
    assert sqlite_db.migrate([*before, repair]) == (2,)


def test_sqlite_says_which_columns_a_reference_named_before_and_after(
    sqlite_db: AppDatabase,
) -> None:
    before = _damaged(sqlite_db, WITH_ROW_IDS)
    other = AppRevision(
        REBUILD.replace(
            "note_id INTEGER REFERENCES notes (id)", "note_id INTEGER REFERENCES notes (code)"
        )
    )
    with pytest.raises(AppDatabaseError) as refused:
        sqlite_db.migrate([*before, other])
    after, earlier = str(refused.value).split("Before it there were others")
    assert "to notes (code): 3" in after
    assert "to notes (id): 2" in earlier


def test_sqlite_compares_as_its_own_check_does(sqlite_db: AppDatabase) -> None:
    before = _damaged(sqlite_db, "")
    # The parent's collation and type decide, not the child's, and any name may be a column's.
    script = """CREATE TABLE app."or""der" (rowid TEXT, _rowid_ TEXT, oid TEXT, "a b" BLOB
        REFERENCES notes (code), PRIMARY KEY (rowid, oid)) WITHOUT ROWID;
    INSERT INTO app."or""der" VALUES ('x', NULL, 'y', 'A'), ('x', NULL, 'z', 'b');
    CREATE TABLE app.plain (rowid TEXT, _rowid_ TEXT, oid TEXT, note_id TEXT REFERENCES notes);
    INSERT INTO app.plain VALUES ('x', NULL, NULL, '1');
    INSERT INTO app.notes VALUES (3, '01'), (4, '7');
    CREATE TABLE app.number (id TEXT PRIMARY KEY, code INTEGER REFERENCES notes (code))
        WITHOUT ROWID;
    INSERT INTO app.number VALUES ('none', NULL), ('seven', 7);"""
    assert sqlite_db.migrate([*before, AppRevision(script)]) == (2,)
    for name, statement in {
        'or"der': """INSERT INTO app."or""der" VALUES ('x', NULL, 'w', 'nowhere')""",
        "number": "INSERT INTO app.number VALUES ('one', 1)",  # As text, '1' isn't '01'.
        "plain": "INSERT INTO app.plain VALUES ('x', NULL, NULL, '5')",
    }.items():
        with pytest.raises(
            AppDatabaseError, match=rf"{name}\..* to notes( \(code\))?: 1, the first with"
        ):
            sqlite_db.migrate([*before, AppRevision(script), AppRevision(statement)])


def test_sqlite_keeps_nothing_from_a_cursor_left_unread(sqlite_db: AppDatabase) -> None:
    sqlite_db.migrate([NOTES])
    with sqlite_db.transaction() as connection:
        for number in range(3):
            _add(connection, number)
    with sqlite_db.transaction() as connection:
        rows = connection.execute("SELECT * FROM app.notes")
        rows.fetchone()
    with sqlite_db.transaction() as connection:
        _add(connection, 9)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        rows.fetchone()


def test_sqlite_names_the_wait_when_another_process_holds_the_file(
    sqlite_db: AppDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sqlite_db.migrate([NOTES])
    monkeypatch.setattr("cayu.app_database._sqlite._SQLITE_BUSY_TIMEOUT_MS", 50)
    process = _start(
        "with db.transaction():\n    print('holding', flush=True)\n    sys.stdin.readline()\n",
        f"sqlite://{tmp_path}/new/folder/app.db",
    )
    assert _line(process) == "holding"
    with (
        pytest.raises(sqlite3.OperationalError, match="locked") as caught,
        sqlite_db.transaction(),
    ):
        pass
    assert "Nothing ran" in caught.value.__notes__[0]
    process.communicate("\n", timeout=30)
    assert _bodies(sqlite_db) == []


# One for the process


@ON_BOTH
def test_first_callers_share_one_database(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "1")
    made: list[AppDatabase] = []
    together = threading.Barrier(16)

    def open_database() -> AppDatabase:
        time.sleep(0.05)  # Long enough for every caller to arrive.
        made.append(AppDatabase(url))
        return made[-1]

    database = SharedDatabase(open_database)

    def first(_: int) -> int | None:
        together.wait()
        db = database()
        with db.transaction() as connection:
            on_sqlite = isinstance(connection, sqlite3.Connection)
            return None if on_sqlite else connection.info.backend_pid

    assert not made
    with concurrent.futures.ThreadPoolExecutor(16) as threads:
        servers = set(threads.map(first, range(16)))
    assert len(made) == len(servers) == 1

    database.close()
    assert made[0].closed
    with database().transaction():
        assert len(made) == 2
    database().close()  # Closing the object itself is the same.
    with database().transaction():
        assert len(made) == 3
    database.close()
    database.close()


def test_an_address_that_cannot_be_read_is_read_again(tmp_path: Path) -> None:
    urls = ["mysql://nowhere/x", f"sqlite://{tmp_path}/app.db"]
    database = SharedDatabase(lambda: AppDatabase(urls.pop(0)))
    with pytest.raises(SessionStoreTargetError):
        database()
    assert database() is database()


@NEEDS_FORK
@ON_BOTH
def test_a_forked_process_opens_its_own(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "1")
    process = _start(
        """
import gc, threading
from cayu.app_database import SharedDatabase
shared = SharedDatabase(lambda: AppDatabase(sys.argv[1]))
def server():
    with shared().transaction() as connection:
        info = getattr(connection, "info", None)
        return info.backend_pid if info else os.getpid()
parent = shared()
before = server()
# The fork happens while another thread holds the lock, which nobody in the child gives back.
held, go = threading.Event(), threading.Event()
def hold():
    with next(iter(shared._opened.values())).lock:
        held.set()
        go.wait()
threading.Thread(target=hold).start()
held.wait()
child = os.fork()
if child == 0:
    ok = shared() is not parent and server() != before
    shared.close()
    gc.collect()
    os._exit(0 if ok else 1)
go.set()
status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
print(status, shared() is parent, server() == before)
""",
        url,
    )
    assert _finish(process).split() == ["0", "True", "True"]


FORKS = """
import asyncio, faulthandler, signal, threading
from cayu.app_database import AppDatabaseError, SharedDatabase, try_lock
shared = SharedDatabase(lambda: AppDatabase(sys.argv[1]))
on_sqlite = shared().backend == "sqlite"
shared().migrate([AppRevision("CREATE TABLE app.n (id INTEGER PRIMARY KEY)")])

def child(work):
    '''Run work() in a forked process; the function returned waits for what it says.'''
    reads, writes = os.pipe()
    pid = os.fork()
    if pid == 0:
        # A lock that nobody gives back ends it, not the test's patience, and it prints where
        # its threads stand. Before the pool's 30 seconds, after which a call gives up.
        faulthandler.dump_traceback_later(25, exit=True)
        try:
            said = work()
        except BaseException as error:
            said = f"{type(error).__name__}: {error}"
        os.write(writes, str(said).encode())
        os._exit(0)
    os.close(writes)
    def says():
        with os.fdopen(reads) as pipe:
            said = pipe.read()
        status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        if status:
            raise SystemExit(f"The forked process ended with {status}.")
        return said
    return says

def server(connection):
    return None if on_sqlite else connection.info.backend_pid

def rows(connection):
    return [row["id"] for row in connection.execute("SELECT id FROM app.n ORDER BY id")]

def refused(work):
    try:
        work()
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    raise SystemExit("not refused")
"""


@NEEDS_FORK
@ON_BOTH
@pytest.mark.parametrize("leaves", ["normally", "with an error", "after the parent"])
def test_a_process_forked_inside_a_block_leaves_the_parents_transaction_alone(
    url: str, monkeypatch: pytest.MonkeyPatch, leaves: str
) -> None:
    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "1")
    process = _start(
        FORKS
        + """
leaves = sys.argv[2]
ended, end = os.pipe()
reads, writes = os.pipe()
pid = None

def says():
    os.close(writes)
    with os.fdopen(reads) as pipe:
        print(pipe.read())
    os.waitpid(pid, 0)

def block():
    global pid
    with shared().transaction() as connection:
        before = server(connection)
        connection.execute("INSERT INTO app.n VALUES (1)")
        pid = os.fork()
        if pid == 0:
            signal.alarm(30)
            for statement in ("INSERT INTO app.n VALUES (100)", "COMMIT", "ROLLBACK"):
                refused(lambda: connection.execute(statement))
            if leaves == "with an error":
                raise ValueError("the child's own")
            return
        if leaves != "after the parent":
            says()
        connection.execute("INSERT INTO app.n VALUES (2)")
        assert rows(connection) == [1, 2] and server(connection) == before
    return before

try:
    before = block()
    left = "left"
except ValueError as error:
    left = str(error)
if pid == 0:
    if leaves == "after the parent":
        os.close(end)
        os.read(ended, 1)
    read = lambda: asyncio.run(shared().run(rows))
    try:
        said = refused(read) if on_sqlite else f"{read()} {read()}"
    except BaseException as error:
        said = repr(error)
    os.write(writes, f"{left}: {said}".encode())
    sys.exit(0)  # The whole end of a process, with what it closes.
os.close(end)
if leaves == "after the parent":
    says()
with shared().transaction() as connection:
    assert rows(connection) == [1, 2] and server(connection) == before
""",
        url,
        leaves,
    )
    said = _finish(process).strip()
    assert said.startswith("the child's own: " if leaves == "with an error" else "left: ")
    if url.startswith("sqlite"):
        assert "forked while a transaction was open on this SQLite file" in said
    else:
        seen = "[1, 2]" if leaves == "after the parent" else "[]"
        assert said.endswith(f": {seen} {seen}")


@NEEDS_FORK
@ON_BOTH
def test_a_database_from_before_a_fork_is_refused_after_it(url: str) -> None:
    process = _start(
        FORKS
        + """
plain = AppDatabase(sys.argv[1])
with plain.transaction() as connection:
    before = server(connection)
def work():
    said = refused(lambda: plain.transaction().__enter__())
    assert said == refused(lambda: asyncio.run(plain.run(rows)))
    assert said == refused(lambda: plain.migrate([]))
    plain.close()
    return said
print(child(work)())
with plain.transaction() as connection:
    assert rows(connection) == []
""",
        url,
    )
    assert "was made before the process was forked" in _finish(process)


@NEEDS_FORK
@ON_BOTH
def test_a_forked_process_never_waits_for_a_lock_of_cayus_or_its_pools(url: str) -> None:
    if url.startswith("postgresql:"):
        # By address: a lock that the system's name lookup held at the fork stays held.
        host = parse_qs(urlsplit(url).query).get("host", [""])[0]
        if host and "/" not in host and ":" not in host:  # A socket's directory, or IPv6.
            url += f"&hostaddr={socket.gethostbyname(host)}"
    process = _start(
        FORKS
        + """
stop = threading.Event()
def busy():
    while not stop.is_set():
        with shared().transaction() as connection:
            rows(connection)
        SharedDatabase(shared._open)().close()
threads = [threading.Thread(target=busy) for _ in range(3)]
for thread in threads:
    thread.start()
def work():
    try:
        with shared().transaction() as connection:
            return rows(connection)
    except AppDatabaseError as error:
        return "in use" if on_sqlite and "SQLite file" in str(error) else error
try:
    for _ in range(25):
        said = child(work)()
        assert said == "[]" or (on_sqlite and said == "in use"), said
        time.sleep(0.003)
finally:
    stop.set()
    for thread in threads:
        thread.join()
with shared().transaction() as connection:
    print(rows(connection))
""",
        url,
    )
    assert _finish(process).strip() == "[]"


@NEEDS_FORK
@pytest.mark.parametrize("backend", ["postgres"])
def test_a_forked_process_holds_none_of_its_parents_locks(url: str) -> None:
    process = _start(
        FORKS
        + """
def work():
    with shared().transaction() as connection:
        return try_lock(connection, "key")
with shared().transaction() as connection:
    lock(connection, "key")
    print(child(work)())
print(child(work)())
""",
        url,
    )
    assert _finish(process).split() == ["False", "True"]


@pytest.mark.parametrize("backend", ["postgres"])
def test_the_end_of_the_process_closes_it(url: str) -> None:
    process = _start(
        """
from cayu.app_database import SharedDatabase
shared = SharedDatabase(lambda: AppDatabase(sys.argv[1]))
with shared().transaction():
    pass
import atexit
atexit.register(lambda: print("open", not shared().closed))
db = shared()
close = db.close
db.close = lambda: (close(), print("closed", db.closed))
""",
        url,
    )
    assert _finish(process).split() == ["open", "True", "closed", "True"]


# Addresses


def test_the_url_names_one_defined_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_DATABASE_DIRECT_URL", "CAYU_REQUIRE_POSTGRES"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "a project"
    local = app_database_url(root)
    assert local.endswith("/a%20project/data/cayu-app.db")
    AppDatabase(local).migrate([NOTES])
    assert (root / "data" / "cayu-app.db").is_file()
    with pytest.raises(SessionStoreTargetError, match="must name a PostgreSQL"):
        app_database_url()
    elsewhere = app_database_url(root, sqlite_path=tmp_path / "private" / "state.db")
    assert elsewhere == f"sqlite://{tmp_path}/private/state-app.db"
    with pytest.raises(SessionStoreTargetError, match="must be absolute"):
        app_database_url(sqlite_path=Path("state.db"))

    monkeypatch.setenv("CAYU_DATABASE_URL", f"sqlite://{tmp_path}/state.sqlite")
    assert app_database_url(root) == f"sqlite://{tmp_path}/state-app.sqlite"
    with pytest.raises(SessionStoreTargetError, match="must name a PostgreSQL"):
        app_database_url()

    monkeypatch.setenv("CAYU_DATABASE_URL", "postgresql://proxy/app?sslmode=require")
    assert app_database_url() == "postgresql://proxy/app?sslmode=require"
    assert app_database_url(root, direct=True) == "postgresql://proxy/app?sslmode=require"
    monkeypatch.setenv("CAYU_DATABASE_URL", "sqlite:///:memory:")
    with pytest.raises(SessionStoreTargetError, match=":memory:"):
        app_database_url(root)


@pytest.mark.parametrize("required", [None, "0", "1"])
@pytest.mark.parametrize("address", [None, "postgresql://server/app"])
@pytest.mark.parametrize("url", [None, "", "sqlite", "postgresql://proxy/app"])
def test_the_tables_are_never_apart_from_cayus_stores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str | None,
    address: str | None,
    required: str | None,
) -> None:
    file = tmp_path / "state" / "cayu.db"
    for name, value in (
        ("CAYU_DATABASE_URL", f"sqlite://{file}" if url == "sqlite" else url),
        ("CAYU_DATABASE_DIRECT_URL", address),
        ("CAYU_REQUIRE_POSTGRES", required),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    def kind(choose: Callable[[], str]) -> str:
        try:
            return choose()
        except (SessionStoreTargetError, PostgresRequiredError):
            return "refused"

    def stores() -> str:
        target = application_store_target(configured_database_url(), sqlite_path=file)
        if target.sqlite_path is not None:
            SQLiteSessionStore(target.sqlite_path).close()
        return target.backend

    def tables() -> str:
        with AppDatabase(app_database_url(sqlite_path=file)) as database:
            return database.backend

    assert kind(stores) == kind(tables)


PROXY, SERVER = "postgresql://proxy/app", "postgresql://server/app"
NOT_POSTGRES = "must name a PostgreSQL"
IS_SQLITE = "session store is SQLite"
NOT_A_SERVER = "must contain a Postgres URL"


@pytest.mark.parametrize(
    ("url", "address", "at_root", "at_root_direct", "alone", "alone_direct"),
    [
        (None, None, "data/cayu-app.db", "data/cayu-app.db", NOT_POSTGRES, NOT_POSTGRES),
        (None, SERVER, "data/cayu-app.db", IS_SQLITE, NOT_POSTGRES, NOT_POSTGRES),
        (None, "sqlite", "data/cayu-app.db", IS_SQLITE, NOT_POSTGRES, NOT_POSTGRES),
        ("sqlite", None, "state-app.db", "state-app.db", NOT_POSTGRES, NOT_POSTGRES),
        ("sqlite", SERVER, "state-app.db", IS_SQLITE, NOT_POSTGRES, NOT_POSTGRES),
        ("sqlite", "sqlite", "state-app.db", IS_SQLITE, NOT_POSTGRES, NOT_POSTGRES),
        (PROXY, None, PROXY, PROXY, PROXY, PROXY),
        (PROXY, SERVER, PROXY, SERVER, PROXY, SERVER),
        (PROXY, "sqlite", PROXY, NOT_A_SERVER, PROXY, NOT_A_SERVER),
        (PROXY, " ", PROXY, NOT_A_SERVER, PROXY, NOT_A_SERVER),
    ],
)
def test_the_direct_address_never_names_another_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str | None,
    address: str | None,
    at_root: str,
    at_root_direct: str,
    alone: str,
    alone_direct: str,
) -> None:
    file = f"sqlite://{tmp_path}/state.db"
    for name, value in (("CAYU_DATABASE_URL", url), ("CAYU_DATABASE_DIRECT_URL", address)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, file if value == "sqlite" else value)
    for root, direct, expected in (
        (tmp_path, False, at_root),
        (tmp_path, True, at_root_direct),
        (None, False, alone),
        (None, True, alone_direct),
    ):
        if expected in (NOT_POSTGRES, IS_SQLITE, NOT_A_SERVER):
            with pytest.raises(SessionStoreTargetError, match=expected):
                app_database_url(root, direct=direct)
            continue
        named = expected if "://" in expected else f"sqlite://{tmp_path}/{expected}"
        assert app_database_url(root, direct=direct) == named


@pytest.mark.parametrize(
    "url", ["sqlite:///:memory:", "sqlite://data/app.db", "sqlite:////x/app.db?mode=ro", "app.db"]
)
def test_other_addresses_are_refused(url: str) -> None:
    with pytest.raises(SessionStoreTargetError):
        AppDatabase(url)


def test_sqlite_is_refused_where_postgres_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", "1")
    with pytest.raises(PostgresRequiredError):
        AppDatabase(f"sqlite://{tmp_path}/app.db")


@pytest.mark.parametrize("name", ['a"b', "App", "cayu_x", "pg_x", "sqlite_x", "a.b", "", "a" * 64])
def test_names_that_go_into_sql_are_checked(tmp_path: Path, name: str) -> None:
    url = f"sqlite://{tmp_path}/app.db"
    with pytest.raises(ValueError, match="lower-case identifier"):
        AppDatabase(url, schema=name)
    with pytest.raises(ValueError, match="lower-case identifier"):
        AppDatabase(url).migrate([], history=name)
    for schema in ("main", "temp", "information_schema"):
        with pytest.raises(ValueError, match="lower-case identifier"):
            AppDatabase(url, schema=schema)


def test_sqlite_needs_no_postgres_driver(tmp_path: Path) -> None:
    process = _start(
        "class Missing:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in {'psycopg', 'psycopg_pool'}:\n"
        "            raise ModuleNotFoundError(name, name=name)\n"
        "sys.meta_path.insert(0, Missing())\n"
        "db.migrate([AppRevision('CREATE TABLE app.a (i INTEGER)')])\n"
        "assert not {'psycopg', 'psycopg_pool'} & set(sys.modules)\n"
        "try: AppDatabase('postgresql://localhost/app')\n"
        "except Exception as error: print(error)\n",
        f"sqlite://{tmp_path}/app.db",
    )
    assert 'Install "cayu[postgres]"' in _finish(process)


def test_threads_that_begin_meanwhile_leave_the_check_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.app_database import _process, database

    class Changing(dict[Any, Any]):
        def __iter__(self) -> Iterator[Any]:
            for item in super().__iter__():
                self["another thread", len(self)] = None
                yield item

        def copy(self) -> dict[Any, Any]:
            return dict(self.items())

    monkeypatch.setattr(_process.current(), "open", Changing({(0, ()): None, (1, ()): None}))
    database.refuse_open_transaction()


@ON_BOTH
def test_a_cursor_and_a_connection_end_with_their_transaction(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "1")  # So the next user has the same one.
    with AppDatabase(url) as db:
        db.migrate([NOTES])
        with db.transaction() as connection:
            cursors = [connection.cursor(), connection.execute("SELECT 1")]
            named = None
            if db.backend == "postgres":
                named = connection.cursor("named", withhold=True).execute("SELECT 1")
        with pytest.raises(Exception, match="ended|closed"):
            connection.execute("INSERT INTO app.notes VALUES (1, 'alone')")
        with db.transaction():
            for cursor in cursors:
                with pytest.raises(Exception, match="closed"):
                    cursor.execute("INSERT INTO app.notes VALUES (1, 'with another')")
            if named is not None:
                with pytest.raises(Exception, match="closed"):
                    named.fetchone()
        assert _bodies(db) == []


def _failing(cursor: Any) -> Any:
    with contextlib.suppress(Exception):
        cursor.execute("SELECT 1 / 0").fetchone()
    return cursor


def _copying(connection: Any, statement: str) -> Any:
    copy = connection.cursor().copy(statement)
    return copy, copy.__enter__()


def _piping(connection: Any, *statements: str) -> Any:
    pipeline = connection.pipeline()
    pipeline.__enter__()
    return pipeline, [connection.execute(statement) for statement in statements]


def _begun(generator: Iterator[Any]) -> Iterator[Any]:
    next(generator)
    return generator


def _notified(connection: Any) -> Any:
    connection._notifies_backlog.append("one that came during an earlier statement")
    return _begun(connection.notifies())


MANY = "SELECT generate_series(1, 1000)"
CURSORS: dict[str, Callable[[Any], Any]] = {
    "client": lambda connection: connection.cursor(),
    "server": lambda connection: connection.cursor("named"),
    "held": lambda connection: connection.cursor("named", withhold=True),
}
USES: dict[str, Callable[[Any], Any]] = {
    "unused": lambda cursor: cursor,
    "half read": lambda cursor: (cursor.execute(MANY).fetchone(), cursor)[1],
    "read": lambda cursor: (cursor.execute(MANY).fetchall(), cursor)[1],
    "failed": _failing,
}
# What a block can leave open.
LEFT: dict[str, Callable[[Any], Any]] = {
    **{
        f"{kind}, {state}": lambda connection, make=make, use=use: use(make(connection))
        for kind, make in CURSORS.items()
        for state, use in USES.items()
    },
    "stream, not begun": lambda connection: connection.cursor().stream(MANY),
    "stream, half read": lambda connection: _begun(connection.cursor().stream(MANY)),
    "stream beside a named cursor": lambda connection: (
        connection.cursor("named").execute(MANY),
        _begun(connection.cursor().stream(MANY)),
    ),
    "copy out": lambda connection: _copying(connection, f"COPY ({MANY}) TO STDOUT"),
    "copy in": lambda connection: _copying(connection, "COPY app.notes FROM STDIN"),
    "pipeline, empty": _piping,
    "pipeline, queued": lambda connection: _piping(connection, "SELECT 1", "SELECT 2"),
    "notifies": _notified,
    **{
        f"a forgotten cursor, {kind}": lambda connection, make=CURSORS[kind]: str(
            USES["half read"](make(connection))
        )
        for kind in ("server", "held")
    },
}


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("backend", ["postgres"])
@pytest.mark.parametrize("borrowed", [False, True])
@pytest.mark.parametrize("end", ["return", "exception", "COMMIT", "ROLLBACK", "lost"])
@pytest.mark.parametrize("left", LEFT)
def test_whatever_a_block_leaves_open_the_next_one_works(
    url: str, left: str, end: str, borrowed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from psycopg_pool import ConnectionPool

    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "1")  # So the next block has the same one.
    kept: list[Any] = []
    done: list[bool] = []

    def block(db: AppDatabase) -> None:
        with db.transaction() as connection:
            _add(connection, 1)
            if end in ("COMMIT", "ROLLBACK"):
                connection.execute(end)
            with contextlib.suppress(psycopg.Error):
                kept.append(LEFT[left](connection))
            if end == "lost":
                with psycopg.connect(url, autocommit=True) as admin:
                    admin.execute(
                        "SELECT pg_terminate_backend(%s, 5000)", (connection.info.backend_pid,)
                    )
            if end == "exception":
                raise LookupError

    def blocks(db: AppDatabase) -> None:
        with contextlib.suppress(Exception):
            block(db)
        with db.transaction() as connection:
            connection.execute("DELETE FROM app.notes")
            _add(connection, 2)
            connection.cursor("named", withhold=True).execute("SELECT 1").close()
            for leftover in kept:
                if isinstance(leftover, psycopg.Cursor):
                    with pytest.raises(psycopg.Error, match="closed|lost"):
                        leftover.execute("INSERT INTO app.notes VALUES (9, 'with another')")
        with db.transaction() as connection:
            rows = connection.execute("SELECT id FROM app.notes").fetchall()
        done.append(len(rows) == 1)

    with AppDatabase(url) as own:
        own.migrate([NOTES])
        pool = ConnectionPool(
            url, max_size=1, min_size=1, open=False, kwargs={"row_factory": psycopg.rows.dict_row}
        )
        with pool if borrowed else contextlib.nullcontext():
            db = AppDatabase(pool=pool) if borrowed else own
            # A thread, because what this guards against is a wait that never ends.
            thread = threading.Thread(target=blocks, args=(db,), daemon=True)
            thread.start()
            thread.join(30)
            assert not thread.is_alive(), "the block never ended"
    assert done == [True]
    kept.clear()
    gc.collect()  # A generator of psycopg's complains here, and not in another test.


PAGE = 1 << 20  # Bytes in the one page each cursor of the next test reads.


def _named_one_after_another(connection: Any, count: int, *, hold: bool, close: bool) -> int:
    """What Python still holds of the pages of ``count`` cursors, in bytes."""

    before = tracemalloc.get_traced_memory()[0]
    for number in range(count):
        cursor = connection.cursor(f"group_{number}", withhold=hold)
        cursor.execute("SELECT repeat('x', %s) FROM generate_series(1, 8)", (PAGE // 8,))
        assert sum(1 for _row in cursor) == 8
        if close:
            cursor.close()
    del cursor
    return tracemalloc.get_traced_memory()[0] - before


@pytest.mark.filterwarnings("ignore::ResourceWarning")  # psycopg's, for a forgotten cursor.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("backend", ["postgres"])
@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("hold", [False, True])
@pytest.mark.parametrize("close", [False, True])
def test_named_cursors_one_after_another_cost_one_page_and_no_search(
    url: str, close: bool, hold: bool, threaded: bool
) -> None:
    import psycopg
    from psycopg_pool import ConnectionPool

    looked_at = 0

    class Counted(psycopg.ServerCursor[Any]):
        @property
        def closed(self) -> bool:
            nonlocal looked_at
            looked_at += 1
            return super().closed

    def configure(connection: Any) -> None:
        connection.server_cursor_factory = Counted

    def work(connection: Any) -> tuple[int, int, int]:
        nonlocal looked_at
        kept = _named_one_after_another(connection, 20, hold=hold, close=close)
        looks = []
        for count in (50, 100):
            looked_at = 0
            for number in range(count):
                cursor = connection.cursor(f"small_{count}_{number}", withhold=hold)
                cursor.execute("SELECT 1")
                if close:
                    cursor.close()
            looks.append(looked_at)
        # Twice the cursors, twice the looks: none looks at those before it.
        assert looks[1] <= 2 * looks[0] + 2
        return kept, tracemalloc.get_traced_memory()[1], connection.info.backend_pid

    with ConnectionPool(url, min_size=1, max_size=1, open=True, configure=configure) as pool:
        db = AppDatabase(pool=pool)
        tracemalloc.start()
        try:
            if threaded:
                kept, peak, pid = asyncio.run(db.run(work))
            else:
                with db.transaction() as connection:
                    kept, peak, pid = work(connection)
        finally:
            tracemalloc.stop()
        assert kept < PAGE
        assert peak < 5 * PAGE
        with db.transaction() as connection:
            # The same connection, on which nothing of the block is open.
            assert connection.info.backend_pid == pid
            assert connection.execute("SELECT count(*) FROM pg_cursors").fetchone() == (0,)


@pytest.mark.parametrize("backend", ["postgres"])
def test_a_pool_whose_connections_return_on_close_gets_no_busy_one(url: str) -> None:
    from psycopg_pool import ConnectionPool

    with ConnectionPool(url, min_size=1, max_size=1, open=True, close_returns=True) as pool:
        db = AppDatabase(pool=pool)
        with pytest.raises(AppDatabaseError, match="left a query running"), db.transaction() as c:
            stream = _begun(c.cursor().stream(MANY))
        with db.transaction() as c:
            assert c.execute("SELECT 1").fetchone() == (1,)
        del stream


# Rows


@ON_BOTH
def test_rows_read_by_name_and_dict_on_both_backends(db: AppDatabase, backend: str) -> None:
    db.migrate([NOTES])
    with db.transaction() as connection:
        _add(connection, 1, "hello")
        row = connection.execute("SELECT id, body FROM app.notes WHERE id = 1").fetchone()
    assert row is not None
    assert row["id"] == 1
    assert row["body"] == "hello"
    assert dict(row) == {"id": 1, "body": "hello"}
    first, second = row
    if backend == "sqlite":
        assert isinstance(row, sqlite3.Row)
        assert row[0] == 1
        assert tuple(row) == (1, "hello")
        assert (first, second) == (1, "hello")
        with pytest.raises(AttributeError):
            row.get("body")
        assert "body" not in row
        assert "hello" in row
    else:
        assert type(row) is dict
        with pytest.raises(KeyError):
            _ = row[0]
        assert tuple(row) == ("id", "body")
        assert (first, second) == ("id", "body")
        assert row.get("body") == "hello"
        assert "body" in row


@ON_BOTH
def test_app_database_doc_first_example_runs_on_both_backends(
    backend: str, url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = Path(__file__).resolve().parents[2] / "docs" / "app-database.md"
    match = re.search(r"```python\n(.*?)\n```", doc.read_text(encoding="utf-8"), re.DOTALL)
    assert match is not None
    snippet = match.group(1)
    assert 'row["state"]' in snippet

    for name in ("CAYU_DATABASE_URL", "CAYU_DATABASE_DIRECT_URL", "CAYU_REQUIRE_POSTGRES"):
        monkeypatch.delenv(name, raising=False)
    if backend == "postgres":
        monkeypatch.setenv("CAYU_DATABASE_URL", url)

    namespace: dict[str, Any] = {"__file__": str(tmp_path / "example.py")}
    code = compile(snippet, str(doc), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    try:
        coro = eval(code, namespace)
        assert coro is not None
        asyncio.run(coro)
        db = namespace["db"]
        open_order = namespace["open_order"]
        assert db.backend == backend
        assert namespace["state"] == "open"
        # Calling open_order again exercises reading row["state"] on an existing row.
        assert asyncio.run(db.run(open_order)) == "open"
        with db.transaction() as connection:
            connection.execute("UPDATE app.orders SET state = 'closed' WHERE id = '42'")
        assert asyncio.run(db.run(open_order)) == "closed"
    finally:
        if isinstance(namespace.get("db"), AppDatabase):
            namespace["db"].close()
