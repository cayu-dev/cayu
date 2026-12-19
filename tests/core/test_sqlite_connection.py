from __future__ import annotations

import multiprocessing as mp
import os
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cayu.storage import _sqlite_connection as sqlite_connection


def _spawned_connect_worker(
    worker_id: int,
    barrier: Any,
    paths: list[str],
    out_queue: Any,
) -> None:
    failures: list[tuple[int, str, str]] = []
    for index, raw_path in enumerate(paths):
        barrier.wait()
        try:
            connection = sqlite_connection.connect(Path(raw_path))
        except BaseException as exc:
            failures.append((index, type(exc).__name__, str(exc)))
        else:
            try:
                mode = str(connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                if mode != "wal":
                    failures.append((index, "JournalMode", mode))
            finally:
                connection.close()
    out_queue.put((worker_id, failures))


def _busy_error(
    message: str = "database is locked",
    *,
    code: int | None = sqlite3.SQLITE_BUSY,
) -> sqlite3.OperationalError:
    error = sqlite3.OperationalError(message)
    if code is not None:
        error.sqlite_errorcode = code
    return error


class _SpyConnection:
    """Minimal proxy around a real sqlite3.Connection for connect() setup tests."""

    def __init__(
        self,
        real: sqlite3.Connection,
        *,
        on_execute: Callable[[str], None] | None = None,
        on_execute_error: Callable[[str, BaseException], None] | None = None,
    ) -> None:
        self._real = real
        self._on_execute = on_execute
        self._on_execute_error = on_execute_error
        self.statements: list[str] = []
        self.closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_real", "_on_execute", "_on_execute_error", "statements", "closed"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._real, name, value)

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        self.statements.append(sql)
        if self._on_execute is not None:
            self._on_execute(sql)
        try:
            return self._real.execute(sql, parameters)
        except BaseException as exc:
            if self._on_execute_error is not None:
                self._on_execute_error(sql, exc)
            raise

    def close(self) -> None:
        self.closed = True
        self._real.close()


def _install_spy_connect(
    monkeypatch: pytest.MonkeyPatch,
    real_connect: Callable[..., sqlite3.Connection],
    *,
    on_execute: Callable[[str], None] | None = None,
    on_execute_error: Callable[[str, BaseException], None] | None = None,
) -> list[_SpyConnection]:
    spies: list[_SpyConnection] = []

    def spy_connect(*args: Any, **kwargs: Any) -> Any:
        spy = _SpyConnection(
            real_connect(*args, **kwargs),
            on_execute=on_execute,
            on_execute_error=on_execute_error,
        )
        spies.append(spy)
        return spy

    monkeypatch.setattr(sqlite_connection.sqlite3, "connect", spy_connect)
    return spies


def test_connect_concurrent_threads_opening_new_store_succeed(tmp_path: Path) -> None:
    runs = 50
    paths = [tmp_path / f"thread_new_{index}.sqlite" for index in range(runs)]
    barrier = threading.Barrier(2)
    failures: list[tuple[int, int, str, str]] = []
    lock = threading.Lock()

    def worker(worker_id: int) -> None:
        for index, path in enumerate(paths):
            barrier.wait()
            try:
                connection = sqlite_connection.connect(path)
            except BaseException as exc:
                with lock:
                    failures.append((worker_id, index, type(exc).__name__, str(exc)))
            else:
                try:
                    mode = str(connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                    assert mode == "wal"
                finally:
                    connection.close()

    threads = [threading.Thread(target=worker, args=(worker_id,)) for worker_id in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    for path in paths:
        check = sqlite_connection.connect(path)
        try:
            assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            check.close()


def test_connect_concurrent_processes_opening_new_store_succeed(tmp_path: Path) -> None:
    runs = 50
    paths = [tmp_path / f"proc_new_{index}.sqlite" for index in range(runs)]
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    out_queue = ctx.Queue()
    raw_paths = [str(path) for path in paths]
    processes = [
        ctx.Process(
            target=_spawned_connect_worker,
            args=(worker_id, barrier, raw_paths, out_queue),
        )
        for worker_id in range(2)
    ]
    for process in processes:
        process.start()
    results = [out_queue.get(timeout=120) for _ in range(2)]
    for process in processes:
        process.join(timeout=120)
        assert process.exitcode == 0

    failures = [(worker_id, item) for worker_id, items in results for item in items]
    assert failures == []
    for path in paths:
        check = sqlite_connection.connect(path)
        try:
            assert str(check.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            check.close()


def test_connect_existing_in_memory_and_read_only_make_no_wal_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = tmp_path / "existing.sqlite"
    seed = sqlite_connection.connect(existing)
    seed.close()

    sleeps: list[float] = []
    spies = _install_spy_connect(monkeypatch, sqlite3.connect)
    monkeypatch.setattr(sqlite_connection.time, "sleep", sleeps.append)

    existing_conn = sqlite_connection.connect(existing)
    try:
        assert spies[-1].statements == [
            "PRAGMA foreign_keys = ON",
            "PRAGMA busy_timeout = 5000",
            "PRAGMA journal_mode = WAL",
        ]
    finally:
        existing_conn.close()

    memory_conn = sqlite_connection.connect(Path(":memory:"))
    try:
        assert spies[-1].statements == [
            "PRAGMA foreign_keys = ON",
            "PRAGMA busy_timeout = 5000",
        ]
    finally:
        memory_conn.close()

    ro_conn = sqlite_connection.connect(existing, read_only=True)
    try:
        assert spies[-1].statements == [
            "PRAGMA busy_timeout = 5000",
            "PRAGMA query_only = ON",
        ]
    finally:
        ro_conn.close()

    assert sleeps == []


@pytest.mark.parametrize(
    "error",
    [
        _busy_error("attempt to write a readonly database", code=sqlite3.SQLITE_READONLY),
        _busy_error("database is locked", code=sqlite3.SQLITE_ERROR),
        _busy_error("database table is locked", code=sqlite3.SQLITE_LOCKED),
        _busy_error("disk I/O error", code=None),
    ],
)
def test_connect_non_busy_wal_error_fails_without_retry_and_closes_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: sqlite3.OperationalError,
) -> None:
    sleeps: list[float] = []
    wal_attempts = 0

    def on_execute(sql: str) -> None:
        nonlocal wal_attempts
        if sql == "PRAGMA journal_mode = WAL":
            wal_attempts += 1
            raise error

    spies = _install_spy_connect(monkeypatch, sqlite3.connect, on_execute=on_execute)
    monkeypatch.setattr(sqlite_connection.time, "sleep", sleeps.append)

    with pytest.raises(sqlite3.OperationalError) as exc_info:
        sqlite_connection.connect(tmp_path / "non_busy.sqlite")

    assert exc_info.value is error
    assert wal_attempts == 1
    assert sleeps == []
    assert len(spies) == 1
    assert spies[0].closed is True


def test_connect_readonly_directory_fails_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses directory write permissions")
    ro_dir = tmp_path / "ro_dir"
    ro_dir.mkdir()
    ro_db = ro_dir / "store.sqlite"
    seed = sqlite3.connect(ro_db)
    seed.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY)")
    seed.commit()
    seed.close()

    sleeps: list[float] = []
    spies = _install_spy_connect(monkeypatch, sqlite3.connect)
    monkeypatch.setattr(sqlite_connection.time, "sleep", sleeps.append)

    ro_db.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            sqlite_connection.connect(ro_db)
    finally:
        ro_dir.chmod(0o755)
        ro_db.chmod(0o644)

    assert getattr(exc_info.value, "sqlite_errorcode", None) == sqlite3.SQLITE_READONLY
    assert sleeps == []
    assert len(spies) == 1
    assert spies[0].statements.count("PRAGMA journal_mode = WAL") == 1
    assert spies[0].closed is True


@pytest.mark.parametrize(
    ("read_only", "target_sql"),
    [
        (False, "PRAGMA foreign_keys = ON"),
        (False, "PRAGMA busy_timeout = 5000"),
        (True, "PRAGMA busy_timeout = 5000"),
        (True, "PRAGMA query_only = ON"),
    ],
)
def test_connect_busy_error_outside_wal_pragma_is_not_retried_and_closes_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_only: bool,
    target_sql: str,
) -> None:
    db_path = tmp_path / "busy_elsewhere.sqlite"
    if read_only:
        seed = sqlite_connection.connect(db_path)
        seed.close()

    sleeps: list[float] = []
    attempts = 0

    def on_execute(sql: str) -> None:
        nonlocal attempts
        if sql == target_sql:
            attempts += 1
            raise _busy_error()

    spies = _install_spy_connect(monkeypatch, sqlite3.connect, on_execute=on_execute)
    monkeypatch.setattr(sqlite_connection.time, "sleep", sleeps.append)

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        sqlite_connection.connect(db_path, read_only=read_only)

    assert attempts == 1
    assert sleeps == []
    assert len(spies) == 1
    assert spies[0].closed is True


def test_connect_wal_busy_retry_clamps_timeout_restores_it_and_stops_at_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_connect = sqlite3.connect
    now = 100.0
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        assert seconds > 0
        sleeps.append(seconds)
        now += seconds

    monkeypatch.setattr(sqlite_connection.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(sqlite_connection.time, "sleep", fake_sleep)
    monkeypatch.setattr(sqlite_connection.random, "uniform", lambda _low, _high: 1.0)

    # 1. Transient SQLITE_BUSY clamps busy_timeout on retries and restores 5000 ms after success.
    transient_attempts = 0
    transient_errors = [
        _busy_error(code=sqlite3.SQLITE_BUSY),
        _busy_error(code=getattr(sqlite3, "SQLITE_BUSY_RECOVERY", sqlite3.SQLITE_BUSY)),
    ]

    def on_transient(sql: str) -> None:
        nonlocal transient_attempts
        if sql == "PRAGMA journal_mode = WAL":
            transient_attempts += 1
            if transient_attempts <= len(transient_errors):
                raise transient_errors[transient_attempts - 1]

    transient_spies = _install_spy_connect(monkeypatch, real_connect, on_execute=on_transient)
    recovered = sqlite_connection.connect(tmp_path / "recover.sqlite")
    try:
        assert transient_attempts == 3
        assert sleeps == [0.005, 0.01]
        assert transient_spies[0].closed is False
        timeout_statements = [
            statement
            for statement in transient_spies[0].statements
            if statement.startswith("PRAGMA busy_timeout = ")
        ]
        assert timeout_statements == [
            "PRAGMA busy_timeout = 5000",
            f"PRAGMA busy_timeout = {int((105.0 - (100.0 + 0.005)) * 1000)}",
            f"PRAGMA busy_timeout = {int((105.0 - (100.0 + 0.005 + 0.01)) * 1000)}",
            "PRAGMA busy_timeout = 5000",
        ]
        assert recovered.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert str(recovered.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
    finally:
        recovered.close()

    # 2. Persistent SQLITE_BUSY stops at the exact 5 s bound with no post-deadline attempt.
    sleeps.clear()
    now = 200.0
    persistent_attempts = 0
    attempt_times: list[float] = []

    def on_persistent(sql: str) -> None:
        nonlocal persistent_attempts
        if sql == "PRAGMA journal_mode = WAL":
            persistent_attempts += 1
            attempt_times.append(now)
            assert persistent_attempts <= 500, "WAL busy retry is unbounded"
            raise _busy_error()

    persistent_spies = _install_spy_connect(monkeypatch, real_connect, on_execute=on_persistent)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        sqlite_connection.connect(tmp_path / "exhausted.sqlite")

    # Deterministic backoff: 0.005 + 0.01 + 0.02 + 0.04 + 98 * 0.05 + 0.025 = 5.0 s (103 attempts).
    assert persistent_attempts == 103
    assert all(moment < 205.0 for moment in attempt_times)
    assert 0.0 <= 205.0 - now < 0.001
    assert len(persistent_spies) == 1
    assert persistent_spies[0].closed is True

    # 3. Sub-millisecond remaining budget rounds down to 0 ms and stops without another attempt.
    sleeps.clear()
    now = 300.0
    sub_ms_attempts = 0

    def fake_sleep_to_sub_ms(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        # Land 0.4 ms before deadline so remaining_ms = int(0.0004 * 1000) == 0.
        now = 304.9996

    def on_sub_ms(sql: str) -> None:
        nonlocal sub_ms_attempts
        if sql == "PRAGMA journal_mode = WAL":
            sub_ms_attempts += 1
            raise _busy_error()

    monkeypatch.setattr(sqlite_connection.time, "sleep", fake_sleep_to_sub_ms)
    sub_ms_spies = _install_spy_connect(monkeypatch, real_connect, on_execute=on_sub_ms)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        sqlite_connection.connect(tmp_path / "sub_ms.sqlite")

    assert sub_ms_attempts == 1
    assert len(sleeps) == 1
    assert 0.0 < 305.0 - now < 0.001
    assert sub_ms_spies[0].closed is True


def test_connect_late_exclusive_lock_clamps_native_busy_timeout_to_remaining_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a writer upgrades to EXCLUSIVE late in the retry window, real SQLite
    receives the clamped remaining budget rather than a fresh 5000 ms timeout."""
    db_path = tmp_path / "late_lock.sqlite"
    writer_ready = threading.Event()
    upgrade_now = threading.Event()
    exclusive_held = threading.Event()
    release_writer = threading.Event()
    writer_errors: list[BaseException] = []

    def writer_thread() -> None:
        writer = sqlite3.connect(db_path)
        try:
            writer.execute("CREATE TABLE sample (payload BLOB)")
            writer.execute("PRAGMA cache_size = 5")
            writer.commit()
            writer.execute("BEGIN IMMEDIATE")
            writer_ready.set()
            assert upgrade_now.wait(timeout=30.0)
            writer.execute("INSERT INTO sample VALUES (zeroblob(100000))")
            exclusive_held.set()
            assert release_writer.wait(timeout=30.0)
        except BaseException as exc:
            writer_errors.append(exc)
            writer_ready.set()
            exclusive_held.set()
        finally:
            writer.rollback()
            writer.close()

    thread = threading.Thread(target=writer_thread)
    thread.start()
    try:
        assert writer_ready.wait(timeout=30.0)
        assert writer_errors == []

        now = 100.0
        sleeps: list[float] = []
        last_clamped_ms: int | None = None
        native_timeout_under_exclusive: int | None = None
        wal_attempts_under_exclusive = 0

        def fake_monotonic() -> float:
            return now

        def fake_sleep(seconds: float) -> None:
            nonlocal now
            sleeps.append(seconds)
            now += seconds

        monkeypatch.setattr(sqlite_connection.time, "monotonic", fake_monotonic)
        monkeypatch.setattr(sqlite_connection.time, "sleep", fake_sleep)
        monkeypatch.setattr(sqlite_connection.random, "uniform", lambda _low, _high: 1.0)

        def on_execute(sql: str) -> None:
            nonlocal last_clamped_ms, native_timeout_under_exclusive, wal_attempts_under_exclusive
            if sql.startswith("PRAGMA busy_timeout = "):
                value = int(sql.split("=", 1)[1].strip())
                if value != 5000:
                    last_clamped_ms = value
            elif sql == "PRAGMA journal_mode = WAL" and now >= 104.85:
                if not upgrade_now.is_set():
                    upgrade_now.set()
                    assert exclusive_held.wait(timeout=30.0)
                    assert writer_errors == []
                wal_attempts_under_exclusive += 1
                native_timeout_under_exclusive = (
                    spies[-1]._real.execute("PRAGMA busy_timeout").fetchone()[0]
                )

        def on_execute_error(sql: str, _exc: BaseException) -> None:
            nonlocal now
            if sql == "PRAGMA journal_mode = WAL" and exclusive_held.is_set():
                assert last_clamped_ms is not None
                # Account for SQLite's native busy handler consuming its clamped budget.
                now += last_clamped_ms / 1000.0

        spies = _install_spy_connect(
            monkeypatch,
            sqlite3.connect,
            on_execute=on_execute,
            on_execute_error=on_execute_error,
        )

        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            sqlite_connection.connect(db_path)

        # Deterministic sleeps reach ~4.875 s (0.005+0.01+0.02+0.04+96*0.05), leaving 125 ms.
        assert exclusive_held.is_set()
        assert native_timeout_under_exclusive == 125
        assert native_timeout_under_exclusive == last_clamped_ms
        assert wal_attempts_under_exclusive == 1
        assert sum(sleeps) + (native_timeout_under_exclusive / 1000.0) == pytest.approx(
            5.0, abs=0.001
        )
        assert spies[0].closed is True
    finally:
        upgrade_now.set()
        release_writer.set()
        thread.join(timeout=30.0)
    assert writer_errors == []


@pytest.mark.parametrize("read_only", [False, True])
def test_connect_closes_connection_when_function_registration_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_only: bool,
) -> None:
    import cayu.storage._sqlite_functions as sqlite_functions

    db_path = tmp_path / "register_fail.sqlite"
    if read_only:
        seed = sqlite_connection.connect(db_path)
        seed.close()

    spies = _install_spy_connect(monkeypatch, sqlite3.connect)

    def fail_register(_connection: sqlite3.Connection) -> None:
        raise RuntimeError("injected registration failure")

    monkeypatch.setattr(sqlite_functions, "_register_sqlite_functions", fail_register)

    with pytest.raises(RuntimeError, match="injected registration failure"):
        sqlite_connection.connect(db_path, read_only=read_only)

    assert len(spies) == 1
    assert spies[0].closed is True
