"""SQLite connections, transactions, diagnostics and off-thread ownership."""

from __future__ import annotations

import asyncio
import contextvars
import os
import random
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import Executor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar, cast
from urllib.parse import quote

from cayu.storage._diagnostic_inspection import (
    DiagnosticStoreInspectionChanged,
    current_diagnostic_store_inspection,
)

_T = TypeVar("_T")
_SQLITE_BUSY_TIMEOUT_MS = 5000
_WAL_RETRY_INITIAL_DELAY_SECONDS = 0.005
_WAL_RETRY_MAX_DELAY_SECONDS = 0.05


def _is_sqlite_busy_error(error: sqlite3.OperationalError) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) == sqlite3.SQLITE_BUSY
    return "database is locked" in str(error).lower()


def _enable_wal_mode(connection: sqlite3.Connection, *, schema: str | None = None) -> None:
    """Enable WAL mode, retrying SQLITE_BUSY within the connection busy timeout.

    Switching a new file into WAL mode upgrades a shared lock to exclusive.
    When two openers attempt that upgrade at the same time, SQLite returns
    SQLITE_BUSY immediately without invoking ``PRAGMA busy_timeout`` to avoid
    a lock-upgrade deadlock. Retry only that pragma on ``SQLITE_BUSY`` with
    short jittered backoff, clamping ``PRAGMA busy_timeout`` to the remaining
    budget on retry attempts so total wait stays within the existing timeout.
    ``schema`` names an attached database; without it the pragma is for ``main``.
    """
    pragma = "PRAGMA journal_mode = WAL"
    if schema is not None:
        pragma = f'PRAGMA "{schema}".journal_mode = WAL'
    deadline = time.monotonic() + (_SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    delay = _WAL_RETRY_INITIAL_DELAY_SECONDS
    timeout_clamped = False
    try:
        while True:
            try:
                connection.execute(pragma)
                if timeout_clamped:
                    connection.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
                return
            except sqlite3.OperationalError as error:
                if not _is_sqlite_busy_error(error):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(remaining, delay * random.uniform(0.5, 1.5)))
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms <= 0:
                    raise
                connection.execute(f"PRAGMA busy_timeout = {remaining_ms}")
                timeout_clamped = True
                delay = min(delay * 2.0, _WAL_RETRY_MAX_DELAY_SECONDS)
    except BaseException:
        if timeout_clamped:
            with suppress(Exception):
                connection.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
        raise


class SQLiteOperationRunner(Protocol):
    """Execute one operation while retaining connection and cancellation ownership."""

    def __call__(self, operation: Callable[[sqlite3.Connection], _T], /) -> Awaitable[_T]: ...


async def _run_off_thread_with_connection_ownership(
    lock: asyncio.Lock,
    connection: sqlite3.Connection,
    operation: Callable[[sqlite3.Connection], _T],
    *,
    executor: Executor | None = None,
    worker_started: asyncio.Event | None = None,
    interrupt_on_cancellation: bool = False,
) -> _T:
    """Keep a SQLite connection owned until its off-thread operation terminates.

    Cancelling an ``asyncio.to_thread`` await does not stop the worker thread.
    For an interruptible read, request ``sqlite3_interrupt()`` after cancellation;
    in every case defer the signal while holding the connection lock so no
    subsequent operation or shutdown can reuse the connection before the worker
    has left it in a terminal transaction state.
    """

    if type(interrupt_on_cancellation) is not bool:
        raise TypeError("interrupt_on_cancellation must be a bool.")

    async with lock:

        def capture_outcome() -> tuple[bool, object]:
            try:
                return True, operation(connection)
            except BaseException as worker_failure:
                # The executor future must complete normally even when the
                # operation raises CancelledError. That makes every cancellation
                # from shield() unambiguously caller-owned and keeps ownership
                # tied to the executor's physical completion.
                return False, worker_failure

        loop = asyncio.get_running_loop()
        context = contextvars.copy_context()
        worker = loop.run_in_executor(executor, context.run, capture_outcome)
        if worker_started is not None:
            worker_started.set()
        cancellation: asyncio.CancelledError | None = None

        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError as exc:
                if cancellation is None:
                    cancellation = exc
                    if interrupt_on_cancellation:
                        connection.interrupt()
            except BaseException:
                if worker.done():
                    break
                raise

        succeeded, outcome = worker.result()
        if not succeeded:
            if not isinstance(outcome, BaseException):
                raise RuntimeError("SQLite worker returned an invalid failure outcome.")
            if cancellation is None:
                raise outcome
            cancellation.add_note(
                "SQLite worker failed while caller cancellation was pending: "
                f"{type(outcome).__name__}: {outcome}"
            )
            raise cancellation from outcome
        if cancellation is not None:
            raise cancellation
        return cast("_T", outcome)


def connect(
    path: Path,
    *,
    read_only: bool = False,
    immutable: bool = False,
) -> sqlite3.Connection:
    from cayu.storage._phase_timing import timed_sqlite_connection
    from cayu.storage._sqlite_functions import _register_sqlite_functions

    if type(read_only) is not bool:
        raise TypeError("read_only must be a bool.")
    if type(immutable) is not bool:
        raise TypeError("immutable must be a bool.")
    if immutable and not read_only:
        raise ValueError("Immutable SQLite connections must be read-only.")
    if (
        current_diagnostic_store_inspection() is not None
        and not read_only
        and str(path) != ":memory:"
    ):
        return connect_read_only_inspection(path)
    if str(path) == ":memory:":
        if read_only:
            raise ValueError("Read-only connections require a file-backed SQLite database.")
    elif not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    if read_only:
        # A dedicated read-only connection lets queries run in worker threads
        # without contending with the writer connection's transactions (WAL
        # readers never block on the writer). query_only guards against any
        # accidental write slipping onto the read path. Immutable inspection is
        # reserved for closed, probe-free diagnostic use that must create no WAL
        # sidecars; it is not the live concurrent-reader mode.
        immutable_query = "&immutable=1" if immutable else ""
        uri = f"file:{quote(str(path.resolve()), safe='/')}?mode=ro{immutable_query}"
        connection = sqlite3.connect(uri, uri=True, check_same_thread=False)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
            connection.execute("PRAGMA query_only = ON")
            _register_sqlite_functions(connection)
            return timed_sqlite_connection(connection)
        except BaseException:
            with suppress(Exception):
                connection.close()
            raise
    connection = sqlite3.connect(path, check_same_thread=False)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
        if str(path) != ":memory:":
            _enable_wal_mode(connection)
        _register_sqlite_functions(connection)
        return timed_sqlite_connection(connection)
    except BaseException:
        with suppress(Exception):
            connection.close()
        raise


def _is_in_memory(connection: sqlite3.Connection) -> bool:
    return any(
        row[1] == "main" and row[2] == ""
        for row in connection.execute("PRAGMA database_list").fetchall()
    )


@dataclass(frozen=True)
class _SQLiteFileIdentity:
    device: int
    inode: int
    size: int
    modified_ns: int


def _sqlite_file_identity(path: Path) -> _SQLiteFileIdentity | None:
    try:
        stat_result = path.stat()
    except FileNotFoundError:
        return None
    return _SQLiteFileIdentity(
        device=stat_result.st_dev,
        inode=stat_result.st_ino,
        size=stat_result.st_size,
        modified_ns=stat_result.st_mtime_ns,
    )


def diagnostic_sqlite_source_missing(path: Path) -> bool:
    """Register a diagnostic absence guard for a missing file-backed database."""

    inspection = current_diagnostic_store_inspection()
    if inspection is None or str(path) == ":memory:":
        return False
    resolved = path.resolve()
    observed_paths = (resolved, Path(f"{resolved}-wal"), Path(f"{resolved}-shm"))
    before = tuple(_sqlite_file_identity(item) for item in observed_paths)
    if any(identity is not None for identity in before):
        return False

    def verify_source_remained_missing() -> None:
        after = tuple(_sqlite_file_identity(item) for item in observed_paths)
        if after != before:
            raise DiagnosticStoreInspectionChanged(
                "A missing SQLite diagnostic source appeared during collection."
            )

    inspection.add_verifier(verify_source_remained_missing)
    return True


def connect_read_only_inspection(path: Path) -> sqlite3.Connection:
    """Open a non-mutating SQLite diagnostic view without ignoring live WAL data."""

    if str(path) == ":memory:":
        raise ValueError("Diagnostic inspection requires a file-backed SQLite database.")
    resolved = path.resolve()
    wal_path = Path(f"{resolved}-wal")
    shm_path = Path(f"{resolved}-shm")
    before = tuple(_sqlite_file_identity(item) for item in (resolved, wal_path, shm_path))
    if before[0] is None:
        raise FileNotFoundError(os.fspath(resolved))

    # A live WAL database must use SQLite's locking-aware read-only mode so the
    # committed WAL frames remain visible. A static database can use immutable
    # mode, which guarantees inspection creates no journal sidecars.
    wal_exists = before[1] is not None
    shm_exists = before[2] is not None
    if wal_exists != shm_exists:
        raise sqlite3.OperationalError("SQLite WAL inspection sidecars are incomplete.")
    live_wal = wal_exists and shm_exists
    inspection = current_diagnostic_store_inspection()
    connection = connect(resolved, read_only=True, immutable=not live_wal)
    if inspection is not None and not live_wal:

        def verify_static_snapshot() -> None:
            after = tuple(_sqlite_file_identity(item) for item in (resolved, wal_path, shm_path))
            if after != before:
                raise DiagnosticStoreInspectionChanged(
                    "A static SQLite diagnostic snapshot changed during collection."
                )

        inspection.add_verifier(verify_static_snapshot)
    return connection


@contextmanager
def _overwriting_deleted(connection: sqlite3.Connection) -> Iterator[None]:
    """Have SQLite overwrite what the block deletes with zeros, not only free its space.

    Wrap the transaction with it. It covers what the block itself deletes: earlier edits
    left copies of their own, and the write-ahead log holds old pages until a checkpoint.
    """

    before = int(connection.execute("PRAGMA secure_delete").fetchone()[0])
    connection.execute("PRAGMA secure_delete = 1")
    try:
        yield
    finally:
        connection.execute(f"PRAGMA secure_delete = {before}")


@contextmanager
def _transaction(
    connection: sqlite3.Connection,
    *,
    begin_immediate: bool = True,
) -> Iterator[None]:
    """Run a block inside one owned SQLite transaction (BEGIN/COMMIT/ROLLBACK).

    Most revisions apply DDL, their data hook, and their revision marker
    atomically. Large revision-17 backfills instead use this helper for short,
    independently committed batches and explicit ready markers, making a crash
    resumable without holding one write lock for the entire data set.

    ``executescript`` cannot be used here: it force-commits any open transaction,
    so revision DDL is executed statement-by-statement.

    ``begin_immediate=False`` starts a deferred transaction. Read paths use it
    to hydrate one authorization-checked result from a stable WAL snapshot;
    writes still take the immediate writer reservation before inspecting state.
    """
    failure: BaseException | None = None
    suppress_implicit_context = False
    transaction_started = False
    try:
        if begin_immediate:
            connection.execute("BEGIN IMMEDIATE")
        else:
            connection.execute("BEGIN")
        transaction_started = True
        yield
        connection.commit()
    except BaseException as primary:
        if transaction_started:
            failure = _settle_failed_transaction(connection, primary)
            suppress_implicit_context = failure is not primary
        else:
            # A boundary wrapper can raise after SQLite accepted BEGIN. Probe
            # conservatively so that owned work is rolled back, while a closed
            # or otherwise unreadable connection preserves the original BEGIN
            # failure instead of manufacturing a cleanup aggregate.
            try:
                began_despite_error = connection.in_transaction
            except BaseException:
                failure = primary
            else:
                failure = (
                    _settle_failed_transaction(connection, primary)
                    if began_despite_error
                    else primary
                )
                suppress_implicit_context = failure is not primary
    if failure is not None:
        # A context-manager body exception remains Python's active implicit
        # context while __exit__ runs. Suppress that incidental chain because the
        # primary is already a cleanup aggregate's first explicit member. Preserve
        # an unchanged primary's own causal evidence when rollback succeeds.
        if suppress_implicit_context:
            raise failure from None
        raise failure


def _settle_failed_transaction(
    connection: sqlite3.Connection,
    primary: BaseException,
) -> BaseException:
    """Roll back ``primary`` or fence a connection whose cleanup is uncertain."""
    try:
        in_transaction = connection.in_transaction
    except BaseException as state_error:
        state_error.__context__ = None
        return _fence_failed_transaction(connection, primary, state_error)
    if not in_transaction:
        # A commit may have completed before its caller observed the failure.
        return primary
    try:
        connection.rollback()
    except BaseException as rollback_error:
        # The primary is already an explicit member of the aggregate. Remove only
        # Python's incidental handler context so it is represented exactly once.
        rollback_error.__context__ = None
        return _fence_failed_transaction(connection, primary, rollback_error)
    return primary


def _fence_failed_transaction(
    connection: sqlite3.Connection,
    primary: BaseException,
    cleanup_error: BaseException,
) -> BaseException:
    failures = [primary, cleanup_error]
    try:
        # Closing a SQLite connection abandons its active transaction and releases
        # writer ownership. The closed connection then fails closed on later use.
        connection.close()
    except BaseException as close_error:
        close_error.__context__ = None
        failures.append(close_error)
    return BaseExceptionGroup(
        "SQLite transaction failed and cleanup could not prove rollback",
        failures,
    )
