"""Store-backed release selection and accounting for application operations."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from cayu._task_wait import await_task_resisting_cancellation
from cayu._validation import require_clean_nonblank

_PENDING_LOCK = threading.Lock()


@dataclass(frozen=True)
class ReleaseHolder:
    ticket: str
    process: str
    operation: str


@dataclass(frozen=True)
class ReleaseStatus:
    revision: str
    selected: str | None
    state: Literal["accepting", "draining", "finished"]
    holders: tuple[ReleaseHolder, ...]


class ReleaseAdmission:
    """One process incarnation of one release in a shared deployment scope.

    Use a persistent SQLite file or PostgreSQL DSN. The controller initializes
    an empty scope and selects the first release explicitly. Starting an old
    process or retrying a stale deploy cannot change the selected release.
    Administrative operations are synchronous. Use a thread in async code.
    """

    def __init__(
        self,
        database: str,
        *,
        backend: Literal["sqlite", "postgres"],
        scope: str,
        release: str,
        process: str,
    ) -> None:
        if backend not in ("sqlite", "postgres"):
            raise ValueError("Unknown admission database.")
        self._database = require_clean_nonblank(database, "database")
        if backend == "sqlite" and database == ":memory:":
            raise ValueError("Release admission needs a shared database.")
        self._pending: set[ReleaseHolder] = set()
        self._backend = backend
        self._scope = require_clean_nonblank(scope, "scope")
        self._release = require_clean_nonblank(release, "release")
        self._process = require_clean_nonblank(process, "process")

    def _connect(self) -> Any:
        if self._backend == "sqlite":
            return sqlite3.connect(self._database, timeout=10)
        import psycopg

        return psycopg.connect(self._database)

    @contextmanager
    def _transaction(self, *, install: bool = False) -> Iterator[Any]:
        db = self._connect()
        try:

            def execute(sql: str, *params: str | None) -> Any:
                return db.execute(
                    sql if self._backend == "sqlite" else sql.replace("?", "%s"), params
                )

            if self._backend == "sqlite":
                execute("BEGIN IMMEDIATE")
            if install:
                if self._backend == "postgres":
                    execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended('release admission schema',0))"
                    )
                execute(
                    "CREATE TABLE IF NOT EXISTS release_admissions (scope text PRIMARY KEY, selected text, revision text NOT NULL)"
                )
                execute(
                    "CREATE TABLE IF NOT EXISTS release_holders (scope text NOT NULL, release_id text NOT NULL, ticket text NOT NULL, process_id text NOT NULL, operation text NOT NULL, PRIMARY KEY(scope,ticket))"
                )
                execute(
                    "INSERT INTO release_admissions(scope,revision) VALUES (?,?) ON CONFLICT(scope) DO NOTHING",
                    self._scope,
                    uuid4().hex,
                )
            suffix = " FOR UPDATE" if self._backend == "postgres" else ""
            row = execute(
                "SELECT selected,revision FROM release_admissions WHERE scope=?" + suffix,
                self._scope,
            ).fetchone()
            if row is None:
                raise RuntimeError("Initialize the release admission scope first.")
            yield execute, row
            db.commit()
        finally:
            db.close()

    def initialize(self) -> None:
        """Create the scope if absent, without enabling admissions."""
        with self._transaction(install=True):
            pass

    def retry_cleanup(self) -> None:
        """Retry only tickets whose local operation has already finished."""
        with self._transaction() as (execute, _):
            pending = self._delete_pending(execute)
        self._forget(pending)

    def _delete_pending(self, execute: Any) -> tuple[ReleaseHolder, ...]:
        # The scope row is already locked. Use this connection for cleanup,
        # so a database outage never fans out into one connection per ticket.
        with _PENDING_LOCK:
            pending = tuple(self._pending)
        for holder in pending:
            self._delete(execute, holder)
        return pending

    def _forget(self, pending: tuple[ReleaseHolder, ...]) -> None:
        # Only forget a deletion after observing the transaction commit.
        with _PENDING_LOCK:
            self._pending.difference_update(pending)

    def _retire(self, holder: ReleaseHolder) -> None:
        try:
            self._finish(holder)
        except Exception:
            with _PENDING_LOCK:
                self._pending.add(holder)
            logging.getLogger(__name__).warning(
                "Release ticket cleanup pending. Retry with retry_cleanup()."
            )
        else:
            with _PENDING_LOCK:
                self._pending.discard(holder)

    def status(self) -> ReleaseStatus:
        with self._transaction() as (execute, (selected, revision)):
            pending = self._delete_pending(execute)
            holders = tuple(
                ReleaseHolder(*row)
                for row in execute(
                    "SELECT ticket,process_id,operation FROM release_holders WHERE scope=? AND release_id=? ORDER BY ticket",
                    self._scope,
                    self._release,
                )
            )
            status = ReleaseStatus(
                revision,
                selected,
                "accepting" if selected == self._release else "draining" if holders else "finished",
                holders,
            )

        self._forget(pending)
        return status

    def _select(self, revision: str, selected: str | None) -> str:
        with self._transaction() as (execute, (current, observed)):
            if observed != revision or (selected is None and current != self._release):
                raise ValueError("Release selection changed.")
            new = uuid4().hex
            execute(
                "UPDATE release_admissions SET selected=?,revision=? WHERE scope=?",
                selected,
                new,
                self._scope,
            )
            return new

    def accept(self, *, revision: str) -> str:
        """Select this release and drain any other one in the same transaction."""
        return self._select(revision, self._release)

    def drain(self, *, revision: str) -> str:
        """Stop this release from admitting work without selecting a replacement."""
        return self._select(revision, None)

    def _acquire(self, holder: ReleaseHolder) -> bool:
        inserted = False
        try:
            with self._transaction() as (execute, (selected, _)):
                pending = self._delete_pending(execute)
                if selected == self._release:
                    execute(
                        "INSERT INTO release_holders(scope,release_id,ticket,process_id,operation) VALUES (?,?,?,?,?)",
                        self._scope,
                        self._release,
                        holder.ticket,
                        holder.process,
                        holder.operation,
                    )
                    inserted = True
        except Exception:
            # Only commit or close can lose a successful insert's reply.
            if inserted:
                self._retire(holder)
            raise
        self._forget(pending)
        return inserted

    def _delete(self, execute: Any, holder: ReleaseHolder) -> None:
        execute(
            "DELETE FROM release_holders WHERE scope=? AND release_id=? AND ticket=? AND process_id=? AND operation=?",
            self._scope,
            self._release,
            holder.ticket,
            holder.process,
            holder.operation,
        )

    def _finish(self, holder: ReleaseHolder) -> None:
        with self._transaction() as (execute, _):
            self._delete(execute, holder)

    def reconcile(self, holder: ReleaseHolder, *, process_stopped: bool) -> None:
        """Retire one observed ticket after a supervisor has confirmed its process exited."""
        if process_stopped is not True:
            raise ValueError("Confirm that the ticket's process has stopped.")
        self._finish(holder)

    async def _enter(self, operation: str) -> _Ticket:
        from cayu.runtime.application_lifecycle import ReleaseDraining

        holder = ReleaseHolder(uuid4().hex, self._process, operation)
        result, cancel = await await_task_resisting_cancellation(
            asyncio.create_task(asyncio.to_thread(self._acquire, holder))
        )
        if result.error is not None:
            if cancel is not None:
                raise cancel from result.error
            raise result.error
        ticket = _Ticket(self, holder)
        if cancel is not None:
            if result.result:
                await ticket.leave()
            raise cancel
        if not result.result:
            raise ReleaseDraining("This release is not accepting new work.")
        return ticket


@dataclass
class _Ticket:
    gate: ReleaseAdmission
    holder: ReleaseHolder
    users: int = 1

    async def leave(self, failure: BaseException | None = None) -> None:
        self.users -= 1
        if self.users:
            return
        outcome, cancel = await await_task_resisting_cancellation(
            asyncio.create_task(asyncio.to_thread(self.gate._retire, self.holder))
        )
        if outcome.error is not None:
            raise outcome.error
        if cancel is not None:
            # Retry handles and other settlement evidence travel on explicit
            # causes. Cancellation during deletion must not hide the owner.
            if failure is not None and failure is not cancel:
                raise cancel from failure
            raise cancel
