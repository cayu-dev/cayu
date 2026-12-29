"""Cross-process coordination for a shared local artifact root."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Protocol
from uuid import uuid4

from cayu._validation import require_clean_nonblank
from cayu.artifacts.base import ArtifactStoreUnavailableError


class ArtifactLock(Protocol):
    """Exclude all mutations of one store, even when its owner disconnects."""

    def hold(self, store_id: str, fingerprint: Callable[[], str]) -> AbstractContextManager[None]:
        """Refuse a stale view and retain exclusion until all file calls have stopped."""
        ...


class PostgresArtifactLock:
    """Serialize filesystem operations with a durable owner and a database lock.

    Use a dedicated PostgreSQL connection in the calling filesystem thread.
    A transaction-level advisory lock alone can disappear while that thread
    still owns a write. Commit an owner before entry and clear only the same
    owner after the last file operation. No owner expires by elapsed time.
    """

    def __init__(self, dsn: str) -> None:
        self._dsn = require_clean_nonblank(dsn, "dsn")
        self._local = threading.Lock()

    def _connect(self) -> Any:
        import psycopg

        return psycopg.connect(self._dsn, autocommit=True)

    @staticmethod
    def _lock(connection: Any, key: str) -> None:
        connection.execute("SET LOCAL idle_in_transaction_session_timeout = 0")
        connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))

    @staticmethod
    def _key(store_id: str) -> str:
        return hashlib.sha256(require_clean_nonblank(store_id, "store_id").encode()).hexdigest()

    def initialize(self) -> None:
        """Install the coordination table once, using a schema writable by the operator."""
        with self._local, self._connect() as connection, connection.transaction():
            self._lock(connection, "shared artifact coordination")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS artifact_publication_locks ("
                "store_key text PRIMARY KEY, owner text, fingerprint text NOT NULL)"
            )

    @contextmanager
    def hold(self, store_id: str, fingerprint: Callable[[], str]) -> Iterator[None]:
        key = self._key(store_id)
        token = uuid4().hex
        with self._local, self._connect() as connection:
            # Keep waiters behind this dedicated session across the owner
            # commit. Closing the connection releases the advisory lock.
            connection.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (key,))
            with connection.transaction():
                row = connection.execute(
                    "SELECT owner, fingerprint FROM artifact_publication_locks WHERE store_key=%s",
                    (key,),
                ).fetchone()
                if row and row[0] is not None:
                    raise ArtifactStoreUnavailableError(
                        "Shared artifact ownership is unresolved. Retry after the writer stops."
                    )
                observed = fingerprint()
                if row is not None and row[1] != observed:
                    raise ArtifactStoreUnavailableError(
                        "Shared artifact inventory is stale or changed outside its lock."
                    )
                connection.execute(
                    "INSERT INTO artifact_publication_locks(store_key, owner, fingerprint) "
                    "VALUES (%s, %s, %s) ON CONFLICT (store_key) DO UPDATE SET owner=excluded.owner",
                    (key, token, observed),
                )
            with connection.transaction():
                row = connection.execute(
                    "SELECT owner FROM artifact_publication_locks WHERE store_key=%s FOR UPDATE",
                    (key,),
                ).fetchone()
                if not row or row[0] != token:
                    raise ArtifactStoreUnavailableError("Shared artifact ownership changed.")
                # Finish even a refused operation before forwarding the error.
                failure = None
                try:
                    yield
                except BaseException as exc:
                    failure = exc
                connection.execute(
                    "UPDATE artifact_publication_locks SET fingerprint=%s, owner=NULL "
                    "WHERE store_key=%s AND owner=%s",
                    (fingerprint(), key, token),
                )
            if failure is not None:
                raise failure

    def reconcile(
        self, store_id: str, fingerprint: Callable[[], str], *, writers_stopped: bool
    ) -> None:
        """Rebaseline an inspected root only after every writer was stopped."""
        if writers_stopped is not True:
            raise ValueError("Confirm that every shared artifact writer has stopped.")
        key = self._key(store_id)
        with self._local, self._connect() as connection, connection.transaction():
            self._lock(connection, key)
            connection.execute(
                "UPDATE artifact_publication_locks SET fingerprint=%s, owner=NULL "
                "WHERE store_key=%s",
                (fingerprint(), key),
            )
