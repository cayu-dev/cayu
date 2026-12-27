"""What the application databases of this process have open, and what a forked one makes of it.

A fork copies the parent's connections and the memory around them, but not its threads. The
child begins with an empty record. It keeps the parent's open transactions only so that
nothing here closes them, and can't use them.
"""

from __future__ import annotations

import os
import socket
import sqlite3
import threading
from contextlib import AbstractContextManager
from typing import Any

Key = tuple[int, tuple[object, ...]]


class Process:
    """The open transactions of one process, by thread and database."""

    def __init__(self, parent: Process | None = None) -> None:
        # A connection is None until its transaction has begun.
        self.open: dict[Key, tuple[AbstractContextManager[Any], Any]] = {}
        self.inherited = [] if parent is None else [*parent.inherited, *parent.open.items()]
        # SQLite's own record of its locks was copied too. For it these files stay in use here,
        # also after the parent's transaction has ended.
        self.files_in_use = {
            database for (_thread, database), _ in self.inherited if database[0] == "sqlite"
        }


_current = Process()


def current() -> Process:
    return _current


class LeftToItsProcess(AbstractContextManager[Any]):
    """A transaction that only the process that began it ends."""

    def __init__(self, key: Key, transaction: AbstractContextManager[Any]) -> None:
        self._key, self._transaction, self._process = key, transaction, _current

    def __enter__(self) -> Any:
        self._process.open[self._key] = (self._transaction, None)
        try:
            connection = self._transaction.__enter__()
        except BaseException:
            del self._process.open[self._key]
            raise
        self._process.open[self._key] = (self._transaction, connection)
        return connection

    def __exit__(self, *error: Any) -> bool | None:
        if self._process is not _current:
            return None
        try:
            return self._transaction.__exit__(*error)
        finally:
            del self._process.open[self._key]


def _forked() -> None:
    global _current
    parent, _current = _current, Process(_current)
    for (thread, _database), (_transaction, connection) in parent.open.items():
        # Only the thread that forked goes on here, perhaps inside its own block.
        if thread == threading.get_ident() and connection is not None:
            _cut_off(connection)


def _cut_off(connection: Any) -> None:
    """Make every statement on this process's copy of the connection fail."""

    if isinstance(connection, sqlite3.Connection):
        connection.set_authorizer(lambda *_: sqlite3.SQLITE_DENY)
    elif not connection.closed:
        # The parent's socket stays as it is; here its number leads to a closed one.
        ours, theirs = socket.socketpair()
        with ours, theirs:
            os.dup2(ours.fileno(), connection.fileno(), inheritable=False)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forked)
