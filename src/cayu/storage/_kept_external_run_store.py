"""Session-store mixins for durable kept external-agent run records."""

from __future__ import annotations

import copy
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC
from typing import Any

from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.storage._kept_external_run_schema import (
    StoredKeptExternalRun,
    encode_json_object,
    format_kept_timestamp_sqlite,
    row_to_kept_external_run,
)

_COLUMNS = (
    "session_id, instance_id, backend, locator_json, record_json, "
    "controller_epoch, owner_token, created_at, expires_at"
)


def _clone_run(run: StoredKeptExternalRun) -> StoredKeptExternalRun:
    return StoredKeptExternalRun(
        session_id=run.session_id,
        instance_id=run.instance_id,
        backend=run.backend,
        locator=copy.deepcopy(run.locator),
        record=copy.deepcopy(run.record),
        controller_epoch=run.controller_epoch,
        owner_token=run.owner_token,
        created_at=run.created_at.astimezone(UTC),
        expires_at=run.expires_at.astimezone(UTC),
    )


def _validate_claim_epochs(expected_epoch: int, new_epoch: int) -> None:
    if type(expected_epoch) is not int or expected_epoch < 0:
        raise ValueError("expected_epoch must be a non-negative integer.")
    if type(new_epoch) is not int or new_epoch <= expected_epoch:
        raise ValueError("new_epoch must be an integer strictly greater than expected_epoch.")


class MemoryKeptExternalRunMixin:
    """In-memory implementation of durable kept external-agent run persistence."""

    _lock: Any
    _kept_external_runs: dict[str, StoredKeptExternalRun]

    async def save_kept_external_run(self, run: StoredKeptExternalRun) -> None:
        cloned = _clone_run(run)
        async with self._lock:
            if cloned.session_id in self._kept_external_runs:
                raise ValueError(
                    f"A kept external run record already exists for session {cloned.session_id!r}."
                )
            self._kept_external_runs[cloned.session_id] = cloned

    async def load_kept_external_run(self, session_id: str) -> StoredKeptExternalRun | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._lock:
            stored = self._kept_external_runs.get(session_id)
            return None if stored is None else _clone_run(stored)

    async def list_kept_external_runs(self) -> list[StoredKeptExternalRun]:
        async with self._lock:
            items = sorted(
                self._kept_external_runs.values(),
                key=lambda item: (item.created_at, item.session_id),
            )
            return [_clone_run(item) for item in items]

    async def claim_kept_external_run(
        self,
        session_id: str,
        *,
        instance_id: str,
        expected_epoch: int,
        new_epoch: int,
        owner_token: str,
    ) -> StoredKeptExternalRun | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        instance_id = require_clean_nonblank(instance_id, "instance_id")
        owner_token = require_clean_nonblank(owner_token, "owner_token")
        _validate_claim_epochs(expected_epoch, new_epoch)
        async with self._lock:
            current = self._kept_external_runs.get(session_id)
            if (
                current is None
                or current.instance_id != instance_id
                or current.controller_epoch != expected_epoch
            ):
                return None
            updated = replace(current, controller_epoch=new_epoch, owner_token=owner_token)
            self._kept_external_runs[session_id] = updated
            return _clone_run(updated)

    async def update_kept_external_run_locator(
        self,
        session_id: str,
        *,
        instance_id: str,
        expected_epoch: int,
        locator: Mapping[str, Any],
    ) -> bool:
        session_id = require_clean_nonblank(session_id, "session_id")
        instance_id = require_clean_nonblank(instance_id, "instance_id")
        if type(expected_epoch) is not int or expected_epoch < 0:
            raise ValueError("expected_epoch must be a non-negative integer.")
        encoded = encode_json_object(locator, "locator")
        del encoded
        cloned_locator = copy.deepcopy(dict(locator))
        async with self._lock:
            current = self._kept_external_runs.get(session_id)
            if (
                current is None
                or current.instance_id != instance_id
                or current.controller_epoch != expected_epoch
            ):
                return False
            self._kept_external_runs[session_id] = replace(current, locator=cloned_locator)
            return True

    async def delete_kept_external_run(
        self, session_id: str, *, instance_id: str | None = None
    ) -> bool:
        session_id = require_clean_nonblank(session_id, "session_id")
        if instance_id is not None:
            instance_id = require_clean_nonblank(instance_id, "instance_id")
        async with self._lock:
            current = self._kept_external_runs.get(session_id)
            if current is None:
                return False
            if instance_id is not None and current.instance_id != instance_id:
                return False
            del self._kept_external_runs[session_id]
            return True


class SQLiteKeptExternalRunMixin:
    """SQLite implementation of durable kept external-agent run persistence."""

    _run_read: Any
    _run_write: Any

    async def save_kept_external_run(self, run: StoredKeptExternalRun) -> None:
        locator_json = encode_json_object(run.locator, "locator")
        record_json = encode_json_object(run.record, "record")
        created_at = format_kept_timestamp_sqlite(run.created_at)
        expires_at = format_kept_timestamp_sqlite(run.expires_at)

        def write(connection: Any) -> None:
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    f"INSERT INTO cayu_kept_external_runs ({_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run.session_id,
                        run.instance_id,
                        run.backend,
                        locator_json,
                        record_json,
                        run.controller_epoch,
                        run.owner_token,
                        created_at,
                        expires_at,
                    ),
                )
                connection.commit()
            except sqlite3.IntegrityError as exc:
                connection.rollback()
                raise ValueError(
                    f"A kept external run record already exists for session {run.session_id!r}."
                ) from exc
            except BaseException:
                connection.rollback()
                raise

        await self._run_write(write)

    async def load_kept_external_run(self, session_id: str) -> StoredKeptExternalRun | None:
        session_id = require_clean_nonblank(session_id, "session_id")

        def read(connection: Any) -> StoredKeptExternalRun | None:
            row = connection.execute(
                f"SELECT {_COLUMNS} FROM cayu_kept_external_runs WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return None if row is None else row_to_kept_external_run(tuple(row))

        return await self._run_read(read)

    async def list_kept_external_runs(self) -> list[StoredKeptExternalRun]:
        def read(connection: Any) -> list[StoredKeptExternalRun]:
            rows = connection.execute(
                f"SELECT {_COLUMNS} FROM cayu_kept_external_runs ORDER BY created_at, session_id"
            ).fetchall()
            return [row_to_kept_external_run(tuple(row)) for row in rows]

        return await self._run_read(read)

    async def claim_kept_external_run(
        self,
        session_id: str,
        *,
        instance_id: str,
        expected_epoch: int,
        new_epoch: int,
        owner_token: str,
    ) -> StoredKeptExternalRun | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        instance_id = require_clean_nonblank(instance_id, "instance_id")
        owner_token = require_clean_nonblank(owner_token, "owner_token")
        _validate_claim_epochs(expected_epoch, new_epoch)

        def write(connection: Any) -> StoredKeptExternalRun | None:
            try:
                connection.execute("BEGIN IMMEDIATE")
                cursor = connection.execute(
                    "UPDATE cayu_kept_external_runs "
                    "SET controller_epoch = ?, owner_token = ? "
                    "WHERE session_id = ? AND instance_id = ? AND controller_epoch = ?",
                    (new_epoch, owner_token, session_id, instance_id, expected_epoch),
                )
                if cursor.rowcount != 1:
                    connection.rollback()
                    return None
                row = connection.execute(
                    f"SELECT {_COLUMNS} FROM cayu_kept_external_runs WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                connection.commit()
                return None if row is None else row_to_kept_external_run(tuple(row))
            except BaseException:
                connection.rollback()
                raise

        return await self._run_write(write)

    async def update_kept_external_run_locator(
        self,
        session_id: str,
        *,
        instance_id: str,
        expected_epoch: int,
        locator: Mapping[str, Any],
    ) -> bool:
        session_id = require_clean_nonblank(session_id, "session_id")
        instance_id = require_clean_nonblank(instance_id, "instance_id")
        if type(expected_epoch) is not int or expected_epoch < 0:
            raise ValueError("expected_epoch must be a non-negative integer.")
        locator_json = encode_json_object(locator, "locator")

        def write(connection: Any) -> bool:
            try:
                connection.execute("BEGIN IMMEDIATE")
                cursor = connection.execute(
                    "UPDATE cayu_kept_external_runs "
                    "SET locator_json = ? "
                    "WHERE session_id = ? AND instance_id = ? AND controller_epoch = ?",
                    (locator_json, session_id, instance_id, expected_epoch),
                )
                updated = cursor.rowcount == 1
                connection.commit()
                return updated
            except BaseException:
                connection.rollback()
                raise

        return await self._run_write(write)

    async def delete_kept_external_run(
        self, session_id: str, *, instance_id: str | None = None
    ) -> bool:
        session_id = require_clean_nonblank(session_id, "session_id")
        if instance_id is not None:
            instance_id = require_clean_nonblank(instance_id, "instance_id")

        def write(connection: Any) -> bool:
            try:
                connection.execute("BEGIN IMMEDIATE")
                if instance_id is None:
                    cursor = connection.execute(
                        "DELETE FROM cayu_kept_external_runs WHERE session_id = ?",
                        (session_id,),
                    )
                else:
                    cursor = connection.execute(
                        "DELETE FROM cayu_kept_external_runs "
                        "WHERE session_id = ? AND instance_id = ?",
                        (session_id, instance_id),
                    )
                deleted = cursor.rowcount == 1
                connection.commit()
                return deleted
            except BaseException:
                connection.rollback()
                raise

        return await self._run_write(write)


class PostgresKeptExternalRunMixin:
    """PostgreSQL implementation of durable kept external-agent run persistence."""

    _ready_connection: Any

    async def save_kept_external_run(self, run: StoredKeptExternalRun) -> None:
        locator_json = encode_json_object(run.locator, "locator")
        record_json = encode_json_object(run.record, "record")
        from psycopg import errors as pg_errors

        async with self._ready_connection() as conn, conn.cursor() as cur:
            try:
                await cur.execute(
                    f"INSERT INTO cayu_kept_external_runs ({_COLUMNS}) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        run.session_id,
                        run.instance_id,
                        run.backend,
                        locator_json,
                        record_json,
                        run.controller_epoch,
                        run.owner_token,
                        run.created_at,
                        run.expires_at,
                    ),
                )
                await conn.commit()
            except pg_errors.UniqueViolation as exc:
                await conn.rollback()
                raise ValueError(
                    f"A kept external run record already exists for session {run.session_id!r}."
                ) from exc
            except BaseException:
                await conn.rollback()
                raise

    async def load_kept_external_run(self, session_id: str) -> StoredKeptExternalRun | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._ready_connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"SELECT {_COLUMNS} FROM cayu_kept_external_runs WHERE session_id = %s",
                (session_id,),
            )
            row = await cur.fetchone()
            return None if row is None else row_to_kept_external_run(tuple(row))

    async def list_kept_external_runs(self) -> list[StoredKeptExternalRun]:
        async with self._ready_connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"SELECT {_COLUMNS} FROM cayu_kept_external_runs ORDER BY created_at, session_id"
            )
            rows = await cur.fetchall()
            return [row_to_kept_external_run(tuple(row)) for row in rows]

    async def claim_kept_external_run(
        self,
        session_id: str,
        *,
        instance_id: str,
        expected_epoch: int,
        new_epoch: int,
        owner_token: str,
    ) -> StoredKeptExternalRun | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        instance_id = require_clean_nonblank(instance_id, "instance_id")
        owner_token = require_clean_nonblank(owner_token, "owner_token")
        _validate_claim_epochs(expected_epoch, new_epoch)
        async with self._ready_connection() as conn, conn.cursor() as cur:
            try:
                await cur.execute(
                    "UPDATE cayu_kept_external_runs "
                    "SET controller_epoch = %s, owner_token = %s "
                    "WHERE session_id = %s AND instance_id = %s AND controller_epoch = %s "
                    f"RETURNING {_COLUMNS}",
                    (new_epoch, owner_token, session_id, instance_id, expected_epoch),
                )
                row = await cur.fetchone()
                await conn.commit()
                return None if row is None else row_to_kept_external_run(tuple(row))
            except BaseException:
                await conn.rollback()
                raise

    async def update_kept_external_run_locator(
        self,
        session_id: str,
        *,
        instance_id: str,
        expected_epoch: int,
        locator: Mapping[str, Any],
    ) -> bool:
        session_id = require_clean_nonblank(session_id, "session_id")
        instance_id = require_clean_nonblank(instance_id, "instance_id")
        if type(expected_epoch) is not int or expected_epoch < 0:
            raise ValueError("expected_epoch must be a non-negative integer.")
        locator_json = encode_json_object(locator, "locator")
        async with self._ready_connection() as conn, conn.cursor() as cur:
            try:
                await cur.execute(
                    "UPDATE cayu_kept_external_runs "
                    "SET locator_json = %s "
                    "WHERE session_id = %s AND instance_id = %s AND controller_epoch = %s",
                    (locator_json, session_id, instance_id, expected_epoch),
                )
                updated = cur.rowcount == 1
                await conn.commit()
                return updated
            except BaseException:
                await conn.rollback()
                raise

    async def delete_kept_external_run(
        self, session_id: str, *, instance_id: str | None = None
    ) -> bool:
        session_id = require_clean_nonblank(session_id, "session_id")
        if instance_id is not None:
            instance_id = require_clean_nonblank(instance_id, "instance_id")
        async with self._ready_connection() as conn, conn.cursor() as cur:
            try:
                if instance_id is None:
                    await cur.execute(
                        "DELETE FROM cayu_kept_external_runs WHERE session_id = %s",
                        (session_id,),
                    )
                else:
                    await cur.execute(
                        "DELETE FROM cayu_kept_external_runs "
                        "WHERE session_id = %s AND instance_id = %s",
                        (session_id, instance_id),
                    )
                deleted = cur.rowcount == 1
                await conn.commit()
                return deleted
            except BaseException:
                await conn.rollback()
                raise


__all__ = [
    "MemoryKeptExternalRunMixin",
    "PostgresKeptExternalRunMixin",
    "SQLiteKeptExternalRunMixin",
]
