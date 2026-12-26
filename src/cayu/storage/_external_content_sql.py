"""Read and write ``cayu_external_contents`` inside a transaction its caller owns."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any

from cayu.sessions._external_content import ExternalContent, ExternalContentConflict

# A body never changes once stored, and never moves between sessions. Writing the same
# one again changes nothing, except that a body stored without a session can be given one.
_PUT = """INSERT INTO cayu_external_contents
        (owner_kind, owner_key, session_id, sha256, byte_length, body)
    VALUES ({0}, {0}, {0}, {0}, {0}, {0})
    ON CONFLICT(owner_kind, owner_key) DO UPDATE SET
        session_id = COALESCE(cayu_external_contents.session_id, excluded.session_id),
        body = excluded.body
    WHERE cayu_external_contents.sha256 = excluded.sha256
        AND cayu_external_contents.byte_length = excluded.byte_length
        AND (cayu_external_contents.session_id IS NULL OR excluded.session_id IS NULL
            OR cayu_external_contents.session_id = excluded.session_id)"""
_GET = "SELECT body FROM cayu_external_contents WHERE owner_kind = {0} AND owner_key = {0}"
_DELETE = "DELETE FROM cayu_external_contents WHERE owner_kind = {0} AND owner_key = {0}"


def content_values(content: ExternalContent) -> tuple[object, ...]:
    ref = content.ref
    return (
        content.owner_kind,
        content.owner_key,
        content.session_id,
        ref.sha256,
        ref.byte_length,
        content.body,
    )


#: The same statements for a repository that turns ``?`` into its own placeholder.
PUT = _PUT.format("?")
GET = _GET.format("?")


def sqlite_put(connection: sqlite3.Connection, contents: Sequence[ExternalContent]) -> None:
    for content in contents:
        if connection.execute(_PUT.format("?"), content_values(content)).rowcount != 1:
            raise ExternalContentConflict()


def sqlite_get(connection: sqlite3.Connection, owner_kind: str, owner_key: str) -> str | None:
    row = connection.execute(_GET.format("?"), (owner_kind, owner_key)).fetchone()
    return None if row is None else row[0]


def sqlite_delete(connection: sqlite3.Connection, owner_kind: str, owner_key: str) -> None:
    connection.execute(_DELETE.format("?"), (owner_kind, owner_key))


async def postgres_put(cur: Any, contents: Sequence[ExternalContent]) -> None:
    for content in contents:
        await cur.execute(_PUT.format("%s"), content_values(content))
        if cur.rowcount != 1:
            raise ExternalContentConflict()


async def postgres_get(cur: Any, owner_kind: str, owner_key: str) -> str | None:
    await cur.execute(_GET.format("%s"), (owner_kind, owner_key))
    row = await cur.fetchone()
    return None if row is None else row[0]


async def postgres_delete(cur: Any, owner_kind: str, owner_key: str) -> None:
    await cur.execute(_DELETE.format("%s"), (owner_kind, owner_key))
