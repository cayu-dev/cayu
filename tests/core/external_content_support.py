"""Change stored bodies behind a store's back, as damage or a bad restore would."""

from __future__ import annotations

import sqlite3

from cayu.sessions.memory import InMemorySessionStore


async def overwrite_bodies(store, body: str | None, session_id: str | None = None) -> int:
    """Set each stored body, of one session if named, or remove it; return their number."""
    if isinstance(store, InMemorySessionStore):
        contents = store._external_contents._contents
        selected = [
            (key, content)
            for key, content in contents.items()
            if session_id is None or content.session_id == session_id
        ]
        for key, content in selected:
            if body is None:
                del contents[key]
            else:
                contents[key] = content.model_copy(update={"body": body})
        return len(selected)
    statement, values = (
        ("DELETE FROM cayu_external_contents", ())
        if body is None
        else ("UPDATE cayu_external_contents SET body = {0}", (body,))
    )
    if session_id is not None:
        statement += " WHERE session_id = {0}"
        values = (*values, session_id)
    if hasattr(store, "_run_write"):

        def write(connection: sqlite3.Connection) -> int:
            count = connection.execute(statement.format("?"), values).rowcount
            connection.commit()
            return count

        return await store._run_write(write)
    async with store._ready_connection() as conn, conn.cursor() as cur:
        await cur.execute(statement.format("%s"), values)
        count = cur.rowcount
        await conn.commit()
        return count
