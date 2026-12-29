"""A close asks for a child whose outcome isn't published yet before it closes the parent."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_close_leaves_forks_alone import _in_world

from cayu import SessionStatus
from cayu.sessions import InMemorySessionStore, SessionStatusConflict
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.queries import SessionQuery
from cayu.storage import SQLiteSessionStore


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_child_that_has_just_stopped_refuses_the_close_of_its_parent_first(
    backend, monkeypatch, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        store = InMemorySessionStore if backend == "memory" else SQLiteSessionStore
        release, stopped, published = store.release_session_invocation, asyncio.Event(), []
        goes_on = asyncio.Event()

        async def waits(self, *args, **options):
            stopped.set()
            await goes_on.wait()
            published.append(True)
            return await release(self, *args, **options)

        monkeypatch.setattr(store, "release_session_invocation", waits)
        child = asyncio.create_task(world.source("child", parent="source"))
        await asyncio.wait_for(stopped.wait(), 30)
        assert await world.status("child") is SessionStatus.INTERRUPTED and not published

        for _ in range(2):
            with pytest.raises(SessionStatusConflict, match="isn't published yet"):
                await world.app.close_session("source", reason="No longer needed.")
            kept = await delete_sessions(
                world.app, SessionQuery(labels={"job": "source"}), close_reason="Reset"
            )
            assert "isn't published yet" in kept.refused[0].reason and kept.closed == ()
            assert await world.status("source") is SessionStatus.INTERRUPTED

        goes_on.set()
        await child
        monkeypatch.undo()
        await world.app.close_session("source", reason="No longer needed.")
        for session_id in ("source", "child"):
            assert await world.status(session_id) is SessionStatus.FAILED

    _in_world(scenario, backend, request, sqlite_resources)
