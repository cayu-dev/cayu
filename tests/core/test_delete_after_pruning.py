"""Ending and deleting a session after its events were pruned."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import timedelta

import pytest
from tests.core.test_resume_after_pruning import ENDS, SESSION, _copy, _World
from tests.core.test_targeted_tool_grants import _codec, _RememberTool

from cayu.events import Event, EventType
from cayu.sessions import EventQuery, SessionStatus
from cayu.storage import RetentionMode, SessionRetentionPolicy
from cayu.tools.grants import TargetedToolGrant

GRANT = TargetedToolGrant(request_id="request", tool_id="cayu:remember")
REFUSED = "terminal publication evidence is incomplete"


async def _delete(world: _World, how: str) -> None:
    if how == "delete":
        await world.app.delete_session(SESSION, finished_only=False)
        return
    await world.store.apply_retention_policy(
        SessionRetentionPolicy(
            older_than=timedelta(microseconds=1), mode=RetentionMode.DELETE, dry_run=False
        )
    )


@pytest.mark.parametrize("recovered", [False, True], ids=["as pruned", "after a recovery"])
@pytest.mark.parametrize(
    ("kind", "grants", "how"),
    [
        ("fail", (), "delete"),
        ("fail", (), "retention"),
        ("fail", (GRANT,), "delete"),
        ("fail", (GRANT,), "retention"),
        # Retention takes no interrupted session.
        ("stop", (), "delete"),
    ],
)
def test_a_pruned_session_that_ended_is_deleted(tmp_path, kind, grants, how, recovered) -> None:
    async def scenario() -> None:
        world = _World(
            tmp_path,
            tools=(_RememberTool(),) if grants else (),
            codec=_codec() if grants else None,
        )
        try:
            assert await world.turn(kind, grants=grants) is ENDS[kind]
            await world.prune(SESSION)
            # A grant keeps two events of its interaction.
            assert bool(await world.types()) is bool(grants)
            if recovered:
                await world.recover()
            await _delete(world, how)
            assert await world.store.load(SESSION) is None
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


def test_wherever_a_prune_cuts_the_session_is_deleted(tmp_path) -> None:
    async def scenario() -> None:
        recorded = _World(tmp_path)
        try:
            await recorded.turn("fail")
            events = await recorded.store.load_events(SESSION)
        finally:
            await recorded.store.close()

        for position, last_pruned in enumerate(events):
            world = _World(_copy(tmp_path, str(position)))
            try:
                await world.prune(SESSION, through=last_pruned)
                await _delete(world, "retention" if position % 2 else "delete")
                assert await world.store.load(SESSION) is None, last_pruned.type
            finally:
                await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


@pytest.mark.parametrize("how", ["delete", "retention"])
@pytest.mark.parametrize("died_after", [EventType.SESSION_RESUMED, EventType.TURN_COMPLETED])
def test_a_run_that_was_cut_short_is_recovered_before_it_is_deleted(
    tmp_path, died_after, how
) -> None:
    async def scenario() -> None:
        world = _World(tmp_path)

        async def die(event: Event) -> None:
            if event.type is died_after:
                _copy(tmp_path, "died")

        try:
            await world.turn("fail")
            await world.turn("fail", meanwhile=die)
        finally:
            await world.store.close()

        with closing(sqlite3.connect(tmp_path / "died" / "sessions.sqlite")) as connection:
            connection.execute(
                "UPDATE cayu_session_execution_owners SET owner_json = "
                "json_set(owner_json, '$.lease_expires_at', '2020-01-01T00:00:00Z')"
            )
            connection.commit()
        world = _World(tmp_path / "died")
        try:
            # The first run was released. That says nothing of the second one.
            await world.prune(SESSION)
            if how == "delete":
                with pytest.raises(ValueError):
                    await _delete(world, how)
            else:
                await _delete(world, how)
            session = await world.store.load(SESSION)
            assert session is not None

            await world.recover()
            session = await world.store.load(SESSION)
            assert session is not None
            # Retention takes no interrupted session.
            await _delete(world, "delete" if session.status is SessionStatus.INTERRUPTED else how)
            assert await world.store.load(SESSION) is None
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


def test_a_pruned_session_is_closed_once(tmp_path) -> None:
    async def scenario() -> None:
        world = _World(tmp_path)
        try:
            await world.turn("stop")
            await world.prune(SESSION)
            await world.app.close_session(SESSION, reason="no longer needed")
            session = await world.store.load(SESSION)
            assert session is not None and session.status is SessionStatus.FAILED
            assert (await world.types()).count(EventType.SESSION_FAILED) == 1

            # A sweep that found no end would finish this close again on every pass.
            await world.prune(SESSION)
            assert await world.app.recover_abandoned_sessions(inactive_for_seconds=0) == ()
            assert await world.types() == []
            await _delete(world, "delete")
            assert await world.store.load(SESSION) is None
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


def _forget_chaining(path) -> None:
    """Leave the stored events as a version without the event chain wrote them."""

    with closing(sqlite3.connect(path / "sessions.sqlite")) as connection:
        connection.execute("UPDATE cayu_events SET chain_hash = NULL")
        connection.execute("DELETE FROM cayu_event_chains")
        connection.commit()


def test_only_pruning_counts_as_pruning(tmp_path) -> None:
    async def scenario() -> None:
        world = _World(tmp_path)
        try:
            await world.turn("fail")
            old = await world.store.load_events(SESSION)
        finally:
            await world.store.close()
        _forget_chaining(tmp_path)

        async def pruned_through() -> int | None:
            return (await world.store.read_event_chain_head(SESSION)).pruned_through

        world = _World(tmp_path)
        try:
            await world.turn("fail")
            head = await world.store.read_event_chain_head(SESSION)
            assert head.starts_after_sequence is not None
            assert head.pruned_through is None

            # Events from before chaining have no hash, so nothing records that they went.
            await world.prune(SESSION, through=old[0])
            assert old[0].id not in {e.id for e in await world.store.load_events(SESSION)}
            assert await world.store.read_event_chain_head(SESSION) == head

            # Across the border, and once more.
            records = await world.store.query_events(EventQuery(session_id=SESSION, limit=1000))
            new = [r for r in records if r.sequence > head.starts_after_sequence]
            for last in (new[0], new[3]):
                await world.prune(SESSION, through=last.event)
                left = await world.store.query_events(EventQuery(session_id=SESSION, limit=1000))
                gone = {r.sequence for r in new} - {r.sequence for r in left}
                assert last.sequence in gone
                assert await pruned_through() == max(gone)
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


def test_a_session_from_before_chaining_resumes_and_is_deleted_after_a_prune(tmp_path) -> None:
    async def scenario() -> None:
        world = _World(tmp_path)
        try:
            await world.turn("fail")
        finally:
            await world.store.close()
        _forget_chaining(tmp_path)
        world = _World(tmp_path)
        try:
            await world.prune(SESSION)
            assert await world.types() == []
        finally:
            await world.store.close()

        world = _World(_copy(tmp_path, "resumed"))
        try:
            assert await world.turn("answer") is SessionStatus.COMPLETED
        finally:
            await world.store.close()

        # Nothing says that its run ended, so a recovery writes the end again first.
        world = _World(_copy(tmp_path, "deleted"))
        try:
            with pytest.raises(ValueError, match=REFUSED):
                await _delete(world, "delete")
            await world.recover()
            assert (await world.types()).count(EventType.SESSION_FAILED) == 1
            await _delete(world, "delete")
            assert await world.store.load(SESSION) is None
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))
