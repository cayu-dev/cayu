"""A watcher whose pending event was deleted records that and goes on with later events."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest

from cayu import CayuApp
from cayu.events import Event, EventType
from cayu.observability import EventWatcher, run_event_watchers_until_idle
from cayu.observability.watchers import (
    EventWatcherClaim,
    EventWatcherLeaseLost,
    EventWatcherStore,
    InMemoryEventWatcherStore,
)
from cayu.sessions import InMemorySessionStore
from cayu.sessions._access_rules import (
    SessionAccessRule,
    SessionAccessScope,
    SessionAccessSelector,
    _query_bounds,
    _SessionAccessBounds,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.sessions.store import SessionStore
from cayu.storage.application import open_application_stores
from cayu.storage.retention import (
    RetentionMode,
    RetentionProtection,
    SessionRetentionPolicy,
)

pytestmark = pytest.mark.store_semantics


@dataclass
class Harness:
    kind: str
    app: CayuApp
    dsn: str | None = None
    seen: list[str] = field(default_factory=list)
    #: What the watcher's handler does with a session's event.
    during: Callable[[str], Awaitable[None]] | None = None
    max_attempts: int = 3

    #: Deleted ids can't be used again, also by another test on the same database.
    prefix: str = field(default_factory=lambda: f"{uuid4().hex}-")

    @property
    def sessions(self) -> Any:
        return self.app.session_store

    @property
    def watchers(self) -> Any:
        return self.app.event_watcher_store

    def watcher(self, name: str = "mail", *, kind: str = "custom.done") -> EventWatcher:
        async def handler(context: Any) -> None:
            session_id = context.record.event.session_id.removeprefix(self.prefix)
            if self.during is not None:
                await self.during(session_id)
            self.seen.append(session_id)

        return EventWatcher(
            name=name,
            query=EventQuery(event_type=kind),
            handler=handler,
            max_attempts=self.max_attempts,
        )

    async def ended(self, session_id: str) -> None:
        """An ended session with one event that the watcher waits for."""

        session_id = self.prefix + session_id
        await self.sessions.create(
            RunRequest(session_id=session_id, agent_name="assistant", messages=[]),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await self.sessions.append_event(
            session_id, Event(type="custom.done", session_id=session_id)
        )
        await self.sessions.update_status(session_id, SessionStatus.COMPLETED)
        await self.sessions.append_event(
            session_id, Event(type=EventType.SESSION_COMPLETED, session_id=session_id)
        )
        while (claim := await self.sessions.claim_persisted_event_side_effect()) is not None:
            await self.sessions.mark_persisted_event_side_effect_delivered(claim)

    async def delete(self, session_id: str) -> None:
        await self.app.delete_session(self.prefix + session_id)

    async def record(self, session_id: str) -> Any:
        query = EventQuery(session_id=self.prefix + session_id, event_type="custom.done")
        return (await self.sessions.query_events(query))[0]

    async def idle(self, *watchers: EventWatcher) -> list[tuple[str, int, int]]:
        results = await run_event_watchers_until_idle(
            self.app, watchers=watchers or [self.watcher()]
        )
        return [(r.reason.value, r.delivered, r.dead_lettered) for r in results]

    async def letters(self, name: str = "mail") -> list[tuple[int, int, str]]:
        letters = await self.watchers.list_dead_letters(name)
        return [(letter.event_sequence, letter.attempts, letter.error) for letter in letters]


async def _fail(_session_id: str) -> None:
    raise RuntimeError("the mail server is down")


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def run(request: pytest.FixtureRequest, tmp_path: Any) -> Callable[..., None]:
    dsn = None
    if request.param == "postgres":
        import psycopg

        dsn = request.getfixturevalue("migrated_postgres_url")
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(
                "TRUNCATE cayu_sessions, "
                "cayu_event_watcher_state, cayu_event_watcher_dead_letters, "
                "cayu_event_watcher_settlements CASCADE"
            )

    def runner(scenario: Callable[[Harness], Awaitable[None]]) -> None:
        async def main() -> None:
            if request.param == "memory":
                app = CayuApp(
                    session_store=InMemorySessionStore(),
                    event_watcher_store=InMemoryEventWatcherStore(),
                    enable_logging=False,
                )
                await scenario(Harness("memory", app))
                await app.aclose()
                return
            async with open_application_stores(dsn, sqlite_path=tmp_path / "cayu.db") as stores:
                app = CayuApp(session_store=stores.session_store, enable_logging=False)
                await scenario(Harness(request.param, app, dsn))
                await app.aclose()

        asyncio.run(main())

    return runner


DELETED = "The event was deleted, with its session, before it was delivered."


def test_an_event_deleted_before_its_retry_is_recorded_and_later_ones_go_on(run) -> None:
    async def scenario(harness: Harness) -> None:
        other = EventWatcher(
            name="other", query=EventQuery(event_type="custom.done"), handler=lambda _context: None
        )
        await harness.ended("first")
        sequence = (await harness.record("first")).sequence
        harness.during = _fail
        assert await harness.idle(other, harness.watcher()) == [
            ("nothing_waiting", 1, 0),
            ("failed", 0, 0),
        ]
        await harness.delete("first")
        harness.during = None
        await harness.ended("second")
        assert await harness.idle(other, harness.watcher()) == [
            ("nothing_waiting", 1, 0),
            ("nothing_waiting", 1, 1),
        ]
        assert harness.seen == ["second"]
        [(at, attempts, error)] = await harness.letters()
        assert (at, attempts) == (sequence, 1)
        assert error.startswith(DELETED) and "the mail server is down" in error
        # Nothing depends on the letter, and a person can still settle it.
        resolved = await harness.watchers.resolve_dead_letter("mail", sequence)
        assert resolved.resolved_at is not None
        assert await harness.letters() == []

    run(scenario)


def test_a_deleted_event_is_recorded_when_no_later_one_waits(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("only")
        harness.during = _fail
        await harness.idle()
        await harness.delete("only")
        assert await harness.idle() == [("nothing_waiting", 0, 1)]
        assert await harness.idle() == [("nothing_waiting", 0, 0)]
        [result] = await harness.app.run_event_watchers([harness.watcher()])
        assert (result.deliveries, result.error) == ([], None)

    run(scenario)


def test_the_limit_counts_a_deleted_event(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        harness.during = _fail
        await harness.idle()
        await harness.delete("first")
        harness.during = None
        await harness.ended("second")
        [result] = await harness.app.run_event_watchers([harness.watcher()], limit=1)
        [delivery] = result.deliveries
        assert delivery.status.value == "dead_lettered"
        assert harness.seen == []
        await harness.app.run_event_watchers([harness.watcher()], limit=1)
        assert harness.seen == ["second"]

    run(scenario)


@pytest.mark.parametrize("fails", [False, True])
def test_an_event_deleted_while_its_handler_runs_counts_as_the_handler_ended(run, fails) -> None:
    async def scenario(harness: Harness) -> None:
        async def delete(session_id: str) -> None:
            await harness.delete(session_id)
            if fails:
                raise RuntimeError("after the delete")

        await harness.ended("first")
        harness.during = delete
        [first] = await harness.idle()
        assert first == (("failed", 0, 0) if fails else ("nothing_waiting", 1, 0))
        harness.during = None
        await harness.ended("second")
        assert await harness.idle() == [("nothing_waiting", 1, int(fails))]
        assert len(await harness.letters()) == int(fails)
        assert harness.seen[-1] == "second"

    run(scenario)


def test_a_deleted_event_waits_for_the_lease_that_holds_it(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        record = await harness.record("first")
        claim = await harness.watchers.claim_event(
            watcher_name="mail", record=record, lease_seconds=60
        )
        assert isinstance(claim, EventWatcherClaim)
        await harness.delete("first")
        await harness.ended("second")
        # The other worker's handler may still succeed.
        assert await harness.idle() == [("held_elsewhere", 0, 0)]
        assert await harness.letters() == [] and harness.seen == []
        await harness.watchers.mark_success(claim)
        assert await harness.idle() == [("nothing_waiting", 1, 0)]
        assert await harness.letters() == []

    run(scenario)


def test_a_deleted_event_is_recorded_once_its_lease_ran_out(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        record = await harness.record("first")
        claim = await harness.watchers.claim_event(
            watcher_name="mail", record=record, lease_seconds=0.05
        )
        assert isinstance(claim, EventWatcherClaim)
        await harness.delete("first")
        await asyncio.sleep(0.1)
        await harness.ended("second")
        assert await harness.idle() == [("nothing_waiting", 1, 1)]
        assert await harness.letters() == [(record.sequence, 1, DELETED)]
        # The worker that lost the lease can't change what was recorded.
        with pytest.raises(EventWatcherLeaseLost):
            await harness.watchers.mark_success(claim)
        assert await harness.letters() == [(record.sequence, 1, DELETED)]

    run(scenario)


def test_only_the_pending_event_can_be_settled_as_deleted(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        record = await harness.record("first")
        settle = harness.watchers.settle_missing_event
        assert (
            await settle("mail", event_id=record.event.id, event_sequence=record.sequence) is None
        )
        harness.during = _fail
        await harness.idle()
        assert await settle("mail", event_id="another", event_sequence=record.sequence) is None
        assert (
            await settle("mail", event_id=record.event.id, event_sequence=record.sequence + 1)
            is None
        )
        assert (await harness.watchers.load_state("mail")).pending_event_id == record.event.id
        assert await harness.letters() == []

    run(scenario)


def test_an_event_that_stopped_matching_the_query_is_not_taken_for_deleted(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        harness.during = _fail
        await harness.idle()
        await harness.idle(harness.watcher(kind=EventType.SESSION_COMPLETED))
        assert await harness.letters() == []
        assert (await harness.watchers.load_state("mail")).pending_event_id is not None

    run(scenario)


def test_a_watcher_with_nothing_pending_reads_as_before(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        await harness.idle()
        reads: list[EventQuery] = []
        query_events = harness.sessions.query_events

        async def counted(query: EventQuery) -> Any:
            reads.append(query)
            return await query_events(query)

        harness.sessions.query_events = counted
        [result] = await harness.app.run_event_watchers([harness.watcher()])
        assert result.deliveries == [] and len(reads) == 1

    run(scenario)


def test_retention_keeps_a_pending_event_and_forgets_a_settled_one(run) -> None:
    async def scenario(harness: Harness) -> None:
        if harness.kind == "memory":
            pytest.skip("Only the SQL stores prune sessions.")
        policy = SessionRetentionPolicy(
            older_than=timedelta(microseconds=1), mode=RetentionMode.DELETE, dry_run=False
        )

        async def prune() -> tuple[list[str], list[str]]:
            report = await harness.sessions.apply_retention_policy(policy)
            for item in report.protected:
                assert item.protections == (RetentionProtection.EVENT_DELIVERY_BACKLOG,)
            return (
                [item.item_id.removeprefix(harness.prefix) for item in report.items],
                [item.item_id.removeprefix(harness.prefix) for item in report.protected],
            )

        # The last event of a session, so that the settled cursor is past all of it.
        watcher = harness.watcher(kind=EventType.SESSION_COMPLETED)
        await harness.ended("first")
        harness.during = _fail
        await harness.idle(watcher)
        assert await prune() == ([], ["first"])
        await harness.delete("first")
        harness.during = None
        await harness.ended("second")
        await harness.idle(watcher)
        assert len(await harness.letters()) == 1
        # The letter names an event that is gone, so it holds no session.
        assert await prune() == (["second"], [])

    run(scenario)


def test_an_open_write_does_not_make_an_event_look_deleted(run) -> None:
    async def scenario(harness: Harness) -> None:
        if harness.dsn is None:
            pytest.skip("Only PostgreSQL has open writes beside a reader.")
        import psycopg

        await harness.ended("first")
        harness.during = _fail
        await harness.idle()
        async with await psycopg.AsyncConnection.connect(harness.dsn) as connection:
            await connection.execute(
                "INSERT INTO cayu_events (session_id, session_order, event_id, event_type, "
                "timestamp, payload, event) SELECT session_id, session_order + 100, "
                "event_id || '-open', event_type, timestamp, payload, event "
                "FROM cayu_events ORDER BY sequence LIMIT 1"
            )
            harness.during = None
            [result] = await harness.app.run_event_watchers([harness.watcher()])
            await connection.rollback()
        assert [delivery.status.value for delivery in result.deliveries] == ["succeeded"]
        assert harness.seen == ["first"] and await harness.letters() == []

    run(scenario)


def test_an_event_read_past_an_open_write_does_not_look_deleted(run) -> None:
    async def scenario(harness: Harness) -> None:
        if harness.dsn is None:
            pytest.skip("Only PostgreSQL has open writes beside a reader.")
        import psycopg

        def watcher(kind: str) -> EventWatcher:
            # Of one session, which reads what was written after a write still open.
            one = harness.watcher(kind=kind)
            query = one.query.model_copy(update={"session_id": f"{harness.prefix}first"})
            return replace(one, query=query)

        await harness.ended("other")
        async with await psycopg.AsyncConnection.connect(harness.dsn) as connection:
            await connection.execute(
                "INSERT INTO cayu_events (session_id, session_order, event_id, event_type, "
                "timestamp, payload, event) SELECT session_id, session_order + 100, "
                "event_id || '-open', event_type, timestamp, payload, event "
                "FROM cayu_events ORDER BY sequence LIMIT 1"
            )
            await harness.ended("first")
            harness.during = _fail
            [failed] = await harness.app.run_event_watchers([watcher("custom.done")])
            assert [delivery.status.value for delivery in failed.deliveries] == ["failed"]
            harness.during = None
            [result] = await harness.app.run_event_watchers([watcher("custom.other")])
            await connection.rollback()
        assert result.deliveries == [] and await harness.letters() == []
        [again] = await harness.app.run_event_watchers([watcher("custom.done")])
        assert [delivery.status.value for delivery in again.deliveries] == ["succeeded"]

    run(scenario)


def test_a_pass_that_ends_before_the_deleted_event_leaves_it(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        harness.during = _fail
        await harness.idle()
        await harness.delete("first")
        harness.during = None
        one = harness.watcher()
        sequence = (await harness.watchers.load_state(one.name)).pending_event_sequence
        for before, statuses in ((sequence, []), (sequence + 1, ["dead_lettered"])):
            query = one.query.model_copy(update={"before_sequence": before})
            [result] = await harness.app.run_event_watchers([replace(one, query=query)])
            assert [delivery.status.value for delivery in result.deliveries] == statuses
            assert len(await harness.letters()) == len(statuses)

    run(scenario)


@pytest.mark.parametrize("why", ["limited access", "no existence query"])
def test_an_event_that_may_still_exist_stays_pending(run, why: str) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        harness.during = _fail
        await harness.idle()
        await harness.delete("first")
        harness.during = None
        if why == "limited access":
            team = SessionAccessSelector(key="team", values=("one",))
            scope = SessionAccessScope(read=(SessionAccessRule(selectors=(team,)),))
            token = _query_bounds.set(_SessionAccessBounds(scope, scope))
            try:
                [result] = await harness.app.run_event_watchers([harness.watcher()])
            finally:
                _query_bounds.reset(token)
        else:
            exists = harness.sessions.event_exists
            harness.sessions.event_exists = SessionStore.event_exists.__get__(harness.sessions)
            [result] = await harness.app.run_event_watchers([harness.watcher()])
            harness.sessions.event_exists = exists
        assert (result.deliveries, result.error, await harness.letters()) == ([], None, [])
        # A pass that can tell records it.
        assert await harness.idle() == [("nothing_waiting", 0, 1)]

    run(scenario)


def test_a_store_without_the_call_reports_it_and_stays(run) -> None:
    async def scenario(harness: Harness) -> None:
        await harness.ended("first")
        harness.during = _fail
        await harness.idle()
        await harness.delete("first")

        harness.watchers.settle_missing_event = EventWatcherStore.settle_missing_event.__get__(
            harness.watchers
        )
        [result] = await harness.app.run_event_watchers([harness.watcher()])
        assert result.error is not None and "can't settle a deleted event" in result.error
        assert result.deliveries == []

    run(scenario)
