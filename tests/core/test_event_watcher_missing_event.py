"""A watcher whose pending event was deleted, or no longer matches, goes on with the others."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import product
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
        settle = partial(harness.watchers.settle_pending_event, reason="deleted")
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
        # The old query is still registered, so a version that uses it may be retrying.
        changed = harness.watcher(kind=EventType.SESSION_COMPLETED)
        assert await harness.idle(changed) == [("held_elsewhere", 0, 0)]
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

        harness.watchers.settle_pending_event = EventWatcherStore.settle_pending_event.__get__(
            harness.watchers
        )
        [result] = await harness.app.run_event_watchers([harness.watcher()])
        assert result.error is not None and "can't settle a pending event" in result.error
        assert result.deliveries == []

    run(scenario)


CHANGED = "The watcher's query was changed and no longer matches this event."


class Versions:
    """Versions of one watcher, told apart by the kinds of event their query matches."""

    def __init__(self, harness: Harness) -> None:
        self.harness = harness
        #: Each delivery: the version's kinds, the event's kind and the attempt.
        self.calls: list[tuple[str, str, int]] = []
        self.failing: set[str] = set()
        self.sequences: dict[str, int] = {}

    async def append(self, *names: str) -> None:
        """One event for each name, of the kind that the name starts with."""

        session_id = f"{self.harness.prefix}events"
        if not self.sequences:
            await self.harness.sessions.create(
                RunRequest(session_id=session_id, agent_name="assistant", messages=[]),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
        for name in names:
            event = Event(type=f"custom.{name[0]}", session_id=session_id, payload={"name": name})
            await self.harness.sessions.append_event(session_id, event)
            query = EventQuery(session_id=session_id, event_type=event.type)
            self.sequences[name] = (await self.harness.sessions.query_events(query))[-1].sequence

    def watcher(self, kinds: str, *, lease_seconds: float = 60, **query: Any) -> EventWatcher:
        async def handler(context: Any) -> None:
            self.calls.append((kinds, context.record.event.payload["name"], context.attempt))
            if kinds in self.failing:
                raise RuntimeError("the mail server is down")

        types = tuple(f"custom.{kind}" for kind in kinds)
        return EventWatcher(
            name="mail",
            query=EventQuery(event_types=types, **query),
            handler=handler,
            lease_seconds=lease_seconds,
        )

    async def run(self, kinds: str, **options: Any) -> Any:
        [result] = await self.harness.app.run_event_watchers([self.watcher(kinds, **options)])
        assert result.error is None, result.error
        return result

    async def retire(self, kinds: str) -> None:
        """Forget a version's query, as a person does once it no longer runs."""

        store = self.harness.watchers
        query = {"event_types": [f"custom.{kind}" for kind in kinds]}
        known = (await store.load_state("mail")).queries
        [query_id] = [item.query_id for item in known if item.query == query]
        marked = await store.forget_watcher_query("mail", query_id)
        assert await store.forget_watcher_query("mail", query_id, confirm=marked.forget_mark)

    async def letters(self) -> list[tuple[str, int]]:
        names = {sequence: name for name, sequence in self.sequences.items()}
        return [(names[at], attempts) for at, attempts, _ in await self.harness.letters()]


@pytest.mark.parametrize("later", [True, False])
def test_an_event_that_no_query_matches_any_more_is_recorded(run, later: bool) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("b1", "a2", *(["b3"] if later else []))
        versions.failing.add("a")
        await versions.run("a")
        await versions.run("a")
        await versions.retire("a")
        result = await versions.run("b")
        # What only the new query matches is delivered, also from before the settled event.
        expected = ["b1", "b3"] if later else ["b1"]
        assert [name for kinds, name, _ in versions.calls if kinds == "b"] == expected
        assert result.deliveries[0].status.value == "dead_lettered"
        assert await versions.letters() == [("a2", 2)]
        [(_, _, error)] = await harness.letters()
        assert error.startswith(CHANGED) and "the mail server is down" in error
        assert await harness.idle(versions.watcher("b")) == [("nothing_waiting", 0, 0)]

    run(scenario)


def test_the_last_event_of_a_changed_query_does_not_wait_for_a_newer_one(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1")
        versions.failing.add("a")
        await versions.run("a")
        assert await harness.idle(versions.watcher("b")) == [("held_elsewhere", 0, 0)]
        await versions.retire("a")
        assert await harness.idle(versions.watcher("b")) == [("nothing_waiting", 0, 1)]
        assert await versions.letters() == [("a1", 1)]

    run(scenario)


def test_an_earlier_event_that_matches_now_goes_before_the_waiting_one(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("b1", "a2", "b3")
        versions.failing.add("a")
        await versions.run("a")
        await versions.run("a")
        versions.calls.clear()
        await versions.run("ab")
        assert versions.calls == [("ab", "b1", 1), ("ab", "a2", 1), ("ab", "b3", 1)]
        assert await versions.letters() == []

    run(scenario)


def test_an_abandoned_event_is_recorded_once_nothing_touched_it_for_a_lease(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1", "b2")
        versions.failing.add("a")
        await versions.run("a")
        result = await versions.run("b", lease_seconds=60)
        assert result.blocked_by_active_lease and result.deliveries == []
        await asyncio.sleep(0.3)
        await versions.run("b", lease_seconds=0.2)
        assert await versions.letters() == [("a1", 1)]
        assert versions.calls == [("a", "a1", 1), ("b", "b2", 1)]

    run(scenario)


@pytest.mark.parametrize("new", ["b", "ab"])
def test_versions_side_by_side_do_not_undo_each_others_attempts(run, new: str) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("b1", "a2")
        versions.failing |= {"a", new}
        for _ in range(12):
            await versions.run("a")
            await versions.run(new)
        await versions.append("a3", "b4")
        versions.failing.clear()
        await versions.run("a")
        await versions.run(new)
        # Each event was given up on after its three attempts, and none was tried again.
        attempts: dict[str, list[int]] = {}
        for _, name, attempt in versions.calls:
            attempts.setdefault(name, []).append(attempt)
        assert attempts["a2"][-3:] == [1, 2, 3]
        assert ("a2", 3) in await versions.letters()
        if new == "ab":
            # The first version's one attempt was put back when the earlier event took its place.
            assert attempts["a2"] == [1, 1, 2, 3] and attempts["b1"] == [1, 2, 3]
            assert await versions.letters() == [("b1", 3), ("a2", 3)]
        assert attempts["a3"] == [1] and attempts["b4"] == [1]

    run(scenario)


def test_a_settled_event_is_not_delivered_again_when_the_query_goes_back(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1")
        versions.failing.add("a")
        await versions.run("a")
        await versions.retire("a")
        await versions.run("b")
        versions.failing.clear()
        versions.calls.clear()
        await versions.append("a2")
        # Resolved or not, the letter says that this name is done with the event.
        await harness.watchers.resolve_dead_letter("mail", versions.sequences["a1"])
        assert await harness.idle(versions.watcher("a")) == [("nothing_waiting", 1, 0)]
        assert versions.calls == [("a", "a2", 1)]

    run(scenario)


def test_a_running_delivery_decides_an_event_the_query_no_longer_matches(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1", "b2")
        await versions.run("b", before_sequence=versions.sequences["a1"])
        query = EventQuery(event_type="custom.a", session_id=f"{harness.prefix}events")
        [record] = await harness.sessions.query_events(query)
        claim = await harness.watchers.claim_event(
            watcher_name="mail", record=record, lease_seconds=60
        )
        # No registered query matches it, and still the live claim holds.
        assert (await versions.run("b")).blocked_by_active_lease
        delivery = await harness.watchers.mark_success(claim)
        assert delivery.status.value == "succeeded"
        await versions.run("b")
        assert versions.calls == [("b", "b2", 1)] and await versions.letters() == []

    run(scenario)


def test_an_event_outside_a_calls_window_stays_for_another_call(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1")
        versions.failing.add("a")
        await versions.run("a")
        query = EventQuery(event_type="custom.a", session_id=f"{harness.prefix}events")
        [record] = await harness.sessions.query_events(query)
        for window in (
            {"until": record.event.timestamp - timedelta(days=1)},
            {"before_sequence": record.sequence},
        ):
            # Untouched for longer than its lease, so nothing else keeps it pending.
            await asyncio.sleep(0.1)
            result = await versions.run("a", lease_seconds=0.05, **window)
            assert (result.deliveries, result.blocked_by_active_lease) == ([], False)
        assert await versions.letters() == []
        await versions.run("a")
        assert versions.calls[-1] == ("a", "a1", 2)

    run(scenario)


@pytest.mark.parametrize("window", ["until", "before_sequence"])
def test_a_call_that_ends_before_the_waiting_event_does_not_put_it_back(run, window: str) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("b1", "a2")
        versions.failing.add("a")
        await versions.run("a")
        await versions.run("a")
        query = EventQuery(event_type="custom.a", session_id=f"{harness.prefix}events")
        [record] = await harness.sessions.query_events(query)
        # Later in sequence, but with an earlier time: ``until`` lets it in.
        early = Event(
            type="custom.b",
            session_id=f"{harness.prefix}events",
            payload={"name": "b3"},
            timestamp=record.event.timestamp - timedelta(days=1),
        )
        await harness.sessions.append_event(early.session_id, early)
        end: dict[str, Any] = {
            "until": {"until": record.event.timestamp - timedelta(microseconds=1)},
            "before_sequence": {"before_sequence": record.sequence},
        }[window]
        [result] = await harness.app.run_event_watchers([versions.watcher("ab", **end)])
        assert result.deliveries == []
        assert result.error is not None and "must settle first" in result.error
        state = await harness.watchers.load_state("mail")
        assert (state.pending_event_sequence, state.pending_attempt) == (record.sequence, 2)

    run(scenario)


def test_a_query_marked_to_be_forgotten_still_keeps_its_versions_event(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1")
        versions.failing.add("a")
        await versions.run("a")
        [known] = (await harness.watchers.load_state("mail")).queries
        await harness.watchers.forget_watcher_query("mail", known.query_id)
        # The version still runs, and registers its query again with its next pass.
        assert (await versions.run("b")).blocked_by_active_lease
        assert await versions.letters() == []
        await versions.run("a")
        assert versions.calls == [("a", "a1", 1), ("a", "a1", 2)]

    run(scenario)


def test_a_registered_query_that_ends_before_the_event_does_not_keep_it(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1", "b2")
        versions.failing.add("a")
        await versions.run("a")
        await versions.retire("a")
        ended = versions.watcher("a", before_sequence=versions.sequences["a1"])
        await harness.watchers.register_watcher("mail", ended.query)
        assert not (await versions.run("b")).blocked_by_active_lease
        assert await versions.letters() == [("a1", 1)]
        assert versions.calls[-1] == ("b", "b2", 1)

    run(scenario)


def test_what_a_pass_does_with_a_waiting_event_it_does_not_read_first(run) -> None:
    """Every case of: the call's window, the query, who else wants the event, and the lease."""

    async def scenario(harness: Harness) -> None:
        start = datetime.now(UTC) - timedelta(days=1)
        lease = 1.0
        cases = list(
            product(
                ("open", "until", "before_sequence"),
                ("matches", "changed"),
                ("nobody", "other version", "marked"),
                ("fresh", "over"),
            )
        )
        prepared: list[tuple[str, dict[str, Any], int, int]] = []
        calls: dict[str, list[tuple[str, int]]] = {}

        def watcher(name: str, query: dict[str, Any], *, fails: bool, seconds: float) -> Any:
            async def handler(context: Any) -> None:
                if fails:
                    raise RuntimeError("the mail server is down")
                event = context.record.event
                calls.setdefault(name, []).append((event.type, context.attempt))

            return EventWatcher(
                name=name, query=EventQuery(**query), handler=handler, lease_seconds=seconds
            )

        for number, (window, _, wanted_by, _) in enumerate(cases):
            name = f"mail-{number}"
            session_id = f"{harness.prefix}{name}"
            await harness.sessions.create(
                RunRequest(session_id=session_id, agent_name="assistant", messages=[]),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            for hours, kind in enumerate(("early", "waiting")):
                await harness.sessions.append_event(
                    session_id,
                    Event(
                        type=f"custom.{kind}",
                        session_id=session_id,
                        timestamp=start + timedelta(hours=hours),
                    ),
                )
            early, waiting = [
                record.sequence
                for record in await harness.sessions.query_events(
                    EventQuery(
                        session_id=session_id, event_types=("custom.early", "custom.waiting")
                    )
                )
            ]
            old = {"session_id": session_id, "event_type": "custom.waiting"}
            [failed] = await harness.app.run_event_watchers(
                [watcher(name, old, fails=True, seconds=60)]
            )
            assert [delivery.status.value for delivery in failed.deliveries] == ["failed"]
            [known] = (await harness.watchers.load_state(name)).queries
            if wanted_by != "other version":
                marked = await harness.watchers.forget_watcher_query(name, known.query_id)
                if wanted_by == "nobody":
                    assert await harness.watchers.forget_watcher_query(
                        name, known.query_id, confirm=marked.forget_mark
                    )
            end = {
                "open": {},
                "until": {"until": start + timedelta(minutes=30)},
                "before_sequence": {"before_sequence": waiting},
            }[window]
            prepared.append((name, {"session_id": session_id, **end}, early, waiting))

        await asyncio.sleep(lease)
        for case, (name, query, early, waiting) in zip(cases, prepared, strict=True):
            window, matching, wanted_by, age = case
            types = ("custom.early", "custom.waiting") if matching == "matches" else None
            query["event_types"] = types or ("custom.early",)
            seconds = lease if age == "over" else 600
            [result] = await harness.app.run_event_watchers(
                [watcher(name, query, fails=False, seconds=seconds)]
            )
            state = await harness.watchers.load_state(name)
            letters = [(at, attempts) for at, attempts, _ in await harness.letters(name)]
            seen = calls.get(name, [])
            pending = (state.pending_event_sequence, state.pending_attempt, state.cursor_sequence)
            if window != "open":
                # Not now: neither put back nor given up on.
                assert result.error is not None and "must settle first" in result.error, case
                assert (pending, letters, seen) == ((waiting, 1, 0), [], []), case
            elif matching == "matches":
                # Put back, and delivered in its order.
                assert result.error is None, case
                assert (pending, letters) == ((None, 0, waiting), []), case
                assert seen == [("custom.early", 1), ("custom.waiting", 1)], case
            elif wanted_by == "nobody" or age == "over":
                # Given up on, and what waited before it is delivered.
                assert result.error is None, case
                assert (pending, letters) == ((None, 0, early), [(waiting, 1)]), case
                assert seen == [("custom.early", 1)], case
            else:
                assert result.blocked_by_active_lease and result.error is None, case
                assert (pending, letters, seen) == ((waiting, 1, 0), [], []), case

    run(scenario)


def test_the_cursor_moves_to_a_settled_event_when_nothing_waits_before_it(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("a1")
        versions.failing.add("a")
        await versions.run("a")
        await versions.retire("a")
        await versions.run("b")
        # A release that doesn't look for the dead letter doesn't find the event again either.
        state = await harness.watchers.load_state("mail")
        assert state.cursor_sequence == versions.sequences["a1"]
        assert await versions.letters() == [("a1", 1)]

    run(scenario)


def test_the_cursor_stays_while_a_write_before_the_settled_event_is_open(run) -> None:
    async def scenario(harness: Harness) -> None:
        if harness.dsn is None:
            pytest.skip("Only PostgreSQL has open writes beside a reader.")
        import psycopg

        versions = Versions(harness)
        await versions.append("b1")
        await versions.run("b")
        await versions.retire("b")
        cursor = (await harness.watchers.load_state("mail")).cursor_sequence
        one_session = {"session_id": f"{harness.prefix}other"}
        async with await psycopg.AsyncConnection.connect(harness.dsn) as connection:
            await connection.execute(
                "INSERT INTO cayu_events (session_id, session_order, event_id, event_type, "
                "timestamp, payload, event) SELECT session_id, session_order + 100, "
                "event_id || '-open', event_type, timestamp, payload, event "
                "FROM cayu_events ORDER BY sequence LIMIT 1"
            )
            await harness.ended("other")
            # A watcher of one session reads past the open write.
            old = replace(
                versions.watcher("a"), query=EventQuery(event_type="custom.done", **one_session)
            )
            versions.failing.add("a")
            await harness.app.run_event_watchers([old])
            [known] = (await harness.watchers.load_state("mail")).queries
            marked = await harness.watchers.forget_watcher_query("mail", known.query_id)
            await harness.watchers.forget_watcher_query(
                "mail", known.query_id, confirm=marked.forget_mark
            )
            [result] = await harness.app.run_event_watchers([versions.watcher("b")])
            assert [item.status.value for item in result.deliveries] == ["dead_lettered"]
            assert (await harness.watchers.load_state("mail")).cursor_sequence == cursor
            await connection.rollback()

    run(scenario)


def test_a_deleted_event_of_a_changed_query_passes_over_nothing(run) -> None:
    async def scenario(harness: Harness) -> None:
        versions = Versions(harness)
        await versions.append("b1")
        await harness.ended("first")
        harness.during = _fail
        await harness.idle()
        await harness.delete("first")
        await versions.run("b")
        assert versions.calls == [("b", "b1", 1)]
        [(_, _, error)] = await harness.letters()
        assert error.startswith(DELETED)

    run(scenario)
