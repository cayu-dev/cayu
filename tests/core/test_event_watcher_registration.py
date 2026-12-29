"""Storage retention keeps what a registered event watcher still waits for, and only that."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from cayu import CayuApp
from cayu.cli import main
from cayu.events import Event, EventType
from cayu.observability import (
    EventWatcher,
    InMemoryEventWatcherStore,
    run_event_watchers_until_idle,
)
from cayu.observability.watchers import (
    EventWatcherQuery,
    dump_event_watcher_queries,
    with_event_watcher_query,
)
from cayu.runtime.storage_retention import apply_storage_retention
from cayu.sessions import InMemorySessionStore
from cayu.sessions._access_rules import (
    SessionAccessScope,
    _query_bounds,
    _SessionAccessBounds,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.storage.application import open_application_stores
from cayu.storage.retention import (
    RetentionMode,
    RetentionProtection,
    SessionRetentionPolicy,
    StorageRetentionPolicy,
)
from cayu.vaults import SecretRedactor

pytestmark = pytest.mark.store_semantics

BACKLOG = (RetentionProtection.EVENT_DELIVERY_BACKLOG,)


class Database:
    """One database that several processes open."""

    def __init__(self, dsn: str | None, path: Any) -> None:
        self.dsn, self.path = dsn, path

    def open(self) -> tuple[Any, CayuApp]:
        stores = open_application_stores(self.dsn, sqlite_path=self.path)
        return stores, CayuApp(session_store=stores.session_store, enable_logging=False)

    @property
    def target(self) -> list[str]:
        return ["--sqlite", str(self.path)] if self.dsn is None else ["--postgres", self.dsn]

    async def execute(self, sql: str) -> list[Any]:
        if self.dsn is None:
            import sqlite3

            with sqlite3.connect(self.path, timeout=5) as connection:
                return connection.execute(sql).fetchall()
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn) as connection:
            cursor = await connection.execute(sql)  # ty: ignore[invalid-argument-type]
            return [] if cursor.description is None else await cursor.fetchall()


@pytest.fixture(params=["sqlite", "postgres"])
def database(request: pytest.FixtureRequest, tmp_path: Any) -> Database:
    dsn = None
    if request.param == "postgres":
        import psycopg

        dsn = request.getfixturevalue("migrated_postgres_url")
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(
                "TRUNCATE cayu_sessions, cayu_event_watcher_state, "
                "cayu_event_watcher_dead_letters, cayu_event_watcher_settlements CASCADE"
            )
    return Database(dsn, tmp_path / "cayu.db")


async def _session(app: CayuApp, session_id: str, *kinds: str) -> None:
    """An ended session with these events, which nothing else keeps."""

    store: Any = app.session_store
    await store.create(
        RunRequest(session_id=session_id, agent_name="assistant", messages=[]),
        identity=SessionIdentity(provider_name="fake", model="fake-model"),
    )
    for kind in kinds:
        await store.append_event(session_id, Event(type=f"custom.{kind}", session_id=session_id))
    await store.update_status(session_id, SessionStatus.COMPLETED)
    await store.append_event(
        session_id, Event(type=EventType.SESSION_COMPLETED, session_id=session_id)
    )
    while (claim := await store.claim_persisted_event_side_effect()) is not None:
        await store.mark_persisted_event_side_effect_delivered(claim)


def _watcher(name: str, *kinds: str, handler: Callable[..., Any] | None = None, **query: Any):
    return EventWatcher(
        name=name,
        query=EventQuery(event_types=tuple(f"custom.{kind}" for kind in kinds), **query),
        handler=handler or (lambda _context: None),
        max_attempts=2,
    )


def _policy(**changes: Any) -> SessionRetentionPolicy:
    return SessionRetentionPolicy(
        older_than=timedelta(microseconds=1), mode=RetentionMode.DELETE, dry_run=False, **changes
    )


async def _queries(stores: Any, name: str) -> tuple[EventWatcherQuery, ...]:
    return (await stores.event_watcher_store.load_state(name)).queries or ()


def _counted(stores: Any) -> list[str]:
    """What this process asks of its watcher store, from now on."""

    calls: list[str] = []
    for method in ("load_state", "register_watcher"):
        original = getattr(stores.event_watcher_store, method)

        async def counted(*args: Any, original: Any = original, method: str = method) -> Any:
            calls.append(method)
            return await original(*args)

        setattr(stores.event_watcher_store, method, counted)
    return calls


async def _prune(app: CayuApp) -> tuple[list[str], dict[str, str | None]]:
    """What another process's retention deletes, and what it keeps for a watcher and why."""

    store: Any = app.session_store
    report = await store.apply_retention_policy(_policy())
    assert all(item.protections == BACKLOG for item in report.protected), report.protected
    return (
        sorted(item.item_id for item in report.items),
        {item.item_id: item.detail for item in report.protected},
    )


def test_a_watcher_keeps_its_events_before_its_first_delivery(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        other_stores, other = database.open()
        async with stores, other_stores:
            seen: list[str] = []
            app.register_event_watcher(
                _watcher("orders", "paid", handler=lambda c: seen.append(c.record.event.session_id))
            )
            await run_event_watchers_until_idle(app)  # Nothing to deliver yet.
            await _session(app, "paid", "paid")
            await _session(app, "viewed", "viewed")
            deleted, kept = await _prune(other)
            assert deleted == ["viewed"]
            assert list(kept) == ["paid"]
            assert "event watchers: orders (at event 0, state updated " in str(kept["paid"])
            [query] = await _queries(stores, "orders")
            assert f", query {query.query_id} registered " in str(kept["paid"])

            await run_event_watchers_until_idle(app)
            assert seen == ["paid"]
            assert await _prune(other) == (["paid"], {})

    asyncio.run(scenario())


def test_an_application_registers_its_watchers_before_its_own_retention(
    database: Database,
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            app.register_event_watcher(_watcher("orders", "paid"))
            await _session(app, "paid", "paid")
            for dry_run in (True, False):
                report = await app.apply_storage_retention(
                    StorageRetentionPolicy(sessions=_policy(), dry_run=dry_run)
                )
                assert report.errors == {}
                [sessions] = report.reports
                assert (sessions.items, sessions.protected[0].protections) == ((), BACKLOG)

    asyncio.run(scenario())


def test_a_caught_up_watcher_does_not_keep_what_it_does_not_wait_for(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            now = datetime.now(UTC)
            for watcher in (
                _watcher("rare", "refunded"),
                _watcher("labelled", "paid", labels={"team": "billing"}),
                _watcher("from-now-on", "paid", since=now + timedelta(days=1)),
                _watcher("until", "paid", before_sequence=1),
            ):
                app.register_event_watcher(watcher)
            await run_event_watchers_until_idle(app)
            await _session(app, "paid", "paid")
            assert await _prune(app) == (["paid"], {})

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "cannot_read",
    [
        "NULL",
        '\'[{"query": {"a_later_filter": 1}, "registered_at": "2026-01-01T00:00:00Z"}]\'',
    ],
)
def test_a_query_that_is_not_known_keeps_every_later_event(
    database: Database, cannot_read: str
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            await app.run_event_watchers([_watcher("old", "refunded")])
            await database.execute(
                f"UPDATE cayu_event_watcher_state SET queries_json = {cannot_read}"
            )
            await _session(app, "paid", "paid")
            assert list((await _prune(app))[1]) == ["paid"]

    asyncio.run(scenario())


def test_a_changed_query_counts_from_the_position_that_the_watcher_has(
    database: Database,
) -> None:
    async def start(*kinds: str) -> None:
        """A new process whose version of the watcher waits for these; nothing is delivered."""

        stores, app = database.open()
        async with stores:
            app.register_event_watcher(_watcher("orders", *kinds))
            await app._register_event_watchers()

    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            await _session(app, "before", "viewed", "paid")
            await app.run_event_watchers([_watcher("orders", "paid")])
            await _session(app, "viewed-later", "viewed")
            await _session(app, "paid-later", "paid")

            await start("paid", "viewed")
            # "before" has a view too, but the watcher is past it and won't get it any more.
            deleted, kept = await _prune(app)
            assert (deleted, sorted(kept)) == (["before"], ["paid-later", "viewed-later"])

            # The earlier versions may still run, so their queries still count.
            await start("viewed")
            deleted, kept = await _prune(app)
            assert (deleted, sorted(kept)) == ([], ["paid-later", "viewed-later"])
            state = await stores.event_watcher_store.load_state("orders")
            assert state.cursor_sequence > 0  # A new query doesn't move the watcher.

    asyncio.run(scenario())


def test_a_query_that_ends_before_the_watchers_position_keeps_nothing(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            await _session(app, "paid", "paid")
            await app.run_event_watchers([_watcher("orders", "paid")])
            ended = _watcher("orders", "paid", before_sequence=1).query
            only = with_event_watcher_query(None, ended, now=datetime.now(UTC))
            assert only is not None
            await database.execute(
                "UPDATE cayu_event_watcher_state "
                f"SET queries_json = '{dump_event_watcher_queries(only)}'"
            )
            await _session(app, "paid-later", "paid")
            assert await _prune(app) == (["paid", "paid-later"], {})

    asyncio.run(scenario())


def test_what_a_caller_may_read_does_not_hide_an_event_a_watcher_waits_for(
    database: Database,
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            app.register_event_watcher(_watcher("orders", "paid"))
            await app._register_event_watchers()
            await _session(app, "paid", "paid")
            nothing = _SessionAccessBounds(SessionAccessScope(), SessionAccessScope())
            token = _query_bounds.set(nothing)
            try:
                store: Any = app.session_store
                report = await store.apply_retention_policy(_policy())
            finally:
                _query_bounds.reset(token)
            assert [item.protections for item in report.protected] == [BACKLOG]

    asyncio.run(scenario())


@pytest.mark.parametrize("first", ["old", "new"])
@pytest.mark.parametrize("last", ["old", "new"])
def test_two_versions_that_run_at_once_are_both_protected(
    database: Database, first: str, last: str
) -> None:
    async def scenario() -> None:
        opened = {"old": database.open(), "new": database.open()}
        watchers = {
            "old": _watcher("orders", "paid", "refunded"),
            "new": _watcher("orders", "paid", "viewed"),
        }
        second = "new" if first == "old" else "old"
        async with opened["old"][0], opened["new"][0]:
            await opened[first][1].run_event_watchers([watchers[first]])
            await _session(opened[first][1], "before", "refunded" if first == "old" else "viewed")
            # The other starts late, and then one of the two exits.
            await opened[second][1].run_event_watchers([watchers[second]])
            await _session(opened[last][1], "refunded", "refunded")
            await _session(opened[last][1], "viewed", "viewed")
            deleted, kept = await _prune(opened[last][1])
            assert (deleted, sorted(kept)) == ([], ["before", "refunded", "viewed"])
            for item in ("refunded", "viewed"):  # Each for its own query only.
                assert str(kept[item]).count(" registered ") == 1

    asyncio.run(scenario())


def test_an_idle_pass_reads_the_state_once_and_writes_nothing(database: Database) -> None:
    async def scenario() -> None:
        old_stores, old = database.open()
        new_stores, new = database.open()
        async with old_stores, new_stores:
            versions = (
                (old, [_watcher("orders", "paid"), _watcher("views", "viewed")]),
                (new, [_watcher("orders", "paid", "viewed"), _watcher("views", "viewed")]),
            )
            for app, watchers in versions:
                await app.run_event_watchers(watchers)
            stored = await database.execute("SELECT * FROM cayu_event_watcher_state")
            calls = [*map(_counted, (old_stores, new_stores))]
            for _ in range(3):
                for app, watchers in versions:
                    await app.run_event_watchers(watchers)
            assert calls == [["load_state"] * 6] * 2
            assert await database.execute("SELECT * FROM cayu_event_watcher_state") == stored

    asyncio.run(scenario())


def test_a_dropped_query_comes_back_only_while_a_process_uses_it(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            await app.run_event_watchers([_watcher("orders", "paid", "viewed")])
            await app.run_event_watchers([_watcher("orders", "paid")])
            assert len(await _queries(stores, "orders")) == 2
            await database.execute("UPDATE cayu_event_watcher_state SET queries_json = '[]'")
            await app.run_event_watchers([_watcher("orders", "paid")])
            [left] = await _queries(stores, "orders")
            assert left.query == {"event_types": ["custom.paid"]}
            await _session(app, "viewed", "viewed")
            assert await _prune(app) == (["viewed"], {})

            # Retention looks afresh too: another process may have dropped it since.
            await database.execute("UPDATE cayu_event_watcher_state SET queries_json = '[]'")
            app.register_event_watcher(_watcher("orders", "paid"))
            await _session(app, "paid", "paid")
            report = await app.apply_storage_retention(StorageRetentionPolicy(sessions=_policy()))
            assert [item.item_id for item in report.reports[0].protected] == ["paid"]

    asyncio.run(scenario())


def test_queries_that_differ_only_in_how_far_they_look_are_one(database: Database) -> None:
    now = datetime.now(UTC)

    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            for days in (2, 3, 1, 2):  # Each start of a process that looks from then on.
                since = now - timedelta(days=days)
                await app.run_event_watchers([_watcher("orders", "paid", since=since)])
            [query] = await _queries(stores, "orders")
            assert datetime.fromisoformat(query.query["since"]) == now - timedelta(days=3)

            await app.run_event_watchers([_watcher("orders", "paid", before_sequence=5)])
            await app.run_event_watchers([_watcher("orders", "paid", before_sequence=10)])
            [query] = await _queries(stores, "orders")
            assert query.query == {"event_types": ["custom.paid"]}

    asyncio.run(scenario())


def test_every_watcher_of_a_pass_is_known_before_the_first_event(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        other_stores, other = database.open()
        async with stores, other_stores:
            found: list[Any] = []

            async def prune(_context: Any) -> None:
                found.append(await _prune(other))

            await _session(app, "paid", "paid")
            await _session(app, "viewed", "viewed")
            results = await app.run_event_watchers(
                [_watcher("orders", "paid", handler=prune), _watcher("views", "viewed")], limit=1
            )
            assert [len(result.deliveries) for result in results] == [1, 0]
            assert [(deleted, sorted(kept)) for deleted, kept in found] == [
                ([], ["paid", "viewed"])
            ]
            assert list((await _prune(other))[1]) == ["viewed"]

    asyncio.run(scenario())


def test_a_watcher_that_cannot_be_registered_reads_no_event_and_stops_no_other(
    database: Database,
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            seen: list[str] = []
            store: Any = stores.event_watcher_store
            register = store.register_watcher

            async def refuse_orders(name: str, query: EventQuery) -> None:
                if name == "orders":
                    raise ConnectionError("no answer")
                await register(name, query)

            store.register_watcher = refuse_orders
            for name, kind in (("orders", "paid"), ("views", "viewed")):
                app.register_event_watcher(
                    _watcher(name, kind, handler=lambda _context, name=name: seen.append(name))
                )
            await _session(app, "both", "paid", "viewed")
            failed, delivered = await app.run_event_watchers(app.event_watchers)
            assert (failed.deliveries, failed.error is not None) == ([], True)
            assert (len(delivered.deliveries), delivered.error, seen) == (1, None, ["views"])

            knowledge: Any = SimpleNamespace(prune_expired=_nothing_expired)
            report = await apply_storage_retention(
                StorageRetentionPolicy(sessions=_policy(), knowledge=True),
                session_store=app.session_store,
                knowledge_store=knowledge,
                app=app,
            )
            assert list(report.errors) == ["sessions"]
            assert report.expired_knowledge_entries == 0
            assert await app.session_store.load("both") is not None

    asyncio.run(scenario())


async def _nothing_expired(**_options: Any) -> int:
    return 0


def test_until_idle_registers_the_whole_query_and_not_one_turn_of_it(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            watcher = _watcher("orders", "paid")
            app.register_event_watcher(watcher)
            await _session(app, "paid", "paid")
            await run_event_watchers_until_idle(app)
            [query] = await _queries(stores, "orders")
            assert query.query == {"event_types": ["custom.paid"]}
            await _session(app, "paid-later", "paid")
            assert list((await _prune(app))[1]) == ["paid-later"]

    asyncio.run(scenario())


def test_a_pending_event_keeps_its_session_whatever_the_query_and_the_position_say(
    database: Database,
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            inside, go_on = asyncio.Event(), asyncio.Event()

            async def slowly(_context: Any) -> None:
                inside.set()
                await go_on.wait()
                raise RuntimeError("not today")

            await _session(app, "paid", "paid")
            running = asyncio.create_task(
                app.run_event_watchers([_watcher("orders", "paid", handler=slowly)])
            )
            await inside.wait()
            await database.execute("UPDATE cayu_event_watcher_state SET queries_json = '[]'")
            assert list((await _prune(app))[1]) == ["paid"]  # Leased.
            go_on.set()
            [result] = await running
            assert result.deliveries[0].status == "failed"
            assert list((await _prune(app))[1]) == ["paid"]  # Failed, to be tried again.
            await database.execute("UPDATE cayu_event_watcher_state SET cursor_sequence = 1000000")
            assert list((await _prune(app))[1]) == ["paid"]  # Below the position.

    asyncio.run(scenario())


def test_a_dead_letter_keeps_its_session_and_is_named(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:

            def refuse(_context: Any) -> None:
                raise RuntimeError("never")

            await _session(app, "paid", "paid")
            for _ in range(2):
                await app.run_event_watchers([_watcher("orders", "paid", handler=refuse)])
            _deleted, kept = await _prune(app)
            assert kept == {"paid": "unresolved dead letters of event watchers: orders"}
            [state] = await stores.event_watcher_store.list_watchers()
            assert state.dead_lettered_count == 1
            assert await stores.event_watcher_store.forget_watcher("orders")
            assert await _prune(app) == (["paid"], {})

    asyncio.run(scenario())


def test_a_watcher_that_registers_after_the_plan_is_seen_by_the_apply(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        other_stores, other = database.open()
        async with stores, other_stores:
            await _session(app, "paid", "paid")

            async def first_pass(progress: Any) -> None:
                if progress.phase == "planned":
                    assert progress.planned_items == 1
                    await other.event_watcher_store.register_watcher(
                        "orders", _watcher("orders", "paid").query
                    )

            store: Any = app.session_store
            report = await store.apply_retention_policy(_policy(), progress=first_pass)
            assert (report.items, report.protected[0].protections) == ((), BACKLOG)

    asyncio.run(scenario())


@pytest.mark.parametrize("database", ["postgres"], indirect=True)
@pytest.mark.parametrize("commits_first", [True, False])
def test_prune_beside_a_first_pass_that_is_writing_its_row(
    database: Database, commits_first: bool
) -> None:
    """Neither waits for the other, and the one that commits first decides."""

    async def scenario() -> None:
        import psycopg

        assert database.dsn is not None
        stores, app = database.open()
        async with stores:
            await _session(app, "paid", "paid")
            queries = with_event_watcher_query(
                None, _watcher("orders", "paid").query, now=datetime.now(UTC)
            )
            assert queries is not None
            async with await psycopg.AsyncConnection.connect(database.dsn) as registering:
                await registering.execute(
                    "INSERT INTO cayu_event_watcher_state (watcher_name, cursor_sequence, "
                    "pending_attempt, dead_lettered_count, updated_at, queries_json) "
                    "VALUES ('orders', 0, 0, 0, now(), %s)",
                    (dump_event_watcher_queries(queries),),
                )
                if commits_first:
                    await registering.commit()
                deleted, kept = await asyncio.wait_for(_prune(app), 30)
                await registering.commit()
            assert (deleted, list(kept)) == (([], ["paid"]) if commits_first else (["paid"], []))
            # The watcher that came too late finds nothing, and isn't stuck.
            [result] = await app.run_event_watchers([_watcher("orders", "paid")])
            assert (len(result.deliveries), result.error) == (int(commits_first), None)

    asyncio.run(scenario())


def test_a_forgotten_watcher_that_still_runs_starts_again_from_the_first_event(
    database: Database,
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        memory = CayuApp(
            session_store=InMemorySessionStore(),
            event_watcher_store=InMemoryEventWatcherStore(),
            enable_logging=False,
        )
        async with stores:
            for each in (app, memory):
                store = each.event_watcher_store
                seen: list[str] = []
                watcher = _watcher(
                    "orders", "paid", handler=lambda c, seen=seen: seen.append(c.record.event.id)
                )
                other = _watcher("other", "paid")
                await each.session_store.create(
                    RunRequest(session_id="one", agent_name="assistant", messages=[]),
                    identity=SessionIdentity(provider_name="fake", model="fake-model"),
                )
                await each.session_store.append_event(
                    "one", Event(type="custom.paid", session_id="one")
                )
                await each.run_event_watchers([watcher, other])
                assert len(seen) == 1
                assert await store.forget_watcher("orders")
                assert not await store.forget_watcher("orders")
                assert [state.watcher_name for state in await store.list_watchers()] == ["other"]

                await each.run_event_watchers([watcher])
                assert len(seen) == 2 and len(set(seen)) == 1
                states = {state.watcher_name: state for state in await store.list_watchers()}
                assert [q.query for q in states["orders"].queries or ()] == [
                    {"event_types": ["custom.paid"]}
                ]
                assert states["orders"].cursor_sequence == states["other"].cursor_sequence

    asyncio.run(scenario())


def test_a_watcher_is_not_forgotten_while_it_delivers(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            refused: list[str] = []

            async def handler(_context: Any) -> None:
                with pytest.raises(ValueError, match="is delivering an event") as error:
                    await app.event_watcher_store.forget_watcher("orders")
                refused.append(str(error.value))

            await _session(app, "paid", "paid")
            [result] = await app.run_event_watchers([_watcher("orders", "paid", handler=handler)])
            assert result.deliveries[0].status == "succeeded"
            assert len(refused) == 1

    asyncio.run(scenario())


def test_one_query_is_forgotten_and_the_other_still_protects(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        memory = InMemoryEventWatcherStore()
        async with stores:
            old, new = _watcher("orders", "refunded"), _watcher("orders", "paid")
            for store in (stores.event_watcher_store, memory):
                await store.register_watcher("orders", old.query)
                await store.register_watcher("orders", new.query)
                [state] = await store.list_watchers()
                gone, kept = state.queries or ()
                assert not await store.forget_watcher_query("orders", "unknown")
                assert not await store.forget_watcher_query("unknown", gone.query_id)
                marked = await store.forget_watcher_query("orders", gone.query_id)
                assert marked.query == gone.query and marked.forget_mark is not None
                # Asked again, for example after an answer that got lost: nothing more happens.
                assert await store.forget_watcher_query("orders", gone.query_id) == marked
                assert (await store.load_state("orders")).queries == (marked, kept)
                for mark in ("wrong", kept.query_id):
                    confirmed = await store.forget_watcher_query(
                        "orders", gone.query_id, confirm=mark
                    )
                    assert confirmed is None
                await _confirm(store, marked)
                assert (await store.load_state("orders")).queries == (kept,)

            await _session(app, "refunded", "refunded")
            await _session(app, "paid", "paid")
            deleted, still = await _prune(app)
            assert (deleted, list(still)) == (["refunded"], ["paid"])
            # Its last query gone, a watcher waits for nothing until a process runs it.
            store = stores.event_watcher_store
            await _confirm(store, await store.forget_watcher_query("orders", kept.query_id))
            assert await _queries(stores, "orders") == ()
            await app.run_event_watchers([_watcher("orders", "refunded")])
            assert list((await _prune(app))[0]) == ["paid"]

    asyncio.run(scenario())


@pytest.mark.parametrize("runs_between", [True, False])
def test_forgetting_a_shared_query_keeps_what_a_running_version_needs(
    database: Database, runs_between: bool
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            store = stores.event_watcher_store
            seen: list[str] = []
            old = _watcher("orders", "paid")
            new = _watcher(
                "orders",
                "paid",
                since=datetime.now(UTC) - timedelta(days=1),
                handler=lambda c: seen.append(c.record.event.session_id),
            )
            for watcher in (old, new):
                await app.run_event_watchers([watcher])
            [shared] = (await store.load_state("orders")).queries or ()
            marked = await store.forget_watcher_query("orders", shared.query_id)
            if runs_between:
                await app.run_event_watchers([new])
            await _session(app, "unread", "paid")
            assert list((await _prune(app))[1]) == ["unread"]

            await _confirm(store, marked)
            deleted, kept = await _prune(app)
            if not runs_between:
                # Nobody registered it again, so nobody was taken to need it.
                assert (deleted, kept) == (["unread"], {})
                return
            assert (deleted, list(kept)) == ([], ["unread"])
            [left] = (await store.load_state("orders")).queries or ()
            assert "since" in left.query and left.forget_mark is None
            await app.run_event_watchers([new])
            assert seen == ["unread"]

    asyncio.run(scenario())


def test_the_same_query_registered_again_outlives_the_one_asked_to_go(database: Database) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        memory = CayuApp(
            session_store=InMemorySessionStore(),
            event_watcher_store=InMemoryEventWatcherStore(),
            enable_logging=False,
        )
        async with stores:
            for each in (app, memory):
                store, watcher = each.event_watcher_store, _watcher("orders", "paid")
                await each.run_event_watchers([watcher])
                [first] = (await store.load_state("orders")).queries or ()
                marked = await store.forget_watcher_query("orders", first.query_id)
                for _ in range(3):  # Registered again once, not at every pass.
                    await each.run_event_watchers([watcher])
                asked, again = (await store.load_state("orders")).queries or ()
                assert (asked.query_id, again.query_id) == (first.query_id, first.query_id)
                assert await store.forget_watcher_query("orders", first.query_id) == marked
                await _confirm(store, marked)
                assert (await store.load_state("orders")).queries == (again,)
                # What was registered since is marked anew, so the old mark can't remove it.
                fresh = await store.forget_watcher_query("orders", first.query_id)
                assert fresh.forget_mark not in (None, marked.forget_mark)
                stale = marked.forget_mark
                assert (
                    await store.forget_watcher_query("orders", first.query_id, confirm=stale)
                    is None
                )

    asyncio.run(scenario())


async def _confirm(store: Any, marked: Any) -> None:
    """Remove a marked query with its mark."""

    removed = await store.forget_watcher_query(
        "orders", marked.query_id, confirm=marked.forget_mark
    )
    assert removed == marked


@pytest.mark.parametrize(
    "how", ["nothing waits", "held here", "held elsewhere", "fails", "left out", "until idle"]
)
def test_however_a_pass_ends_it_registers_a_marked_query(database: Database, how: str) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        others, other_app = database.open()
        async with stores, others:
            store = stores.event_watcher_store
            started, release = asyncio.Event(), asyncio.Event()

            async def wait(_context: Any) -> None:
                started.set()
                await release.wait()

            def fail(_context: Any) -> None:
                raise RuntimeError("the mail server is down")

            watcher = _watcher("orders", "paid", handler=wait)
            holding = None
            if how != "nothing waits":
                await _session(app, "first", "paid")
            if how in ("held here", "held elsewhere"):
                runs = app if how == "held here" else other_app
                holding = asyncio.create_task(runs.run_event_watchers([watcher]))
                await asyncio.wait_for(started.wait(), 30)
            else:
                watcher = _watcher("orders", "paid", handler=fail if how == "fails" else None)
                await store.register_watcher("orders", watcher.query)
            [query] = (await store.load_state("orders")).queries or ()
            marked = await store.forget_watcher_query("orders", query.query_id)
            try:
                if holding is not None:
                    # The pass that delivers began before the mark: its query isn't back yet.
                    with pytest.raises(ValueError, match="is delivering an event"):
                        await _confirm(store, marked)
                if how == "until idle":
                    await run_event_watchers_until_idle(app, watchers=[watcher])
                elif how == "left out":
                    first = _watcher("first", "paid")
                    [_, result] = await app.run_event_watchers([first, watcher], limit=1)
                    assert result.deliveries == []
                else:
                    [result] = await app.run_event_watchers([watcher])
                    assert result.blocked_by_active_lease is (holding is not None)
                await _confirm(store, marked)
                assert [q.query for q in (await store.load_state("orders")).queries or ()] == [
                    query.query
                ]
                await _session(app, "unread", "paid")
                assert "unread" in (await _prune(app))[1]
            finally:
                release.set()
                if holding is not None:
                    await holding

    asyncio.run(scenario())


@pytest.mark.parametrize("store_kind", ["database", "memory"])
def test_events_read_before_a_watcher_was_forgotten_do_not_skip_earlier_ones(
    database: Database, monkeypatch: pytest.MonkeyPatch, store_kind: str
) -> None:
    async def scenario() -> None:
        stores, app = database.open()
        async with stores:
            if store_kind == "memory":
                app = CayuApp(
                    session_store=stores.session_store,
                    event_watcher_store=InMemoryEventWatcherStore(),
                    enable_logging=False,
                )
            store = app.event_watcher_store
            seen: list[str] = []
            watcher = _watcher(
                "orders", "paid", handler=lambda c: seen.append(c.record.event.session_id)
            )
            await _session(app, "one", "paid")
            await app.run_event_watchers([watcher])
            await _session(app, "two", "paid")
            await _session(app, "three", "paid")
            claim, forget_before = store.claim_event, ["two", "three"]

            async def forgotten_first(**request: Any) -> Any:
                if forget_before and request["record"].event.session_id == forget_before[0]:
                    forget_before.pop(0)
                    assert await store.forget_watcher("orders")
                return await claim(**request)

            monkeypatch.setattr(store, "claim_event", forgotten_first)
            [result] = await app.run_event_watchers([watcher])
            assert (result.error, result.blocked_by_active_lease) == (None, False)
            # Forgotten before "two" was claimed, and again before "three" was.
            assert seen == ["one", "one", "two", "one", "two", "three"]
            state = await store.load_state("orders")
            assert state.queries and state.pending_event_id is None

    asyncio.run(scenario())


def test_a_command_that_cannot_write_its_report_changes_nothing(
    database: Database, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    async def prepare() -> str:
        stores, app = database.open()
        async with stores:
            await app.run_event_watchers([_watcher("orders", "paid")])
            [query] = (await stores.event_watcher_store.load_state("orders")).queries or ()
            return query.query_id

    query_id = asyncio.run(prepare())
    command = ["storage", "watchers", *database.target]
    forget = [*command, "--forget", "orders"]
    missing = str(tmp_path / "missing" / "report.json")
    for request in ([*forget, "--query", query_id], forget):
        assert main([*request, "--output", missing]) == 1
        capsys.readouterr()
    assert main(command) == 0
    [watcher] = json.loads(capsys.readouterr().out)["watchers"]
    assert [item["forget_mark"] for item in watcher["queries"]] == [None]
    if database.dsn is None:
        alias = tmp_path / "alias.db"
        alias.symlink_to(database.path)
        for path in (str(database.path), f"{database.path}-wal", str(alias)):
            assert main([*forget, "--output", path]) == 1
            assert "is a SQLite database or one of its files" in "".join(capsys.readouterr())
        assert main(command) == 0
        assert len(json.loads(capsys.readouterr().out)["watchers"]) == 1


def test_a_database_error_is_reported_like_every_other(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken.db"
    broken.write_text("not a database, and long enough to be read as one" * 4)
    assert main(["storage", "watchers", "--sqlite", str(broken)]) == 1
    assert "STORAGE_COMMAND_FAILED" in "".join(capsys.readouterr())


def test_a_query_with_a_workload_secret_is_refused(tmp_path: Any) -> None:
    async def scenario() -> None:
        app = CayuApp(
            session_store=InMemorySessionStore(),
            secret_redactor=SecretRedactor(["not-a-real-secret"]),
            enable_logging=False,
        )
        watcher = _watcher("orders", "paid", labels={"key": "not-a-real-secret"})
        with pytest.raises(ValueError, match="query contains a workload secret"):
            await app.run_event_watchers([watcher])

    asyncio.run(scenario())


def test_the_command_lists_watchers_and_forgets_one(
    database: Database, capsys: pytest.CaptureFixture[str]
) -> None:
    async def prepare() -> None:
        stores, app = database.open()
        async with stores:
            await _session(app, "paid", "paid")
            await app.run_event_watchers([_watcher("orders", "paid"), _watcher("gone", "refunded")])
            await app.run_event_watchers([_watcher("orders", "paid", "viewed")])

    asyncio.run(prepare())
    command = ["storage", "watchers", *database.target]
    assert main(command) == 0
    gone, orders = json.loads(capsys.readouterr().out)["watchers"]
    assert (gone["name"], gone["cursor"]) == ("gone", 0)
    assert [item["query"] for item in gone["queries"]] == [{"event_types": ["custom.refunded"]}]
    old, new = orders["queries"]
    forget_old = [*command, "--forget", "orders", "--query", old["id"]]
    assert main(forget_old) == 0
    document = json.loads(capsys.readouterr().out)
    assert (document["forget_asked"], document["forget_asked_query"]) == ("orders", old["id"])
    assert "forgotten" not in document
    mark = document["confirm"]
    assert main(forget_old) == 0
    assert json.loads(capsys.readouterr().out)["confirm"] == mark
    assert main([*forget_old, "--format", "table"]) == 0
    assert f"--confirm {mark}\n" in capsys.readouterr().out
    assert main([*forget_old, "--confirm", "wrong"]) == 1
    assert "marked 'wrong'" in "".join(capsys.readouterr())
    assert main([*command, "--forget", "orders", "--confirm", mark]) == 1
    assert "--confirm needs --query" in "".join(capsys.readouterr())
    assert main([*command, "--format", "table"]) == 0
    assert f"query {old['id']} registered {old['registered_at']}  marked {mark}" in (
        capsys.readouterr().out
    )
    assert main([*forget_old, "--confirm", mark, "--format", "table"]) == 0
    said = capsys.readouterr().out
    assert f"Forgot query {old['id']} of orders." in said
    assert f"  query {new['id']} registered {new['registered_at']}" in said
    assert main([*command, "--forget", "orders", "--query", old["id"]]) == 1
    assert f"with a query '{old['id']}'" in "".join(capsys.readouterr())
    assert main([*command, "--query", new["id"]]) == 1
    assert "--query needs --forget" in "".join(capsys.readouterr())
    assert (orders["name"], orders["status"]) == ("orders", "succeeded")
    assert orders["cursor"] > 0
    assert main([*command, "--forget", "gone", "--format", "table"]) == 0
    said = capsys.readouterr().out
    assert "Forgot gone." in said and "orders  at event" in said
    assert main([*command, "--forget", "gone"]) == 1
    assert "No event watcher named 'gone'" in "".join(capsys.readouterr())
