"""``run_event_watchers_until_idle``: what each pass can return and what the call does next.

| The call saw                                      | It does next                              |
|---------------------------------------------------|-------------------------------------------|
| no event after the cursor, or the bound reached   | ``nothing_waiting``                       |
| only settled deliveries (a full or a short batch) | reads again                               |
| no deliveries: another process settled the events | reads again                               |
| an active lease, here or in another process       | ``held_elsewhere``                        |
| a delivery that did not settle, an error          | ``failed``; the other watchers go on      |
| an event newer than the watcher's turn            | next turn, then ``later_events``          |
| ``stop`` set, admissions sealed                   | ``stopped`` for the watchers not finished |
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from cayu import CayuApp
from cayu.events import Event
from cayu.observability import (
    EventWatcher,
    EventWatcherIdleReason,
    InMemoryEventWatcherStore,
    run_event_watchers_until_idle,
    serve_event_watchers,
)
from cayu.sessions import InMemorySessionStore
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest
from cayu.storage.application import open_application_stores
from cayu.vaults import SecretRedactor

_SESSION = "sess_watched"
NOTHING = EventWatcherIdleReason.NOTHING_WAITING
HELD = EventWatcherIdleReason.HELD_ELSEWHERE
FAILED = EventWatcherIdleReason.FAILED
LATER = EventWatcherIdleReason.LATER_EVENTS
STOPPED = EventWatcherIdleReason.STOPPED


async def _append(app: CayuApp, kind: str, count: int = 1) -> None:
    for number in range(count):
        await app.session_store.append_event(
            _SESSION,
            Event(type=f"custom.{kind}", session_id=_SESSION, payload={"number": number}),
        )


async def _create_session(app: CayuApp) -> None:
    await app.session_store.create(
        RunRequest(session_id=_SESSION, agent_name="assistant", messages=[]),
        identity=SessionIdentity(provider_name="fake", model="fake-model"),
    )


async def _memory_app(**kwargs) -> CayuApp:
    app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False, **kwargs)
    await _create_session(app)
    return app


def _watcher(name: str, handler, kind: str | None = None, **options) -> EventWatcher:
    query = EventQuery(event_type=f"custom.{kind or name}")
    return EventWatcher(name=name, query=query, handler=handler, **options)


def _ignore(_context) -> None:
    return None


@pytest.fixture(params=["sqlite", "postgres"])
def open_app(request, tmp_path):
    """Open one more process's worth of stores on the same database."""
    dsn = None
    if request.param == "postgres":
        import psycopg

        dsn = request.getfixturevalue("migrated_postgres_url")
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(
                "TRUNCATE cayu_sessions, cayu_event_watcher_state, cayu_event_watcher_dead_letters"
                " CASCADE"
            )

    def open_one():
        stores = open_application_stores(dsn, sqlite_path=tmp_path / "cayu.db")
        return stores, CayuApp(session_store=stores.session_store, enable_logging=False)

    return open_one


def test_several_batches_are_delivered_in_one_call(open_app) -> None:
    async def scenario() -> None:
        stores, app = open_app()
        async with stores:
            await _create_session(app)
            await _append(app, "orders", 7)
            seen: list[int] = []
            app.register_event_watcher(
                _watcher(
                    "orders", lambda c: seen.append(c.record.event.payload["number"]), batch_size=2
                )
            )
            [result] = await run_event_watchers_until_idle(app, limit=3)
            assert seen == list(range(7))
            assert (result.reason, result.delivered, result.error) == (NOTHING, 7, None)
            [again] = await run_event_watchers_until_idle(app)
            assert (again.reason, again.delivered) == (NOTHING, 0)

    asyncio.run(scenario())


def test_a_watcher_another_connection_delivers_to_is_held_and_others_go_on(open_app) -> None:
    async def scenario() -> None:
        first_stores, first = open_app()
        second_stores, second = open_app()
        async with first_stores, second_stores:
            await _create_session(first)
            await _append(first, "orders", 2)
            await _append(first, "refunds")
            started, release = asyncio.Event(), asyncio.Event()

            async def slow(_context) -> None:
                started.set()
                await release.wait()

            holder = asyncio.create_task(
                run_event_watchers_until_idle(first, watchers=[_watcher("orders", slow)])
            )
            await asyncio.wait_for(started.wait(), 20)
            stolen: list[str] = []
            held, other = await run_event_watchers_until_idle(
                second,
                watchers=[
                    _watcher("orders", lambda c: stolen.append("orders")),
                    _watcher("refunds", _ignore),
                ],
            )
            assert (held.reason, held.delivered, stolen) == (HELD, 0, [])
            assert (other.reason, other.delivered) == (NOTHING, 1)
            release.set()
            [finished] = await asyncio.wait_for(holder, 20)
            assert (finished.reason, finished.delivered) == (NOTHING, 2)

    asyncio.run(scenario())


def test_a_lease_left_by_a_lost_process_is_held_and_not_waited_for(tmp_path: Path) -> None:
    script = tmp_path / "lost.py"
    script.write_text(
        """
import asyncio, os, sys
from cayu import CayuApp
from cayu.observability import EventWatcher, run_event_watchers_until_idle
from cayu.sessions.event_queries import EventQuery
from cayu.storage.application import open_application_stores

async def main():
    stores = open_application_stores(None, sqlite_path=sys.argv[1])
    app = CayuApp(session_store=stores.session_store, enable_logging=False)
    watcher = EventWatcher(name="orders", query=EventQuery(event_type="custom.orders"),
                           handler=lambda context: os._exit(73))
    await run_event_watchers_until_idle(app, watchers=[watcher])

asyncio.run(main())
"""
    )
    database = tmp_path / "cayu.db"

    async def scenario() -> None:
        async with open_application_stores(None, sqlite_path=database) as stores:
            app = CayuApp(session_store=stores.session_store, enable_logging=False)
            await _create_session(app)
            await _append(app, "orders")
            source = Path(__file__).resolve().parents[2] / "src"
            lost = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(script), str(database)],
                env={**os.environ, "PYTHONPATH": str(source)},
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert lost.returncode == 73, lost.stderr
            [result] = await run_event_watchers_until_idle(
                app, watchers=[_watcher("orders", _ignore)]
            )
            assert (result.reason, result.delivered) == (HELD, 0)

    asyncio.run(scenario())


def test_events_another_process_settled_meanwhile_are_not_taken_for_the_end() -> None:
    """A pass can return no deliveries while more events wait behind the settled ones."""

    async def scenario() -> None:
        class OvertakenStore(InMemoryEventWatcherStore):
            overtaken = False

            async def claim_event(
                self, *, watcher_name, record, lease_seconds, max_attempts=3, read_after=0
            ):
                if not self.overtaken:
                    # Another process delivers this event first, and one more arrives.
                    self.overtaken = True
                    claim = await super().claim_event(
                        watcher_name=watcher_name, record=record, lease_seconds=lease_seconds
                    )
                    await self.mark_success(claim)
                    await _append(app, "orders")
                return await super().claim_event(
                    watcher_name=watcher_name,
                    record=record,
                    lease_seconds=lease_seconds,
                    max_attempts=max_attempts,
                    read_after=read_after,
                )

        app = await _memory_app(event_watcher_store=OvertakenStore())
        await _append(app, "orders")
        # The pass itself says only that it delivered nothing.
        [bare] = await app.run_event_watchers([_watcher("orders", _ignore)])
        assert (bare.deliveries, bare.blocked_by_active_lease, bare.error) == ([], False, None)
        app.event_watcher_store.overtaken = False
        [result] = await run_event_watchers_until_idle(app, watchers=[_watcher("orders", _ignore)])
        # The event that arrived meanwhile is newer than the only turn, so it is reported.
        assert (result.reason, result.delivered) == (LATER, 0)
        [result] = await run_event_watchers_until_idle(app, watchers=[_watcher("orders", _ignore)])
        assert (result.reason, result.delivered) == (NOTHING, 1)

    asyncio.run(scenario())


def test_a_query_bound_that_was_reached_means_nothing_waits() -> None:
    async def scenario() -> None:
        app = await _memory_app()
        await _append(app, "orders", 4)
        records = await app.session_store.query_events(EventQuery(event_type="custom.orders"))
        bounded = EventWatcher(
            name="orders",
            query=EventQuery(event_type="custom.orders", before_sequence=records[2].sequence),
            handler=_ignore,
        )
        for delivered in (2, 0):
            [result] = await run_event_watchers_until_idle(app, watchers=[bounded])
            assert (result.reason, result.delivered) == (NOTHING, delivered)

    asyncio.run(scenario())


def test_a_failing_event_is_tried_once_a_call_until_it_is_dead_lettered(open_app) -> None:
    async def scenario() -> None:
        stores, app = open_app()
        async with stores:
            await _create_session(app)
            await _append(app, "orders", 2)
            await _append(app, "refunds", 2)
            attempts: list[int] = []

            def fail(context) -> None:
                attempts.append(context.record.sequence)
                raise RuntimeError("downstream unavailable")

            watchers = [_watcher("orders", fail, max_attempts=2), _watcher("refunds", _ignore)]
            orders, refunds = await run_event_watchers_until_idle(app, watchers=watchers)
            assert len(attempts) == 1
            assert (orders.reason, orders.delivered, orders.dead_lettered) == (FAILED, 0, 0)
            assert orders.error is not None and "downstream unavailable" in orders.error
            assert (refunds.reason, refunds.delivered) == (NOTHING, 2)
            # The second attempt is the last: the event is settled and the next one tried.
            orders, _ = await run_event_watchers_until_idle(app, watchers=watchers)
            assert (orders.reason, orders.dead_lettered) == (FAILED, 1)
            assert len(attempts) == 3
            orders, _ = await run_event_watchers_until_idle(app, watchers=watchers)
            assert (orders.reason, orders.dead_lettered, orders.error) == (NOTHING, 1, None)
            assert len(attempts) == 4

    asyncio.run(scenario())


def test_a_handler_that_feeds_its_own_watcher_ends_with_later_events(open_app) -> None:
    async def scenario() -> None:
        stores, app = open_app()
        async with stores:
            await _create_session(app)
            await _append(app, "orders", 3)

            async def feed(_context) -> None:
                await _append(app, "orders")

            # A pass could take ten: only the three that were there when it began count.
            loop = [_watcher("orders", feed, batch_size=10)]
            for _ in range(2):
                [result] = await asyncio.wait_for(
                    run_event_watchers_until_idle(app, watchers=loop), 60
                )
                assert (result.reason, result.delivered) == (LATER, 3)

    asyncio.run(scenario())


def test_watchers_that_feed_each_other_end_with_later_events() -> None:
    async def scenario() -> None:
        app = await _memory_app()
        await _append(app, "ping")

        async def ping(_context) -> None:
            await _append(app, "pong")

        async def pong(_context) -> None:
            await _append(app, "ping")

        results = await asyncio.wait_for(
            run_event_watchers_until_idle(
                app,
                watchers=[_watcher("ping", ping), _watcher("pong", pong), _watcher("x", _ignore)],
            ),
            30,
        )
        assert [result.reason for result in results].count(LATER) == 1
        # One delivery a turn each, and as many turns as watchers.
        assert [result.delivered for result in results] == [3, 3, 0]
        assert results[2].reason is NOTHING

    asyncio.run(scenario())


def test_a_chain_of_handlers_is_followed_to_its_end_in_any_order() -> None:
    async def scenario() -> None:
        app = await _memory_app()
        await _append(app, "a", 2)

        def then(kind: str):
            async def handler(_context) -> None:
                await _append(app, kind)

            return handler

        # Against the chain's direction, so each link needs one more turn.
        results = await run_event_watchers_until_idle(
            app,
            watchers=[
                _watcher("d", _ignore),
                _watcher("c", then("d")),
                _watcher("b", then("c")),
                _watcher("a", then("b")),
            ],
        )
        assert [(result.reason, result.delivered) for result in results] == [(NOTHING, 2)] * 4

    asyncio.run(scenario())


def test_events_a_failing_handler_appended_are_still_taken() -> None:
    async def scenario() -> None:
        app = await _memory_app()
        await _append(app, "orders")

        async def append_then_fail(_context) -> None:
            await _append(app, "refunds")
            raise RuntimeError("downstream unavailable")

        # "refunds" was looked at, and had nothing, before the handler ran.
        refunds, orders = await run_event_watchers_until_idle(
            app, watchers=[_watcher("refunds", _ignore), _watcher("orders", append_then_fail)]
        )
        assert (refunds.reason, refunds.delivered) == (NOTHING, 1)
        assert (orders.reason, orders.delivered) == (FAILED, 0)

    asyncio.run(scenario())


def test_store_and_lease_failures_are_reported_without_their_messages(caplog) -> None:
    class BrokenStore(InMemoryEventWatcherStore):
        async def load_state(self, watcher_name):
            if watcher_name == "orders":
                raise ConnectionError("postgresql://user:canary@db")
            return await super().load_state(watcher_name)

        async def renew_claim(self, claim, *, lease_seconds):
            if claim.watcher_name == "refunds":
                raise ConnectionError("postgresql://user:canary@db")
            return await super().renew_claim(claim, lease_seconds=lease_seconds)

    async def scenario():
        app = await _memory_app(event_watcher_store=BrokenStore())
        for kind in ("orders", "refunds", "alerts"):
            await _append(app, kind)
        return await run_event_watchers_until_idle(
            app, watchers=[_watcher(kind, _ignore) for kind in ("orders", "refunds", "alerts")]
        )

    with caplog.at_level(logging.WARNING, logger="cayu.observability.watchers"):
        orders, refunds, alerts = asyncio.run(scenario())
    assert (orders.reason, orders.error) == (FAILED, "ConnectionError")
    assert refunds.reason is FAILED and "lease renewal" in (refunds.error or "")
    assert (alerts.reason, alerts.delivered) == (NOTHING, 1)
    assert "orders pass failed: ConnectionError" in caplog.text
    assert "canary" not in caplog.text and "canary" not in (refunds.error or "")


def test_stop_and_shutdown_end_the_call_between_passes() -> None:
    async def scenario() -> None:
        app = await _memory_app()
        await _append(app, "orders", 3)
        stop = asyncio.Event()

        async def last(_context) -> None:
            stop.set()

        watchers = [
            _watcher("idle", _ignore),
            _watcher("orders", last, batch_size=1),
            _watcher("orders-too", _ignore, kind="orders"),
        ]
        idle, orders, other = await run_event_watchers_until_idle(app, watchers=watchers, stop=stop)
        assert (orders.reason, orders.delivered) == (STOPPED, 1)
        # A handler ran after "idle" was looked at, so its reading no longer counts.
        assert (idle.reason, other.reason, other.delivered) == (STOPPED, STOPPED, 0)
        # Nothing stays leased: the next call goes on with the next event.
        [_, orders, _] = await run_event_watchers_until_idle(app, watchers=watchers)
        assert (orders.reason, orders.delivered) == (NOTHING, 2)

        await _append(app, "orders", 2)
        closing: list[asyncio.Task] = []

        async def close(_context) -> None:
            closing.append(asyncio.create_task(app.aclose()))
            while app.lifecycle_state == "open":
                await asyncio.sleep(0)

        [result] = await run_event_watchers_until_idle(
            app, watchers=[_watcher("orders", close, batch_size=1)]
        )
        assert (result.reason, result.delivered) == (STOPPED, 1)
        assert (await closing[0]).settled
        [result] = await run_event_watchers_until_idle(app, watchers=[_watcher("orders", _ignore)])
        assert result.reason is STOPPED

    asyncio.run(scenario())


@pytest.mark.parametrize("read", ["_next_event_watcher_sequence", "_newest_event_sequence"])
def test_stop_set_during_a_read_starts_no_delivery(monkeypatch, read: str) -> None:
    async def scenario() -> None:
        app = await _memory_app()
        await _append(app, "failing")
        await _append(app, "orders", 2)
        stop, reading, answer = asyncio.Event(), asyncio.Event(), asyncio.Event()
        seen: list[int] = []

        async def fail(_context) -> None:
            raise RuntimeError("downstream unavailable")

        watchers = [
            _watcher("failing", fail),
            _watcher("orders", lambda context: seen.append(context.record.sequence)),
        ]
        original = getattr(app, read)
        # Each read runs once for "failing", then once for "orders".
        calls = 0

        async def waits(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                reading.set()
                await answer.wait()
            return await original(*args)

        monkeypatch.setattr(app, read, waits)
        call = asyncio.create_task(run_event_watchers_until_idle(app, watchers=watchers, stop=stop))
        await asyncio.wait_for(reading.wait(), 20)
        stop.set()
        answer.set()
        failing, orders = await asyncio.wait_for(call, 20)
        assert seen == []
        assert (orders.reason, orders.delivered) == (STOPPED, 0)
        # A watcher that already had its final reason keeps it.
        assert failing.reason is FAILED and "downstream unavailable" in (failing.error or "")

    asyncio.run(scenario())


def test_cancellation_leaves_the_delivery_to_its_supervisor() -> None:
    async def scenario() -> None:
        app = await _memory_app()
        await _append(app, "orders")
        await _append(app, "refunds")

        async def cancels_itself(_context) -> None:
            raise asyncio.CancelledError

        orders, refunds = await run_event_watchers_until_idle(
            app, watchers=[_watcher("orders", cancels_itself), _watcher("refunds", _ignore)]
        )
        assert (orders.reason, orders.error) == (FAILED, "Event watcher handler was cancelled.")
        assert (refunds.reason, refunds.delivered) == (NOTHING, 1)

        started, release = threading.Event(), threading.Event()

        def blocking(_context) -> None:
            started.set()
            assert release.wait(20)

        caller = asyncio.create_task(
            run_event_watchers_until_idle(app, watchers=[_watcher("orders", blocking)])
        )
        assert await asyncio.to_thread(started.wait, 20)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        # The handler's thread still runs, so this process holds the watcher.
        [held] = await run_event_watchers_until_idle(app, watchers=[_watcher("orders", _ignore)])
        assert held.reason is HELD
        release.set()
        assert await app.drain_event_watchers(timeout_s=20)
        [result] = await run_event_watchers_until_idle(app, watchers=[_watcher("orders", _ignore)])
        assert (result.reason, result.delivered) == (NOTHING, 1)

    asyncio.run(scenario())


def test_an_idle_call_costs_one_cursor_read_and_one_query_a_watcher() -> None:
    reads: list[str] = []

    class CountingSessions(InMemorySessionStore):
        async def query_events(self, query=None):
            reads.append("events")
            return await super().query_events(query)

    class CountingWatchers(InMemoryEventWatcherStore):
        async def load_state(self, watcher_name):
            reads.append(watcher_name)
            return await super().load_state(watcher_name)

    async def scenario() -> None:
        app = CayuApp(
            session_store=CountingSessions(),
            event_watcher_store=CountingWatchers(),
            enable_logging=False,
        )
        await _create_session(app)
        await _append(app, "unrelated", 3)
        app.register_event_watcher(_watcher("orders", _ignore))
        app.register_event_watcher(_watcher("refunds", _ignore))
        reads.clear()
        results = await run_event_watchers_until_idle(app)
        assert [result.reason for result in results] == [NOTHING, NOTHING]
        assert reads == ["orders", "events", "refunds", "events"]
        assert await run_event_watchers_until_idle(app, watchers=[]) == []

    asyncio.run(scenario())


def test_arguments_are_checked_before_anything_is_delivered() -> None:
    class CustomWatcher(EventWatcher):
        pass

    async def scenario() -> None:
        app = await _memory_app(secret_redactor=SecretRedactor("sk-canary"))
        await _append(app, "orders")
        seen: list[int] = []
        good = _watcher("orders", lambda c: seen.append(1))
        for watchers, error, match in (
            ([good, good], ValueError, "Duplicate"),
            ([good, _watcher("sk-canary", _ignore, kind="x")], ValueError, "workload secret"),
            ([good, CustomWatcher("c", EventQuery(), _ignore)], TypeError, "EventWatcher inst"),
            ("orders", TypeError, "iterable"),
        ):
            with pytest.raises(error, match=match) as raised:
                await run_event_watchers_until_idle(app, watchers=watchers)
            assert "sk-canary" not in str(raised.value)
        with pytest.raises(ValueError, match="limit"):
            await run_event_watchers_until_idle(app, watchers=[good], limit=0)
        with pytest.raises(TypeError, match=r"asyncio\.Event"):
            await run_event_watchers_until_idle(
                app,
                watchers=[good],
                stop=threading.Event(),  # ty: ignore[invalid-argument-type]
            )
        assert seen == []

    asyncio.run(scenario())


def test_serving_still_rests_a_failing_watcher_and_logs_it(caplog) -> None:
    """The serve loop shares the pass and the progress rule with the until-idle call."""

    async def scenario() -> int:
        app = await _memory_app()
        await _append(app, "orders", 2)
        stop = asyncio.Event()
        attempts = 0

        async def fail(_context) -> None:
            nonlocal attempts
            attempts += 1
            raise RuntimeError("downstream unavailable")

        serving = asyncio.create_task(
            serve_event_watchers(
                app, stop, watchers=[_watcher("orders", fail)], poll_interval_seconds=60
            )
        )
        async with asyncio.timeout(20):
            while "delivery failed" not in caplog.text:
                await asyncio.sleep(0.01)
        stop.set()
        await asyncio.wait_for(serving, 20)
        return attempts

    with caplog.at_level(logging.WARNING, logger="cayu.observability.watchers"):
        assert asyncio.run(scenario()) == 1
    assert "Event watcher orders delivery failed: " in caplog.text
