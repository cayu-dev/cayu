"""Tests for persistent cost checkpoints, rolling-window SQL, and PG MVCC safety."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest

from cayu.budgets.base import BudgetWindow, InMemoryBudgetStore, SessionBudgetStore
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.runtime._cost_accounting_refresh import CostAccountingRead
from cayu.sessions.access import (
    ScopedSessionAccess,
    SessionAccessRule,
    SessionAccessScope,
    SessionAccessSelector,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage import _cost_checkpoint_schema as checkpoint_schema
from cayu.storage import _postgres_session_queries as pg_queries
from cayu.storage import _sqlite_session_queries as sqlite_queries
from cayu.storage import migrations as schema
from cayu.storage.migrations import SchemaMode, SchemaState


def _pricing(
    *,
    input_per_million: str = "1.25",
    output_per_million: str = "3.75",
    web_search_per_thousand: str = "10",
    extra_models: tuple[ModelPrice, ...] = (),
) -> PriceBook:
    return PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-test",
                input_per_million=Decimal(input_per_million),
                output_per_million=Decimal(output_per_million),
                web_search_per_thousand=Decimal(web_search_per_thousand),
            ),
            *extra_models,
        )
    )


def _model_completed(
    session_id: str,
    *,
    agent_name: str = "assistant",
    timestamp: datetime,
    input_tokens: int = 1000,
    output_tokens: int = 500,
    provider_name: str = "openai",
    model: str = "gpt-test",
    attempt_id: str | None = None,
    reported_cost: Decimal | None = None,
    reported_currency: str = "USD",
) -> Event:
    payload: dict[str, object] = {
        "provider_name": provider_name,
        "model": model,
        "usage_metrics": {
            "provider_name": provider_name,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }
    if attempt_id is not None:
        payload["model_attempt_id"] = attempt_id
    if reported_cost is not None:
        payload["request_charge"] = {
            "amount": str(reported_cost),
            "currency": reported_currency,
        }
    return Event(
        session_id=session_id,
        agent_name=agent_name,
        type=EventType.MODEL_COMPLETED,
        timestamp=timestamp,
        payload=payload,
    )


async def _create_session(
    store,
    session_id: str,
    *,
    agent_name: str = "assistant",
    causal_budget_id: str | None = None,
    labels: dict[str, str] | None = None,
    metadata: dict[str, object] | None = None,
) -> None:
    await store.create(
        RunRequest(
            session_id=session_id,
            agent_name=agent_name,
            messages=[Message.text("user", "hi")],
            causal_budget_id=causal_budget_id,
            labels=labels or {},
            metadata=metadata or {},
        ),
        identity=SessionIdentity(provider_name="openai", model="gpt-test"),
    )


async def _open_store(backend: str, tmp_path, request, *, fresh: bool = False):
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        path = tmp_path / "cost_checkpoints.sqlite"
        return SQLiteSessionStore(
            path,
            schema_mode=SchemaMode.VALIDATE if fresh else SchemaMode.CREATE,
        )
    dsn = request.getfixturevalue("postgres_dsn")
    return PostgresSessionStore(
        dsn,
        schema_mode=SchemaMode.VALIDATE if fresh else SchemaMode.CREATE,
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize(
    ("scope", "window"),
    [
        ("app", BudgetWindow.all_time()),
        ("agent", BudgetWindow.calendar(period="month", timezone="UTC")),
        ("causal", BudgetWindow.rolling(seconds=3600)),
    ],
)
def test_budget_reads_scale_with_new_events_not_period_size(
    backend, scope, window, tmp_path, request, monkeypatch
):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        reopened = None
        try:
            causal_id = f"causal-{uuid4()}"
            agent_name = f"agent-{uuid4().hex[:8]}"
            base_time = datetime(2026, 3, 15, 12, 0, 0, tzinfo=UTC)
            now = base_time + timedelta(minutes=30)
            session_count = 10
            events_per_session = 5
            total_seeded = session_count * events_per_session

            for s_idx in range(session_count):
                session_id = f"seed-{s_idx}-{uuid4()}"
                await _create_session(
                    store,
                    session_id,
                    agent_name=agent_name,
                    causal_budget_id=causal_id,
                )
                batch = [
                    _model_completed(
                        session_id,
                        agent_name=agent_name,
                        timestamp=base_time + timedelta(seconds=s_idx * 10 + e_idx),
                    )
                    for e_idx in range(events_per_session)
                ]
                await store.append_events(session_id, batch)

            priced_rows = 0
            original_add = CostAccountingRead.add

            def counting_add(self, sequence, event):
                nonlocal priced_rows
                priced_rows += 1
                return original_add(self, sequence, event)

            monkeypatch.setattr(CostAccountingRead, "add", counting_add)

            checkpoint_writes = 0
            if backend == "sqlite":
                orig_persist = sqlite_queries._persist_cost_checkpoint

                async def counted_sqlite_persist(run_write, pending):
                    nonlocal checkpoint_writes
                    checkpoint_writes += 1
                    return await orig_persist(run_write, pending)

                monkeypatch.setattr(
                    sqlite_queries, "_persist_cost_checkpoint", counted_sqlite_persist
                )
            elif backend == "postgres":
                orig_persist = pg_queries._persist_cost_checkpoint

                async def counted_pg_persist(conn, pending):
                    nonlocal checkpoint_writes
                    checkpoint_writes += 1
                    return await orig_persist(conn, pending)

                monkeypatch.setattr(pg_queries, "_persist_cost_checkpoint", counted_pg_persist)

            budget_store = SessionBudgetStore(store)
            key = None if scope == "app" else (agent_name if scope == "agent" else causal_id)
            pricing = _pricing()

            # 1. Cold first check prices all seeded events and writes 1 checkpoint.
            first = await budget_store.read_cost_for_budget(
                scope=scope, key=key, window=window, pricing=pricing, now=now
            )
            assert first.totals.model_steps == total_seeded
            assert priced_rows == total_seeded
            if backend != "memory":
                assert checkpoint_writes == 1

            # 2. Idle check prices 0 rows and executes 0 checkpoint writes.
            priced_rows = 0
            checkpoint_writes = 0
            second = await budget_store.read_cost_for_budget(
                scope=scope, key=key, window=window, pricing=pricing, now=now
            )
            assert second.totals == first.totals
            assert priced_rows == 0
            assert checkpoint_writes == 0

            # 3. Append 1 new call in a new session, then check from a brand-new
            # store instance (simulating a new process on durable backends).
            new_session_id = f"new-{uuid4()}"
            await _create_session(
                store,
                new_session_id,
                agent_name=agent_name,
                causal_budget_id=causal_id,
            )
            await store.append_event(
                new_session_id,
                _model_completed(
                    new_session_id,
                    agent_name=agent_name,
                    timestamp=now - timedelta(seconds=1),
                ),
            )

            reader_store = store
            if backend != "memory":
                reopened = await _open_store(backend, tmp_path, request, fresh=True)
                reader_store = reopened
            reader_budget = SessionBudgetStore(reader_store)

            priced_rows = 0
            checkpoint_writes = 0
            third = await reader_budget.read_cost_for_budget(
                scope=scope, key=key, window=window, pricing=pricing, now=now
            )
            assert third.totals.model_steps == total_seeded + 1
            assert priced_rows == 1
            if backend != "memory":
                assert checkpoint_writes == 1

            # Compare bit-for-bit against a cold detailed reference read.
            since, until = window.bounds(now)
            reference = await reader_store.read_cost_accounting(
                EventQuery(
                    agent_name=agent_name if scope == "agent" else None,
                    causal_budget_id=causal_id if scope == "causal" else None,
                    since=since,
                    until=until,
                ),
                pricing,
                details=True,
            )
            assert third.totals == reference.totals
        finally:
            if reopened is not None and hasattr(reopened, "close"):
                await reopened.close()
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


def test_in_memory_budget_store_checkpoints_repeated_reads(monkeypatch):
    async def run() -> None:
        store = InMemoryBudgetStore()
        base = datetime(2026, 4, 1, 10, 0, 0, tzinfo=UTC)
        now = base + timedelta(minutes=10)
        for idx in range(25):
            await store.append_event(
                _model_completed(
                    f"mem-{idx}",
                    timestamp=base + timedelta(seconds=idx),
                )
            )
        priced = 0
        orig_add = CostAccountingRead.add

        def counted_add(self, seq, event):
            nonlocal priced
            priced += 1
            return orig_add(self, seq, event)

        monkeypatch.setattr(CostAccountingRead, "add", counted_add)
        window = BudgetWindow.rolling(seconds=3600)
        first = await store.read_cost_for_budget(
            scope="app", key=None, window=window, pricing=_pricing(), now=now
        )
        assert priced == 25
        priced = 0
        second = await store.read_cost_for_budget(
            scope="app", key=None, window=window, pricing=_pricing(), now=now
        )
        assert second.totals == first.totals
        assert priced == 0
        await store.append_event(_model_completed("mem-new", timestamp=now - timedelta(seconds=1)))
        priced = 0
        third = await store.read_cost_for_budget(
            scope="app", key=None, window=window, pricing=_pricing(), now=now
        )
        assert third.totals.model_steps == 26
        assert priced == 1

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_checkpoint_invalidation_multi_window_pricing_and_hosted_split(
    backend, tmp_path, request, monkeypatch
):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        reopened = None
        try:
            agent_name = f"multi-{uuid4().hex[:8]}"
            base = datetime(2026, 5, 10, 12, 0, 0, tzinfo=UTC)
            now = base + timedelta(minutes=5)
            s1 = f"s1-{uuid4()}"
            s2 = f"s2-{uuid4()}"
            for sid in (s1, s2):
                await _create_session(store, sid, agent_name=agent_name)
                await store.append_events(
                    sid,
                    [
                        _model_completed(
                            sid,
                            agent_name=agent_name,
                            timestamp=base + timedelta(seconds=i),
                            reported_cost=Decimal("0.05"),
                        )
                        for i in range(5)
                    ],
                )
                await store.update_status(sid, SessionStatus.COMPLETED)
                await store.append_event(
                    sid, Event(session_id=sid, type=EventType.SESSION_COMPLETED)
                )
            # Also add a zero-cost event (0 tokens) and a different model/currency entry.
            s_zero = f"s0-{uuid4()}"
            await _create_session(store, s_zero, agent_name=agent_name)
            await store.append_event(
                s_zero,
                _model_completed(
                    s_zero,
                    agent_name=agent_name,
                    timestamp=base + timedelta(seconds=20),
                    input_tokens=0,
                    output_tokens=0,
                ),
            )

            priced = 0
            orig_add = CostAccountingRead.add

            def counted_add(self, seq, event):
                nonlocal priced
                priced += 1
                return orig_add(self, seq, event)

            monkeypatch.setattr(CostAccountingRead, "add", counted_add)
            budget_store = SessionBudgetStore(store)
            book_a = _pricing(input_per_million="1.25", output_per_million="3.75")
            book_b = _pricing(input_per_million="2.50", output_per_million="7.50")

            # Multiple windows on the same scope + PriceBook do not thrash.
            windows = [
                BudgetWindow.all_time(),
                BudgetWindow.calendar(period="day", timezone="UTC"),
                BudgetWindow.calendar(period="month", timezone="UTC"),
                BudgetWindow.rolling(seconds=3600),
            ]
            first_totals = {}
            for w in windows:
                snap = await budget_store.read_cost_for_budget(
                    scope="agent", key=agent_name, window=w, pricing=book_a, now=now
                )
                first_totals[w.storage_key] = snap.totals
            for w in windows:
                priced = 0
                snap = await budget_store.read_cost_for_budget(
                    scope="agent", key=agent_name, window=w, pricing=book_a, now=now
                )
                assert snap.totals == first_totals[w.storage_key]
                assert priced == 0

            # Book B and reported_charges=True keep separate checkpoints without thrashing Book A.
            snap_b = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=book_b,
                now=now,
            )
            assert snap_b.totals.total_cost == first_totals["all_time"].total_cost * 2
            snap_reported = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=book_a,
                now=now,
                reported_charges=True,
            )
            assert snap_reported.totals.total_cost == Decimal("0.50")

            # Book A is still warm (0 rows).
            priced = 0
            snap_a_again = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=book_a,
                now=now,
            )
            assert snap_a_again.totals == first_totals["all_time"]
            assert priced == 0

            # Deleting s2 invalidates via generation and recomputes exact lower total.
            await store.delete_session(s2)
            reader = store
            if backend != "memory":
                reopened = await _open_store(backend, tmp_path, request, fresh=True)
                reader = reopened
            reader_budget = SessionBudgetStore(reader)
            after_del = await reader_budget.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=book_a,
                now=now,
            )
            assert after_del.totals.model_steps == 6  # 5 in s1 + 1 zero-cost in s_zero
            priced = 0
            after_del_idle = await reader_budget.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=book_a,
                now=now,
            )
            assert after_del_idle.totals == after_del.totals
            assert priced == 0

            # Hosted tool call before checkpoint + completion after checkpoint reconciles cleanly.
            s_host = f"host-{uuid4()}"
            await _create_session(store, s_host, agent_name=agent_name)
            attempt_id = f"att-{uuid4().hex[:8]}"
            await store.append_event(
                s_host,
                Event(
                    session_id=s_host,
                    agent_name=agent_name,
                    type=EventType.MODEL_HOSTED_TOOL_CALL,
                    timestamp=now - timedelta(seconds=5),
                    payload={
                        "provider_name": "openai",
                        "model": "gpt-test",
                        "model_attempt_id": attempt_id,
                        "tool_type": "web_search",
                        "call_id": "call-1",
                        "status": "completed",
                    },
                ),
            )
            with_hosted = await reader_budget.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=book_a,
                now=now,
            )
            # Web search = $10 / 1000 = $0.01
            assert with_hosted.totals.total_cost == after_del.totals.total_cost + Decimal("0.01")

            await store.append_event(
                s_host,
                _model_completed(
                    s_host,
                    agent_name=agent_name,
                    timestamp=now - timedelta(seconds=1),
                    attempt_id=attempt_id,
                ),
            )
            priced = 0
            with_completed = await reader_budget.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=book_a,
                now=now,
            )
            # Only the 1 changed group (hosted + completion = 2 rows) is repriced.
            assert priced == 2
            ref = await reader.read_cost_accounting(
                EventQuery(agent_name=agent_name), book_a, details=True
            )
            assert with_completed.totals == ref.totals
        finally:
            if reopened is not None and hasattr(reopened, "close"):
                await reopened.close()
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_rolling_window_expiry_boundaries_rollover_and_plan(
    backend, tmp_path, request, monkeypatch
):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        try:
            agent_name = f"roll-{uuid4().hex[:8]}"
            t0 = datetime(2026, 1, 15, 10, 0, 0, tzinfo=UTC)
            sid = f"roll-s-{uuid4()}"
            await _create_session(store, sid, agent_name=agent_name)
            # Seed 30 events: 2 in [t0, t0+5s), 27 in [t0+10s, t0+37s), 1 at exact boundary t0+3600s.
            events = [
                _model_completed(sid, agent_name=agent_name, timestamp=t0),
                _model_completed(sid, agent_name=agent_name, timestamp=t0 + timedelta(seconds=3)),
                *[
                    _model_completed(
                        sid, agent_name=agent_name, timestamp=t0 + timedelta(seconds=10 + i)
                    )
                    for i in range(27)
                ],
                _model_completed(
                    sid, agent_name=agent_name, timestamp=t0 + timedelta(seconds=3600)
                ),
            ]
            await store.append_events(sid, events)

            priced = 0
            orig_add = CostAccountingRead.add

            def counted_add(self, seq, event):
                nonlocal priced
                priced += 1
                return orig_add(self, seq, event)

            monkeypatch.setattr(CostAccountingRead, "add", counted_add)
            budget_store = SessionBudgetStore(store)
            pricing = _pricing()
            rolling = BudgetWindow.rolling(seconds=3600)

            # At now = t0 + 3600s, window is [t0, t0+3600s): includes t0, excludes t0+3600s -> 29 steps.
            now1 = t0 + timedelta(seconds=3600)
            snap1 = await budget_store.read_cost_for_budget(
                scope="agent", key=agent_name, window=rolling, pricing=pricing, now=now1
            )
            assert snap1.totals.model_steps == 29

            # Advance clock 5s: [t0+5s, t0+3605s) -> 2 events expire (t0, t0+3s), 1 enters (t0+3600s).
            now2 = now1 + timedelta(seconds=5)
            priced = 0
            snap2 = await budget_store.read_cost_for_budget(
                scope="agent", key=agent_name, window=rolling, pricing=pricing, now=now2
            )
            assert snap2.totals.model_steps == 28
            assert priced == 3

            # Verify SQLite EXPLAIN QUERY PLAN uses both sequence and type/timestamp indexes.
            if backend == "sqlite":
                from cayu.runtime._cost_accounting import cost_accounting_query
                from cayu.storage._cost_accounting_sql import changed_cost_groups_statement

                q_new = cost_accounting_query(
                    EventQuery(
                        agent_name=agent_name,
                        since=now2 - timedelta(seconds=3600),
                        until=now2,
                    )
                )
                probe = CostAccountingRead(
                    q_new,
                    pricing,
                    currency="USD",
                    previous=snap1,
                    generation=snap1.cursor.generation,
                    through_sequence=snap1.through_sequence,
                    authority=store._cost_accounting_authority,
                )
                stmt, params = changed_cost_groups_statement(
                    probe, dialect=sqlite_queries.SQL_DIALECT
                )
                plan_rows = await store._run_read(
                    lambda c: c.execute(f"EXPLAIN QUERY PLAN {stmt}", params).fetchall()
                )
                plan_text = "\n".join(str(tuple(row)) for row in plan_rows)
                assert "idx_cayu_events_cost_sequence" in plan_text, plan_text
                assert "idx_cayu_events_type_timestamp" in plan_text, plan_text

            # Advance >50% of the rolling window -> clean cold read, exact total.
            now3 = now2 + timedelta(seconds=2000)
            snap3 = await budget_store.read_cost_for_budget(
                scope="agent", key=agent_name, window=rolling, pricing=pricing, now=now3
            )
            assert snap3.totals.model_steps == 1  # only the event at t0+3600s

            # Calendar rollover Jan -> Feb: cold-reads Feb (0 rows), stale Jan cannot overwrite Feb.
            monthly = BudgetWindow.calendar(period="month", timezone="UTC")
            jan_now = datetime(2026, 1, 20, tzinfo=UTC)
            feb_now = datetime(2026, 2, 1, 1, 0, tzinfo=UTC)
            jan_snap = await budget_store.read_cost_for_budget(
                scope="agent", key=agent_name, window=monthly, pricing=pricing, now=jan_now
            )
            assert jan_snap.totals.model_steps == 30

            priced = 0
            feb_snap = await budget_store.read_cost_for_budget(
                scope="agent", key=agent_name, window=monthly, pricing=pricing, now=feb_now
            )
            assert feb_snap.totals.model_steps == 0
            assert priced == 0

            # Stale Jan-clock worker reads Jan again; Feb checkpoint must remain intact.
            jan_late = await budget_store.read_cost_for_budget(
                scope="agent", key=agent_name, window=monthly, pricing=pricing, now=jan_now
            )
            assert jan_late.totals.model_steps == 30
            priced = 0
            feb_again = await budget_store.read_cost_for_budget(
                scope="agent", key=agent_name, window=monthly, pricing=pricing, now=feb_now
            )
            assert feb_again.totals.model_steps == 0
            assert priced == 0
        finally:
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_checkpoint_preserves_excluded_fields_across_restart(backend, tmp_path, request):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        reopened = None
        try:
            agent_name = f"excl-{uuid4().hex[:8]}"
            now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
            sid = f"excl-s-{uuid4()}"
            await _create_session(store, sid, agent_name=agent_name)
            await store.append_events(
                sid,
                [
                    # Priced call
                    _model_completed(sid, agent_name=agent_name, timestamp=now),
                    # Unpriced calls from two providers (populate missing_pricing_by_provider)
                    _model_completed(
                        sid,
                        agent_name=agent_name,
                        timestamp=now,
                        provider_name="anthropic",
                        model="claude-unpriced",
                    ),
                    _model_completed(
                        sid,
                        agent_name=agent_name,
                        timestamp=now,
                        provider_name="anthropic",
                        model="claude-unpriced",
                    ),
                    _model_completed(
                        sid,
                        agent_name=agent_name,
                        timestamp=now,
                        provider_name="gateway",
                        model="gw-unpriced",
                    ),
                    # Interrupted model error with partial output (populates interrupted_model_steps)
                    Event(
                        session_id=sid,
                        agent_name=agent_name,
                        type=EventType.MODEL_ERROR,
                        timestamp=now,
                        payload={
                            "provider_name": "openai",
                            "model": "gpt-test",
                            "output_before_failure": True,
                        },
                    ),
                ],
            )
            pricing = _pricing()
            warmed = await SessionBudgetStore(store).read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert warmed.totals.missing_pricing_by_provider == {"anthropic": 2, "gateway": 1}
            assert warmed.totals.interrupted_model_steps == 1

            # Open brand-new store instance to force loading totals from cayu_cost_checkpoints.
            reopened = await _open_store(backend, tmp_path, request, fresh=True)
            loaded = await SessionBudgetStore(reopened).read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            reference = await reopened.read_cost_accounting(
                EventQuery(agent_name=agent_name), pricing, details=True
            )
            assert loaded.totals == reference.totals
            assert loaded.totals.missing_pricing_by_provider == {"anthropic": 2, "gateway": 1}
            assert loaded.totals.interrupted_model_steps == 1
        finally:
            if reopened is not None and hasattr(reopened, "close"):
                await reopened.close()
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_access_bounded_filtered_mutable_and_adhoc_reads_bypass_checkpoints(
    backend, tmp_path, request
):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        try:
            now = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
            agent_name = f"scope-{uuid4().hex[:8]}"
            team_key = f"team_{uuid4().hex[:8]}"
            s_a = f"scope-a-{uuid4()}"
            s_b = f"scope-b-{uuid4()}"
            await _create_session(
                store,
                s_a,
                agent_name=agent_name,
                labels={team_key: "alpha"},
                metadata={"task_id": "t1"},
            )
            await _create_session(store, s_b, agent_name=agent_name, labels={team_key: "beta"})
            await store.append_event(
                s_a, _model_completed(s_a, agent_name=agent_name, timestamp=now)
            )
            await store.append_event(
                s_b, _model_completed(s_b, agent_name=agent_name, timestamp=now)
            )
            pricing = _pricing()

            # Warm the unfiltered all-time agent checkpoint (2 steps).
            unfiltered = await SessionBudgetStore(store).read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert unfiltered.totals.model_steps == 2

            # Access-bounded read must NOT read from or poison the shared checkpoint.
            alpha_scope = SessionAccessScope(
                read=(
                    SessionAccessRule(
                        selectors=(SessionAccessSelector(key=team_key, values=("alpha",)),),
                    ),
                )
            )

            async def resolve_alpha() -> SessionAccessScope:
                return alpha_scope

            scoped = ScopedSessionAccess(store, admitted=alpha_scope, resolve=resolve_alpha)
            bounded = await scoped.costs(pricing, EventQuery(agent_name=agent_name))
            assert bounded.totals.model_steps == 1
            assert bounded.cursor is None

            # Filtered / mutable-predicate reads must bypass checkpoints.
            labeled = await store.read_cost_accounting(
                EventQuery(agent_name=agent_name, labels={team_key: "alpha"}), pricing
            )
            assert labeled.totals.model_steps == 1
            unreserved = await store.read_cost_accounting(
                EventQuery(agent_name=agent_name),
                pricing,
                without_reservation_for=f"blim_{uuid4().hex}{uuid4().hex}",
            )
            assert unreserved.totals.model_steps == 2
            assert unreserved.cursor is None

            # Ad-hoc date range must NOT write a row into cayu_cost_checkpoints.
            adhoc = await store.read_cost_accounting(
                EventQuery(
                    agent_name=agent_name,
                    since=now - timedelta(hours=1),
                    until=now + timedelta(hours=1),
                ),
                pricing,
            )
            assert adhoc.totals.model_steps == 2
            if backend == "sqlite":
                with contextlib.closing(sqlite3.connect(tmp_path / "cost_checkpoints.sqlite")) as c:
                    keys = [
                        row[0] for row in c.execute("SELECT window_key FROM cayu_cost_checkpoints")
                    ]
                assert keys == ["all_time"]
        finally:
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_crash_between_writes_corrupt_self_heal_and_readonly_store(
    backend, tmp_path, request, monkeypatch
):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        reopened = None
        ro_store = None
        try:
            agent_name = f"resil-{uuid4().hex[:8]}"
            now = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)
            s1 = f"resil-1-{uuid4()}"
            await _create_session(store, s1, agent_name=agent_name)
            await store.append_event(s1, _model_completed(s1, agent_name=agent_name, timestamp=now))
            pricing = _pricing()
            budget_store = SessionBudgetStore(store)
            first = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert first.totals.model_steps == 1

            # 1. Crash before checkpoint write-back after appending a second event.
            s2 = f"resil-2-{uuid4()}"
            await _create_session(store, s2, agent_name=agent_name)
            await store.append_event(s2, _model_completed(s2, agent_name=agent_name, timestamp=now))

            async def crash_persist(*args, **kwargs):
                raise RuntimeError("simulated crash before checkpoint write-back")

            target_mod = sqlite_queries if backend == "sqlite" else pg_queries
            with monkeypatch.context() as mp:
                mp.setattr(target_mod, "_persist_cost_checkpoint", crash_persist)
                with pytest.raises(RuntimeError, match="simulated crash"):
                    await budget_store.read_cost_for_budget(
                        scope="agent",
                        key=agent_name,
                        window=BudgetWindow.all_time(),
                        pricing=pricing,
                        now=now,
                    )

            # Brand-new process recovers cleanly from the intact prior checkpoint (prices only 1 row).
            reopened = await _open_store(backend, tmp_path, request, fresh=True)
            priced = 0
            orig_add = CostAccountingRead.add

            def counted_add(self, seq, event):
                nonlocal priced
                priced += 1
                return orig_add(self, seq, event)

            with monkeypatch.context() as mp:
                mp.setattr(CostAccountingRead, "add", counted_add)
                recovered = await SessionBudgetStore(reopened).read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
            assert recovered.totals.model_steps == 2
            assert priced == 1

            # 2. Corrupt totals_json at the SAME through_sequence self-heals on next read.
            assert recovered.cursor is not None
            if backend == "sqlite":
                with contextlib.closing(sqlite3.connect(tmp_path / "cost_checkpoints.sqlite")) as c:
                    c.execute(
                        "UPDATE cayu_cost_checkpoints SET totals_json = '{corrupt' "
                        "WHERE scope_digest = ? AND pricing_digest = ? AND window_key = 'all_time'",
                        (recovered.cursor.scope_digest, recovered.cursor.pricing_digest),
                    )
                    c.commit()
            else:
                import psycopg

                dsn = request.getfixturevalue("postgres_dsn")
                async with await psycopg.AsyncConnection.connect(dsn) as conn:
                    await conn.execute(
                        "UPDATE cayu_cost_checkpoints SET totals_json = '{corrupt' "
                        "WHERE scope_digest = %s AND pricing_digest = %s AND window_key = 'all_time'",
                        (recovered.cursor.scope_digest, recovered.cursor.pricing_digest),
                    )
                    await conn.commit()

            healed = await SessionBudgetStore(reopened).read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert healed.totals == recovered.totals
            with monkeypatch.context() as mp:
                priced = 0
                mp.setattr(CostAccountingRead, "add", counted_add)
                after_heal = await SessionBudgetStore(reopened).read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
            assert after_heal.totals == recovered.totals
            assert priced == 0

            # 3. Version-mismatched checkpoint row also self-heals.
            if backend == "sqlite":
                with contextlib.closing(sqlite3.connect(tmp_path / "cost_checkpoints.sqlite")) as c:
                    c.execute(
                        "UPDATE cayu_cost_checkpoints SET checkpoint_version = 999 "
                        "WHERE scope_digest = ? AND pricing_digest = ? AND window_key = 'all_time'",
                        (recovered.cursor.scope_digest, recovered.cursor.pricing_digest),
                    )
                    c.commit()
            else:
                import psycopg

                dsn = request.getfixturevalue("postgres_dsn")
                async with await psycopg.AsyncConnection.connect(dsn) as conn:
                    await conn.execute(
                        "UPDATE cayu_cost_checkpoints SET checkpoint_version = 999 "
                        "WHERE scope_digest = %s AND pricing_digest = %s AND window_key = 'all_time'",
                        (recovered.cursor.scope_digest, recovered.cursor.pricing_digest),
                    )
                    await conn.commit()
            reversioned = await SessionBudgetStore(reopened).read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert reversioned.totals == recovered.totals

            # 3b. Corrupted session_id in totals_json also self-heals.
            import json

            from cayu.runtime._cost_accounting_refresh import serialize_cost_totals

            bad_totals = json.loads(serialize_cost_totals(recovered.totals))
            bad_totals["session_id"] = "corrupted-session-id"
            bad_totals_raw = json.dumps(bad_totals, sort_keys=True, separators=(",", ":"))
            if backend == "sqlite":
                with contextlib.closing(sqlite3.connect(tmp_path / "cost_checkpoints.sqlite")) as c:
                    c.execute(
                        "UPDATE cayu_cost_checkpoints SET totals_json = ? "
                        "WHERE scope_digest = ? AND pricing_digest = ? AND window_key = 'all_time'",
                        (
                            bad_totals_raw,
                            recovered.cursor.scope_digest,
                            recovered.cursor.pricing_digest,
                        ),
                    )
                    c.commit()
            else:
                import psycopg

                dsn = request.getfixturevalue("postgres_dsn")
                async with await psycopg.AsyncConnection.connect(dsn) as conn:
                    await conn.execute(
                        "UPDATE cayu_cost_checkpoints SET totals_json = %s "
                        "WHERE scope_digest = %s AND pricing_digest = %s AND window_key = 'all_time'",
                        (
                            bad_totals_raw,
                            recovered.cursor.scope_digest,
                            recovered.cursor.pricing_digest,
                        ),
                    )
                    await conn.commit()
            healed_sid = await SessionBudgetStore(reopened).read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert healed_sid.totals == recovered.totals
            assert healed_sid.totals.session_id == "cost-query"
            with monkeypatch.context() as mp:
                priced = 0
                mp.setattr(CostAccountingRead, "add", counted_add)
                after_sid_heal = await SessionBudgetStore(reopened).read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
            assert after_sid_heal.totals == recovered.totals
            assert priced == 0

            # 4. Read-only store succeeds without failing or writing on checkpoint write-back.
            s3 = f"resil-3-{uuid4()}"
            await _create_session(store, s3, agent_name=agent_name)
            await store.append_event(s3, _model_completed(s3, agent_name=agent_name, timestamp=now))
            if backend == "sqlite":
                ro_store = SQLiteSessionStore(
                    tmp_path / "cost_checkpoints.sqlite",
                    schema_mode=SchemaMode.VALIDATE,
                    read_only=True,
                )
                ro_snap = await SessionBudgetStore(ro_store).read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
                assert ro_snap.totals.model_steps == 3
            else:
                import psycopg

                dsn = request.getfixturevalue("postgres_dsn")
                # 4a. Real PostgresSessionStore(..., read_only=True) must never write checkpoints.
                ro_agent = f"pgro-{uuid4().hex[:8]}"
                s_ro = f"pgro-s-{uuid4()}"
                await _create_session(store, s_ro, agent_name=ro_agent)
                await store.append_event(
                    s_ro, _model_completed(s_ro, agent_name=ro_agent, timestamp=now)
                )
                ro_store = PostgresSessionStore(
                    dsn,
                    schema_mode=SchemaMode.VALIDATE,
                    read_only=True,
                )
                await ro_store.ensure_schema()
                ro_existing = await SessionBudgetStore(ro_store).read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
                assert ro_existing.totals.model_steps == 3
                ro_new = await SessionBudgetStore(ro_store).read_cost_for_budget(
                    scope="agent",
                    key=ro_agent,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
                assert ro_new.totals.model_steps == 1
                assert ro_new.cursor is not None
                async with (
                    await psycopg.AsyncConnection.connect(dsn) as check_conn,
                    check_conn.cursor() as cur,
                ):
                    await cur.execute(
                        "SELECT through_sequence FROM cayu_cost_checkpoints "
                        "WHERE scope_digest = %s AND pricing_digest = %s AND window_key = 'all_time'",
                        (recovered.cursor.scope_digest, recovered.cursor.pricing_digest),
                    )
                    existing_row = await cur.fetchone()
                    await cur.execute(
                        "SELECT 1 FROM cayu_cost_checkpoints "
                        "WHERE scope_digest = %s AND pricing_digest = %s",
                        (ro_new.cursor.scope_digest, ro_new.cursor.pricing_digest),
                    )
                    new_row = await cur.fetchone()
                assert existing_row is not None
                assert existing_row[0] == recovered.through_sequence
                assert new_row is None

                # 4b. Read-only Postgres session (default_transaction_read_only=on) degrades cleanly.
                orig_connect = reopened._ready_connection

                @contextlib.asynccontextmanager
                async def readonly_connect():
                    async with orig_connect() as conn:
                        async with conn.cursor() as cur:
                            await cur.execute("SET default_transaction_read_only = on")
                        await conn.commit()
                        try:
                            yield conn
                        finally:
                            async with conn.cursor() as cur:
                                await cur.execute("SET default_transaction_read_only = off")
                            await conn.commit()

                with monkeypatch.context() as mp:
                    mp.setattr(reopened, "_ready_connection", readonly_connect)
                    ro_snap = await SessionBudgetStore(reopened).read_cost_for_budget(
                        scope="agent",
                        key=agent_name,
                        window=BudgetWindow.all_time(),
                        pricing=pricing,
                        now=now,
                    )
                assert ro_snap.totals.model_steps == 3
        finally:
            if ro_store is not None and hasattr(ro_store, "close"):
                await ro_store.close()
            if reopened is not None and hasattr(reopened, "close"):
                await reopened.close()
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


@pytest.mark.store_semantics
def test_postgres_mvcc_late_commit_and_cross_boundary_hosted_attempt(request, monkeypatch):
    import json

    import psycopg

    dsn = request.getfixturevalue("postgres_dsn")

    async def run() -> None:
        store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        reopened = None
        try:
            await store.ensure_schema()
            agent_name = f"mvcc-{uuid4().hex[:8]}"
            now = datetime(2026, 9, 1, 12, 0, 0, tzinfo=UTC)
            s_base = f"mvcc-base-{uuid4()}"
            s_late = f"mvcc-late-{uuid4()}"
            s_early = f"mvcc-early-{uuid4()}"
            for sid in (s_base, s_late, s_early):
                await _create_session(store, sid, agent_name=agent_name)

            # Commit a hosted tool call in s_early before the visibility gap.
            split_attempt = f"split-{uuid4().hex[:8]}"
            await store.append_event(
                s_early,
                Event(
                    session_id=s_early,
                    agent_name=agent_name,
                    type=EventType.MODEL_HOSTED_TOOL_CALL,
                    timestamp=now,
                    payload={
                        "provider_name": "openai",
                        "model": "gpt-test",
                        "model_attempt_id": split_attempt,
                        "tool_type": "web_search",
                        "call_id": "call-split",
                        "status": "completed",
                    },
                ),
            )
            await store.append_event(
                s_base,
                _model_completed(
                    s_base,
                    agent_name=agent_name,
                    timestamp=now,
                    input_tokens=1_000_000,
                    output_tokens=0,
                ),
            )
            pricing = _pricing(
                input_per_million="1.00", output_per_million="0", web_search_per_thousand="10"
            )
            # Warm checkpoint: base ($1.00) + standalone hosted web search ($0.01) = $1.01.
            budget_store = SessionBudgetStore(store)
            warm = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert warm.totals.total_cost == Decimal("1.01")
            seq_before_gap = warm.through_sequence

            # Open TX1 (late), insert a $5.00 event (holding sequence N), leave UNCOMMITTED!
            late_event = _model_completed(
                s_late,
                agent_name=agent_name,
                timestamp=now,
                input_tokens=5_000_000,
                output_tokens=0,
            )
            late_conn = await psycopg.AsyncConnection.connect(dsn)
            try:
                async with late_conn.cursor() as cur:
                    await cur.execute(
                        "INSERT INTO cayu_events ("
                        "session_id, session_order, event_id, event_type, timestamp, "
                        "agent_name, payload, event"
                        ") VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb) RETURNING sequence",
                        (
                            s_late,
                            1,
                            late_event.id,
                            str(late_event.type),
                            late_event.timestamp,
                            agent_name,
                            json.dumps(late_event.payload),
                            json.dumps(late_event.model_dump(mode="json")),
                        ),
                    )
                    late_seq = (await cur.fetchone())[0]
                    assert late_seq > seq_before_gap

                # While TX1 is uncommitted, commit TX2 (early) at seq > late_seq:
                # completes `split_attempt` ($2.00 tokens + existing $0.01 hosted = $2.01).
                await store.append_event(
                    s_early,
                    _model_completed(
                        s_early,
                        agent_name=agent_name,
                        timestamp=now,
                        input_tokens=2_000_000,
                        output_tokens=0,
                        attempt_id=split_attempt,
                    ),
                )

                # Immediate read MUST see committed TX2 ($1.00 + $2.01 = $3.01),
                # while keeping durable checkpoint anchored BELOW late_seq (at $1.01)!
                mid = await budget_store.read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
                assert mid.totals.total_cost == Decimal("3.01")
                assert mid.durable_totals is not None
                assert mid.durable_totals.total_cost == Decimal("1.01")
                assert mid.through_sequence < late_seq

                # Verify persisted DB checkpoint did NOT advance past late_seq.
                async with (
                    await psycopg.AsyncConnection.connect(dsn) as check_conn,
                    check_conn.cursor() as cur,
                ):
                    await cur.execute(
                        "SELECT through_sequence, totals_json FROM cayu_cost_checkpoints "
                        "WHERE scope_digest = %s AND pricing_digest = %s AND window_key = 'all_time'",
                        (mid.cursor.scope_digest, mid.cursor.pricing_digest),
                    )
                    cp_row = await cur.fetchone()
                assert cp_row is not None
                assert cp_row[0] < late_seq

                # Now commit TX1 ($5.00)!
                await late_conn.commit()
            finally:
                await late_conn.close()

            # Brand-new store instance reconciles BOTH late ($5.00) and early ($2.00 + hosted)
            # cleanly with zero drift: $1.00 + $5.00 + $2.01 = $8.01!
            reopened = PostgresSessionStore(dsn, schema_mode=SchemaMode.VALIDATE)
            priced = 0
            orig_add = CostAccountingRead.add

            def counted_add(self, seq, event):
                nonlocal priced
                priced += 1
                return orig_add(self, seq, event)

            with monkeypatch.context() as mp:
                mp.setattr(CostAccountingRead, "add", counted_add)
                final = await SessionBudgetStore(reopened).read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=now,
                )
            assert final.totals.total_cost == Decimal("8.01")
            assert final.durable_totals is not None
            assert final.durable_totals.total_cost == Decimal("8.01")
            assert final.through_sequence > late_seq
            # Priced ONLY the 2 changed groups: s_late (1 row) + split_attempt (hosted + completed = 2 rows).
            assert priced == 3

            reference = await reopened.read_cost_accounting(
                EventQuery(agent_name=agent_name), pricing, details=True
            )
            assert final.totals == reference.totals
        finally:
            if reopened is not None:
                await reopened.close()
            await store.close()

    asyncio.run(run())


@pytest.mark.store_semantics
def test_postgres_delete_during_read_does_not_write_stale_generation(request, monkeypatch):
    dsn = request.getfixturevalue("postgres_dsn")

    async def run() -> None:
        store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        deleter = PostgresSessionStore(dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            await store.ensure_schema()
            await deleter.ensure_schema()
            agent_name = f"delrace-{uuid4().hex[:8]}"
            now = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
            s1 = f"dr-1-{uuid4()}"
            s2 = f"dr-2-{uuid4()}"
            for sid in (s1, s2):
                await _create_session(store, sid, agent_name=agent_name)
                await store.append_event(
                    sid, _model_completed(sid, agent_name=agent_name, timestamp=now)
                )
                await store.update_status(sid, SessionStatus.COMPLETED)
                await store.append_event(
                    sid, Event(session_id=sid, type=EventType.SESSION_COMPLETED)
                )

            orig_persist = pg_queries._persist_cost_checkpoint
            deleted = False

            async def delete_then_persist(conn, pending):
                nonlocal deleted
                if not deleted:
                    deleted = True
                    await deleter.delete_session(s2)
                return await orig_persist(conn, pending)

            with monkeypatch.context() as mp:
                mp.setattr(pg_queries, "_persist_cost_checkpoint", delete_then_persist)
                first = await SessionBudgetStore(store).read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=_pricing(),
                    now=now,
                )
            assert first.totals.model_steps == 2
            assert deleted is True

            # Subsequent read sees generation+1 and exact lower total (1 step).
            second = await SessionBudgetStore(deleter).read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=_pricing(),
                now=now,
            )
            assert second.totals.model_steps == 1
        finally:
            await deleter.close()
            await store.close()

    asyncio.run(run())


def test_revision_193_is_additive_and_rollback_compatible() -> None:
    from cayu.storage import postgres, sqlite

    rev = schema.revision(checkpoint_schema.COST_CHECKPOINT_REVISION)
    prev = schema.revision(checkpoint_schema.COST_CHECKPOINT_REVISION - 1)
    assert rev.kind is schema.RevisionKind.ADDITIVE
    assert rev.compatible_from == prev.compatible_from
    assert rev.compatible_from <= schema.ROLLBACK_REVISION
    assert rev.revision <= sqlite._SQLITE_SESSION_MIN_REQUIRED_REVISION
    assert rev.revision <= postgres._POSTGRES_SESSION_MIN_REQUIRED_REVISION
    schema.validate(
        SchemaState(revision=rev.revision, compatible_from=rev.compatible_from),
        app_latest=prev.revision,
        app_min_supported=prev.compatible_from,
    )


def test_sqlite_migration_from_192_to_193_enables_checkpoints(tmp_path) -> None:
    path = tmp_path / "upgrade_cost.sqlite"
    rev = checkpoint_schema.COST_CHECKPOINT_REVISION
    now = datetime(2026, 11, 1, 12, 0, 0, tzinfo=UTC)

    async def seed() -> None:
        store = SQLiteSessionStore(path)
        try:
            await _create_session(store, "mig-1", agent_name="mig-agent")
            await store.append_event(
                "mig-1", _model_completed("mig-1", agent_name="mig-agent", timestamp=now)
            )
        finally:
            await store.close()

    asyncio.run(seed())

    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE cayu_cost_checkpoints")
        conn.execute("DELETE FROM cayu_schema_migrations WHERE revision >= ?", (rev,))
        conn.execute(f"PRAGMA user_version = {rev - 1}")
        conn.commit()

    with pytest.raises(schema.SchemaTooOld, match="cayu storage migrate"):
        SQLiteSessionStore(path, schema_mode=SchemaMode.VALIDATE)

    async def migrate_and_verify() -> None:
        store = SQLiteSessionStore(path, schema_mode=SchemaMode.MIGRATE)
        try:
            snap = await SessionBudgetStore(store).read_cost_for_budget(
                scope="agent",
                key="mig-agent",
                window=BudgetWindow.all_time(),
                pricing=_pricing(),
                now=now,
            )
            assert snap.totals.model_steps == 1
        finally:
            await store.close()

    asyncio.run(migrate_and_verify())


@pytest.mark.store_semantics
def test_postgres_migration_from_192_to_193_enables_checkpoints(request) -> None:
    import psycopg

    dsn = request.getfixturevalue("postgres_test_dsn")
    rev = checkpoint_schema.COST_CHECKPOINT_REVISION
    now = datetime(2026, 11, 1, 12, 0, 0, tzinfo=UTC)

    async def run() -> None:
        store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        try:
            await store.ensure_schema()
            await _create_session(store, "pg-mig-1", agent_name="pg-mig-agent")
            await store.append_event(
                "pg-mig-1", _model_completed("pg-mig-1", agent_name="pg-mig-agent", timestamp=now)
            )
        finally:
            await store.close()

        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            await conn.execute("DROP TABLE cayu_cost_checkpoints")
            await conn.execute("DELETE FROM cayu_schema_migrations WHERE revision >= %s", (rev,))
            await conn.commit()

        validator = PostgresSessionStore(dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(schema.SchemaTooOld, match="cayu storage migrate"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        migrator = PostgresSessionStore(dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
            snap = await SessionBudgetStore(migrator).read_cost_for_budget(
                scope="agent",
                key="pg-mig-agent",
                window=BudgetWindow.all_time(),
                pricing=_pricing(),
                now=now,
            )
            assert snap.totals.model_steps == 1
        finally:
            await migrator.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_cross_window_cold_reads_do_not_adopt_narrower_checkpoints(
    backend, tmp_path, request, monkeypatch
):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        try:
            agent_name = f"crosswin-{uuid4().hex[:8]}"
            now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
            sid = f"cw-s-{uuid4()}"
            await _create_session(store, sid, agent_name=agent_name)
            await store.append_events(
                sid,
                [
                    _model_completed(
                        sid, agent_name=agent_name, timestamp=now - timedelta(days=40)
                    ),
                    _model_completed(sid, agent_name=agent_name, timestamp=now - timedelta(days=5)),
                    _model_completed(sid, agent_name=agent_name, timestamp=now),
                ],
            )
            pricing = _pricing()
            budget_store = SessionBudgetStore(store)
            incremental_flags: list[bool] = []
            orig_init = CostAccountingRead.__init__

            def tracking_init(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                incremental_flags.append(self.incremental)

            monkeypatch.setattr(CostAccountingRead, "__init__", tracking_init)

            # 1. Warm calendar:day:UTC checkpoint (1 event today).
            day_snap = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.calendar(period="day", timezone="UTC"),
                pricing=pricing,
                now=now,
            )
            assert day_snap.totals.model_steps == 1
            assert incremental_flags[-1] is False

            # 2. Cold calendar:month:UTC read MUST NOT adopt calendar:day (no N+1 expansion).
            month_snap = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.calendar(period="month", timezone="UTC"),
                pricing=pricing,
                now=now,
            )
            assert month_snap.totals.model_steps == 2
            assert incremental_flags[-1] is False

            # 3. Cold all_time read MUST NOT adopt calendar:month (bounded -> unbounded).
            all_snap = await budget_store.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=now,
            )
            assert all_snap.totals.model_steps == 3
            assert incremental_flags[-1] is False
        finally:
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


@pytest.mark.store_semantics
def test_postgres_concurrent_checkpoint_advance_and_rollover_never_regress(request, monkeypatch):
    import psycopg

    dsn = request.getfixturevalue("postgres_dsn")

    async def run() -> None:
        store_a = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        store_b = PostgresSessionStore(dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            await store_a.ensure_schema()
            await store_b.ensure_schema()
            agent_name = f"conc-{uuid4().hex[:8]}"
            jan_now = datetime(2026, 1, 20, 12, 0, 0, tzinfo=UTC)
            feb_now = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
            s1 = f"conc-1-{uuid4()}"
            await _create_session(store_a, s1, agent_name=agent_name)
            await store_a.append_events(
                s1,
                [
                    _model_completed(
                        s1, agent_name=agent_name, timestamp=jan_now - timedelta(minutes=i + 1)
                    )
                    for i in range(10)
                ],
            )
            pricing = _pricing()
            budget_a = SessionBudgetStore(store_a)
            budget_b = SessionBudgetStore(store_b)

            # Warm all_time and monthly checkpoints with the initial 10 events.
            warm_all = await budget_b.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.all_time(),
                pricing=pricing,
                now=jan_now,
            )
            assert warm_all.totals.model_steps == 10
            assert warm_all.cursor is not None
            warm_month = await budget_b.read_cost_for_budget(
                scope="agent",
                key=agent_name,
                window=BudgetWindow.calendar(period="month", timezone="UTC"),
                pricing=pricing,
                now=jan_now,
            )
            assert warm_month.totals.model_steps == 10
            assert warm_month.cursor is not None

            # Case A: Reader A reads visible_sequence BEFORE a new event commits and Reader B
            # advances the all_time checkpoint. Reader A must reuse Reader B's valid row
            # (0 rows priced) and must NEVER classify it as corrupt or regress it.
            orig_read_vis = pg_queries._read_visible_sequence
            in_b = False
            b_done = False
            b_advanced_seq = 0
            s2 = f"conc-2-{uuid4()}"
            await _create_session(store_b, s2, agent_name=agent_name)

            async def pause_and_count(cur):
                nonlocal in_b, b_done, b_advanced_seq
                vis = await orig_read_vis(cur)
                if not in_b and not b_done:
                    in_b = True
                    try:
                        await store_b.append_event(
                            s2, _model_completed(s2, agent_name=agent_name, timestamp=jan_now)
                        )
                        adv = await budget_b.read_cost_for_budget(
                            scope="agent",
                            key=agent_name,
                            window=BudgetWindow.all_time(),
                            pricing=pricing,
                            now=jan_now,
                        )
                        b_advanced_seq = adv.through_sequence
                        assert b_advanced_seq > vis
                    finally:
                        in_b = False
                        b_done = True
                return vis

            priced_by_a = 0
            orig_add = CostAccountingRead.add

            def counting_add(self, seq, event):
                nonlocal priced_by_a
                if b_done:
                    priced_by_a += 1
                return orig_add(self, seq, event)

            with monkeypatch.context() as mp:
                mp.setattr(pg_queries, "_read_visible_sequence", pause_and_count)
                mp.setattr(CostAccountingRead, "add", counting_add)
                snap_a = await budget_a.read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.all_time(),
                    pricing=pricing,
                    now=jan_now,
                )
            assert snap_a.totals.model_steps == 11
            assert priced_by_a == 0
            async with (
                await psycopg.AsyncConnection.connect(dsn) as conn,
                conn.cursor() as cur,
            ):
                await cur.execute(
                    "SELECT through_sequence FROM cayu_cost_checkpoints "
                    "WHERE scope_digest = %s AND pricing_digest = %s AND window_key = 'all_time'",
                    (warm_all.cursor.scope_digest, warm_all.cursor.pricing_digest),
                )
                row = await cur.fetchone()
            assert row is not None
            assert row[0] == b_advanced_seq

            # Case B: Reader A reads January and pauses after _read_visible_sequence while
            # Reader B appends a February event and rolls the monthly checkpoint over to Feb.
            # Reader A must NOT regress the persisted Feb checkpoint back to Jan.
            interleaved_b = False
            feb_seq = 0
            s_feb = f"conc-feb-{uuid4()}"
            await _create_session(store_b, s_feb, agent_name=agent_name)

            async def pause_for_rollover(cur):
                nonlocal interleaved_b, feb_seq
                vis = await orig_read_vis(cur)
                if not interleaved_b:
                    interleaved_b = True
                    await store_b.append_event(
                        s_feb, _model_completed(s_feb, agent_name=agent_name, timestamp=feb_now)
                    )
                    feb_snap = await budget_b.read_cost_for_budget(
                        scope="agent",
                        key=agent_name,
                        window=BudgetWindow.calendar(period="month", timezone="UTC"),
                        pricing=pricing,
                        now=feb_now,
                    )
                    feb_seq = feb_snap.through_sequence
                    assert feb_seq > vis
                return vis

            with monkeypatch.context() as mp:
                mp.setattr(pg_queries, "_read_visible_sequence", pause_for_rollover)
                jan_snap = await budget_a.read_cost_for_budget(
                    scope="agent",
                    key=agent_name,
                    window=BudgetWindow.calendar(period="month", timezone="UTC"),
                    pricing=pricing,
                    now=jan_now,
                )
            assert jan_snap.totals.model_steps == 11
            async with (
                await psycopg.AsyncConnection.connect(dsn) as conn,
                conn.cursor() as cur,
            ):
                await cur.execute(
                    "SELECT window_since, through_sequence FROM cayu_cost_checkpoints "
                    "WHERE scope_digest = %s AND pricing_digest = %s "
                    "AND window_key = 'calendar:month:UTC'",
                    (warm_month.cursor.scope_digest, warm_month.cursor.pricing_digest),
                )
                month_row = await cur.fetchone()
            assert month_row is not None
            assert month_row[0] == datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC)
            assert month_row[1] == feb_seq
        finally:
            await store_b.close()
            await store_a.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_label_filtered_cost_reads_never_reuse_cursor_across_label_updates(
    backend, tmp_path, request
):
    async def run() -> None:
        store = await _open_store(backend, tmp_path, request)
        try:
            now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
            team_key = f"team_{uuid4().hex[:8]}"
            s1 = f"lbl-1-{uuid4()}"
            s2 = f"lbl-2-{uuid4()}"
            await _create_session(store, s1, labels={team_key: "alpha"})
            await _create_session(store, s2, labels={team_key: "beta"})
            await store.append_event(s1, _model_completed(s1, timestamp=now))
            await store.append_event(s2, _model_completed(s2, timestamp=now))
            pricing = _pricing()
            query = EventQuery(labels={team_key: "alpha"})

            first = await store.read_cost_accounting(query, pricing)
            assert first.totals.model_steps == 1
            assert first.cursor is None

            await store.update_labels(s2, {team_key: "alpha"})
            second = await store.read_cost_accounting(query, pricing, previous=first)
            assert second.totals.model_steps == 2
            assert second.cursor is None
        finally:
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(run())


def test_in_memory_checkpoint_caches_isolate_caller_mutations():
    async def run() -> None:
        now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)
        pricing = _pricing()

        # 1. InMemorySessionStore
        session_store = InMemorySessionStore()
        s1 = f"mut-s1-{uuid4()}"
        await _create_session(session_store, s1, agent_name="mut-agent")
        await session_store.append_event(
            s1, _model_completed(s1, agent_name="mut-agent", timestamp=now)
        )
        budget_store = SessionBudgetStore(session_store)
        first = await budget_store.read_cost_for_budget(
            scope="agent",
            key="mut-agent",
            window=BudgetWindow.all_time(),
            pricing=pricing,
            now=now,
        )
        expected_one = first.totals.total_cost
        assert expected_one > Decimal(0)
        first.totals.total_cost = Decimal(0)
        assert first.durable_totals is not None
        first.durable_totals.total_cost = Decimal(0)

        second = await budget_store.read_cost_for_budget(
            scope="agent",
            key="mut-agent",
            window=BudgetWindow.all_time(),
            pricing=pricing,
            now=now,
        )
        assert second.totals.total_cost == expected_one
        assert second.durable_totals is not None
        assert second.durable_totals.total_cost == expected_one
        second.totals.total_cost = Decimal(0)

        s2 = f"mut-s2-{uuid4()}"
        await _create_session(session_store, s2, agent_name="mut-agent")
        await session_store.append_event(
            s2, _model_completed(s2, agent_name="mut-agent", timestamp=now)
        )
        third = await budget_store.read_cost_for_budget(
            scope="agent",
            key="mut-agent",
            window=BudgetWindow.all_time(),
            pricing=pricing,
            now=now,
        )
        assert third.totals.total_cost == expected_one * 2

        # 2. InMemoryBudgetStore
        mem_budget = InMemoryBudgetStore()
        await mem_budget.append_event(_model_completed("mb-1", timestamp=now))
        mb_first = await mem_budget.read_cost_for_budget(
            scope="app",
            key=None,
            window=BudgetWindow.all_time(),
            pricing=pricing,
            now=now,
        )
        assert mb_first.totals.total_cost == expected_one
        mb_first.totals.total_cost = Decimal(0)
        assert mb_first.durable_totals is not None
        mb_first.durable_totals.total_cost = Decimal(0)

        mb_second = await mem_budget.read_cost_for_budget(
            scope="app",
            key=None,
            window=BudgetWindow.all_time(),
            pricing=pricing,
            now=now,
        )
        assert mb_second.totals.total_cost == expected_one
        mb_second.totals.total_cost = Decimal(0)

        await mem_budget.append_event(_model_completed("mb-2", timestamp=now))
        mb_third = await mem_budget.read_cost_for_budget(
            scope="app",
            key=None,
            window=BudgetWindow.all_time(),
            pricing=pricing,
            now=now,
        )
        assert mb_third.totals.total_cost == expected_one * 2

    asyncio.run(run())
