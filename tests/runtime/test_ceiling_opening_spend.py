"""Spending ceilings set mid-window hold concurrent calls against prior and gap spend."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

import httpx
import pytest
from tests.runtime.test_ceiling_reservations import (
    INPUT,
    MODEL,
    OUTPUT,
    build,
    of,
    run,
)
from tests.runtime.test_live_budget_amount import Channel, Cloud

from cayu import AgentSpec, CayuApp, EventType, Message
from cayu.budgets import (
    BudgetLimit,
    BudgetReservation,
    BudgetWindow,
    InMemoryBudgetLedger,
)
from cayu.budgets._opening_spend import opening_spend_record
from cayu.budgets.base import _CEILING_NAMESPACE, _effective_budget_limits
from cayu.evals import ScriptedModelProvider
from cayu.execution_units import new_model_step_identity
from cayu.managed_settings import ManagedSettings
from cayu.providers import (
    GatewayProvider,
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
)
from cayu.providers.gateway import HttpxGatewayTransport
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._budget_preview import first_step_refusal
from cayu.sessions import InMemorySessionStore
from cayu.storage import (
    PostgresBudgetLedger,
    PostgresSessionStore,
    SQLiteBudgetLedger,
    SQLiteSessionStore,
)
from cayu.storage.migrations import SchemaMode

DAY_CEILING = "budget.ceiling.app-day"
MONTH_CEILING = "budget.ceiling.app-month"


def _answer_with_usage(
    input_tokens: int, output_tokens: int, text: str = "ok"
) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed(
            {
                "finish_reason": "stop",
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            }
        ),
    ]


def _cost_for_tokens(input_tokens: int, output_tokens: int) -> Decimal:
    return (INPUT * input_tokens + OUTPUT * output_tokens) / Decimal(1_000_000)


def _calendar_ceiling_limit(period: Literal["day", "month"] = "day", amount: str = "10") -> Any:
    limit = BudgetLimit.usd(
        Decimal(amount), scope="app", window=BudgetWindow.calendar(period=period)
    )
    (effective,) = _effective_budget_limits((limit,), identity_namespace=_CEILING_NAMESPACE)
    return effective


async def _poll(app: CayuApp) -> None:
    controller = app.managed_settings_controller
    assert controller is not None
    await controller.poll_once()


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def shared_stores(request, tmp_path) -> Callable[[], dict[str, Any]]:
    """Open one shared session store and budget ledger per worker."""

    if request.param == "memory":
        session_store = InMemorySessionStore()
        budget_ledger = InMemoryBudgetLedger()
        return lambda: {"session_store": session_store, "budget_ledger": budget_ledger}
    if request.param == "sqlite":
        path = tmp_path / "state.sqlite"
        return lambda: {
            "session_store": SQLiteSessionStore(path),
            "budget_ledger": SQLiteBudgetLedger(path),
        }
    dsn = request.getfixturevalue("postgres_test_dsn")
    return lambda: {
        "session_store": PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE),
        "budget_ledger": PostgresBudgetLedger(dsn, schema_mode=SchemaMode.CREATE),
    }


@pytest.fixture(params=["sqlite", "postgres"])
def durable_stores(request, tmp_path) -> Callable[[], dict[str, Any]]:
    """Open one shared durable database per worker."""

    if request.param == "sqlite":
        path = tmp_path / "durable.sqlite"
        return lambda: {
            "session_store": SQLiteSessionStore(path),
            "budget_ledger": SQLiteBudgetLedger(path),
        }
    dsn = request.getfixturevalue("postgres_test_dsn")
    return lambda: {
        "session_store": PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE),
        "budget_ledger": PostgresBudgetLedger(dsn, schema_mode=SchemaMode.CREATE),
    }


async def _close_apps(apps: list[Any], *, backend: str) -> None:
    for app in apps:
        await app.aclose()
        if backend != "memory":
            await app.budget_ledger.close()
            await app.session_store.close()


async def _open_ledger(
    backend: str,
    tmp_path: Any,
    request: pytest.FixtureRequest,
    *,
    clock: Callable[[], datetime] | None = None,
    ttl: int | None = 60,
) -> Any:
    if backend == "memory":
        return InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=ttl)
    if backend == "sqlite":
        return SQLiteBudgetLedger(
            tmp_path / "ledger.sqlite", clock=clock, reservation_ttl_seconds=ttl
        )
    dsn = request.getfixturevalue("postgres_test_dsn")
    return PostgresBudgetLedger(
        dsn, schema_mode=SchemaMode.CREATE, clock=clock, reservation_ttl_seconds=ttl
    )


async def _close_ledger(ledger: Any, backend: str) -> None:
    if backend != "memory":
        await ledger.close()


@pytest.mark.parametrize("ceiling_key", [DAY_CEILING, MONTH_CEILING])
def test_concurrent_calls_cannot_overshoot_mid_period_ceiling_by_prior_spend(
    shared_stores, ceiling_key, request
) -> None:
    """Spend recorded before a ceiling is set counts in the ledger across concurrent workers."""

    backend = request.node.callspec.params["shared_stores"]
    prior_usage = (0, 1_000_000)  # $0.50 on MODEL
    prior_cost = _cost_for_tokens(*prior_usage)
    # With cap=100_000, each concurrent call holds a little over $0.05.
    # Leaving $0.075 above prior spend leaves room for at most one call's worst case.
    ceiling_amount = float(prior_cost + Decimal("0.075"))

    async def main() -> None:
        apps: list[Any] = []
        try:
            seed_app = build(
                Cloud(values={}),
                lambda _req: _answer_with_usage(*prior_usage),
                cap=100_000,
                **shared_stores(),
            )
            apps.append(seed_app)
            seed_events = await run(seed_app, "prior-spend")
            assert seed_events[-1].type is EventType.SESSION_COMPLETED
            assert not of(seed_events, EventType.BUDGET_RESERVED)

            entered = asyncio.Event()
            release = asyncio.Event()
            concurrent_entered = 0

            class BarrierProvider(ScriptedModelProvider):
                async def stream(self, request):
                    nonlocal concurrent_entered
                    concurrent_entered += 1
                    entered.set()
                    await release.wait()
                    for ev in _answer_with_usage(0, 100_000):
                        yield ev

            cloud = Cloud(values={ceiling_key: ceiling_amount}, revision=2)
            workers = [
                build(
                    cloud,
                    cap=100_000,
                    provider=BarrierProvider(
                        response_factory=lambda _req: _answer_with_usage(0, 100_000),
                        name="openai",
                    ),
                    **shared_stores(),
                )
                for _ in range(3)
            ]
            apps.extend(workers)

            tasks = [
                asyncio.create_task(run(worker, f"concurrent-{i}"))
                for i, worker in enumerate(workers)
            ]
            await entered.wait()
            done, _ = await asyncio.wait(tasks, timeout=0.5)
            while len(done) < 2 and concurrent_entered < 2:
                done, _ = await asyncio.wait(tasks, timeout=0.05)
            release.set()
            results = await asyncio.gather(*tasks)

            completed = [ev for ev in results if ev[-1].type is EventType.SESSION_COMPLETED]
            interrupted = [ev for ev in results if ev[-1].type is EventType.SESSION_INTERRUPTED]
            assert concurrent_entered == 1, (
                f"Expected 1 concurrent call admitted, got {concurrent_entered}"
            )
            assert len(completed) == 1
            assert len(interrupted) == 2
            for ev in interrupted:
                assert of(ev, EventType.BUDGET_RESERVATION_FAILED)
        finally:
            await _close_apps(apps, backend=backend)

    asyncio.run(asyncio.wait_for(main(), 120))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_opening_spend_ledger_monotonic_boundaries_and_consistency(
    backend, tmp_path, request
) -> None:
    """Opening spend is monotonic (exact Decimal, no SQLite '9'>'10' bug), isolated per window,
    excluded from pending settlements and real session scans, and consistent with readbacks."""

    day1 = datetime(2026, 6, 15, 0, 0, tzinfo=UTC)
    day1_end = datetime(2026, 6, 15, 23, 59, 59, 999999, tzinfo=UTC)
    day2 = datetime(2026, 6, 16, 0, 0, tzinfo=UTC)
    now_box = [day1 + timedelta(hours=9)]

    async def main() -> None:
        ledger = await _open_ledger(backend, tmp_path, request, clock=lambda: now_box[0], ttl=30)
        try:
            limit = _calendar_ceiling_limit("day", "25")
            # Race concurrent writers with '9', '10', stale smaller '2', and high precision '10.123456789'.
            amounts = [
                Decimal("9"),
                Decimal("10"),
                Decimal("2"),
                Decimal("10.123456789"),
                Decimal("9.999999999"),
            ]
            results = await asyncio.gather(
                *(
                    ledger._record_opening_spend(limit=limit, window_start=day1, amount=a)
                    for a in amounts
                )
            )
            assert max(results) == Decimal("10.123456789")
            # A later stale smaller write must never lower the standing opening spend.
            after_stale = await ledger._record_opening_spend(
                limit=limit, window_start=day1, amount=Decimal("9")
            )
            assert after_stale == Decimal("10.123456789")

            # Verify total_reservations and list_reservations agree and pending settlements stay empty.
            total = await ledger.total_reservations(scope="app", key=None)
            assert len(total.limits) == 1
            assert total.limits[0].settled == Decimal("10.123456789")
            assert total.limits[0].counted == Decimal("10.123456789")

            page = await ledger.list_reservations(scope="app", key=None)
            assert len(page.entries) == 1
            entry = page.entries[0]
            assert entry.settlement_kind is None
            assert entry.expired is False
            assert entry.counted == Decimal("10.123456789")
            assert entry.record.created_at == day1
            assert entry.record.updated_at == day1
            assert await ledger.list_pending_settlements() == []
            assert await ledger._scan_reservation_records(session_id="real-session") == ()

            # Advance clock past TTL and reserve: reaping must not touch the reconciled opening row.
            now_box[0] = day1 + timedelta(hours=10)
            reserved_limit = limit.model_copy(
                update={"reservation": BudgetReservation(max_input_tokens=1, max_output_tokens=1)}
            )
            res = await ledger.reserve(
                limit=reserved_limit,
                session_id="real-session",
                agent_name="assistant",
                provider_name="openai",
                model=MODEL,
                model_attempt_identity=new_model_step_identity().new_attempt(),
                requested_amount=Decimal("2"),
            )
            assert res.accepted and res.record is not None
            assert res.actual == Decimal("12.123456789")

            # Reconcile one conservative settlement ($2) and one completed settlement ($1):
            # _completed_settled_amount must include opening + completed, excluding conservative.
            await ledger.reconcile(
                reservation_id=res.record.reservation_id,
                actual_amount=Decimal("2"),
                settlement_kind="conservative",
                occurred_at=now_box[0],
            )
            res2 = await ledger.reserve(
                limit=reserved_limit,
                session_id="real-session",
                agent_name="assistant",
                provider_name="openai",
                model=MODEL,
                model_attempt_identity=new_model_step_identity().new_attempt(),
                requested_amount=Decimal("3"),
            )
            assert res2.accepted and res2.record is not None
            await ledger.reconcile(
                reservation_id=res2.record.reservation_id,
                actual_amount=Decimal("1"),
                settlement_kind="completed",
                occurred_at=now_box[0],
            )
            completed_settled = await ledger._completed_settled_amount(
                limit=limit, since=day1, until=day2
            )
            assert completed_settled == Decimal("11.123456789")

            # Boundary isolation: counts at day1 start and day1 end, counts $0 at day2 start.
            for ts, expected_settled in (
                (day1, Decimal("13.123456789")),
                (day1_end, Decimal("13.123456789")),
                (day2, Decimal("0")),
            ):
                now_box[0] = ts
                # Re-check via _completed_settled_amount for the day window at ts.
                s, u = limit.window.bounds(ts)
                val = await ledger._completed_settled_amount(limit=limit, since=s, until=u)
                if ts == day2:
                    assert val == Decimal("0")
                else:
                    assert val == Decimal("11.123456789")
                t = await ledger.total_reservations(scope="app", key=None)
                assert t.limits[0].settled == expected_settled

            # Verify opening_spend_record rejects non-midnight window_start and non-positive amounts.
            with pytest.raises(ValueError):
                opening_spend_record(
                    limit, window_start=day1 + timedelta(seconds=1), amount=Decimal("1")
                )
            with pytest.raises(ValueError):
                opening_spend_record(limit, window_start=day1, amount=Decimal("0"))
        finally:
            await _close_ledger(ledger, backend)

    asyncio.run(asyncio.wait_for(main(), 60))


def test_sqlite_read_only_empty_schema_completed_settled_returns_zero(tmp_path) -> None:
    """Read-only SQLite ledger on an empty file returns 0 without raising."""

    path = tmp_path / "empty.sqlite"
    path.touch()

    async def main() -> None:
        ledger = SQLiteBudgetLedger(path, schema_mode=SchemaMode.VALIDATE, read_only=True)
        try:
            limit = _calendar_ceiling_limit("day", "10")
            day = datetime(2026, 6, 15, 0, 0, tzinfo=UTC)
            assert await ledger._completed_settled_amount(
                limit=limit, since=day, until=day + timedelta(days=1)
            ) == Decimal("0")
        finally:
            await ledger.close()

    asyncio.run(main())


def test_in_flight_unreserved_call_caught_when_it_finishes(shared_stores, request) -> None:
    """An unreserved call already in flight when the ceiling is set is folded into the monotonic
    opening entry once it completes, holding later concurrent calls."""

    backend = request.node.callspec.params["shared_stores"]

    async def main() -> None:
        apps: list[Any] = []
        try:
            inflight_started = asyncio.Event()
            inflight_release = asyncio.Event()

            class SlowUnreserved(ScriptedModelProvider):
                async def stream(self, request):
                    inflight_started.set()
                    await inflight_release.wait()
                    for ev in _answer_with_usage(0, 1_000_000):  # $0.50 unreserved
                        yield ev

            # 1. Start Call 1 with NO ceiling; block inside provider.
            app1 = build(
                Cloud(values={}),
                cap=100_000,
                provider=SlowUnreserved(
                    response_factory=lambda _req: _answer_with_usage(0, 1_000_000), name="openai"
                ),
                **shared_stores(),
            )
            apps.append(app1)
            inflight_task = asyncio.create_task(run(app1, "inflight"))
            await inflight_started.wait()

            # 2. Set ceiling ($0.58) while Call 1 is in flight, and run Call 2 ($0.005 actual).
            cloud = Cloud(values={MONTH_CEILING: 0.58}, revision=2)
            app2 = build(
                cloud,
                lambda _req: _answer_with_usage(0, 10_000),  # $0.005 reserved
                cap=100_000,
                **shared_stores(),
            )
            apps.append(app2)
            ev2 = await run(app2, "reserved-during-inflight")
            assert ev2[-1].type is EventType.SESSION_COMPLETED
            assert of(ev2, EventType.BUDGET_RESERVED)

            # 3. Release Call 1 so it finishes unreserved ($0.50).
            # Total spent is now $0.505, leaving $0.075 (room for 1 call of ~$0.05, not 2).
            inflight_release.set()
            ev1 = await inflight_task
            assert ev1[-1].type is EventType.SESSION_COMPLETED
            assert not of(ev1, EventType.BUDGET_RESERVED)

            # 4. Launch 2 concurrent calls on separate workers: only 1 may be admitted.
            entered, release = asyncio.Event(), asyncio.Event()
            admitted = 0

            class Barrier(ScriptedModelProvider):
                async def stream(self, request):
                    nonlocal admitted
                    admitted += 1
                    entered.set()
                    await release.wait()
                    for ev in _answer_with_usage(0, 10_000):
                        yield ev

            workers = [
                build(
                    cloud,
                    cap=100_000,
                    provider=Barrier(
                        response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
                    ),
                    **shared_stores(),
                )
                for _ in range(2)
            ]
            apps.extend(workers)
            tasks = [
                asyncio.create_task(run(w, f"after-inflight-{i}")) for i, w in enumerate(workers)
            ]
            await entered.wait()
            done, _ = await asyncio.wait(tasks, timeout=0.5)
            while len(done) < 1 and admitted < 2:
                done, _ = await asyncio.wait(tasks, timeout=0.05)
            release.set()
            results = await asyncio.gather(*tasks)

            assert admitted == 1
            assert sum(r[-1].type is EventType.SESSION_COMPLETED for r in results) == 1
            assert sum(r[-1].type is EventType.SESSION_INTERRUPTED for r in results) == 1
        finally:
            await _close_apps(apps, backend=backend)

    asyncio.run(asyncio.wait_for(main(), 120))


@pytest.mark.parametrize("re_enable_amount", [0.60, 0.62])
def test_clear_and_re_enable_ceiling_captures_gap_spend_without_double_counting(
    shared_stores, re_enable_amount, request
) -> None:
    """Spend recorded while a ceiling is cleared is added to opening spend on re-enable (whether
    same or changed amount) without double-counting previously reserved spend."""

    backend = request.node.callspec.params["shared_stores"]

    async def main() -> None:
        apps: list[Any] = []
        try:
            # 1. Ceiling active: Call 1 runs reserved ($0.025 actual).
            cloud = Cloud(values={DAY_CEILING: 0.60}, revision=1)
            app = build(
                cloud,
                lambda _req: _answer_with_usage(0, 50_000),  # $0.025
                cap=100_000,
                **shared_stores(),
            )
            apps.append(app)
            ev1 = await run(app, "before-clear")
            assert ev1[-1].type is EventType.SESSION_COMPLETED
            assert of(ev1, EventType.BUDGET_RESERVED)

            # 2. Clear ceiling: Call 2 runs unreserved ($0.50 actual).
            cloud.values = {}
            cloud.revision += 1
            await _poll(app)
            app_gap = build(
                cloud,
                lambda _req: _answer_with_usage(0, 1_000_000),  # $0.50 unreserved
                cap=100_000,
                **shared_stores(),
            )
            apps.append(app_gap)
            ev2 = await run(app_gap, "during-clear")
            assert ev2[-1].type is EventType.SESSION_COMPLETED
            assert not of(ev2, EventType.BUDGET_RESERVED)

            # 3. Re-enable ceiling: spent is $0.525, leaving $0.075 (or $0.095) -> room for 1 call (~$0.05), not 2.
            cloud.values = {DAY_CEILING: re_enable_amount}
            cloud.revision += 1
            await _poll(app)

            entered, release = asyncio.Event(), asyncio.Event()
            admitted = 0

            class Barrier(ScriptedModelProvider):
                async def stream(self, request):
                    nonlocal admitted
                    admitted += 1
                    entered.set()
                    await release.wait()
                    for ev in _answer_with_usage(0, 10_000):  # $0.005
                        yield ev

            workers = [
                build(
                    cloud,
                    cap=100_000,
                    provider=Barrier(
                        response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
                    ),
                    **shared_stores(),
                )
                for _ in range(2)
            ]
            apps.extend(workers)
            tasks = [asyncio.create_task(run(w, f"re-enabled-{i}")) for i, w in enumerate(workers)]
            await entered.wait()
            done, _ = await asyncio.wait(tasks, timeout=0.5)
            while len(done) < 1 and admitted < 2:
                done, _ = await asyncio.wait(tasks, timeout=0.05)
            release.set()
            results = await asyncio.gather(*tasks)

            assert admitted == 1
            assert sum(r[-1].type is EventType.SESSION_COMPLETED for r in results) == 1
            assert sum(r[-1].type is EventType.SESSION_INTERRUPTED for r in results) == 1

            # Verify no double-counting: total settled = $0.025 (Call 1) + $0.50 (opening) + $0.005 (winner) = $0.530.
            total = await workers[0].budget_ledger.total_reservations(scope="app", key=None)
            assert total.limits[0].settled == Decimal("0.530")
        finally:
            await _close_apps(apps, backend=backend)

    asyncio.run(asyncio.wait_for(main(), 120))


def test_conservative_settlement_does_not_mask_unreserved_gap_spend() -> None:
    """A conservative settlement (held in ledger, $0 in session_store) must not mask smaller
    later unreserved spend from the cheap signal."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()
        # 1. Conservative settlement holds >$0.06 in ledger while session_store sees $0.
        cloud = Cloud(values={DAY_CEILING: 1.0}, revision=1)

        def lost(_req):
            raise ModelProviderError("connection lost", provider="openai")

        app_lost = build(cloud, lost, cap=128_000, session_store=store, budget_ledger=ledger)
        await run(app_lost, "lost-call")
        total_after_lost = await ledger.total_reservations(scope="app", key=None)
        conservative_amount = total_after_lost.limits[0].settled
        assert conservative_amount > Decimal("0.06")

        # 2. Clear ceiling and spend $0.04 unreserved on another worker (< conservative_amount!).
        app_unreserved = build(
            Cloud(values={}, revision=2),
            lambda _req: _answer_with_usage(0, 80_000),  # $0.04 < conservative_amount
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        ev_gap = await run(app_unreserved, "gap-call")
        assert ev_gap[-1].type is EventType.SESSION_COMPLETED

        # 3. Worker keeping revision=1 (already synced at $0) with ceiling leaving $0.075 above
        #    (conservative + $0.04): fits 1 call (~$0.05), NOT 2 (~$0.10). If conservative masked
        #    the $0.04 gap, remaining $0.115 would erroneously admit both calls.
        tight_ceiling = float(conservative_amount + Decimal("0.04") + Decimal("0.075"))
        cloud_tight = Cloud(values={DAY_CEILING: tight_ceiling}, revision=3)
        entered, release = asyncio.Event(), asyncio.Event()
        admitted = 0

        class Barrier(ScriptedModelProvider):
            async def stream(self, request):
                nonlocal admitted
                admitted += 1
                entered.set()
                await release.wait()
                for ev in _answer_with_usage(0, 10_000):
                    yield ev

        w1 = build(
            cloud_tight,
            cap=100_000,
            provider=Barrier(
                response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
            ),
            session_store=store,
            budget_ledger=ledger,
        )
        limit_id = w1._managed_ceilings[0].budget_limit_id
        window_start = w1._managed_ceilings[0].window.bounds(w1._run_limit_controller._clock())[0]
        assert window_start is not None
        # Simulate worker already synced at revision=3 so only the settled-total check detects $0.04.
        w1._run_limit_controller._ceiling_opening_synced[limit_id] = (window_start, 3)
        w2 = build(
            cloud_tight,
            cap=100_000,
            provider=Barrier(
                response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
            ),
            session_store=store,
            budget_ledger=ledger,
        )
        w2._run_limit_controller._ceiling_opening_synced[limit_id] = (window_start, 3)
        tasks = [asyncio.create_task(run(w1, "c1")), asyncio.create_task(run(w2, "c2"))]
        await entered.wait()
        done, _ = await asyncio.wait(tasks, timeout=0.3)
        while len(done) < 1 and admitted < 2:
            done, _ = await asyncio.wait(tasks, timeout=0.05)
        release.set()
        results = await asyncio.gather(*tasks)

        assert admitted == 1
        assert sum(r[-1].type is EventType.SESSION_COMPLETED for r in results) == 1
        assert sum(r[-1].type is EventType.SESSION_INTERRUPTED for r in results) == 1

    asyncio.run(asyncio.wait_for(main(), 30))


def test_settlement_during_admission_cannot_hide_unreserved_spend(monkeypatch) -> None:
    """A later settlement must not make earlier unreserved spend look covered."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()
        entered, release = asyncio.Event(), asyncio.Event()
        dispatched = 0

        class Barrier(ScriptedModelProvider):
            async def stream(self, request):
                nonlocal dispatched
                dispatched += 1
                entered.set()
                await release.wait()
                for event in _answer_with_usage(0, 100_000):
                    yield event

        # One reserved call is in flight while another worker spends without a ceiling.
        app = build(
            Cloud(values={DAY_CEILING: 0.12}, revision=1),
            cap=100_000,
            provider=Barrier(events=[], name="openai"),
            session_store=store,
            budget_ledger=ledger,
        )
        first = asyncio.create_task(run(app, "reserved"))
        try:
            await entered.wait()
            gap = build(
                Cloud(values={}, revision=2),
                lambda _: _answer_with_usage(0, 80_000),
                cap=100_000,
                session_store=store,
                budget_ledger=ledger,
            )
            assert (await run(gap, "unreserved"))[-1].type is EventType.SESSION_COMPLETED
            read = InMemoryBudgetLedger._completed_settled_amount

            async def finish_before_read(self, **kwargs):
                if not release.is_set():
                    release.set()
                    await first
                return await read(self, **kwargs)

            monkeypatch.setattr(
                InMemoryBudgetLedger, "_completed_settled_amount", finish_before_read
            )
            events = await run(app, "next")
        finally:
            release.set()
            await first

        # The first call spent 0.05 and the gap spent 0.04. Another 0.05 cannot fit.
        assert dispatched == 1
        assert events[-1].type is EventType.SESSION_INTERRUPTED

    asyncio.run(asyncio.wait_for(main(), 30))


def test_no_double_counting_when_completion_races_with_reconcile() -> None:
    """Between MODEL_COMPLETED and ledger.reconcile, another worker's opening sync must NOT
    fold the reserved call into the opening entry."""

    async def main() -> None:
        store = InMemorySessionStore()
        reconcile_entered = asyncio.Event()
        reconcile_release = asyncio.Event()
        real_reconcile = InMemoryBudgetLedger.reconcile
        paused_once = False

        class PausingLedger(InMemoryBudgetLedger):
            _reads_managed_amounts = True
            _records_opening_spend = True

            async def reconcile(self, **kwargs):
                nonlocal paused_once
                if not paused_once:
                    paused_once = True
                    reconcile_entered.set()
                    await reconcile_release.wait()
                return await real_reconcile(self, **kwargs)

        ledger = PausingLedger()
        # First create $0.10 unreserved prior spend so there is an opening entry too.
        seed = build(
            Cloud(values={}),
            lambda _req: _answer_with_usage(0, 200_000),  # $0.10
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        await run(seed, "prior")

        cloud = Cloud(values={DAY_CEILING: 5.0}, revision=2)
        app1 = build(
            cloud,
            lambda _req: _answer_with_usage(0, 100_000),  # $0.05
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        app2 = build(
            cloud,
            lambda _req: _answer_with_usage(0, 60_000),  # $0.03
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        task1 = asyncio.create_task(run(app1, "raced-1"))
        await reconcile_entered.wait()

        # app1 has written MODEL_COMPLETED ($0.05) but has NOT reconciled yet.
        # app2 now syncs opening spend and runs ($0.03).
        ev2 = await run(app2, "raced-2")
        assert ev2[-1].type is EventType.SESSION_COMPLETED

        reconcile_release.set()
        ev1 = await task1
        assert ev1[-1].type is EventType.SESSION_COMPLETED

        # Exact total settled must be $0.10 (opening) + $0.05 (app1) + $0.03 (app2) = $0.18.
        total = await ledger.total_reservations(scope="app", key=None)
        assert total.limits[0].settled == Decimal("0.18")

    asyncio.run(asyncio.wait_for(main(), 30))


def test_raise_lower_and_dual_day_month_ceilings() -> None:
    """Raising/lowering preserves the opening entry; enabling app-day mid-day while app-month
    was already active records today's spend only on app-day without double-counting app-month."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()

        # 1. Start with app-month active; spend $0.10 reserved under app-month (unreserved under app-day).
        cloud = Cloud(values={MONTH_CEILING: 5.0}, revision=1)
        app = build(
            cloud,
            lambda _req: _answer_with_usage(0, 200_000),  # $0.10
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        ev1 = await run(app, "month-only")
        assert ev1[-1].type is EventType.SESSION_COMPLETED

        # 2. Enable app-day at $0.25 (total after ev2 is $0.20 < $0.25) alongside app-month.
        cloud.values = {MONTH_CEILING: 5.0, DAY_CEILING: 0.25}
        cloud.revision += 1
        await _poll(app)

        ev2 = await run(app, "both-active")
        assert ev2[-1].type is EventType.SESSION_COMPLETED

        total = await ledger.total_reservations(scope="app", key=None)
        by_window = {lim.window.period: lim.settled for lim in total.limits}
        # Both day (opening $0.10 + ev2 $0.10) and month (ev1 $0.10 + ev2 $0.10) equal $0.20 exactly.
        assert by_window["day"] == Decimal("0.20")
        assert by_window["month"] == Decimal("0.20")

        # Only app-day has an opening row; app-month never wrote one.
        page = await ledger.list_reservations(scope="app", key=None)
        opening_rows = [e for e in page.entries if e.record.reservation_id.startswith("bopen_")]
        assert len(opening_rows) == 1
        assert opening_rows[0].record.window.period == "day"
        assert opening_rows[0].counted == Decimal("0.10")

        # 3. Raise app-day to $0.35 -> another call ($0.10, total $0.30 < $0.35) fits, same opening row preserved.
        cloud.values = {MONTH_CEILING: 5.0, DAY_CEILING: 0.35}
        cloud.revision += 1
        await _poll(app)
        ev3 = await run(app, "raised-day")
        assert ev3[-1].type is EventType.SESSION_COMPLETED

        # 4. Lower app-day to $0.32 (spent is $0.30, next call needs ~$0.05) -> refused.
        cloud.values = {MONTH_CEILING: 5.0, DAY_CEILING: 0.32}
        cloud.revision += 1
        await _poll(app)
        ev4 = await run(app, "lowered-day")
        assert ev4[-1].type is EventType.SESSION_INTERRUPTED
        assert of(ev4, EventType.BUDGET_RESERVATION_FAILED)

    asyncio.run(asyncio.wait_for(main(), 30))


@pytest.mark.parametrize("crash_point", ["before_opening", "after_opening_before_reserve"])
def test_crash_between_opening_and_reserve_recovers_cleanly(
    durable_stores, crash_point, request
) -> None:
    """Process crash before opening write or between opening write and reserve leaves consistent
    durable state and enforces the ceiling on retry."""

    backend = request.node.callspec.params["durable_stores"]

    async def main() -> None:
        apps: list[Any] = []
        try:
            # 1. Record $0.50 unreserved prior spend.
            seed = build(
                Cloud(values={}),
                lambda _req: _answer_with_usage(0, 1_000_000),  # $0.50
                cap=100_000,
                **durable_stores(),
            )
            apps.append(seed)
            assert (await run(seed, "prior"))[-1].type is EventType.SESSION_COMPLETED

            # 2. Crash a worker at the chosen boundary when ceiling is $0.575.
            cloud = Cloud(values={DAY_CEILING: 0.575}, revision=2)
            crashing_stores = durable_stores()
            ledger = crashing_stores["budget_ledger"]
            orig_opening = ledger._record_opening_spend
            orig_reserve = ledger.reserve
            crashed = False

            if crash_point == "before_opening":

                async def fail_before(**kwargs):
                    nonlocal crashed
                    if not crashed:
                        crashed = True
                        raise RuntimeError("simulated crash before opening write")
                    return await orig_opening(**kwargs)

                ledger._record_opening_spend = fail_before
            else:

                async def fail_after(**kwargs):
                    nonlocal crashed
                    if not crashed:
                        crashed = True
                        raise RuntimeError("simulated crash after opening write before reserve")
                    return await orig_reserve(**kwargs)

                ledger.reserve = fail_after

            # Keep _keeps_opening_spend True despite instance wrapper for this crash injection.
            ledger._keeps_opening_spend = lambda: True

            crash_app = build(
                cloud,
                lambda _req: _answer_with_usage(0, 10_000),
                cap=100_000,
                **crashing_stores,
            )
            apps.append(crash_app)
            crash_events = await run(crash_app, "crashed-worker")
            assert crashed is True
            assert crash_events[-1].type is EventType.SESSION_FAILED

            # Verify durable ledger state immediately after crash.
            check_stores = durable_stores()
            check_ledger = check_stores["budget_ledger"]
            try:
                page = await check_ledger.list_reservations(scope="app", key=None)
                if crash_point == "before_opening":
                    assert page.entries == ()
                else:
                    assert len(page.entries) == 1
                    assert page.entries[0].counted == Decimal("0.50")
            finally:
                await check_ledger.close()
                await check_stores["session_store"].close()

            # 3. Fresh workers retry concurrently: only 1 of 2 fits under $0.575, single opening row.
            entered, release = asyncio.Event(), asyncio.Event()
            admitted = 0

            class Barrier(ScriptedModelProvider):
                async def stream(self, request):
                    nonlocal admitted
                    admitted += 1
                    entered.set()
                    await release.wait()
                    for ev in _answer_with_usage(0, 10_000):
                        yield ev

            workers = [
                build(
                    cloud,
                    cap=100_000,
                    provider=Barrier(
                        response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
                    ),
                    **durable_stores(),
                )
                for _ in range(2)
            ]
            apps.extend(workers)
            tasks = [asyncio.create_task(run(w, f"recovery-{i}")) for i, w in enumerate(workers)]
            await entered.wait()
            done, _ = await asyncio.wait(tasks, timeout=0.5)
            while len(done) < 1 and admitted < 2:
                done, _ = await asyncio.wait(tasks, timeout=0.05)
            release.set()
            results = await asyncio.gather(*tasks)

            assert admitted == 1
            assert sum(r[-1].type is EventType.SESSION_COMPLETED for r in results) == 1
            assert sum(r[-1].type is EventType.SESSION_INTERRUPTED for r in results) == 1
            page = await workers[0].budget_ledger.list_reservations(scope="app", key=None)
            opening_rows = [e for e in page.entries if e.record.reservation_id.startswith("bopen_")]
            assert len(opening_rows) == 1
            assert opening_rows[0].counted == Decimal("0.50")
        finally:
            await _close_apps(apps, backend=backend)

    asyncio.run(asyncio.wait_for(main(), 120))


def test_custom_ledger_fallback_never_calls_opening_spend() -> None:
    """A custom BudgetLedger overriding reserve keeps the pre-call check and never calls
    _record_opening_spend."""

    class CustomLedger(InMemoryBudgetLedger):
        async def reserve(self, **kwargs):
            return await super().reserve(**kwargs)

        async def _record_opening_spend(self, **kwargs):
            raise AssertionError("custom ledger must not be asked to record opening spend")

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = CustomLedger()
        assert ledger._keeps_opening_spend() is False

        seed = build(
            Cloud(values={}),
            lambda _req: _answer_with_usage(0, 1_000_000),  # $0.50
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        await run(seed, "prior")

        # Refused by pre-call check when $0.50 + ~$0.05 > $0.52.
        tight = build(
            Cloud(values={DAY_CEILING: 0.52}, revision=2),
            lambda _req: _answer_with_usage(0, 10_000),
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        ev_refused = await run(tight, "refused")
        assert ev_refused[-1].type is EventType.SESSION_INTERRUPTED

        # Admitted cleanly when $0.50 + ~$0.05 <= $0.60, with no opening entry written.
        roomy = build(
            Cloud(values={DAY_CEILING: 0.60}, revision=3),
            lambda _req: _answer_with_usage(0, 10_000),
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        ev_ok = await run(roomy, "ok")
        assert ev_ok[-1].type is EventType.SESSION_COMPLETED
        page = await ledger.list_reservations(scope="app", key=None)
        assert not [e for e in page.entries if e.record.reservation_id.startswith("bopen_")]

    asyncio.run(main())


def test_budget_preview_stays_read_only_and_reads_opening_entry() -> None:
    """_budget_preview.first_step_refusal writes nothing to the ledger while refusing when prior
    spend leaves no room, and observes the opening entry once written."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()
        seed = build(
            Cloud(values={}),
            lambda _req: _answer_with_usage(0, 1_000_000),  # $0.50
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        await run(seed, "prior")

        provider = ScriptedModelProvider(
            response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
        )
        cloud = Cloud(values={DAY_CEILING: 0.52}, revision=2)
        app = build(
            cloud,
            cap=100_000,
            provider=provider,
            session_store=store,
            budget_ledger=ledger,
        )
        req = ModelRequest(
            model=MODEL,
            messages=[Message.text("user", "Hi")],
            options={"openai": {"max_output_tokens": 100_000}},
        )
        why = await first_step_refusal(
            app._run_limit_controller,
            policy=app.budget_policy,
            cap=None,
            session_id="preview-1",
            agent_name="assistant",
            causal_budget_id="preview-1",
            provider=provider,
            provider_name="openai",
            request=req,
        )
        assert why is not None
        # Strictly read-only: ledger still has zero rows.
        assert await ledger.list_reservations(scope="app", key=None)
        assert (await ledger.list_reservations(scope="app", key=None)).entries == ()

        # Raising ceiling to $0.60 and previewing still writes zero rows.
        cloud.values = {DAY_CEILING: 0.60}
        cloud.revision += 1
        await _poll(app)
        assert (
            await first_step_refusal(
                app._run_limit_controller,
                policy=app.budget_policy,
                cap=None,
                session_id="preview-2",
                agent_name="assistant",
                causal_budget_id="preview-2",
                provider=provider,
                provider_name="openai",
                request=req,
            )
            is None
        )
        assert (await ledger.list_reservations(scope="app", key=None)).entries == ()

        # After a real call writes the opening entry, a fresh worker's preview sees it via held_against.
        assert (await run(app, "real-call"))[-1].type is EventType.SESSION_COMPLETED
        page = await ledger.list_reservations(scope="app", key=None)
        assert any(e.record.reservation_id.startswith("bopen_") for e in page.entries)

    asyncio.run(main())


def test_gateway_priced_prior_spend_recorded_in_opening_entry() -> None:
    """Prior spend on a Gateway model priced via PolicyPrices is folded into the opening entry
    without clobbering _ceiling_spend."""

    gw_model = "example/gateway-model"

    def catalog_response() -> httpx.Response:
        row = {
            "id": gw_model,
            "object": "model",
            "cayu": {
                "schema_version": 1,
                "protocol": "chat_completions",
                "price_id": "price-v1",
                "currency": "USD",
                "context_window": 32_000,
                "max_output_tokens": 4_000,
                "components": [
                    {
                        "schema_version": 1,
                        "dimension": "input_tokens",
                        "nano_usd": 1000,
                        "per_units": 1,
                    },
                    {
                        "schema_version": 1,
                        "dimension": "output_tokens",
                        "nano_usd": 2000,
                        "per_units": 1,
                    },
                ],
            },
        }
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=httpx.ByteStream(json.dumps({"data": [row]}).encode()),
        )

    def completion_response(output_tokens: int) -> httpx.Response:
        chunks = [
            {
                "id": "gen-1",
                "model": gw_model,
                "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
            },
            {
                "id": "gen-1",
                "model": gw_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": output_tokens,
                    "total_tokens": output_tokens,
                },
            },
        ]
        body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(body.encode()),
        )

    def make_gateway(output_tokens: int) -> GatewayProvider:
        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/models"):
                return catalog_response()
            return completion_response(output_tokens)

        transport = HttpxGatewayTransport()
        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return GatewayProvider(
            base_url="https://gateway.example/v1", api_key="example-key", transport=transport
        )

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()

        # 1. Spend 100_000 output tokens at $2/1M = $0.20 via Gateway with no ceiling set.
        gw_seed = make_gateway(100_000)
        app_seed = CayuApp(
            enable_logging=False,
            session_store=store,
            budget_ledger=ledger,
            managed_settings=ManagedSettings(Channel(Cloud(values={}))),
        )
        app_seed.register_provider(gw_seed, default=True)
        app_seed.register_agent(
            AgentSpec(
                name="assistant",
                model=gw_model,
                provider_options={"cayu_gateway": {"max_output_tokens": 1_000}},
            )
        )
        ev1 = await run(app_seed, "gw-prior")
        assert ev1[-1].type is EventType.SESSION_COMPLETED

        # 2. Set ceiling to $0.25 and run on OpenAI (cross-provider!) — Gateway prior spend ($0.20)
        #    must be priced via PolicyPrices and recorded in the opening entry!
        cloud = Cloud(values={DAY_CEILING: 0.25}, revision=2)
        app_after = build(
            cloud,
            lambda _req: _answer_with_usage(0, 10_000),  # $0.005
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )
        app_after.register_provider(make_gateway(1_000))
        ev2 = await run(app_after, "after-gw")
        assert ev2[-1].type is EventType.SESSION_COMPLETED

        page = await ledger.list_reservations(scope="app", key=None)
        opening_rows = [e for e in page.entries if e.record.reservation_id.startswith("bopen_")]
        assert len(opening_rows) == 1
        assert opening_rows[0].counted == Decimal("0.20")
        # _ceiling_spend must retain the full observed total ($0.20 Gateway + $0.005 OpenAI),
        # never overwritten with the unreserved-only subtotal ($0.20).
        limit_id = app_after._managed_ceilings[0].budget_limit_id
        assert app_after._run_limit_controller._ceiling_spend[limit_id][1] == Decimal("0.205")

    asyncio.run(asyncio.wait_for(main(), 30))


def test_retry_path_syncs_opening_spend_without_evaluate_policy_budgets() -> None:
    """When a ceiling is enabled between attempt 1 (transient 503) and retry attempt 2,
    reserve_for_model_step syncs opening spend even though evaluate_policy_budgets does not re-run."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()

        # 1. Prior unreserved spend: $0.50.
        seed = build(
            Cloud(values={}),
            lambda _req: _answer_with_usage(0, 1_000_000),  # $0.50
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        await run(seed, "prior")

        # 2. Start a run with no ceiling; attempt 1 fails with retryable 503 after turning on ceiling $0.52.
        cloud = Cloud(values={}, revision=1)
        attempts = 0

        class ToggleOnFirstAttempt(ScriptedModelProvider):
            async def stream(self, request):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    cloud.values = {DAY_CEILING: 0.52}
                    cloud.revision += 1
                    await _poll(app)
                    raise ModelProviderError(
                        "busy", provider="openai", status_code=503, retryable=True
                    )
                for ev in _answer_with_usage(0, 10_000):
                    yield ev

        app = build(
            cloud,
            cap=100_000,
            provider=ToggleOnFirstAttempt(
                response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
            ),
            session_store=store,
            budget_ledger=ledger,
        )
        events = await run(
            app, "retry-target", retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0)
        )
        # Attempt 2 needs ~$0.05 on top of $0.50 opening spend > $0.52 -> refused!
        assert attempts == 1
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert of(events, EventType.BUDGET_RESERVATION_FAILED)
        page = await ledger.list_reservations(scope="app", key=None)
        opening_rows = [e for e in page.entries if e.record.reservation_id.startswith("bopen_")]
        assert len(opening_rows) == 1
        assert opening_rows[0].counted == Decimal("0.50")

    asyncio.run(asyncio.wait_for(main(), 30))


def test_steady_state_calls_do_zero_extra_unreserved_event_scans(monkeypatch) -> None:
    """Once opening spend is synced with no further unreserved spend, subsequent calls must not
    scan cayu_events with without_reservation_for."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()
        unreserved_scans = 0
        orig_read = store.read_cost_accounting

        async def counting_read(*args, **kwargs):
            nonlocal unreserved_scans
            if kwargs.get("without_reservation_for") is not None:
                unreserved_scans += 1
            return await orig_read(*args, **kwargs)

        monkeypatch.setattr(store, "read_cost_accounting", counting_read)

        # 1. Prior unreserved spend ($0.10), then enable ceiling ($5.0).
        seed = build(
            Cloud(values={}),
            lambda _req: _answer_with_usage(0, 200_000),
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )
        await run(seed, "prior")
        assert unreserved_scans == 0

        cloud = Cloud(values={DAY_CEILING: 5.0}, revision=2)
        app = build(
            cloud,
            lambda _req: _answer_with_usage(0, 10_000),
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )

        # Call 1 syncs the opening entry (1 unreserved scan).
        assert (await run(app, "call-1"))[-1].type is EventType.SESSION_COMPLETED
        assert unreserved_scans == 1

        # Calls 2..5 are steady-state reserved calls -> ZERO additional unreserved scans!
        for i in range(2, 6):
            assert (await run(app, f"call-{i}"))[-1].type is EventType.SESSION_COMPLETED
        assert unreserved_scans == 1

    asyncio.run(asyncio.wait_for(main(), 30))


@pytest.mark.parametrize(
    "error",
    [
        NotImplementedError("without_reservation_for not implemented"),
        TypeError(
            "read_cost_accounting() got an unexpected keyword argument 'without_reservation_for'"
        ),
    ],
)
def test_custom_session_store_without_reservation_filter_falls_back_cleanly(
    error, monkeypatch
) -> None:
    """If a custom session store does not implement without_reservation_for, opening sync falls
    back cleanly, remembers the unsupported store on later calls, and writes no bogus zero row."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()
        orig_read = store.read_cost_accounting
        filter_calls = 0

        async def legacy_read(*args, **kwargs):
            nonlocal filter_calls
            if kwargs.get("without_reservation_for") is not None:
                filter_calls += 1
                raise error
            return await orig_read(*args, **kwargs)

        monkeypatch.setattr(store, "read_cost_accounting", legacy_read)
        seed = build(
            Cloud(values={}),
            lambda _req: _answer_with_usage(0, 200_000),  # $0.10
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )
        await run(seed, "prior")

        app = build(
            Cloud(values={DAY_CEILING: 5.0}, revision=2),
            lambda _req: _answer_with_usage(0, 10_000),
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )
        assert (await run(app, "after-1"))[-1].type is EventType.SESSION_COMPLETED
        assert filter_calls == 1
        # Second call remembers that the custom store lacks the filter and does not repeat it.
        assert (await run(app, "after-2"))[-1].type is EventType.SESSION_COMPLETED
        assert filter_calls == 1
        page = await ledger.list_reservations(scope="app", key=None)
        assert not [e for e in page.entries if e.record.reservation_id.startswith("bopen_")]

    asyncio.run(asyncio.wait_for(main(), 30))


def test_internal_type_error_inside_cost_filter_is_not_swallowed(monkeypatch) -> None:
    """A TypeError other than missing without_reservation_for kwarg must propagate."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()
        orig_read = store.read_cost_accounting

        async def bad_read(*args, **kwargs):
            if kwargs.get("without_reservation_for") is not None:
                raise TypeError("without_reservation_for must be a budget limit id.")
            return await orig_read(*args, **kwargs)

        monkeypatch.setattr(store, "read_cost_accounting", bad_read)
        seed = build(
            Cloud(values={}),
            lambda _req: _answer_with_usage(0, 200_000),
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )
        await run(seed, "prior")

        app = build(
            Cloud(values={DAY_CEILING: 5.0}, revision=2),
            lambda _req: _answer_with_usage(0, 10_000),
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )
        events = await run(app, "after")
        assert events[-1].type is EventType.SESSION_FAILED

    asyncio.run(asyncio.wait_for(main(), 30))


def test_retry_at_same_revision_does_not_short_circuit_on_stale_ceiling_spend() -> None:
    """When attempt 1 sees $0 at (since, rev) and fails with 503 while an in-flight unreserved
    call finishes with $0.50, attempt 2 (same rev, skips evaluate_policy_budgets) must not
    short-circuit on stale $0 and must record the $0.50 opening spend before reserving."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()

        inflight_started = asyncio.Event()
        inflight_release = asyncio.Event()

        class InFlightUnreserved(ScriptedModelProvider):
            async def stream(self, request):
                inflight_started.set()
                await inflight_release.wait()
                for ev in _answer_with_usage(0, 1_000_000):  # $0.50 unreserved
                    yield ev

        # 1. Start an unreserved call that is still in flight when ceiling rev=2 is enabled.
        app_unreserved = build(
            Cloud(values={}, revision=1),
            cap=100_000,
            provider=InFlightUnreserved(
                response_factory=lambda _req: _answer_with_usage(0, 1_000_000), name="openai"
            ),
            session_store=store,
            budget_ledger=ledger,
        )
        inflight_task = asyncio.create_task(run(app_unreserved, "inflight-unreserved"))
        await inflight_started.wait()

        # 2. Ceiling is $0.52 at revision=2. Attempt 1 sees $0 in evaluate_policy_budgets,
        #    caches (since, 2, $0), then fails with retryable 503 right after the unreserved
        #    call finishes ($0.50).
        attempts = 0

        class FailAfterUnreservedCompletes(ScriptedModelProvider):
            async def stream(self, request):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    inflight_release.set()
                    ev_u = await inflight_task
                    assert ev_u[-1].type is EventType.SESSION_COMPLETED
                    raise ModelProviderError(
                        "busy", provider="openai", status_code=503, retryable=True
                    )
                for ev in _answer_with_usage(0, 10_000):
                    yield ev

        app = build(
            Cloud(values={DAY_CEILING: 0.52}, revision=2),
            cap=100_000,
            provider=FailAfterUnreservedCompletes(
                response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
            ),
            session_store=store,
            budget_ledger=ledger,
        )
        events = await run(
            app, "retried-same-rev", retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0)
        )
        # Attempt 2 needs ~$0.05 on top of $0.50 opening spend > $0.52 -> refused!
        assert attempts == 1
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert of(events, EventType.BUDGET_RESERVATION_FAILED)
        page = await ledger.list_reservations(scope="app", key=None)
        opening_rows = [e for e in page.entries if e.record.reservation_id.startswith("bopen_")]
        assert len(opening_rows) == 1
        assert opening_rows[0].counted == Decimal("0.50")

    asyncio.run(asyncio.wait_for(main(), 30))


def test_concurrent_sessions_on_same_app_cannot_clobber_higher_ceiling_spend(
    monkeypatch,
) -> None:
    """Two concurrent sessions on the same CayuApp racing inside evaluate_policy_budgets must
    not let an older $0 read overwrite a newer $0.50 read in _ceiling_spend and cause both
    sessions to skip opening-spend sync and overshoot together."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()

        session_a_read_done = asyncio.Event()
        release_session_a = asyncio.Event()
        session_b_read_done = asyncio.Event()
        orig_read = store.read_cost_accounting
        plain_reads = 0

        async def interleaved_read(*args, **kwargs):
            nonlocal plain_reads
            snapshot = await orig_read(*args, **kwargs)
            if kwargs.get("without_reservation_for") is None:
                plain_reads += 1
                if plain_reads == 1:
                    # Session A read $0 before unreserved $0.50 finishes; hold it before _priced_cost returns.
                    session_a_read_done.set()
                    await release_session_a.wait()
                elif plain_reads == 2:
                    # Session B read $0.50 after unreserved finished.
                    session_b_read_done.set()
            return snapshot

        monkeypatch.setattr(store, "read_cost_accounting", interleaved_read)

        entered = asyncio.Event()
        release_provider = asyncio.Event()
        admitted = 0

        class Barrier(ScriptedModelProvider):
            async def stream(self, request):
                nonlocal admitted
                admitted += 1
                entered.set()
                await release_provider.wait()
                for ev in _answer_with_usage(0, 10_000):
                    yield ev

        # Ceiling $0.575 leaves $0.075 above $0.50 -> room for at most 1 call (~$0.05), NOT 2.
        app = build(
            Cloud(values={DAY_CEILING: 0.575}, revision=1),
            cap=100_000,
            provider=Barrier(
                response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
            ),
            session_store=store,
            budget_ledger=ledger,
        )

        # Start Session A: it reads $0 and pauses before updating _ceiling_spend.
        task_a = asyncio.create_task(run(app, "session-a"))
        await session_a_read_done.wait()

        # Unreserved $0.50 spend finishes on another worker.
        seed = build(
            Cloud(values={}, revision=1),
            lambda _req: _answer_with_usage(0, 1_000_000),  # $0.50
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        assert (await run(seed, "unreserved-gap"))[-1].type is EventType.SESSION_COMPLETED

        # Start Session B on the SAME CayuApp: it reads $0.50 and updates _ceiling_spend to $0.50.
        task_b = asyncio.create_task(run(app, "session-b"))
        await session_b_read_done.wait()
        await asyncio.sleep(0.05)

        # Now release Session A so its stale $0 returns from _priced_cost AFTER Session B's $0.50!
        release_session_a.set()

        await entered.wait()
        done, _ = await asyncio.wait([task_a, task_b], timeout=0.5)
        while len(done) < 1 and admitted < 2:
            done, _ = await asyncio.wait([task_a, task_b], timeout=0.05)
        release_provider.set()
        results = await asyncio.gather(task_a, task_b)

        assert admitted == 1, f"Expected 1 session admitted on shared CayuApp, got {admitted}"
        assert sum(r[-1].type is EventType.SESSION_COMPLETED for r in results) == 1
        assert sum(r[-1].type is EventType.SESSION_INTERRUPTED for r in results) == 1
        limit_id = app._managed_ceilings[0].budget_limit_id
        assert app._run_limit_controller._ceiling_spend[limit_id][1] >= Decimal("0.50")

    asyncio.run(asyncio.wait_for(main(), 30))


def test_stale_older_revision_read_cannot_clobber_higher_spend_for_newer_revision(
    monkeypatch,
) -> None:
    """A slow evaluate_policy_budgets read started under rev=1 ($0) resuming after a rev=2 read
    recorded $0.50 must not lower _ceiling_spend back to $0 for subsequent rev=2 calls."""

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()

        session_a_read_done = asyncio.Event()
        release_session_a = asyncio.Event()
        session_b_read_done = asyncio.Event()
        orig_read = store.read_cost_accounting
        plain_reads = 0

        async def interleaved_read(*args, **kwargs):
            nonlocal plain_reads
            snapshot = await orig_read(*args, **kwargs)
            if kwargs.get("without_reservation_for") is None:
                plain_reads += 1
                if plain_reads == 1:
                    session_a_read_done.set()
                    await release_session_a.wait()
                elif plain_reads == 2:
                    session_b_read_done.set()
            return snapshot

        monkeypatch.setattr(store, "read_cost_accounting", interleaved_read)

        entered = asyncio.Event()
        release_provider = asyncio.Event()
        admitted = 0

        class Barrier(ScriptedModelProvider):
            async def stream(self, request):
                nonlocal admitted
                admitted += 1
                entered.set()
                await release_provider.wait()
                for ev in _answer_with_usage(0, 10_000):
                    yield ev

        cloud = Cloud(values={DAY_CEILING: 0.60}, revision=1)
        app = build(
            cloud,
            cap=100_000,
            provider=Barrier(
                response_factory=lambda _req: _answer_with_usage(0, 10_000), name="openai"
            ),
            session_store=store,
            budget_ledger=ledger,
        )

        # 1. Session A starts at rev=1, reads $0, and pauses before _priced_cost returns.
        task_a = asyncio.create_task(run(app, "session-a"))
        await session_a_read_done.wait()

        # 2. Ceiling updates to rev=2 ($0.575) and unreserved $0.50 finishes.
        cloud.values = {DAY_CEILING: 0.575}
        cloud.revision = 2
        await _poll(app)
        seed = build(
            Cloud(values={}, revision=2),
            lambda _req: _answer_with_usage(0, 1_000_000),  # $0.50
            cap=100_000,
            session_store=store,
            budget_ledger=ledger,
        )
        assert (await run(seed, "unreserved-gap"))[-1].type is EventType.SESSION_COMPLETED

        # 3. Session B runs at rev=2, reads $0.50, and writes (since, $0.50) to _ceiling_spend.
        task_b = asyncio.create_task(run(app, "session-b"))
        await session_b_read_done.wait()
        await asyncio.sleep(0.05)

        # 4. Release Session A (rev=1, $0) so it resumes after Session B's rev=2 ($0.50) write.
        release_session_a.set()
        await entered.wait()
        done, _ = await asyncio.wait([task_a, task_b], timeout=0.5)
        while len(done) < 1 and admitted < 2:
            done, _ = await asyncio.wait([task_a, task_b], timeout=0.05)
        release_provider.set()
        results = await asyncio.gather(task_a, task_b)

        assert admitted == 1
        assert sum(r[-1].type is EventType.SESSION_COMPLETED for r in results) == 1
        assert sum(r[-1].type is EventType.SESSION_INTERRUPTED for r in results) == 1
        limit_id = app._managed_ceilings[0].budget_limit_id
        assert app._run_limit_controller._ceiling_spend[limit_id][1] >= Decimal("0.50")

    asyncio.run(asyncio.wait_for(main(), 30))


def test_stale_prior_window_read_cannot_clobber_newer_window_ceiling_spend() -> None:
    """A slow _priced_cost read from day 1 resuming after day 2 has already updated
    _ceiling_spend must not overwrite day 2's window start or spend total."""

    day1 = datetime(2026, 6, 15, 23, 59, 59, tzinfo=UTC)
    day2 = datetime(2026, 6, 16, 0, 0, 1, tzinfo=UTC)

    async def main() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger()
        app = build(
            Cloud(values={DAY_CEILING: 5.0}, revision=1),
            cap=1_000,
            session_store=store,
            budget_ledger=ledger,
        )
        controller = app._run_limit_controller
        ceiling = app._managed_ceilings[0]
        limit_id = ceiling.budget_limit_id

        day1_read_started = asyncio.Event()
        release_day1 = asyncio.Event()

        async def slow_day1_cost(_pricing):
            day1_read_started.set()
            await release_day1.wait()
            from cayu.budgets.pricing import SessionCostTotals

            return SessionCostTotals(
                session_id="app",
                currency="USD",
                model_steps=1,
                priced_model_steps=1,
                unpriced_model_steps=0,
                total_cost=Decimal("0.50"),
            )

        async def fast_day2_cost(_pricing):
            from cayu.budgets.pricing import SessionCostTotals

            return SessionCostTotals(
                session_id="app",
                currency="USD",
                model_steps=1,
                priced_model_steps=1,
                unpriced_model_steps=0,
                total_cost=Decimal("0.10"),
            )

        from cayu.budgets.billing import UNRESOLVED_BILLING_IDENTITY

        task_day1 = asyncio.create_task(
            controller._priced_cost(
                ceiling,
                slow_day1_cost,
                provider_name="openai",
                model=MODEL,
                billing_identity_state=UNRESOLVED_BILLING_IDENTITY,
                effective_at=day1,
            )
        )
        await day1_read_started.wait()

        # Day 2 completes first and records (day2_start, $0.10).
        await controller._priced_cost(
            ceiling,
            fast_day2_cost,
            provider_name="openai",
            model=MODEL,
            billing_identity_state=UNRESOLVED_BILLING_IDENTITY,
            effective_at=day2,
        )
        day2_start = ceiling.window.bounds(day2)[0]
        assert controller._ceiling_spend[limit_id] == (day2_start, Decimal("0.10"))

        # Now release stale Day 1 ($0.50): Day 2's entry must remain intact.
        release_day1.set()
        await task_day1
        assert controller._ceiling_spend[limit_id] == (day2_start, Decimal("0.10"))

    asyncio.run(asyncio.wait_for(main(), 30))
