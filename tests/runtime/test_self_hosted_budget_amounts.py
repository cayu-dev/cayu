"""Self-hosted budget amounts change while work runs without Cayu Cloud."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    RunRequest,
    Tool,
    ToolResult,
    ToolSpec,
)
from cayu.budgets import (
    BudgetAmountConflict,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetWindow,
    InMemoryBudgetLedger,
    ModelPrice,
    PriceBook,
)
from cayu.evals import ScriptedModelProvider
from cayu.managed_settings import (
    ManagedSettings,
    ManagedSettingsChannel,
    ManagedSettingsSnapshot,
)
from cayu.providers import ModelProvider, ModelProviderError, ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.storage import (
    PostgresBudgetLedger,
    PostgresSessionStore,
    SQLiteBudgetLedger,
    SQLiteSessionStore,
)
from cayu.storage._budget_set_amount_schema import SET_BUDGET_AMOUNT_REVISION
from cayu.storage.migrations import SchemaMode, SchemaTooOld

USAGE = {"input_tokens": 100, "output_tokens": 100}  # 0.0002 at $1/1M
PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted",
            model="model",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("1"),
        ),
    )
)
UPDATED_PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted",
            model="model",
            input_per_million=Decimal("2"),
            output_per_million=Decimal("2"),
        ),
    )
)


def monthly_limit(
    cap: str = "1",
    *,
    pricing: PriceBook = PRICES,
    **options: Any,
) -> BudgetLimit:
    options.setdefault(
        "reservation",
        BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
    )
    options.setdefault("window", BudgetWindow.calendar(period="month"))
    return BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal(cap),
        pricing=pricing,
        **options,
    )


class _PauseTool(Tool):
    spec = ToolSpec(
        name="pause",
        description="Pause between model steps.",
        input_schema={"type": "object"},
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests.self_hosted_budget_pause",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    def __init__(self, during: Any) -> None:
        self._during = during

    async def run(self, ctx, args) -> ToolResult:
        await self._during()
        return ToolResult(content="ok")


def _completed(reason: str) -> ModelStreamEvent:
    return ModelStreamEvent.completed({"finish_reason": reason, "usage": USAGE})


def _two_step_provider() -> ScriptedModelProvider:
    call = ModelStreamEvent.tool_call(id="call-1", name="pause", arguments={})
    return ScriptedModelProvider(
        [
            [call, _completed("tool_calls")],
            *([[ModelStreamEvent.text_delta("done"), _completed("stop")]] * 6),
        ]
    )


def _single_step_provider(count: int = 6) -> ScriptedModelProvider:
    return ScriptedModelProvider(
        [[ModelStreamEvent.text_delta("done"), _completed("stop")] for _ in range(count)]
    )


class _SelfHostedWorker:
    """One worker process with its own connections to a shared database."""

    def __init__(
        self,
        database: str,
        *,
        budget_application: str | None = "orders",
        limits: tuple[BudgetLimit, ...] | None = None,
        during: Any = None,
        provider: ScriptedModelProvider | None = None,
        managed_settings: ManagedSettings | None = None,
    ) -> None:
        if database.startswith("sqlite:"):
            path = database.removeprefix("sqlite:")
            self.store: Any = SQLiteSessionStore(path)
            self.ledger: SQLiteBudgetLedger | PostgresBudgetLedger = SQLiteBudgetLedger(path)
        else:
            self.store = PostgresSessionStore(database, schema_mode=SchemaMode.CREATE)
            self.ledger = PostgresBudgetLedger(database, schema_mode=SchemaMode.CREATE)
        self.provider = provider or _single_step_provider()
        self.app = CayuApp(
            session_store=self.store,
            budget_ledger=self.ledger,
            budget_application=budget_application,
            budget_policy=BudgetPolicy(limits=limits if limits is not None else (monthly_limit(),)),
            managed_settings=managed_settings,
            enable_logging=False,
        )
        self.app.register_provider(self.provider, default=True)

        async def _noop() -> None:
            return None

        self.app.register_agent(
            AgentSpec(name="assistant", model="model"),
            tools=[_PauseTool(during or _noop)],
        )

    async def run(self, session_id: str) -> list[Any]:
        request = RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[Message.text("user", "go")],
        )
        return [event async for event in self.app.run(request)]

    async def close(self) -> None:
        await self.app.aclose()
        await self.ledger.close()
        await self.store.close()


def _reservation_refusals(events: list[Any]) -> list[Decimal]:
    return [
        Decimal(event.payload["maximum"])
        for event in events
        if event.type is EventType.BUDGET_RESERVATION_FAILED
    ]


def _limit_reached(events: list[Any]) -> list[Decimal]:
    return [
        Decimal(event.payload["maximum"])
        for event in events
        if event.type is EventType.BUDGET_LIMIT_REACHED
    ]


def _run_third_process_change(
    database: str,
    *,
    action: str,
    name: str,
    expected_revision: int,
    set_by: str,
    amount: str | None = None,
    budget_application: str = "orders",
) -> dict[str, Any]:
    """Mutate a budget amount from a separate Python OS process."""

    script = (
        "import asyncio, json, sys\n"
        "from decimal import Decimal\n"
        "from cayu import CayuApp\n"
        "from cayu.budgets import (\n"
        "    BudgetLimit, BudgetPolicy, BudgetReservation, BudgetWindow, ModelPrice, PriceBook\n"
        ")\n"
        "from cayu.storage import PostgresBudgetLedger, SQLiteBudgetLedger\n"
        "from cayu.storage.migrations import SchemaMode\n"
        "database, action, name, rev_text, set_by, amount_text, app_name = sys.argv[1:8]\n"
        "prices = PriceBook(prices=(ModelPrice.fixed("
        "provider_name='scripted', model='model', input_per_million=1, output_per_million=1),))\n"
        "cap = BudgetLimit(\n"
        "    scope='app', max_estimated_cost=Decimal('1'), pricing=prices,\n"
        "    window=BudgetWindow.calendar(period='month'),\n"
        "    reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),\n"
        ")\n"
        "async def main():\n"
        "    if database.startswith('sqlite:'):\n"
        "        ledger = SQLiteBudgetLedger(database.removeprefix('sqlite:'))\n"
        "    else:\n"
        "        ledger = PostgresBudgetLedger(database, schema_mode=SchemaMode.VALIDATE)\n"
        "    app = CayuApp(\n"
        "        budget_ledger=ledger, budget_application=app_name,\n"
        "        budget_policy=BudgetPolicy(limits=(cap,)), enable_logging=False,\n"
        "    )\n"
        "    try:\n"
        "        if action == 'set':\n"
        "            state = await app.set_budget_amount(\n"
        "                name, Decimal(amount_text), expected_revision=int(rev_text), set_by=set_by\n"
        "            )\n"
        "        else:\n"
        "            state = await app.clear_budget_amount(\n"
        "                name, expected_revision=int(rev_text), set_by=set_by\n"
        "            )\n"
        "        print(state.model_dump_json())\n"
        "    finally:\n"
        "        await app.aclose()\n"
        "        await ledger.close()\n"
        "asyncio.run(main())\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            database,
            action,
            name,
            str(expected_revision),
            set_by,
            "" if amount is None else amount,
            budget_application,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path) -> str:
    if request.param == "sqlite":
        return f"sqlite:{tmp_path / 'state.sqlite'}"
    return request.getfixturevalue("postgres_test_dsn")


def test_two_workers_enforce_cap_lowered_and_raised_by_third_process(database: str) -> None:
    """Two workers sharing one ledger enforce lowered and raised caps from a third process."""

    async def main() -> None:
        async def lower_mid_run() -> None:
            # 0.0002 is spent; 0.001 passes the pre-call spend check but refuses a 0.002 hold.
            state = await asyncio.to_thread(
                _run_third_process_change,
                database,
                action="set",
                name="app-month",
                amount="0.001",
                expected_revision=0,
                set_by="ada",
            )
            assert state["revision"] == 1
            assert Decimal(state["amount"]) == Decimal("0.001")

        worker_one = _SelfHostedWorker(
            database,
            during=lower_mid_run,
            provider=_two_step_provider(),
        )
        worker_two = _SelfHostedWorker(database)
        try:
            # Worker 1 starts under code default ($1), completes step 1, then process 3 lowers cap.
            # Step 2 of the SAME running session is refused without restarting worker 1.
            events_w1 = await worker_one.run("w1-mid-run")
            assert _reservation_refusals(events_w1) == [Decimal("0.001")]
            assert len(worker_one.provider.requests) == 1

            # Worker 2 (never restarted, never told in-process) is also refused on its next call.
            events_w2 = await worker_two.run("w2-after-lower")
            assert _reservation_refusals(events_w2) == [Decimal("0.001")]
            assert len(worker_two.provider.requests) == 0

            # Process 3 lowers below already-spent amount (0.0002) -> pre-call check stops early.
            await asyncio.to_thread(
                _run_third_process_change,
                database,
                action="set",
                name="app-month",
                amount="0.0001",
                expected_revision=1,
                set_by="ada",
            )
            events_w2_check = await worker_two.run("w2-check-refuse")
            assert _limit_reached(events_w2_check) == [Decimal("0.0001")]
            assert not _reservation_refusals(events_w2_check)
            assert len(worker_two.provider.requests) == 0

            # Process 3 raises the cap -> both workers admit the next call without restart.
            raised = await asyncio.to_thread(
                _run_third_process_change,
                database,
                action="set",
                name="app-month",
                amount="0.5",
                expected_revision=2,
                set_by="grace",
            )
            assert raised["revision"] == 3
            assert raised["set_by"] == "grace"

            events_w1_after = await worker_one.run("w1-after-raise")
            events_w2_after = await worker_two.run("w2-after-raise")
            assert not _reservation_refusals(events_w1_after)
            assert not _limit_reached(events_w1_after)
            assert not _reservation_refusals(events_w2_after)
            assert not _limit_reached(events_w2_after)
            assert len(worker_one.provider.requests) == 2
            assert len(worker_two.provider.requests) == 1
        finally:
            await worker_one.close()
            await worker_two.close()

    asyncio.run(main())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_reserve_batch_reads_set_amount_inside_transaction(tmp_path, request, backend: str) -> None:
    """``reserve_batch`` reads self-hosted set amounts atomically alongside other batch members."""

    from uuid import uuid4

    from cayu.budgets._batch import BudgetBatchMember
    from cayu.budgets._managed_amounts import ManagedAmount
    from cayu.budgets.base import (
        BudgetReservationRecord,
        _effective_budget_limits,
        _with_managed_amount,
    )

    postgres_dsn = request.getfixturevalue("postgres_test_dsn") if backend == "postgres" else None

    async def main() -> None:
        ledger: InMemoryBudgetLedger | SQLiteBudgetLedger | PostgresBudgetLedger
        if backend == "memory":
            ledger = InMemoryBudgetLedger()
        elif backend == "sqlite":
            ledger = SQLiteBudgetLedger(tmp_path / "batch.sqlite")
        else:
            assert postgres_dsn is not None
            ledger = PostgresBudgetLedger(postgres_dsn, schema_mode=SchemaMode.CREATE)

        daily = monthly_limit("2", window=BudgetWindow.calendar(period="day"))
        monthly = monthly_limit("5", window=BudgetWindow.calendar(period="month"))
        # A third limit in the same batch without a self-hosted managed_amount (e.g. a binding cap).
        binding_cap = BudgetLimit(
            scope="causal",
            key=f"batch-{uuid4().hex}",
            max_estimated_cost=Decimal("10"),
            pricing=PRICES,
            reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
        )
        eff_daily, eff_monthly = _effective_budget_limits(
            (daily, monthly), identity_namespace="app_policy"
        )
        (eff_binding,) = _effective_budget_limits((binding_cap,), identity_namespace="request")

        daily_with_key = _with_managed_amount(
            eff_daily,
            ManagedAmount(
                application_id="orders",
                limit_name="app-day",
                code_amount=Decimal("2"),
            ),
            Decimal("2"),
        )
        monthly_with_key = _with_managed_amount(
            eff_monthly,
            ManagedAmount(
                application_id="orders",
                limit_name="app-month",
                code_amount=Decimal("5"),
            ),
            Decimal("5"),
        )

        def make_members(requested: Decimal) -> tuple[BudgetBatchMember, ...]:
            step_id = f"mstep_{uuid4().hex}"
            attempt_id = f"matt_{uuid4().hex}"
            return tuple(
                BudgetBatchMember(
                    limit=lim,
                    record=BudgetReservationRecord(
                        budget_limit_id=lim.budget_limit_id,
                        model_step_id=step_id,
                        model_attempt_id=attempt_id,
                        scope=lim.scope,
                        key=lim.key,
                        window=lim.window,
                        currency=lim.currency,
                        reserved_amount=requested,
                        session_id="s-batch",
                        agent_name="assistant",
                        provider_name="scripted",
                        model="model",
                    ),
                )
                for lim in (daily_with_key, monthly_with_key, eff_binding)
            )

        try:
            # 1. Lower app-day to 0.001: reserve_batch refuses and persists none of the 3 members.
            written, _ = await ledger._write_set_amount(
                "orders",
                "app-day",
                Decimal("0.001"),
                expected_revision=0,
                set_by="ada",
            )
            assert written
            refused_members = make_members(Decimal("0.05"))
            refused = await ledger.reserve_batch(members=refused_members)
            assert refused.failure is not None
            assert refused.records == ()
            assert refused.failure.budget_limit_id == eff_daily.budget_limit_id
            assert refused.failure.maximum == Decimal("0.001")
            for member in refused_members:
                assert await ledger.load_reservation(member.record.reservation_id) is None

            # 2. Raise app-day to 0.5: reserve_batch admits all 3 and reports exact maximums.
            written, _ = await ledger._write_set_amount(
                "orders",
                "app-day",
                Decimal("0.5"),
                expected_revision=1,
                set_by="ada",
            )
            assert written
            admitted_members = make_members(Decimal("0.05"))
            admitted = await ledger.reserve_batch(members=admitted_members)
            assert admitted.failure is None
            assert len(admitted.records) == 3
            assert admitted.maximums == (Decimal("0.5"), Decimal("5"), Decimal("10"))
            for member in admitted_members:
                assert await ledger.load_reservation(member.record.reservation_id) is not None

            # 3. Clear app-day back to code_amount (2): reserve_batch enforces code default (2).
            written, _ = await ledger._write_set_amount(
                "orders",
                "app-day",
                None,
                expected_revision=2,
                set_by="ada",
            )
            assert written
            after_clear_ok = await ledger.reserve_batch(members=make_members(Decimal("1.0")))
            assert after_clear_ok.failure is None
            assert after_clear_ok.maximums == (Decimal("2"), Decimal("5"), Decimal("10"))

            # 1.05 is now held under app-day; another 1.0 exceeds code_amount (2).
            after_clear_refused = await ledger.reserve_batch(members=make_members(Decimal("1.0")))
            assert after_clear_refused.failure is not None
            assert after_clear_refused.failure.budget_limit_id == eff_daily.budget_limit_id
            assert after_clear_refused.failure.maximum == Decimal("2")
        finally:
            if not isinstance(ledger, InMemoryBudgetLedger):
                await ledger.close()

    asyncio.run(main())


def test_stale_revision_carries_current_state(database: str) -> None:
    async def main() -> None:
        worker = _SelfHostedWorker(database)
        try:
            initial = await worker.app.read_budget_amount("app-month")
            assert initial.name == "app-month"
            assert initial.amount == Decimal("1")
            assert initial.code_amount == Decimal("1")
            assert initial.currency == "USD"
            assert initial.source == "code"
            assert initial.revision == 0
            assert initial.set_by is None
            assert initial.set_at is None

            # Setting with wrong initial revision raises conflict carrying revision 0 state.
            with pytest.raises(BudgetAmountConflict) as exc_info:
                await worker.app.set_budget_amount(
                    "app-month", Decimal("25"), expected_revision=1, set_by="ada"
                )
            assert exc_info.value.expected_revision == 1
            assert exc_info.value.current == initial

            updated = await worker.app.set_budget_amount(
                "app-month", Decimal("25"), expected_revision=0, set_by="ada"
            )
            assert updated.amount == Decimal("25")
            assert updated.code_amount == Decimal("1")
            assert updated.source == "set"
            assert updated.revision == 1
            assert updated.set_by == "ada"
            assert updated.set_at is not None

            # Stale set and stale clear both carry the current state.
            with pytest.raises(BudgetAmountConflict) as stale_set:
                await worker.app.set_budget_amount(
                    "app-month", Decimal("30"), expected_revision=0, set_by="bob"
                )
            assert stale_set.value.expected_revision == 0
            assert stale_set.value.current == updated

            with pytest.raises(BudgetAmountConflict) as stale_clear:
                await worker.app.clear_budget_amount("app-month", expected_revision=0, set_by="bob")
            assert stale_clear.value.expected_revision == 0
            assert stale_clear.value.current == updated
        finally:
            await worker.close()

    asyncio.run(main())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_two_concurrent_sets_race_cleanly_one_wins(tmp_path, request, backend: str) -> None:
    postgres_dsn = request.getfixturevalue("postgres_test_dsn") if backend == "postgres" else None

    async def main() -> None:
        if backend == "memory":
            shared_ledger = InMemoryBudgetLedger()
            app_a = CayuApp(
                budget_ledger=shared_ledger,
                budget_application="orders",
                budget_policy=BudgetPolicy(limits=(monthly_limit(),)),
                enable_logging=False,
            )
            app_b = CayuApp(
                budget_ledger=shared_ledger,
                budget_application="orders",
                budget_policy=BudgetPolicy(limits=(monthly_limit(),)),
                enable_logging=False,
            )
            closers: list[Any] = [app_a.aclose, app_b.aclose]
        else:
            db = f"sqlite:{tmp_path / 'race.sqlite'}" if backend == "sqlite" else postgres_dsn
            assert db is not None
            worker_a = _SelfHostedWorker(db)
            worker_b = _SelfHostedWorker(db)
            app_a, app_b = worker_a.app, worker_b.app
            closers = [worker_a.close, worker_b.close]

        async def attempt(app: CayuApp, amount: Decimal, rev: int, actor: str) -> tuple[str, Any]:
            try:
                state = await app.set_budget_amount(
                    "app-month", amount, expected_revision=rev, set_by=actor
                )
                return "ok", state
            except BudgetAmountConflict as exc:
                return "conflict", exc

        try:
            # First write race at revision 0 (row does not exist yet).
            first_results = await asyncio.gather(
                attempt(app_a, Decimal("10"), 0, "ada"),
                attempt(app_b, Decimal("20"), 0, "bob"),
            )
            wins = [value for kind, value in first_results if kind == "ok"]
            conflicts = [value for kind, value in first_results if kind == "conflict"]
            assert len(wins) == 1
            assert len(conflicts) == 1
            assert wins[0].revision == 1
            assert conflicts[0].current == wins[0]

            # Second write race at revision 1 (row exists).
            second_results = await asyncio.gather(
                attempt(app_a, Decimal("30"), 1, "ada"),
                attempt(app_b, Decimal("40"), 1, "bob"),
            )
            wins2 = [value for kind, value in second_results if kind == "ok"]
            conflicts2 = [value for kind, value in second_results if kind == "conflict"]
            assert len(wins2) == 1
            assert len(conflicts2) == 1
            assert wins2[0].revision == 2
            assert conflicts2[0].current == wins2[0]
        finally:
            for close in closers:
                await close()

    asyncio.run(main())


def test_cleared_amount_falls_back_to_code_amount_with_incremented_revision(database: str) -> None:
    async def main() -> None:
        worker = _SelfHostedWorker(database, limits=(monthly_limit("1"),))
        try:
            set_state = await worker.app.set_budget_amount(
                "app-month", Decimal("0.001"), expected_revision=0, set_by="ada"
            )
            assert set_state.revision == 1
            assert set_state.source == "set"
            assert _reservation_refusals(await worker.run("refused")) == [Decimal("0.001")]

            cleared = await worker.app.clear_budget_amount(
                "app-month", expected_revision=1, set_by="bob"
            )
            assert cleared.amount == Decimal("1")
            assert cleared.code_amount == Decimal("1")
            assert cleared.source == "code"
            assert cleared.revision == 2
            assert cleared.set_by == "bob"
            assert cleared.set_at is not None

            # Stored row stays with NULL amount and revision 2.
            re_read = await worker.app.read_budget_amount("app-month")
            assert re_read == cleared

            # Next call is admitted under code_amount ($1).
            assert not _reservation_refusals(await worker.run("admitted"))

            # Subsequent write must pass expected_revision=2, not 0.
            with pytest.raises(BudgetAmountConflict) as exc_info:
                await worker.app.set_budget_amount(
                    "app-month", Decimal("5"), expected_revision=0, set_by="ada"
                )
            assert exc_info.value.current == cleared
        finally:
            await worker.close()

    asyncio.run(main())


def test_set_amount_survives_changed_price_book(database: str) -> None:
    """Keying by (application_name, limit_name) keeps an operator-set cap across price updates."""

    async def main() -> None:
        old_worker = _SelfHostedWorker(database, limits=(monthly_limit("1", pricing=PRICES),))
        try:
            written = await old_worker.app.set_budget_amount(
                "app-month", Decimal("0.001"), expected_revision=0, set_by="ada"
            )
            assert written.revision == 1
        finally:
            await old_worker.close()

        # New process uses a changed price book (different budget_limit_id!).
        new_worker = _SelfHostedWorker(
            database, limits=(monthly_limit("10", pricing=UPDATED_PRICES),)
        )
        try:
            state = await new_worker.app.read_budget_amount("app-month")
            assert state.amount == Decimal("0.001")
            assert state.code_amount == Decimal("10")
            assert state.source == "set"
            assert state.revision == 1
            assert state.set_by == "ada"

            # Still enforced at $0.001, not reverted to $10.
            events = await new_worker.run("after-price-change")
            assert _reservation_refusals(events) == [Decimal("0.001")]
            assert len(new_worker.provider.requests) == 0
        finally:
            await new_worker.close()

    asyncio.run(main())


def test_two_applications_with_same_limit_name_are_isolated(database: str) -> None:
    async def main() -> None:
        orders = _SelfHostedWorker(database, budget_application="orders")
        billing = _SelfHostedWorker(database, budget_application="billing")
        try:
            await orders.app.set_budget_amount(
                "app-month", Decimal("0.001"), expected_revision=0, set_by="ada"
            )
            billing_state = await billing.app.read_budget_amount("app-month")
            assert billing_state.amount == Decimal("1")
            assert billing_state.revision == 0

            # Orders is refused at $0.001 while billing is still admitted at $1.
            assert _reservation_refusals(await orders.run("orders-run")) == [Decimal("0.001")]
            assert not _reservation_refusals(await billing.run("billing-run"))
            assert len(billing.provider.requests) == 1

            # Billing has its own independent revision sequence starting at 0.
            billing_updated = await billing.app.set_budget_amount(
                "app-month", Decimal("5"), expected_revision=0, set_by="grace"
            )
            assert billing_updated.revision == 1
            assert (await orders.app.read_budget_amount("app-month")).amount == Decimal("0.001")
        finally:
            await orders.close()
            await billing.close()

    asyncio.run(main())


def test_without_budget_application_zero_extra_sql_statements(tmp_path) -> None:
    """Omitting budget_application executes zero statements against cayu_budget_set_amounts."""

    async def main() -> None:
        db_path = tmp_path / "zero_extra.sqlite"
        store = SQLiteSessionStore(db_path)
        ledger = SQLiteBudgetLedger(db_path)
        statements: list[str] = []
        ledger._connection.set_trace_callback(statements.append)
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=BudgetPolicy(limits=(monthly_limit("1"),)),
            enable_logging=False,
        )
        app.register_provider(_single_step_provider(), default=True)
        app.register_agent(AgentSpec(name="assistant", model="model"))
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="no-opt-in",
                        messages=[Message.text("user", "hi")],
                    )
                )
            ]
            assert not _reservation_refusals(events)
            assert not any("cayu_budget_set_amounts" in sql for sql in statements)

            # Calling the three methods without budget_application fails naming the argument.
            with pytest.raises(RuntimeError, match="budget_application"):
                await app.read_budget_amount("app-month")
            with pytest.raises(RuntimeError, match="budget_application"):
                await app.set_budget_amount(
                    "app-month", Decimal("5"), expected_revision=0, set_by="ada"
                )
            with pytest.raises(RuntimeError, match="budget_application"):
                await app.clear_budget_amount("app-month", expected_revision=0, set_by="ada")
        finally:
            ledger._connection.set_trace_callback(None)
            await app.aclose()
            await ledger.close()
            await store.close()

    asyncio.run(main())


class _StaticCloudChannel(ManagedSettingsChannel):
    release_id = "rel-1"

    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    async def read(self) -> ManagedSettingsSnapshot:
        return self.read_at_build()

    async def report(self, report: Any) -> None:
        return None

    def read_at_build(self) -> ManagedSettingsSnapshot:
        return ManagedSettingsSnapshot(
            contract="cayu.managed-settings-values/v1",
            application_id="cloud-app-1",
            release_id="rel-1",
            schema_digest="sha256:" + "0" * 64,
            revision=1,
            valid_until=datetime.now(UTC) + timedelta(hours=1),
            values=dict(self._values),
            conflicts=(),
        )


def test_refusals_for_invalid_config_limits_amounts_custom_ledger_and_cloud(tmp_path) -> None:
    # Invalid budget_application argument values.
    invalid_app_name: Any = 123
    with pytest.raises(TypeError, match="budget_application"):
        CayuApp(budget_application=invalid_app_name, enable_logging=False)
    for bad in ("", "   ", " orders", "orders "):
        with pytest.raises(ValueError, match="budget_application"):
            CayuApp(budget_application=bad, enable_logging=False)

    async def main() -> None:
        # Policy with one settable limit, one non-reserving limit, and two duplicate-named limits.
        settable_app = monthly_limit("1")
        no_reservation = BudgetLimit(
            scope="agent",
            key="assistant",
            max_estimated_cost=Decimal("2"),
            pricing=PRICES,
            window=BudgetWindow.calendar(period="day"),
            reservation=None,
        )
        dup_one = BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("3"),
            pricing=PRICES,
            window=BudgetWindow.all_time(),
            reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
        )
        dup_two = BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("4"),
            pricing=PRICES,
            window=BudgetWindow.all_time(),
            reservation=BudgetReservation(max_input_tokens=500, max_output_tokens=500),
        )
        app = CayuApp(
            budget_application="orders",
            budget_policy=BudgetPolicy(limits=(settable_app, no_reservation, dup_one, dup_two)),
            enable_logging=False,
        )
        try:
            # Unknown limit name lists valid settable names.
            with pytest.raises(ValueError, match="app-month") as missing:
                await app.read_budget_amount("no-such-limit")
            assert "No budget limit named 'no-such-limit'" in str(missing.value)

            # Ambiguous duplicate name (matches 2 limits) lists valid settable names.
            with pytest.raises(ValueError, match="matches 2 limits") as ambiguous:
                await app.read_budget_amount("app")
            assert "app-month" in str(ambiguous.value)

            # Limit without reservation is refused and lists valid settable names.
            with pytest.raises(ValueError, match="has no reservation") as no_res:
                await app.set_budget_amount(
                    "agent-assistant-day", Decimal("5"), expected_revision=0, set_by="ada"
                )
            assert "app-month" in str(no_res.value)

            # Invalid amounts: <= 0, NaN, Inf, non-Decimal.
            bad_amounts: tuple[Any, ...] = (
                Decimal("0"),
                Decimal("-1"),
                Decimal("NaN"),
                Decimal("Infinity"),
                Decimal("-Infinity"),
                5,
                5.0,
                "5",
            )
            for bad_amount in bad_amounts:
                with pytest.raises(ValueError, match="greater than 0"):
                    await app.set_budget_amount(
                        "app-month",
                        bad_amount,
                        expected_revision=0,
                        set_by="ada",
                    )

            # Invalid expected_revision / set_by.
            bad_revs: tuple[Any, ...] = (-1, True, "0")
            for bad_rev in bad_revs:
                with pytest.raises(ValueError, match="expected_revision"):
                    await app.set_budget_amount(
                        "app-month",
                        Decimal("5"),
                        expected_revision=bad_rev,
                        set_by="ada",
                    )
            with pytest.raises(ValueError, match="set_by"):
                await app.set_budget_amount(
                    "app-month", Decimal("5"), expected_revision=0, set_by="   "
                )
        finally:
            await app.aclose()

        # Custom ledger that overrides reserve without keeping managed amounts.
        class CustomLedger(InMemoryBudgetLedger):
            async def reserve(self, **kwargs):
                return await super().reserve(**kwargs)

        custom_app = CayuApp(
            budget_ledger=CustomLedger(),
            budget_application="orders",
            budget_policy=BudgetPolicy(limits=(monthly_limit("1"),)),
            enable_logging=False,
        )
        try:
            with pytest.raises(RuntimeError, match="does not keep budget amounts"):
                await custom_app.read_budget_amount("app-month")
            with pytest.raises(RuntimeError, match="does not keep budget amounts"):
                await custom_app.set_budget_amount(
                    "app-month", Decimal("5"), expected_revision=0, set_by="ada"
                )
            with pytest.raises(RuntimeError, match="does not keep budget amounts"):
                await custom_app.clear_budget_amount("app-month", expected_revision=0, set_by="ada")
        finally:
            await custom_app.aclose()

        # Cloud managed_settings takes precedence: budget_application is ignored and calls refused.
        db_path = tmp_path / "cloud_precedence.sqlite"
        seeder = _SelfHostedWorker(f"sqlite:{db_path}", budget_application="orders")
        try:
            await seeder.app.set_budget_amount(
                "app-month", Decimal("0.001"), expected_revision=0, set_by="ada"
            )
        finally:
            await seeder.close()

        cloud_worker = _SelfHostedWorker(
            f"sqlite:{db_path}",
            budget_application="orders",
            managed_settings=ManagedSettings(
                _StaticCloudChannel({"budget.app-month.max_estimated_cost": 5})
            ),
        )
        try:
            with pytest.raises(RuntimeError, match="Cayu Cloud"):
                await cloud_worker.app.read_budget_amount("app-month")
            with pytest.raises(RuntimeError, match="Cayu Cloud"):
                await cloud_worker.app.set_budget_amount(
                    "app-month", Decimal("10"), expected_revision=1, set_by="ada"
                )
            with pytest.raises(RuntimeError, match="Cayu Cloud"):
                await cloud_worker.app.clear_budget_amount(
                    "app-month", expected_revision=1, set_by="ada"
                )
            # Enforcement ignores the $0.001 row in cayu_budget_set_amounts and admits under $5.
            events = await cloud_worker.run("cloud-admitted")
            assert not _reservation_refusals(events)
            assert len(cloud_worker.provider.requests) == 1
        finally:
            await cloud_worker.close()

    asyncio.run(main())


def test_retry_attempt_reads_lowered_set_amount(tmp_path) -> None:
    """A retry attempt reads the newly lowered self-hosted cap inside its reservation."""

    from cayu.configuration import RetryPolicy

    db_path = tmp_path / "retry.sqlite"

    class _FailFirstLowerCap(ModelProvider):
        name = "scripted"

        def __init__(self, app_ref: list[CayuApp]) -> None:
            self._app_ref = app_ref
            self.calls = 0

        async def stream(self, request):
            self.calls += 1
            if self.calls == 1:
                await self._app_ref[0].set_budget_amount(
                    "app-month", Decimal("0.001"), expected_revision=0, set_by="ada"
                )
                raise ModelProviderError(
                    "rate limited", provider=self.name, status_code=429, retryable=True
                )
            yield ModelStreamEvent.text_delta("should not run")
            yield _completed("stop")

    async def main() -> None:
        store = SQLiteSessionStore(db_path)
        ledger = SQLiteBudgetLedger(db_path)
        app_ref: list[CayuApp] = []
        provider = _FailFirstLowerCap(app_ref)
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_application="orders",
            budget_policy=BudgetPolicy(limits=(monthly_limit("1"),)),
            enable_logging=False,
        )
        app_ref.append(app)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="model"))
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="retry-session",
                        messages=[Message.text("user", "go")],
                        retry_policy=RetryPolicy(
                            max_attempts=2, initial_delay_s=0.0, max_delay_s=0.0
                        ),
                    )
                )
            ]
            assert provider.calls == 1
            assert _reservation_refusals(events) == [Decimal("0.001")]
        finally:
            await app.aclose()
            await ledger.close()
            await store.close()

    asyncio.run(main())


def test_replacing_budget_policy_mid_run_still_enforces_stored_cap_for_in_flight_run(
    tmp_path,
) -> None:
    """Replacing app.budget_policy with a new price book does not drop caps for an in-flight run."""

    db = f"sqlite:{tmp_path / 'policy_swap.sqlite'}"

    async def main() -> None:
        worker: _SelfHostedWorker

        async def swap_policy_and_lower() -> None:
            # Replace app.budget_policy with a different price book (different budget_limit_id!).
            worker.app.budget_policy = BudgetPolicy(
                limits=(monthly_limit("5", pricing=UPDATED_PRICES),)
            )
            await worker.app.set_budget_amount(
                "app-month", Decimal("0.001"), expected_revision=0, set_by="ada"
            )

        worker = _SelfHostedWorker(
            db,
            limits=(monthly_limit("1", pricing=PRICES),),
            during=swap_policy_and_lower,
            provider=_two_step_provider(),
        )
        try:
            events = await worker.run("in-flight-after-swap")
            assert len(worker.provider.requests) == 1
            assert _reservation_refusals(events) == [Decimal("0.001")]
        finally:
            await worker.close()

    asyncio.run(main())


def test_postgres_reserve_and_reserve_batch_acquire_set_amount_advisory_locks_in_order() -> None:
    """Postgres reserve and reserve_batch lock set-amount keys in sorted order before limit locks."""

    from contextlib import asynccontextmanager
    from uuid import uuid4

    from cayu.budgets._batch import BudgetBatchMember
    from cayu.budgets._managed_amounts import ManagedAmount
    from cayu.budgets.base import (
        BudgetReservationRecord,
        _effective_budget_limits,
        _with_managed_amount,
    )
    from cayu.execution_units import ModelAttemptIdentity
    from cayu.storage.budget_postgres import (
        _budget_advisory_lock_key,
        _set_amount_advisory_lock_key,
    )

    executed: list[tuple[str, Any]] = []
    now = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)

    class _FakeCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql.strip(), params))
            self._last_sql = sql.strip()

        async def fetchone(self):
            if "clock_timestamp" in self._last_sql or "NOW()" in self._last_sql:
                return (now,)
            if "COALESCE(SUM(" in self._last_sql:
                return (Decimal("0"),)
            if "FROM cayu_budget_set_amounts" in self._last_sql:
                return ("0.001", 1, "ada", now)
            return None

        async def fetchall(self):
            return []

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

    class _FakePool:
        @asynccontextmanager
        async def connection(self):
            yield _FakeConn()

    ledger = PostgresBudgetLedger.__new__(PostgresBudgetLedger)
    ledger._pool = _FakePool()  # type: ignore[assignment]
    ledger._clock = lambda: now
    ledger._clock_is_injected = True
    ledger._reservation_ttl_seconds = None

    async def _ready() -> None:
        return None

    ledger._ensure_ready = _ready  # type: ignore[method-assign]

    daily = monthly_limit("2", window=BudgetWindow.calendar(period="day"))
    monthly = monthly_limit("5", window=BudgetWindow.calendar(period="month"))
    plain = BudgetLimit(
        scope="causal",
        key=f"lock-{uuid4().hex}",
        max_estimated_cost=Decimal("10"),
        pricing=PRICES,
        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
    )
    eff_daily, eff_monthly = _effective_budget_limits(
        (daily, monthly), identity_namespace="app_policy"
    )
    (eff_plain,) = _effective_budget_limits((plain,), identity_namespace="request")

    managed_daily = _with_managed_amount(
        eff_daily,
        ManagedAmount(application_id="orders", limit_name="app-day", code_amount=Decimal("2")),
        Decimal("2"),
    )
    managed_monthly = _with_managed_amount(
        eff_monthly,
        ManagedAmount(application_id="orders", limit_name="app-month", code_amount=Decimal("5")),
        Decimal("5"),
    )

    async def main() -> None:
        # 1. Single reserve() acquires set-amount lock BEFORE budget-limit lock and SELECT.
        executed.clear()
        res = await ledger.reserve(
            limit=managed_monthly,
            session_id="s1",
            agent_name="assistant",
            provider_name="scripted",
            model="model",
            model_attempt_identity=ModelAttemptIdentity(
                model_step_id=f"mstep_{uuid4().hex}",
                model_attempt_id=f"matt_{uuid4().hex}",
            ),
            requested_amount=Decimal("0.05"),
        )
        assert not res.accepted and res.maximum == Decimal("0.001")
        locks = [params[0] for sql, params in executed if sql == "SELECT pg_advisory_xact_lock(%s)"]
        assert locks == [
            _set_amount_advisory_lock_key("orders", "app-month"),
            _budget_advisory_lock_key(managed_monthly),
        ]
        lock_indices = [
            i for i, (sql, _) in enumerate(executed) if sql == "SELECT pg_advisory_xact_lock(%s)"
        ]
        read_indices = [
            i for i, (sql, _) in enumerate(executed) if "cayu_budget_set_amounts" in sql
        ]
        assert lock_indices and read_indices and max(lock_indices) < min(read_indices)

        # 2. Plain reserve() without self-hosted key acquires only the budget-limit lock.
        executed.clear()
        await ledger.reserve(
            limit=eff_plain,
            session_id="s1",
            agent_name="assistant",
            provider_name="scripted",
            model="model",
            model_attempt_identity=ModelAttemptIdentity(
                model_step_id=f"mstep_{uuid4().hex}",
                model_attempt_id=f"matt_{uuid4().hex}",
            ),
            requested_amount=Decimal("0.05"),
        )
        plain_locks = [
            params[0] for sql, params in executed if sql == "SELECT pg_advisory_xact_lock(%s)"
        ]
        assert plain_locks == [_budget_advisory_lock_key(eff_plain)]

        # 3. reserve_batch() locks all set-amount keys in sorted order (app-day before app-month)
        # even when members are passed in reverse order, before budget-limit locks and SELECTs.
        executed.clear()
        step_id = f"mstep_{uuid4().hex}"
        attempt_id = f"matt_{uuid4().hex}"
        members = tuple(
            BudgetBatchMember(
                limit=lim,
                record=BudgetReservationRecord(
                    budget_limit_id=lim.budget_limit_id,
                    model_step_id=step_id,
                    model_attempt_id=attempt_id,
                    scope=lim.scope,
                    key=lim.key,
                    window=lim.window,
                    currency=lim.currency,
                    reserved_amount=Decimal("0.05"),
                    session_id="s-batch",
                    agent_name="assistant",
                    provider_name="scripted",
                    model="model",
                ),
            )
            for lim in (managed_monthly, eff_plain, managed_daily)
        )
        batch = await ledger.reserve_batch(members=members)
        assert batch.failure is not None and batch.failure.maximum == Decimal("0.001")
        batch_locks = [
            params[0] for sql, params in executed if sql == "SELECT pg_advisory_xact_lock(%s)"
        ]
        expected_limit_locks = [
            _budget_advisory_lock_key(lim)
            for lim in sorted(
                (managed_monthly, eff_plain, managed_daily),
                key=lambda item: item.budget_limit_id,
            )
        ]
        assert batch_locks == [
            _set_amount_advisory_lock_key("orders", "app-day"),
            _set_amount_advisory_lock_key("orders", "app-month"),
            *expected_limit_locks,
        ]
        batch_lock_indices = [
            i for i, (sql, _) in enumerate(executed) if sql == "SELECT pg_advisory_xact_lock(%s)"
        ]
        batch_read_indices = [
            i for i, (sql, _) in enumerate(executed) if "cayu_budget_set_amounts" in sql
        ]
        assert max(batch_lock_indices) < min(batch_read_indices)

    asyncio.run(main())


def test_sqlite_migration_186_to_187_adds_set_amounts_table(tmp_path) -> None:
    """Migrating SQLite from revision 186 to 187 creates cayu_budget_set_amounts."""

    db_path = tmp_path / "migrate_186.sqlite"
    bootstrap = SQLiteBudgetLedger(db_path, schema_mode=SchemaMode.CREATE)
    asyncio.run(bootstrap.close())

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE cayu_budget_set_amounts")
        conn.execute(
            "DELETE FROM cayu_schema_migrations WHERE revision >= ?",
            (SET_BUDGET_AMOUNT_REVISION,),
        )
        conn.execute(f"PRAGMA user_version = {SET_BUDGET_AMOUNT_REVISION - 1}")
        conn.commit()
    finally:
        conn.close()

    # Budget ledger in VALIDATE mode rejects a revision-186 database.
    with pytest.raises(SchemaTooOld):
        SQLiteBudgetLedger(db_path, schema_mode=SchemaMode.VALIDATE)

    # MIGRATE applies revision 187 cleanly and table works immediately.
    ledger = SQLiteBudgetLedger(db_path, schema_mode=SchemaMode.MIGRATE)

    async def verify() -> None:
        try:
            written, stored = await ledger._write_set_amount(
                "orders",
                "app-month",
                Decimal("42"),
                expected_revision=0,
                set_by="ada",
            )
            assert written and stored is not None
            assert stored.amount == Decimal("42")
            assert stored.revision == 1
        finally:
            await ledger.close()

    asyncio.run(verify())


def test_postgres_migration_186_to_187_adds_set_amounts_table(postgres_test_dsn: str) -> None:
    """Migrating PostgreSQL from revision 186 to 187 creates cayu_budget_set_amounts."""

    import psycopg

    async def main() -> None:
        # Bootstrap schema then step back to revision 186.
        bootstrap = PostgresBudgetLedger(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await bootstrap._ensure_ready()
        finally:
            await bootstrap.close()

        with psycopg.connect(postgres_test_dsn) as conn:
            conn.execute("DROP TABLE cayu_budget_set_amounts")
            conn.execute(
                "DELETE FROM cayu_schema_migrations WHERE revision >= %s",
                (SET_BUDGET_AMOUNT_REVISION,),
            )
            conn.commit()

        # VALIDATE mode rejects revision 186.
        validate_ledger = PostgresBudgetLedger(postgres_test_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(SchemaTooOld):
                await validate_ledger._read_set_amount("orders", "app-month")
        finally:
            await validate_ledger.close()

        # MIGRATE applies revision 187 and persists set amounts.
        migrated = PostgresBudgetLedger(postgres_test_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            written, stored = await migrated._write_set_amount(
                "orders",
                "app-month",
                Decimal("42"),
                expected_revision=0,
                set_by="ada",
            )
            assert written and stored is not None
            assert stored.amount == Decimal("42")
            assert stored.revision == 1
        finally:
            await migrated.close()

    asyncio.run(main())
