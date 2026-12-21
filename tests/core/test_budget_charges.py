"""Charges for model and search calls an application makes outside a Cayu provider."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu._fork_controller_errors import ForkControllerDenied
from cayu.budgets import (
    BillingIdentity,
    BudgetBinding,
    BudgetChargeConflict,
    BudgetChargeRefused,
    BudgetCharges,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetWindow,
    HostedToolUsageMetrics,
    InMemoryBudgetLedger,
    InMemoryBudgetStore,
    ModelPrice,
    PriceBook,
    UsageMetrics,
)
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.storage import (
    PostgresBudgetLedger,
    PostgresSessionStore,
    SQLiteBudgetLedger,
    SQLiteSessionStore,
)
from cayu.storage.migrations import SchemaMode

# One token costs one dollar and one search costs ten, so amounts read as counts.
BOOK = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted",
            model="searching",
            match="exact",
            input_per_million=Decimal(1_000_000),
            output_per_million=Decimal(1_000_000),
            web_search_per_thousand=Decimal(10_000),
        ),
        ModelPrice.fixed(
            provider_name="scripted",
            model="plain",
            match="exact",
            input_per_million=Decimal(1_000_000),
            output_per_million=Decimal(1_000_000),
        ),
    )
)
MONTH = BudgetWindow.calendar(period="month")
CALL = BudgetReservation(max_input_tokens=5, max_output_tokens=5, max_web_search_calls=2)
COST = Decimal(30)  # 10 tokens and 2 searches.
STEP = BudgetReservation(max_input_tokens=1, max_output_tokens=1)


def _limit(amount: int, **options: Any) -> BudgetLimit:
    """An app limit that reserves, as a hard cap does."""

    return BudgetLimit.usd(
        amount,
        **{"scope": "app", "window": MONTH, "pricing": BOOK, "reservation": STEP, **options},
    )


def _checked(amount: int, **options: Any) -> BudgetLimit:
    """An app limit that is only checked, like a managed ceiling."""

    return _limit(amount, reservation=None, **options)


def _usage(tokens: int = 4, searches: int = 1) -> UsageMetrics:
    return UsageMetrics(
        input_tokens=tokens,
        total_tokens=tokens,
        hosted_tools=HostedToolUsageMetrics(web_search_calls=searches),
    )


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 10, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


class Stores:
    """Stores that several apps share, as processes share one database."""

    def __init__(self, kind: str, tmp_path, dsn: str | None = None) -> None:
        self.clock = Clock()
        self.kind = kind
        self.path = tmp_path / "state.sqlite"
        self.dsn = dsn
        self.memory = InMemorySessionStore()
        self.memory_ledger = InMemoryBudgetLedger(clock=self.clock)

    def _stores(self) -> tuple[Any, Any]:
        if self.kind == "sqlite":
            return SQLiteSessionStore(self.path), SQLiteBudgetLedger(self.path, clock=self.clock)
        if self.kind == "postgres":
            # Each app opens its own pools, as a process does.
            return (
                PostgresSessionStore(self.dsn, max_size=2, schema_mode=SchemaMode.CREATE),
                PostgresBudgetLedger(
                    self.dsn, max_size=2, schema_mode=SchemaMode.CREATE, clock=self.clock
                ),
            )
        return self.memory, self.memory_ledger

    def skip_lease_expiry(self) -> None:
        if self.kind == "postgres":
            pytest.skip(
                "PostgreSQL expires leases by the database's clock, which a test can't move."
            )

    def app(self, *limits: BudgetLimit, tokens: int = 1, **options: Any) -> CayuApp:
        session_store, budget_ledger = self._stores()
        app = CayuApp(
            enable_logging=False,
            session_store=session_store,
            budget_ledger=budget_ledger,
            budget_policy=BudgetPolicy(limits=limits) if limits else None,
            clock=self.clock,
            **options,
        )
        usage = {"input_tokens": tokens, "output_tokens": 0}
        app.register_provider(
            ScriptedModelProvider(
                response_factory=lambda request: [
                    ModelStreamEvent.text_delta("ok"),
                    ModelStreamEvent.completed({"finish_reason": "stop", "usage": usage}),
                ],
                name="scripted",
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="searching"))
        return app


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def stores(request, tmp_path) -> Stores:
    dsn = request.getfixturevalue("postgres_test_dsn") if request.param == "postgres" else None
    return Stores(request.param, tmp_path, dsn)


async def _session(app: CayuApp, session_id: str = "s") -> list[Any]:
    request = RunRequest(
        agent_name="assistant", session_id=session_id, messages=[Message.text("user", "Hi")]
    )
    return [event async for event in app.run(request)]


async def _resume(app: CayuApp) -> list[Any]:
    request = ResumeRequest(session_id="s", messages=[Message.text("user", "Again")])
    return [event async for event in app.resume(request)]


async def _reserve(app: CayuApp, charge_id: str = "c", session_id: str = "s", **options: Any):
    return await BudgetCharges(app).reserve(
        session_id,
        charge_id,
        **{"provider_name": "scripted", "model": "searching", "allowance": CALL, **options},
    )


async def _held(app: CayuApp, charge) -> list[tuple[str, Decimal | None]]:
    records = [await app.budget_ledger.load_reservation(item) for item in charge.reservation_ids]
    return [(record.status, record.actual_amount) for record in records]


async def _events(app: CayuApp, event_type: EventType, session_id: str = "s") -> list[Any]:
    return [
        event
        for event in await app.session_store.load_events(session_id)
        if event.type is event_type
    ]


def test_a_charge_holds_its_worst_case_and_settles_what_was_used(stores) -> None:
    async def scenario() -> None:
        app = stores.app(_limit(100))
        await _session(app)
        charge = await _reserve(app)
        assert not charge.replayed and len(charge.reservation_ids) == 1
        record = await app.budget_ledger.load_reservation(charge.reservation_ids[0])
        assert record.reserved_amount == COST and record.dispatch_id is not None

        settled = await BudgetCharges(app).settle("s", "c", _usage())
        assert settled.outcome == "settled"
        # 4 tokens and 1 search.
        assert await _held(app, charge) == [("reconciled", Decimal(14))]
        cost = await app.get_session_cost("s", BOOK)
        # The run's own step cost 1.
        assert cost.total_cost == Decimal(15)
        assert (cost.auxiliary_attempts, cost.model_steps) == (1, 1)
        [line] = [item for item in cost.line_items if item.auxiliary_attempt]
        assert (line.web_search_calls, line.web_search_cost) == (1, Decimal(10))
        assert len(await _events(app, EventType.BUDGET_RESERVED)) == 2
        assert len(await _events(app, EventType.BUDGET_RECONCILED)) == 2

        # Settling again with the same usage changes nothing; other usage is refused.
        assert await BudgetCharges(app).settle("s", "c", _usage()) == settled
        with pytest.raises(BudgetChargeConflict, match="already settled"):
            await BudgetCharges(app).settle("s", "c", _usage(tokens=5))
        with pytest.raises(BudgetChargeConflict, match="already settled"):
            await BudgetCharges(app).release("s", "c", reason="never sent")
        assert (await app.get_session_cost("s", BOOK)).total_cost == Decimal(15)

    asyncio.run(scenario())


def test_charges_and_model_steps_share_one_cap(stores) -> None:
    async def scenario() -> None:
        app = stores.app(_limit(60), tokens=10)
        # The session's own step spent 10 of the 60.
        assert (await _session(app))[-1].type is EventType.SESSION_COMPLETED
        first = await _reserve(app, "first")
        with pytest.raises(BudgetChargeRefused, match="70"):
            await _reserve(app, "second")
        # The refusal left nothing held, and the id can be used again.
        await BudgetCharges(app).settle("s", "first", _usage(tokens=8, searches=1))
        assert await _held(app, first) == [("reconciled", Decimal(18))]
        second = await _reserve(app, "second")
        await BudgetCharges(app).settle("s", "second", _usage(tokens=12, searches=2))
        assert await _held(app, second) == [("reconciled", Decimal(32))]
        # 10 + 18 + 32 reaches the cap, so the next model step is refused.
        assert (await _resume(app))[-1].type is EventType.SESSION_INTERRUPTED

    asyncio.run(scenario())


def test_a_limit_without_a_reservation_is_checked_as_it_is_for_a_model_step(stores) -> None:
    async def scenario() -> None:
        app = stores.app(_checked(20), tokens=10)
        await _session(app)
        charge = await _reserve(app)
        assert charge.reservation_ids == ()
        await BudgetCharges(app).settle("s", "c", _usage(tokens=10, searches=0))
        with pytest.raises(BudgetChargeRefused, match="Budget reached"):
            await _reserve(app, "next")

    asyncio.run(scenario())


def test_two_processes_admit_exactly_what_the_cap_has_room_for(stores) -> None:
    async def scenario() -> None:
        apps = [stores.app(_limit(50)), stores.app(_limit(50))]
        await _session(apps[0])
        results = await asyncio.gather(
            _reserve(apps[0], "one"), _reserve(apps[1], "two"), return_exceptions=True
        )
        assert sorted(type(item).__name__ for item in results) == [
            "BudgetCharge",
            "BudgetChargeRefused",
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("held", [True, False])
def test_one_charge_id_reserved_twice_at_once_has_one_owner(stores, held, monkeypatch) -> None:
    both_looked = asyncio.Barrier(2)
    look = BudgetCharges._record

    async def record(self, *args):
        found = await look(self, *args)
        await both_looked.wait()
        return found

    monkeypatch.setattr(BudgetCharges, "_record", record)

    async def scenario() -> None:
        limits = (_limit(500),) if held else ()
        apps = [stores.app(*limits), stores.app(*limits)]
        await _session(apps[0])
        first, second = await asyncio.gather(_reserve(apps[0]), _reserve(apps[1]))
        assert first.reservation_ids == second.reservation_ids
        assert [first.replayed, second.replayed].count(True) == 1
        monkeypatch.setattr(BudgetCharges, "_record", look)
        if held:
            # Only 30 of the 500 is held: a charge for the rest is admitted.
            big = BudgetReservation(max_input_tokens=468, max_output_tokens=0)
            assert not (await _reserve(apps[0], "rest", allowance=big)).replayed

    asyncio.run(scenario())


def test_a_crash_between_reserve_and_settle_keeps_the_amount_held(stores) -> None:
    async def scenario() -> None:
        limit = _limit(50)
        app = stores.app(limit)
        await _session(app)
        charge = await _reserve(app)
        # The process is gone, and the ledger's reservation lease has long expired.
        stores.clock.now += timedelta(days=2)
        restarted = stores.app(limit)
        with pytest.raises(BudgetChargeRefused):
            await _reserve(restarted, "other")
        assert await BudgetCharges(restarted).recover("s") == (charge,)

        replay = await _reserve(restarted)
        assert replay.replayed and replay.reservation_ids == charge.reservation_ids
        with pytest.raises(BudgetChargeConflict, match="different call"):
            await _reserve(restarted, model="plain", allowance=CALL)

        await BudgetCharges(restarted).abandon("s", "c", reason="the response was lost")
        assert await _held(restarted, charge) == [("reconciled", COST)]
        # Reports count the same worst case the ledger charged (the run's step cost 1).
        assert (await restarted.get_session_cost("s", BOOK)).total_cost == COST + 1
        assert await BudgetCharges(restarted).recover("s") == ()

    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["settled", "abandoned", "released"])
def test_a_crash_after_the_outcome_is_recorded_is_finished_by_recover(
    stores, outcome, monkeypatch
) -> None:
    async def scenario() -> None:
        limit = _limit(50)
        app = stores.app(limit)
        await _session(app)
        charge = await _reserve(app)
        charges = BudgetCharges(app)

        async def crash(*args: Any, **kwargs: Any) -> None:
            raise ConnectionError("the process died")

        monkeypatch.setattr(charges, "_settle_ledger", crash)
        with pytest.raises(ConnectionError):
            if outcome == "settled":
                await charges.settle("s", "c", _usage())
            else:
                end = charges.abandon if outcome == "abandoned" else charges.release
                await end("s", "c", reason="gone")
        assert await _held(app, charge) == [("active", None)]

        restarted = stores.app(limit)
        assert await BudgetCharges(restarted).recover("s") == ()
        assert await _held(restarted, charge) == [
            {
                "settled": ("reconciled", Decimal(14)),
                "abandoned": ("reconciled", COST),
                "released": ("released", None),
            }[outcome]
        ]
        assert not await restarted.budget_ledger.list_pending_settlements()

    asyncio.run(scenario())


def test_a_crash_before_the_charge_is_recorded_lets_the_hold_expire(stores, monkeypatch) -> None:
    stores.skip_lease_expiry()

    async def scenario() -> None:
        limit = _limit(50)
        app = stores.app(limit)
        await _session(app)
        charges = BudgetCharges(app)

        async def crash(*args: Any, **kwargs: Any) -> None:
            raise asyncio.CancelledError

        # Neither the record nor the cleanup happens, as when the process is killed.
        monkeypatch.setattr(charges, "_emit_once", crash)
        monkeypatch.setattr(charges, "_drop", crash)
        with pytest.raises(asyncio.CancelledError):
            await charges.reserve(
                "s", "c", provider_name="scripted", model="searching", allowance=CALL
            )
        restarted = stores.app(limit)
        with pytest.raises(BudgetChargeRefused):
            await _reserve(restarted)
        stores.clock.now += timedelta(hours=2)
        assert not (await _reserve(restarted)).replayed

    asyncio.run(scenario())


def test_a_released_charge_costs_nothing(stores) -> None:
    async def scenario() -> None:
        app = stores.app(_limit(50))
        await _session(app)
        charge = await _reserve(app)
        await BudgetCharges(app).release("s", "c", reason="the request was never sent")
        assert await _held(app, charge) == [("released", None)]
        assert (await app.get_session_cost("s", BOOK)).total_cost == 1
        with pytest.raises(BudgetChargeConflict, match="already released"):
            await BudgetCharges(app).settle("s", "c", _usage())
        assert not (await _reserve(app, "next")).replayed

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"unbounded_web_search": True}, "no bound on the call's web searches"),
        ({"model": "plain"}, "cannot price hosted web searches"),
        ({"model": "unknown"}, "no matching model pricing"),
    ],
)
def test_a_call_no_one_can_price_needs_a_limit_that_allows_it(options, message, tmp_path) -> None:
    async def scenario() -> None:
        stores = Stores("memory", tmp_path)
        app = stores.app()
        await _session(app)
        for strict in (_limit(100), _checked(100)):
            app.budget_policy = BudgetPolicy(limits=(strict,))
            with pytest.raises(BudgetChargeRefused, match=message):
                await _reserve(app, **options)
        assert await BudgetCharges(app).recover("s") == ()

        app.budget_policy = BudgetPolicy(limits=(_checked(100, allow_unpriced=True),))
        charge = await _reserve(app, **options)
        assert charge.reservation_ids == ()
        await BudgetCharges(app).settle("s", "c", _usage())

    asyncio.run(scenario())


def test_a_charge_without_budgets_is_still_recorded(stores) -> None:
    async def scenario() -> None:
        app = stores.app()
        await _session(app)
        charge = await _reserve(app)
        assert charge.reservation_ids == ()
        assert await BudgetCharges(app).recover("s") == (charge,)
        await BudgetCharges(app).settle("s", "c", _usage())
        assert (await app.get_session_cost("s", BOOK)).total_cost == 15
        # The same id in another session is another charge.
        await _session(app, "t")
        assert not (await _reserve(app, session_id="t")).replayed
        with pytest.raises(KeyError):
            await BudgetCharges(app).settle("missing", "c", _usage())
        with pytest.raises(KeyError):
            await BudgetCharges(app).settle("s", "missing", _usage())

    asyncio.run(scenario())


def test_a_crash_before_the_hold_is_permanent_leaves_a_charge_to_release(
    stores, monkeypatch
) -> None:
    """The record is written, but ``reserve`` never returned, so nothing was sent."""

    stores.skip_lease_expiry()

    async def scenario() -> None:
        app = stores.app(_limit(50))
        await _session(app)
        charges = BudgetCharges(app)

        async def crash(*args: Any, **kwargs: Any) -> None:
            raise ConnectionError("the process died")

        monkeypatch.setattr(charges, "_hold", crash)
        with pytest.raises(ConnectionError):
            await charges.reserve(
                "s", "c", provider_name="scripted", model="searching", allowance=CALL
            )
        stores.clock.now += timedelta(hours=2)
        restarted = stores.app(_limit(50))
        # The lease ran out, so another charge takes the room and expires the first.
        assert not (await _reserve(restarted, "other")).replayed
        with pytest.raises(BudgetChargeRefused, match="lost its reservation"):
            await _reserve(restarted)
        recovered = await BudgetCharges(restarted).recover("s")
        assert {charge.id for charge in recovered} == {"c", "other"}
        await BudgetCharges(restarted).release("s", "c", reason="never returned to the caller")
        assert [charge.id for charge in await BudgetCharges(restarted).recover("s")] == ["other"]

    asyncio.run(scenario())


def test_a_crash_before_the_ledgers_audit_event_is_published_by_recover(
    stores, monkeypatch
) -> None:
    async def scenario() -> None:
        app = stores.app(_limit(50))
        await _session(app)
        charge = await _reserve(app)

        async def crash(*args: Any, **kwargs: Any) -> None:
            raise ConnectionError("the process died")

        monkeypatch.setattr(app._run_limit_controller, "recover_pending_budget_settlements", crash)
        with pytest.raises(ConnectionError):
            await BudgetCharges(app).settle("s", "c", _usage())
        assert await _held(app, charge) == [("reconciled", Decimal(14))]
        restarted = stores.app(_limit(50))
        assert await restarted.budget_ledger.list_pending_settlements()
        assert await BudgetCharges(restarted).recover("s") == ()
        assert not await restarted.budget_ledger.list_pending_settlements()
        assert len(await _events(restarted, EventType.BUDGET_RECONCILED)) == 2

    asyncio.run(scenario())


def test_a_charge_settles_by_the_limits_that_admitted_it(stores, monkeypatch) -> None:
    """Whatever changed since: the limits, the prices, or the host's permission to run."""

    async def scenario() -> None:
        app = stores.app()
        await _session(app)
        app.budget_policy = BudgetPolicy(limits=(_limit(100), _limit(90)))
        charge = await _reserve(app)
        assert len(charge.reservation_ids) == 2

        async def revoked(session: Any) -> None:
            raise ForkControllerDenied("The controller is gone.")

        restarted = stores.app()
        monkeypatch.setattr(restarted._run_limit_controller, "fork_lineage_budget_limits", revoked)
        await BudgetCharges(restarted).settle("s", "c", _usage())
        assert await _held(restarted, charge) == [("reconciled", Decimal(14))] * 2

    asyncio.run(scenario())


def test_a_charge_settles_at_the_price_of_the_model_the_provider_reports(stores) -> None:
    async def scenario() -> None:
        app = stores.app(_limit(50))
        await _session(app)
        charge = await _reserve(app)
        usage = UsageMetrics(model="plain", input_tokens=4, total_tokens=4)
        await BudgetCharges(app).settle("s", "c", usage)
        assert await _held(app, charge) == [("reconciled", Decimal(4))]
        # The session's own step cost 1.
        assert (await app.get_session_cost("s", BOOK)).total_cost == Decimal(5)

    asyncio.run(scenario())


def test_a_binding_the_call_must_meet_is_priced_held_and_settled(tmp_path) -> None:
    class Receiver:
        async def resolve_budget_binding(self, *, request: object) -> BudgetBinding:
            return BudgetBinding(
                binding_id="binding-1",
                application_scope="app",
                initiator="principal-1",
                sponsor="sponsor-1",
                purpose="model-step",
                root_budget_id="s",
                limits=(_limit(100, scope="causal", key="s", window=None),),
                ledger_owner="ledger-1",
                receiver_id="receiver-1",
                receiver_generation=1,
                allowance=16,
                retention_policy="conservative",
                settlement_policy="exact-or-conservative",
                provider_name="scripted",
                model="searching",
            )

    async def scenario() -> None:
        app = Stores("memory", tmp_path).app(
            budget_binding_receiver=Receiver(), enable_common_root_budget_binding=True
        )
        await _session(app)
        with pytest.raises(BudgetChargeRefused, match="no bound"):
            await _reserve(app, unbounded_web_search=True)
        charge = await _reserve(app)
        assert await _held(app, charge) == [("active", None)]
        await BudgetCharges(app).settle("s", "c", _usage())
        assert await _held(app, charge) == [("reconciled", Decimal(14))]

    asyncio.run(scenario())


def test_the_applications_shared_budget_store_is_what_a_charge_is_checked_against(
    tmp_path,
) -> None:
    async def scenario() -> None:
        shared = InMemoryBudgetStore()
        first = Stores("memory", tmp_path).app(_checked(45), tokens=45, budget_store=shared)
        second = Stores("memory", tmp_path).app(budget_store=shared)
        await _session(second)
        await _session(first)
        second.budget_policy = BudgetPolicy(limits=(_checked(45),))
        with pytest.raises(BudgetChargeRefused, match="Budget reached"):
            await _reserve(second)

    asyncio.run(scenario())


def test_a_spent_limit_refuses_even_when_it_allows_unpriced_calls(tmp_path) -> None:
    async def scenario() -> None:
        app = Stores("memory", tmp_path).app(_checked(10, allow_unpriced=True), tokens=10)
        await _session(app)
        with pytest.raises(BudgetChargeRefused, match="Budget reached"):
            await _reserve(app, unbounded_web_search=True)

    asyncio.run(scenario())


def test_a_released_call_needs_no_price_anywhere(tmp_path) -> None:
    async def scenario() -> None:
        app = Stores("memory", tmp_path).app()
        cap = BudgetLimit.usd(50, pricing=BOOK)
        request = RunRequest(
            agent_name="assistant",
            session_id="s",
            messages=[Message.text("user", "Hi")],
            budget_limits=(cap,),
        )
        async for _ in app.run(request):
            pass
        await _reserve(app, provider_name="other", model="sdk-model")
        await BudgetCharges(app).release("s", "c", reason="the request was never sent")
        again = ResumeRequest(
            session_id="s", messages=[Message.text("user", "Again")], budget_limits=(cap,)
        )
        events = [event async for event in app.resume(again)]
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload

    asyncio.run(scenario())


def test_a_refusal_by_a_later_limit_publishes_the_first_ones_release(stores) -> None:
    async def scenario() -> None:
        app = stores.app(_limit(100), _limit(20))
        await _session(app)
        with pytest.raises(BudgetChargeRefused, match="> 20"):
            await _reserve(app)
        assert not await app.budget_ledger.list_pending_settlements()
        assert len(await _events(app, EventType.BUDGET_RESERVATION_RELEASED)) == 1

    asyncio.run(scenario())


def test_usage_with_a_billing_identity_settles(stores) -> None:
    async def scenario() -> None:
        app = stores.app(_limit(50))
        await _session(app)
        charge = await _reserve(app)
        identity = BillingIdentity(provider_name="scripted", resource_id="searching")
        usage = _usage().model_copy(update={"billing_identity": identity})
        for _ in range(2):
            await BudgetCharges(app).settle("s", "c", usage)
        assert (await _held(app, charge))[0][0] == "reconciled"

    asyncio.run(scenario())
