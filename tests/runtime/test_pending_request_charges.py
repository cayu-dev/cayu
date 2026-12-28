"""A call whose charge is pending counts in full, and at its charge once that is read."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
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
    BudgetLedger,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetReservationRecord,
    BudgetReservationResult,
    BudgetWindow,
    InMemoryBudgetLedger,
    ModelPrice,
    PendingRequestCharge,
    PriceBook,
    RequestCharge,
    RunLimits,
)
from cayu.budgets._batch import BudgetBatchMember
from cayu.budgets._pending_charges import ChargeOutcome, PendingCharge
from cayu.budgets.base import _effective_budget_limits
from cayu.budgets.request_charge_reads import RequestChargeSettlement
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.evals import ScriptedModelProvider
from cayu.execution_units import ModelAttemptIdentity
from cayu.providers import (
    GatewayProvider,
    HttpxGatewayTransport,
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._budget_preview import first_step_refusal
from cayu.runtime._pending_request_charges import PendingRequestCharges
from cayu.sessions import ModelFailoverPolicy, ModelTarget
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import CompactSessionRequest
from cayu.storage import (
    PostgresBudgetLedger,
    PostgresSessionStore,
    SQLiteBudgetLedger,
    SQLiteSessionStore,
)
from cayu.storage.migrations import SchemaMode
from cayu.tools import AuxiliaryInferencePolicy, InferenceLimits

USAGE = {"input_tokens": 10, "output_tokens": 5}
RESERVED = Decimal("0.002")
BOUNDS = InferenceLimits(max_input_tokens=1000, max_output_tokens=1000, timeout_seconds=60)
PRICES = PriceBook(
    prices=tuple(
        ModelPrice.fixed(
            provider_name=name, model="model", input_per_million=1, output_per_million=1
        )
        for name in ("scripted", "cayu_gateway", "reseller", "first")
    )
)


def limit(cap: str = "0.005", **options: Any) -> BudgetLimit:
    return BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal(cap),
        pricing=PRICES,
        reservation=BudgetReservation(
            max_input_tokens=1000, max_output_tokens=1000, settle="reported"
        ),
        **options,
    )


def pending(
    number: int, *, call: bool = False, usage: dict[str, int] | None = None
) -> list[ModelStreamEvent]:
    first = (
        ModelStreamEvent.tool_call(name="summarize", id="1", arguments={})
        if call
        else ModelStreamEvent.text_delta("ok")
    )
    payload = {
        "finish_reason": "stop",
        "usage": usage or USAGE,
        "request_charge": PendingRequestCharge(f"r{number}").payload(),
    }
    return [first, ModelStreamEvent.completed(payload)]


class Provider(ScriptedModelProvider):
    """Answers with pending charges, and says later what ``charges`` holds."""

    reports_request_charge = True

    def __init__(
        self, *batches: Any, charges: dict[str, Any] | None = None, name: str = "scripted"
    ) -> None:
        super().__init__(list(batches) or [pending(number) for number in range(9)])
        self.name = name
        self.charges = charges or {}
        self.asked: list[str] = []
        self.together: asyncio.Barrier | None = None

    async def read_request_charge(self, request_id: str) -> Any:
        self.asked.append(request_id)
        if (together := self.together) is not None:
            # Only this read: which worker still asks after it is up to the race.
            self.together = None
            await together.wait()
        charge = self.charges.get(request_id, PendingRequestCharge(request_id))
        if isinstance(charge, Exception):
            raise charge
        return RequestCharge(Decimal(charge)) if isinstance(charge, str) else charge


class Worker:
    """One process on its own connections."""

    def __init__(self, database: str, provider: Any, *limits: BudgetLimit, **agent: Any) -> None:
        self.store: Any
        self.ledger: BudgetLedger
        if database == "memory":
            self.store, self.ledger = InMemorySessionStore(), InMemoryBudgetLedger()
        elif database.startswith("sqlite:"):
            path = database.removeprefix("sqlite:")
            self.store, self.ledger = SQLiteSessionStore(path), SQLiteBudgetLedger(path)
        else:
            self.store = PostgresSessionStore(database, schema_mode=SchemaMode.CREATE)
            self.ledger = PostgresBudgetLedger(database, schema_mode=SchemaMode.CREATE)
        self.provider = provider
        self.app = CayuApp(
            session_store=self.store,
            budget_ledger=self.ledger,
            enable_logging=False,
            budget_policy=BudgetPolicy(limits=limits or (limit(),)),
        )
        self.app.register_provider(provider, default=True)
        self.app.register_agent(AgentSpec(name="assistant", model="model"), **agent)

    async def run(self, session_id: str, *messages: Message, **options: Any) -> str | None:
        """Why the run was refused, or ``None`` when it completed."""

        request = RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=list(messages) or [Message.text("user", "go")],
            **options,
        )
        events = [event async for event in self.app.run(request)]
        refused = [e for e in events if e.type is EventType.BUDGET_RESERVATION_FAILED]
        assert refused or events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
        return refused[0].payload["message"] if refused else None

    async def used(self) -> Decimal:
        [total] = (await self.ledger.total_reservations(scope="app", key=None)).limits
        # The list says of each call what the total counts for it.
        page = await self.ledger.list_reservations(scope="app", key=None)
        assert sum(entry.counted for entry in page.entries) == total.counted
        return total.counted

    async def close(self) -> None:
        await self.app.aclose()
        for owner in (self.ledger, self.store):
            if (close := getattr(owner, "close", None)) is not None:
                await close()


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def database(request, tmp_path) -> str:
    if request.param == "postgres":
        return request.getfixturevalue("postgres_test_dsn")
    return "memory" if request.param == "memory" else f"sqlite:{tmp_path / 'state.sqlite'}"


def on(worker: Worker, scenario: Any) -> None:
    async def main() -> None:
        try:
            await scenario(worker)
        finally:
            await worker.close()

    asyncio.run(main())


def test_the_charges_are_read_when_a_call_has_no_room(database) -> None:
    provider = Provider(charges={"r0": "0.0005", "r1": "0.0001"})

    async def scenario(worker: Worker) -> None:
        assert await worker.run("s0") is None and await worker.run("s1") is None
        assert await worker.used() == 2 * RESERVED and not provider.asked
        # The third needs 0.001 more than is left. The oldest charge alone makes that room.
        assert await worker.run("s2") is None
        assert provider.asked == ["r0"]
        assert await worker.used() == Decimal("0.0005") + 2 * RESERVED
        assert await worker.run("s3") is None
        assert provider.asked == ["r0", "r1"]
        assert await worker.used() == Decimal("0.0006") + 2 * RESERVED

    on(Worker(database, provider), scenario)


def test_a_budget_asked_about_a_run_that_is_not_started_reads_the_charges_too(database) -> None:
    provider = Provider()

    async def scenario(worker: Worker) -> None:
        async def refusal() -> str | None:
            return await first_step_refusal(
                worker.app._run_limit_controller,
                policy=worker.app.budget_policy,
                cap=None,
                session_id="s2",
                agent_name="assistant",
                causal_budget_id="s2",
                provider=provider,
                provider_name="scripted",
                request=ModelRequest(model="model", messages=[]),
            )

        assert await worker.run("s0") is None and await refusal() is None
        assert await worker.run("s1") is None and not provider.asked
        assert "a step can cost" in (await refusal() or "")
        assert provider.asked == ["r0", "r1"]
        provider.charges = {"r0": "0.0005"}
        assert await refusal() is None
        assert provider.asked == ["r0", "r1", "r0"]
        assert await worker.used() == Decimal("0.0005") + RESERVED

    on(Worker(database, provider), scenario)


def test_a_settlement_stays_as_an_older_release_reads_it(database) -> None:
    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        [event] = [
            e for e in await worker.store.load_events("s0") if e.type is EventType.BUDGET_RECONCILED
        ]
        record = await worker.ledger.load_reservation(event.payload["reservation_id"])
        settlement = await worker.ledger.load_settlement(event.payload["settlement_id"])
        assert record is not None and settlement is not None
        assert "still pending" in str(record.reason) and record.actual_amount == RESERVED
        await worker.run("s1")
        await worker.run("s2")
        assert await worker.used() == Decimal("0.0005") + 2 * RESERVED
        assert await worker.ledger.load_reservation(record.reservation_id) == record
        assert await worker.ledger.load_settlement(settlement.settlement_id) == settlement

    on(Worker(database, Provider(charges={"r0": "0.0005"})), scenario)


@pytest.mark.parametrize(
    ("charges", "asked", "again"),
    [
        # Not yet: ask about the next one, and about both at the next refusal.
        pytest.param({}, ["r0", "r1"], ["r0", "r1"], id="still-pending"),
        # Never, or not in the limit's currency: settled in full, and not asked again.
        pytest.param({"r0": None}, ["r0", "r1"], ["r1"], id="never"),
        pytest.param(
            {"r0": RequestCharge(Decimal("0.0001"), "EUR")}, ["r0", "r1"], ["r1"], id="currency"
        ),
        # No answer: that provider isn't asked about the next one.
        pytest.param({"r0": TimeoutError()}, ["r0"], ["r0"], id="no-answer"),
        pytest.param(
            {"r0": ModelProviderError("no", provider="scripted", status_code=401)},
            ["r0"],
            ["r0"],
            id="refused-key",
        ),
    ],
)
def test_what_a_read_without_a_charge_does(database, charges, asked, again) -> None:
    provider = Provider(charges=charges)

    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        await worker.run("s1")
        message = await worker.run("s2")
        assert provider.asked == asked
        held = RESERVED * len(set(again)) if len(asked) > 1 else 2 * RESERVED
        assert message is not None and f"still pending hold {held} USD" in message
        assert await worker.used() == 2 * RESERVED and len(provider.requests) == 2
        assert await worker.run("s3") is not None
        assert provider.asked == [*asked, *again]

    on(Worker(database, provider), scenario)


def test_a_charge_above_the_reservation_counts_as_it_is(database) -> None:
    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        await worker.run("s1")
        assert await worker.run("s2") is not None
        assert await worker.used() == Decimal("0.009")

    on(Worker(database, Provider(charges={"r0": "0.007"})), scenario)


@pytest.mark.parametrize("database", ["sqlite", "postgres"], indirect=True)
def test_two_workers_that_read_one_charge_count_it_once(database) -> None:
    async def main() -> None:
        # Both have the charge of the first call, which makes room for one more.
        providers = [Provider(charges={"r0": "0.0005", "r1": None}) for _ in range(2)]
        workers = [Worker(database, provider) for provider in providers]
        try:
            await workers[0].run("s0")
            await workers[0].run("s1")
            # Neither gets its answer before both have asked about the first call.
            barrier = asyncio.Barrier(2)
            for provider in providers:
                provider.together = barrier
            results = await asyncio.gather(*(w.run(f"t{i}") for i, w in enumerate(workers)))
            assert sorted(result is None for result in results) == [False, True]
            assert await workers[0].used() == Decimal("0.0005") + 2 * RESERVED
        finally:
            for worker in workers:
                await worker.close()

    asyncio.run(main())


@pytest.mark.parametrize(
    ("before", "charge", "admitted", "used"),
    [
        # Refused by the total from before the correction, so it tries once more.
        (2, "0", True, "0.004"),
        (2, "0.0035", False, "0.0055"),
        # It had its place before the dear charge came.
        (1, "0.0045", True, "0.0065"),
    ],
)
@pytest.mark.parametrize("database", ["postgres"], indirect=True)
def test_a_correction_while_another_worker_reserves(
    database, monkeypatch, before, charge, admitted, used
) -> None:
    async def main() -> None:
        workers = [Worker(database, Provider()) for _ in range(2)]
        try:
            for number in range(before):
                await workers[0].run(f"s{number}")
            [own] = _effective_budget_limits((limit(),), identity_namespace="app_policy")
            first = (await workers[0].ledger._pending_charges(own))[0]
            ledger: Any = workers[1].ledger
            total, corrected = ledger._used_amount, []

            async def used_amount(*args: Any, **options: Any) -> Decimal:
                # The other worker's correction lands inside this reservation.
                amount = await total(*args, **options)
                if not corrected:
                    corrected.append(amount)
                    await workers[0].ledger._settle_pending_charge(
                        reservation_id=first.reservation_id,
                        request_id=first.request_id,
                        amount=Decimal(charge),
                        outcome="reported",
                    )
                return amount

            monkeypatch.setattr(ledger, "_used_amount", used_amount)
            assert (await workers[1].run("t") is None) is admitted
            assert corrected == [before * RESERVED]
            assert await workers[0].used() == Decimal(used)
        finally:
            for worker in workers:
                await worker.close()

    asyncio.run(main())


def test_a_provider_without_an_answer_does_not_hide_anothers_charge(monkeypatch) -> None:
    async def main() -> None:
        ledger = InMemoryBudgetLedger()
        down, up = Provider(charges={"r0": TimeoutError()}), Provider(charges={"r2": "0"})
        settled = []

        async def calls(limit: Any) -> tuple[PendingCharge, ...]:
            names = ("down", "down", "gone", "up")
            return tuple(
                PendingCharge(f"b{n}", f"r{n if name != 'up' else 2}", name, RESERVED)
                for n, name in enumerate(names)
            )

        async def settle(
            *, reservation_id: str, request_id: str, amount: Decimal, outcome: ChargeOutcome
        ) -> RequestChargeSettlement:
            settled.append(request_id)
            return RequestChargeSettlement(changed=True, amount=amount, outcome=outcome)

        async def renew() -> None:
            return None

        monkeypatch.setattr(ledger, "_pending_charges", calls)
        monkeypatch.setattr(ledger, "_settle_pending_charge", settle)
        charges = PendingRequestCharges(ledger, {"down": down, "up": up}.get)
        [own] = _effective_budget_limits((limit(),), identity_namespace="app_policy")
        refusal: Any = SimpleNamespace(actual=Decimal("0.006"), maximum=Decimal("0.005"))
        assert await charges.make_room(own, refusal.actual - refusal.maximum, renew=renew)
        assert (down.asked, up.asked, settled) == (["r0"], ["r2"], ["r2"])

    asyncio.run(main())


def test_the_request_is_kept_before_the_completion_is_stored(database, monkeypatch) -> None:
    async def scenario(worker: Worker) -> None:
        keep, seen = type(worker.ledger)._keep_pending_charge, []

        async def kept(ledger, **values: Any) -> None:
            types = {event.type for event in await worker.store.load_events("s0")}
            seen.append(EventType.MODEL_COMPLETED in types)
            await keep(ledger, **values)
            if len(seen) == 1:
                [record] = await worker.ledger._scan_reservation_records(session_id="s0")
                # Until the call has settled, its reservation counts and nobody asks.
                [own] = _effective_budget_limits((limit(),), identity_namespace="app_policy")
                assert record.status == "active"
                assert await worker.ledger._pending_charges(own) == ()

        monkeypatch.setattr(type(worker.ledger), "_keep_pending_charge", kept)
        await worker.run("s0")
        # Before it is stored. The run settles once the event is there.
        assert seen == [False]

    on(Worker(database, Provider()), scenario)


def test_a_reference_that_cannot_be_kept_costs_only_the_correction(database, monkeypatch) -> None:
    async def scenario(worker: Worker) -> None:
        async def broken(ledger, **values: Any) -> None:
            raise RuntimeError("disk")

        monkeypatch.setattr(type(worker.ledger), "_keep_pending_charge", broken)
        assert await worker.run("s0") is None and await worker.run("s1") is None
        message = await worker.run("s2")
        assert message is not None and "still pending" not in message
        assert not worker.provider.asked

    on(Worker(database, Provider(charges={"r0": "0"})), scenario)


@pytest.mark.parametrize("database", ["sqlite", "postgres"], indirect=True)
def test_a_new_process_reads_what_another_left(database) -> None:
    async def main() -> None:
        first = Worker(database, Provider())
        await first.run("s0")
        await first.run("s1")
        await first.close()
        provider = Provider(charges={"r0": "0"})
        second = Worker(database, provider)
        try:
            assert await second.run("s2") is None and provider.asked == ["r0"]
        finally:
            await second.close()

    asyncio.run(main())


def test_only_the_window_that_has_no_room_is_read(database) -> None:
    provider = Provider(charges={"r0": "0", "r1": "0", "r2": "0"})
    day = limit(window=BudgetWindow.rolling(seconds=60))

    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        await worker.run("s1")
        [own] = _effective_budget_limits((day,), identity_namespace="app_policy")
        assert len(await worker.ledger._pending_charges(own)) == 2
        later = datetime.now(UTC) + timedelta(hours=1)

        async def database_now(cur: Any) -> datetime:
            return later

        ledger: Any = worker.ledger
        ledger._clock = lambda: later
        if isinstance(ledger, PostgresBudgetLedger):
            ledger._budget_database_now = database_now  # type: ignore[method-assign]
        assert await worker.ledger._pending_charges(own) == ()
        if isinstance(ledger, PostgresBudgetLedger):
            # Admission judges a window by the clock a ledger was given, so this does too.
            ledger._clock_is_injected = True
            ledger._clock = lambda: datetime.now(UTC)
            assert len(await worker.ledger._pending_charges(own)) == 2

    on(Worker(database, provider, day), scenario)


class Summarize(Tool):
    spec = ToolSpec(
        name="summarize",
        description="Ask the model",
        input_schema={"type": "object"},
        auxiliary_inference=AuxiliaryInferencePolicy(limits=BOUNDS, purposes=("tool.summary",)),
    )

    async def run(self, ctx, args):
        request = ModelRequest(model="model", messages=[Message.text("user", "nested")])
        await ctx.inference.invoke(request, purpose="tool.summary", limits=BOUNDS)
        return ToolResult(content="done")


class Reseller(Provider):
    """Registered under its own name, with the prices of another provider."""

    billing_provider_name = "cayu_gateway"

    async def billing_identity_for_request(self, request: ModelRequest) -> None:
        return None


class Down(Provider):
    async def stream(self, request: ModelRequest):
        raise ModelProviderError("down", provider="first", status_code=503, retryable=True)
        yield  # an async generator


@pytest.mark.parametrize("vendor", [False, True], ids=["alone", "beside-the-vendor"])
@pytest.mark.parametrize("work", ["step", "tool", "automatic", "explicit", "failover"])
def test_the_provider_that_made_the_call_is_asked(database, work, vendor) -> None:
    calls = {"tool": 3, "automatic": 2, "explicit": 2}.get(work, 1)
    charges = {f"r{number}": "0.0001" for number in range(calls)}
    batches = [pending(0, call=True), pending(1), pending(2)] if work == "tool" else []
    reseller = Reseller(*batches, charges=charges, name="reseller")
    # It would say "never" about a call it hasn't made, and that would stay.
    other = Provider(charges=dict.fromkeys(charges), name="cayu_gateway")
    agent: dict[str, Any] = {"tools": [Summarize()]} if work == "tool" else {}
    if work in ("automatic", "explicit"):
        agent["context_policy"] = CheckpointCompactionContextPolicy(
            compactor=ModelCompactor(provider=reseller, model="model"),
            max_user_turns=1,
            compact_after_messages=100 if work == "explicit" else 2,
        )
    first: Provider = reseller
    request: dict[str, Any] = {}
    if work == "failover":
        first = Down(name="first")
        request["failover"] = ModelFailoverPolicy(
            fallbacks=(ModelTarget(provider_name="reseller", model="model"),),
            max_total_attempts=2,
        )
        request["retry_policy"] = RetryPolicy(max_attempts=1)

    async def scenario(worker: Worker) -> None:
        for provider in (reseller, other):
            if provider is not first and (provider is reseller or vendor):
                worker.app.register_provider(provider)
        messages = [
            Message.text("user", "old"),
            Message.text("assistant", "old answer"),
            Message.text("user", "current"),
        ]
        await worker.run("s0", *messages, **request)
        if work == "explicit":
            session = await worker.store.load("s0")
            compact = CompactSessionRequest(
                session_id="s0",
                idempotency_key="compact",
                expected_run_epoch=session.run_epoch,
                expected_transcript_cursor=len(await worker.store.load_transcript("s0")),
            )
            async for _ in worker.app.compact_session(compact):
                pass
        assert len(reseller.requests) == calls and not other.requests
        # A failed attempt has no completion, so it stays held in full.
        failed = RESERVED if work == "failover" else Decimal("0")
        assert await worker.used() == failed + calls * RESERVED
        [own] = _effective_budget_limits((limit("1"),), identity_namespace="app_policy")
        kept = await worker.ledger._pending_charges(own)
        assert [call.provider_name for call in kept] == ["reseller"] * calls
        full = BudgetReservationResult.model_construct(actual=Decimal(2), maximum=Decimal(1))

        async def renew() -> None:
            return None

        registry = worker.app._run_limit_controller._pending_charges
        assert await registry.make_room(own, full.actual - full.maximum, renew=renew)
        assert not other.asked and len(reseller.asked) == calls
        assert await worker.used() == failed + calls * Decimal("0.0001")

    on(Worker(database, first, limit("1"), **agent), scenario)


def test_nobody_else_is_asked_when_the_provider_is_gone(database) -> None:
    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        [own] = _effective_budget_limits((limit(),), identity_namespace="app_policy")
        other = Provider(charges={"r0": "0"}, name="cayu_gateway")
        charges = PendingRequestCharges(worker.ledger, {"cayu_gateway": other}.get)
        full = BudgetReservationResult.model_construct(actual=Decimal(2), maximum=Decimal(1))

        async def renew() -> None:
            return None

        assert not await charges.make_room(own, full.actual - full.maximum, renew=renew)
        assert not other.asked and await worker.used() == RESERVED

    on(Worker(database, Reseller(name="reseller")), scenario)


@pytest.mark.parametrize(
    ("cap", "on_limit", "asked"),
    [
        # The prices make 0.0018 of each call: three reach the first cap, and the point
        # where a run finishes early below the second.
        ("0.004", "interrupt", ["r0", "r1", "r2"]),
        ("0.0058", "finish", ["r0", "r1"]),
    ],
)
def test_the_check_before_a_call_counts_the_charges_too(
    database, monkeypatch, cap, on_limit, asked
) -> None:
    usage = {"input_tokens": 900, "output_tokens": 900}
    provider = Provider(
        *(pending(number, usage=usage) for number in range(5)),
        charges={f"r{number}": "0.0001" for number in range(3)},
    )
    reads: list[str] = []
    finishing: list[Any] = []

    async def scenario(worker: Worker) -> None:
        correct = worker.ledger._estimate_correction

        async def counted(own: Any) -> Decimal:
            reads.append(session)
            return await correct(own)

        monkeypatch.setattr(worker.ledger, "_estimate_correction", counted)
        controller = worker.app._run_limit_controller
        evaluate = controller.evaluate_policy_budgets

        async def evaluated(**arguments: Any) -> Any:
            evaluation = await evaluate(**arguments)
            finishing.append(evaluation.finish)
            return evaluation

        monkeypatch.setattr(controller, "evaluate_policy_budgets", evaluated)
        for session in ("s0", "s1", "s2", "s3"):
            limits = RunLimits(on_limit=on_limit)
            assert await worker.run(session, limits=limits) is None
            events = await worker.store.load_events(session)
            assert events[-1].type is EventType.SESSION_COMPLETED
        assert provider.asked == asked
        # With room, a check reads nothing.
        if on_limit == "finish":
            assert finishing and not any(finishing)
        assert "s0" not in reads and "s3" in reads

    on(Worker(database, provider, limit(cap)), scenario)


def test_the_list_the_total_and_the_check_count_a_call_the_same(database) -> None:
    usage = {"input_tokens": 900, "output_tokens": 900}
    provider = Provider(
        *(pending(number, usage=usage) for number in range(5)),
        charges={
            "r0": "0.0001",
            "r1": "0.0030",
            "r2": None,
            "r3": RequestCharge(Decimal("0.0001"), "EUR"),
        },
    )

    async def scenario(worker: Worker) -> None:
        for number in range(4):
            assert await worker.run(f"s{number}") is None
        controller = worker.app._run_limit_controller
        # The same budget, at an amount where its check matters.
        [own] = _effective_budget_limits((limit("0.0001"),), identity_namespace="app_policy")

        async def checked() -> Decimal:
            now = datetime.now(UTC)
            cost = await controller._cost_for_budget(
                session_id="s0", limit=own, additional_events=[], now=now
            )
            return cost.total_cost

        # While a charge is pending, the check has its estimate and the ledger its hold.
        assert await checked() == 4 * Decimal("0.0018")
        assert await worker.used() == 4 * RESERVED
        full = BudgetReservationResult.model_construct(actual=Decimal(2), maximum=Decimal(1))

        async def renew() -> None:
            return None

        await controller._pending_charges.make_room(own, full.actual - full.maximum, renew=renew)
        assert provider.asked == ["r0", "r1", "r2", "r3"]
        page = await worker.ledger.list_reservations(scope="app", key=None)
        assert sorted(entry.counted for entry in page.entries) == [
            Decimal("0.0001"),
            RESERVED,
            RESERVED,
            Decimal("0.0030"),
        ]
        # ``used`` compares the rows with the total.
        assert await checked() == await worker.used() == Decimal("0.0071")

    on(Worker(database, provider, limit("1")), scenario)


def test_a_batch_reads_for_each_limit_without_room(database) -> None:
    provider = Provider(charges={"r0": "0"})
    both = (limit("0.003"), limit("0.0035"))

    async def scenario(worker: Worker) -> None:
        await worker.run("s0")
        limits = _effective_budget_limits(both, identity_namespace="app_policy")
        attempt = ModelAttemptIdentity(
            model_step_id=f"mstep_{uuid4().hex}", model_attempt_id=f"matt_{uuid4().hex}"
        )
        members = tuple(
            BudgetBatchMember(
                own,
                BudgetReservationRecord(
                    budget_limit_id=own.budget_limit_id,
                    model_step_id=attempt.model_step_id,
                    model_attempt_id=attempt.model_attempt_id,
                    scope=own.scope,
                    key=own.key,
                    window=own.window,
                    currency=own.currency,
                    reserved_amount=RESERVED,
                    session_id="s1",
                    agent_name="assistant",
                    provider_name="scripted",
                    model="model",
                ),
            )
            for own in limits
        )
        charges = PendingRequestCharges(worker.ledger, lambda name: provider)
        batch = await charges.reserve_batch(
            members, lambda: worker.ledger.reserve_batch(members=members)
        )
        assert batch.failure is None and len(batch.records) == 2
        # Each limit settled the call on its own.
        assert provider.asked == ["r0", "r0"]

    on(Worker(database, provider, *both), scenario)


def gateway(status: int, body: dict[str, Any]) -> GatewayProvider:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/generation" and request.url.params["id"] == "r0"
        return httpx.Response(status, stream=httpx.ByteStream(json.dumps(body).encode()))

    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return GatewayProvider(
        api_key="fake",
        base_url="https://gateway.example/v1",
        transport=transport,
        reports_request_charge=True,
    )


def generation(cost: str | None, status: str) -> dict[str, Any]:
    usage = {"cost": cost, "cost_currency": "USD", "cost_status": status}
    return {"data": {"id": "r0", "usage": usage}}


def failure(code: str) -> dict[str, Any]:
    return {"error": {"schema_version": 1, "code": code, "message": "no", "retryable": False}}


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, generation("0.001500000", "reported"), RequestCharge(Decimal("0.001500000"))),
        (200, generation(None, "pending"), PendingRequestCharge("r0")),
        (200, generation(None, "unavailable"), None),
        (404, failure("request_not_found"), None),
        (400, failure("unsupported_request"), None),
        # The public address has no such route, so its 404 says nothing about the request.
        (404, failure("not_found"), ModelProviderError),
        (404, {}, ModelProviderError),
        (401, failure("invalid_key"), ModelProviderError),
        (403, failure("forbidden"), ModelProviderError),
        (429, failure("rate_limited"), ModelProviderError),
        (503, failure("gateway_unavailable"), ModelProviderError),
    ],
)
def test_what_each_gateway_answer_means(status, body, expected) -> None:
    async def main() -> None:
        provider = gateway(status, body)
        try:
            if expected is ModelProviderError:
                with pytest.raises(ModelProviderError):
                    await provider.read_request_charge("r0")
            else:
                assert await provider.read_request_charge("r0") == expected
        finally:
            await provider.aclose()

    asyncio.run(main())
