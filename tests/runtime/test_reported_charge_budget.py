"""A limit that opts in settles each call at what the provider says it charged."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any
from uuid import uuid4

import httpx
import pytest

from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    Tool,
    ToolResult,
    ToolSpec,
)
from cayu.budgets import (
    BudgetCharges,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    ModelPrice,
    PriceBook,
    RequestCharge,
    UsageMetrics,
    gateway_request_charge,
    openrouter_request_charge,
    xai_request_charge,
)
from cayu.budgets.pricing import _estimate_session_cost
from cayu.budgets.request_charges import request_charge_from_payload
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.evals import ScriptedModelProvider
from cayu.providers import (
    ChatCompletionsProvider,
    GatewayProvider,
    HttpxGatewayTransport,
    ModelRequest,
    ModelStreamEvent,
    RetryPolicy,
)
from cayu.providers.chat_completions import HttpxChatCompletionsTransport
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import CompactSessionRequest
from cayu.storage import PostgresSessionStore, SQLiteBudgetLedger, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tools import AuxiliaryInferencePolicy, InferenceLimits

USAGE = {"input_tokens": 10, "output_tokens": 5}
ESTIMATE = Decimal("0.000015")
RESERVED = Decimal("0.002")
BOUNDS = InferenceLimits(max_input_tokens=1000, max_output_tokens=1000, timeout_seconds=60)


def prices(*providers: str) -> PriceBook:
    return PriceBook(
        prices=tuple(
            ModelPrice.fixed(
                provider_name=name, model="model", input_per_million=1, output_per_million=1
            )
            for name in providers or ("scripted",)
        )
    )


def limit(cap: str = "1", *, settle: Any = "reported", **options: Any) -> BudgetLimit:
    return BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal(cap),
        pricing=options.pop("pricing", None) or prices(),
        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000, settle=settle),
        **options,
    )


def answer(
    charge: Any = "0.0015", currency: str = "USD", usage: dict[str, int] = USAGE
) -> list[ModelStreamEvent]:
    payload: dict[str, Any] = {"finish_reason": "stop", "usage": usage}
    if charge is not None:
        payload["request_charge"] = {"amount": charge, "currency": currency}
    return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed(payload)]


def scripted(*batches: Any, declared: bool = True) -> ScriptedModelProvider:
    provider = ScriptedModelProvider(list(batches))
    provider.reports_request_charge = declared
    return provider


class Run:
    def __init__(self, tmp_path, provider, *limits: BudgetLimit, tools=(), **agent: Any) -> None:
        self.path = tmp_path / "state.sqlite"
        self.provider = provider
        self.limits = limits
        self.tools = tools
        self.agent = agent
        self.open()

    def open(self) -> None:
        self.store = SQLiteSessionStore(self.path)
        self.ledger = SQLiteBudgetLedger(self.path)
        self.app = CayuApp(
            session_store=self.store,
            budget_ledger=self.ledger,
            enable_logging=False,
            budget_policy=BudgetPolicy(limits=self.limits),
        )
        self.app.register_provider(self.provider, default=True)
        self.app.register_agent(
            AgentSpec(name="assistant", model="model"), tools=list(self.tools), **self.agent
        )

    async def run(
        self, session_id: str = "s", messages: list[Message] | None = None, **options: Any
    ):
        request = RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=messages or [Message.text("user", "go")],
            **options,
        )
        return [event async for event in self.app.run(request)]

    async def settled(self, session_id: str = "s") -> list[tuple[Decimal | None, str | None]]:
        """The amount and the reason of each settlement, as the ledger and its event have it."""

        events = await self.store.load_events(session_id)
        reasons = {
            event.payload["reservation_id"]: event.payload["reason"]
            for event in events
            if event.type is EventType.BUDGET_RECONCILED
        }
        result = []
        for event in events:
            if event.type is EventType.BUDGET_RESERVED:
                reservation_id = event.payload["reservation_id"]
                record = await self.ledger.load_reservation(reservation_id)
                assert record is not None and record.status == "reconciled"
                result.append((record.actual_amount, reasons.get(reservation_id)))
        return result

    async def totals(self, *charges: str | None) -> None:
        """The check before a call totals these stored calls, one without a charge at its estimate."""

        snapshot = await self.store.read_cost_accounting(
            EventQuery(session_id="s"), prices(), reported_charges=True
        )
        assert snapshot.totals.total_cost == sum(Decimal(c or ESTIMATE) for c in charges)

    async def close(self) -> None:
        await self.ledger.close()
        await self.store.close()


def with_run(tmp_path, *args: Any, **options: Any):
    def decorate(scenario):
        async def main() -> None:
            run = Run(tmp_path, *args, **options)
            try:
                await scenario(run)
            finally:
                await run.close()

        asyncio.run(main())

    return decorate


@pytest.mark.parametrize(("settle", "admitted"), [("reported", 3), ("estimate", 5)])
def test_a_cap_holds_against_the_charge_and_not_the_estimate(tmp_path, settle, admitted) -> None:
    # A fourth call would need 0.0045 + 0.002 of 0.005. By the estimate all five fit.
    provider = scripted(*[answer() for _ in range(5)])

    @with_run(tmp_path, provider, limit("0.005", settle=settle))
    async def scenario(run: Run) -> None:
        for number in range(5):
            events = await run.run(f"s{number}")
            refused = [e for e in events if e.type is EventType.BUDGET_RESERVATION_FAILED]
            assert bool(refused) is (number >= admitted)
        assert len(provider.requests) == admitted
        [(amount, reason)] = await run.settled("s0")
        assert amount == (Decimal("0.0015") if settle == "reported" else ESTIMATE)
        assert reason is not None and ("reported charge" in reason) is (settle == "reported")


DEAR_USAGE = {"input_tokens": 900, "output_tokens": 900}  # 0.0018 by the price book


@pytest.mark.parametrize(
    ("charge", "usage", "cap", "calls"),
    [
        # Two estimates are past the cap, four charges are not.
        pytest.param("0.0001", DEAR_USAGE, "0.0025", 4, id="estimate-above-the-charge"),
        # One charge is past the cap, all the estimates are far from it.
        pytest.param("0.0035", USAGE, "0.003", 1, id="estimate-below-the-charge"),
    ],
)
def test_the_check_before_each_call_totals_the_charges(tmp_path, charge, usage, cap, calls) -> None:
    provider = scripted(*[answer(charge, usage=usage) for _ in range(4)])

    @with_run(tmp_path, provider, limit(cap))
    async def scenario(run: Run) -> None:
        for number in range(4):
            kinds = {event.type for event in await run.run(f"s{number}")}
            assert (EventType.BUDGET_LIMIT_REACHED in kinds) is (calls < 4)
            # It is the check that stops, not the ledger.
            assert EventType.BUDGET_RESERVATION_FAILED not in kinds
        assert len(provider.requests) == calls


def test_a_call_without_a_charge_still_counts_in_full_in_the_ledger(tmp_path) -> None:
    # The check has 0.000015 for the first call; the ledger holds its whole 0.002.
    provider = scripted(answer(None), answer())

    @with_run(tmp_path, provider, limit("0.003"))
    async def scenario(run: Run) -> None:
        await run.run("a")
        kinds = {event.type for event in await run.run("b")}
        assert EventType.BUDGET_RESERVATION_FAILED in kinds
        assert len(provider.requests) == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_stored_completions_total_at_the_charge_where_they_have_one(
    tmp_path, request, backend
) -> None:
    def completed(session_id: str, attempt: str, charge: dict[str, str] | None, model="model"):
        payload: dict[str, Any] = {
            "model_attempt_id": attempt,
            "usage_metrics": {
                "provider_name": "scripted",
                "model": model,
                "input_tokens": 1000,
                "output_tokens": 0,
                "total_tokens": 1000,
            },
        }
        if charge is not None:
            payload["request_charge"] = charge
        return Event(type=EventType.MODEL_COMPLETED, session_id=session_id, payload=payload)

    async def main() -> None:
        store: Any
        if backend == "memory":
            store = InMemorySessionStore()
        elif backend == "sqlite":
            store = SQLiteSessionStore(tmp_path / "reads.sqlite")
        else:
            store = PostgresSessionStore(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
        session_id = f"charges-{uuid4()}"
        query = EventQuery(session_id=session_id)

        async def total(previous=None, **options):
            return await store.read_cost_accounting(query, prices(), previous=previous, **options)

        try:
            await store.create(
                RunRequest(
                    session_id=session_id,
                    agent_name="assistant",
                    messages=[Message.text("user", "hi")],
                ),
                identity=SessionIdentity(provider_name="scripted", model="model"),
            )
            # Four calls with the same usage; one of them has no price either.
            await store.append_events(
                session_id,
                [
                    completed(session_id, "a", {"amount": "0.5", "currency": "USD"}),
                    completed(session_id, "b", {"amount": "0.25", "currency": "USD"}, "unpriced"),
                    completed(session_id, "c", None),
                    completed(session_id, "d", {"amount": "9", "currency": "EUR"}),
                ],
            )
            estimated = await total()
            assert estimated.totals.total_cost == Decimal("0.003")
            assert estimated.totals.unpriced_model_steps == 1
            charged = await total(reported_charges=True)
            assert charged.totals.total_cost == Decimal("0.752")
            assert charged.totals.unpriced_model_steps == 0
            # A snapshot of the other basis is never continued.
            assert (await total(estimated, reported_charges=True)).totals == charged.totals
            assert (await total(charged)).totals == estimated.totals

            late = completed(session_id, "e", {"amount": "0.1", "currency": "USD"})
            pending = await total(charged, reported_charges=True, additional_events=(late,))
            assert pending.totals.total_cost == Decimal("0.852")
            await store.append_events(session_id, [late])
            refreshed = await total(charged, reported_charges=True)
            assert refreshed.totals == (await total(reported_charges=True)).totals
            assert refreshed.totals.total_cost == Decimal("0.852")
        finally:
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(main())


@pytest.mark.parametrize(
    ("batch", "expected"),
    [
        pytest.param(answer("0"), Decimal(0), id="zero-is-a-charge"),
        pytest.param(answer("0", "EUR"), Decimal(0), id="zero-in-any-currency"),
        pytest.param(answer("0.0051"), Decimal("0.0051"), id="more-than-reserved"),
        pytest.param(answer(None), RESERVED, id="none"),
        pytest.param(answer("-0.001"), RESERVED, id="negative"),
        pytest.param(answer("NaN"), RESERVED, id="nan"),
        pytest.param(answer("Infinity"), RESERVED, id="infinite"),
        pytest.param(answer("1e999999"), RESERVED, id="absurd"),
        pytest.param(answer("much"), RESERVED, id="not-a-number"),
        pytest.param(answer(True), RESERVED, id="bool"),
        pytest.param(answer("0.001", ""), RESERVED, id="no-currency"),
        pytest.param(answer("0.001", "EUR"), RESERVED, id="other-currency"),
    ],
)
def test_an_answer_without_a_usable_charge_settles_in_full_and_says_so(
    tmp_path, batch, expected
) -> None:
    @with_run(tmp_path, scripted(batch), limit())
    async def scenario(run: Run) -> None:
        events = await run.run()
        assert events[-1].type is EventType.SESSION_COMPLETED
        [(amount, reason)] = await run.settled()
        assert amount == expected and reason is not None
        if expected == RESERVED:
            assert "charged reserved amount" in reason
            assert "charge was reported" in reason or "another currency" in reason


def test_an_undeclared_provider_is_refused_before_the_call(tmp_path) -> None:
    provider = scripted(answer(), declared=False)

    @with_run(tmp_path, provider, limit())
    async def scenario(run: Run) -> None:
        events = await run.run()
        assert not provider.requests
        text = json.dumps([e.payload for e in events], default=str)
        assert "reports_request_charge=True" in text and "request_charge=..." in text
        assert "each call without one is charged its whole reservation" in text


def test_two_limits_on_one_call_settle_separately(tmp_path) -> None:
    @with_run(tmp_path, scripted(answer()), limit("1"), limit("2", settle="estimate"))
    async def scenario(run: Run) -> None:
        await run.run()
        amounts = {amount for amount, _ in await run.settled()}
        assert amounts == {Decimal("0.0015"), ESTIMATE}


def compacting(
    provider: ScriptedModelProvider, *, after: int = 2
) -> CheckpointCompactionContextPolicy:
    return CheckpointCompactionContextPolicy(
        compactor=ModelCompactor(provider=provider, model="model"),
        max_user_turns=1,
        compact_after_messages=after,
    )


HISTORY = [
    Message.text("user", "old"),
    Message.text("assistant", "old answer"),
    Message.text("user", "current"),
]


@pytest.mark.parametrize(("charge", "expected"), [("0.0007", "0.0007"), (None, "0.002")])
def test_automatic_compaction_settles_at_its_charge(tmp_path, charge, expected) -> None:
    provider = scripted(answer(charge), answer())

    @with_run(tmp_path, provider, limit(), context_policy=compacting(provider))
    async def scenario(run: Run) -> None:
        await run.run(messages=HISTORY)
        assert len(provider.requests) == 2
        [(amount, reason), (answered, _)] = await run.settled()
        assert (amount, answered) == (Decimal(expected), Decimal("0.0015"))
        assert ("no request charge was reported" in str(reason)) is (charge is None)
        await run.totals(charge, "0.0015")


@pytest.mark.parametrize(("charge", "expected"), [("0.0007", "0.0007"), (None, "0.002")])
def test_explicit_compaction_settles_at_its_charge(tmp_path, charge, expected) -> None:
    provider = scripted(answer(), answer(charge))

    @with_run(tmp_path, provider, limit(), context_policy=compacting(provider, after=100))
    async def scenario(run: Run) -> None:
        await run.run(messages=HISTORY)
        session = await run.store.load("s")
        assert session is not None
        request = CompactSessionRequest(
            session_id="s",
            idempotency_key="compact",
            expected_run_epoch=session.run_epoch,
            expected_transcript_cursor=len(await run.store.load_transcript("s")),
        )
        async for _ in run.app.compact_session(request):
            pass
        assert len(provider.requests) == 2
        [(answered, _), (amount, reason)] = await run.settled()
        assert (answered, amount) == (Decimal("0.0015"), Decimal(expected))
        assert ("no request charge was reported" in str(reason)) is (charge is None)
        await run.totals("0.0015", charge)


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


@pytest.mark.parametrize(("charge", "expected"), [("0.0007", "0.0007"), (None, "0.002")])
def test_a_tools_own_model_call_settles_at_its_charge(tmp_path, charge, expected) -> None:
    call = [ModelStreamEvent.tool_call(name="summarize", id="1", arguments={}), answer()[-1]]
    provider = scripted(call, answer(charge), answer())

    @with_run(tmp_path, provider, limit(), tools=[Summarize()])
    async def scenario(run: Run) -> None:
        await run.run()
        assert len(provider.requests) == 3
        amounts = sorted(a for a, _ in await run.settled() if a is not None)
        assert amounts == sorted([Decimal("0.0015"), Decimal(expected), Decimal("0.0015")])


def test_a_call_the_application_made_itself_settles_in_full(tmp_path) -> None:
    @with_run(tmp_path, scripted(answer()), limit())
    async def scenario(run: Run) -> None:
        await run.run()
        charges = BudgetCharges(run.app)
        charge = await charges.reserve(
            "s",
            "own-call",
            provider_name="scripted",
            model="model",
            allowance=BudgetReservation(max_input_tokens=100, max_output_tokens=100),
        )
        usage = UsageMetrics(
            provider_name="scripted", model="model", input_tokens=1, output_tokens=1, total_tokens=2
        )
        await charges.settle("s", charge.id, usage)
        [reservation_id] = charge.reservation_ids
        record = await run.ledger.load_reservation(reservation_id)
        assert record is not None and record.actual_amount == Decimal("0.0002")


def test_a_crash_before_the_ledger_settles_finishes_at_the_charge(tmp_path, monkeypatch) -> None:
    @with_run(tmp_path, scripted(answer(), answer("0.0007")), limit())
    async def scenario(run: Run) -> None:
        async def crash(*args: Any, **kwargs: Any) -> None:
            raise ConnectionError("the process died")

        monkeypatch.setattr(run.ledger, "reconcile", crash)
        await run.run()
        await run.close()
        # Another process finishes it from the stored answer and calls nobody for it.
        run.open()
        resumed = ResumeRequest(session_id="s", messages=[Message.text("user", "again")])
        async for _ in run.app.resume(resumed):
            pass
        assert len(run.provider.requests) == 2
        assert [a for a, _ in await run.settled()] == [Decimal("0.0015"), Decimal("0.0007")]


def test_the_option_leaves_other_limits_their_stored_form() -> None:
    size = {"max_input_tokens": 1, "max_output_tokens": 1}
    plain = BudgetReservation(**size)
    assert "settle" not in plain.model_dump()
    assert BudgetReservation(**size, settle="reported").model_dump()["settle"]


@pytest.mark.parametrize(
    ("reader", "usage", "expected"),
    [
        (
            gateway_request_charge,
            {"cost": "0.001234567", "cost_currency": "USD", "cost_status": "reported"},
            "0.001234567",
        ),
        (
            gateway_request_charge,
            {"cost": "0.000000000", "cost_currency": "USD", "cost_status": "reported"},
            "0",
        ),
        (gateway_request_charge, {"cost_currency": "USD", "cost_status": "pending"}, None),
        (gateway_request_charge, {"cost_currency": "USD", "cost_status": "unavailable"}, None),
        (gateway_request_charge, {"cost": "0.1", "cost_status": "reported"}, None),
        (openrouter_request_charge, {"cost": 0.00014}, "0.00014"),
        (openrouter_request_charge, {"cost": 0}, "0"),
        (openrouter_request_charge, {"cost": 1.4e-07, "is_byok": False}, "0.00000014"),
        (openrouter_request_charge, {"cost": 0.00014, "is_byok": True}, None),
        (openrouter_request_charge, {"cost": None}, None),
        (openrouter_request_charge, {"cost": float("nan")}, None),
        (xai_request_charge, {"cost_in_usd_ticks": 37756000}, "0.0037756"),
        (xai_request_charge, {"cost_in_usd_ticks": -1}, None),
        (xai_request_charge, {"cost_in_usd_ticks": True}, None),
        (xai_request_charge, {}, None),
    ],
)
def test_a_services_own_field_is_read_exactly(reader, usage, expected) -> None:
    charge = reader({"usage": usage})
    if expected is None:
        assert charge is None
    else:
        assert charge == RequestCharge(Decimal(expected))
        assert request_charge_from_payload({"request_charge": charge.payload()}) == charge


def test_a_fee_for_a_key_of_your_own_is_no_charge_wherever_the_answer_says_so() -> None:
    payload = {"usage": {"cost": 0.0001}, "openrouter_metadata": {"is_byok": True}}
    assert openrouter_request_charge(payload) is None
    payload["openrouter_metadata"] = {"is_byok": False}
    assert openrouter_request_charge(payload) == RequestCharge(Decimal("0.0001"))
    assert openrouter_request_charge({}) is None


def test_a_charge_replaces_the_estimates_parts_and_price() -> None:
    [_, completed] = answer("0.5")
    for book in (prices(), prices("another")):
        [item] = _estimate_session_cost(
            session_id="s",
            events=[
                Event(
                    type=EventType.MODEL_COMPLETED,
                    session_id="s",
                    payload={**completed.payload, "provider_name": "scripted", "model": "model"},
                )
            ],
            pricing=book,
            currency="USD",
            reported_charges=True,
        ).line_items
        assert item.priced and item.request_cost == item.total_cost == Decimal("0.5")
        assert not (item.input_cost or item.output_cost)
        assert item.pricing_match is item.pricing_provenance is item.missing_pricing_reason is None


def http(transport, *chunks: dict[str, Any]):
    body = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
    transport._client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=httpx.ByteStream(body + b"data: [DONE]\n\n"),
            )
        )
    )
    return transport


def chat_chunks(usage: dict[str, Any]) -> list[dict[str, Any]]:
    head = {"id": "r1", "object": "chat.completion.chunk", "created": 1, "model": "model"}
    return [
        {**head, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            **head,
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, **usage},
        },
    ]


def openrouter(usage: dict[str, Any], reader: Any = openrouter_request_charge):
    return ChatCompletionsProvider(
        name="openrouter",
        api_key="fake",
        base_url="https://router.example/v1",
        transport=http(HttpxChatCompletionsTransport(), *chat_chunks(usage)),
        request_charge=reader,
    )


def gateway_chat(usage: dict[str, Any]):
    return GatewayProvider(
        api_key="fake",
        base_url="https://gateway.example/v1",
        transport=http(HttpxGatewayTransport(), *chat_chunks(usage)),
        reports_request_charge=True,
    )


def gateway_responses(usage: dict[str, Any]):
    message = {
        "type": "message",
        "id": "m1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
    }
    done = {
        "id": "r1",
        "model": "model",
        "status": "completed",
        "output": [message],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, **usage},
    }
    return GatewayProvider(
        api_key="fake",
        base_url="https://gateway.example/v1",
        transport=http(
            HttpxGatewayTransport(),
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.output_text.delta", "delta": "ok"},
            {"type": "response.completed", "response": done},
        ),
        api="responses",
        reports_request_charge=True,
    )


def broken_reader(usage: Any) -> None:
    raise RuntimeError("reader")


REPORTED = {"cost": "0.001500000", "cost_currency": "USD", "cost_status": "reported"}
PENDING = {"cost": None, "cost_currency": "USD", "cost_status": "pending"}


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        pytest.param(lambda: openrouter({"cost": 0.0015}), "0.0015", id="openrouter"),
        pytest.param(lambda: openrouter({}), "0.002", id="openrouter-without-cost"),
        pytest.param(lambda: openrouter({"cost": 1}, broken_reader), "0.002", id="broken-reader"),
        pytest.param(lambda: gateway_chat(REPORTED), "0.0015", id="gateway-chat"),
        pytest.param(lambda: gateway_chat(PENDING), "0.002", id="gateway-pending"),
        pytest.param(lambda: gateway_responses(REPORTED), "0.0015", id="gateway-responses"),
    ],
)
def test_a_real_answer_settles_at_the_charge_it_carries(tmp_path, provider, expected) -> None:
    @with_run(tmp_path, provider(), limit(pricing=prices("openrouter", "cayu_gateway")))
    async def scenario(run: Run) -> None:
        try:
            events = await run.run()
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert [a for a, _ in await run.settled()] == [Decimal(expected)]
        finally:
            await run.provider.aclose()


@pytest.mark.parametrize("again", [True, False])
@pytest.mark.parametrize("provider", [openrouter, gateway_chat])
def test_an_attempt_without_an_answer_in_time_counts_in_full_beside_its_retry(
    tmp_path, provider, again
) -> None:
    # It may have been billed, and nobody said how much. The retry has a charge of its own.
    configured = provider({"cost": 0.0001} if provider is openrouter else REPORTED)
    transport = configured.transport._client._client._transport
    answered, requests = transport.handler, []

    def late_once(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ReadTimeout("no answer")
        return answered(request)

    transport.handler = late_once
    charge = Decimal("0.0001" if provider is openrouter else "0.0015")

    @with_run(tmp_path, configured, limit(pricing=prices("openrouter", "cayu_gateway")))
    async def scenario(run: Run) -> None:
        policy = RetryPolicy(
            max_attempts=2, initial_delay_s=0.0, jitter_s=0.0, retry_on_timeout=again
        )
        try:
            events = await run.run(retry_policy=policy)
            ended = EventType.SESSION_COMPLETED if again else EventType.SESSION_FAILED
            assert events[-1].type is ended
            settled = await run.settled()
            assert [amount for amount, _ in settled] == [RESERVED, charge][: 1 + again]
            assert "reported charge" not in (settled[0][1] or "")
            assert len(requests) == 1 + again
        finally:
            await run.provider.aclose()


def test_a_lost_gateway_request_counts_in_full_beside_its_redispatch(tmp_path) -> None:
    # Both may be billed, so each is an attempt with a reservation of its own.
    configured = gateway_chat(REPORTED)
    transport = configured.transport._client._client._transport
    answered, requests = transport.handler, []
    error = {"code": "outcome_unknown", "message": "Gateway error.", "request_id": "req_lost"}

    def lost_once(request: httpx.Request) -> httpx.Response:
        requests.append(request.headers.get("cayu-redispatch-of"))
        return (
            httpx.Response(409, json={"error": error}) if len(requests) == 1 else answered(request)
        )

    transport.handler = lost_once

    @with_run(tmp_path, configured, limit(pricing=prices("cayu_gateway")))
    async def scenario(run: Run) -> None:
        try:
            events = await run.run(retry_policy=RetryPolicy(initial_delay_s=0.0, jitter_s=0.0))
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert requests == [None, "req_lost"]
            assert [amount for amount, _ in await run.settled()] == [RESERVED, Decimal("0.0015")]
        finally:
            await run.provider.aclose()


def test_the_declaration_belongs_to_the_configured_instance() -> None:
    plain = {"api_key": "fake", "base_url": "https://gateway.example/v1"}
    assert GatewayProvider(**plain).reports_request_charge is False
    assert ChatCompletionsProvider(api_key="fake").reports_request_charge is False
    with pytest.raises(TypeError, match="reports_request_charge"):
        GatewayProvider(**plain, reports_request_charge="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="request_charge"):
        ChatCompletionsProvider(api_key="fake", request_charge="cost")  # type: ignore[arg-type]
