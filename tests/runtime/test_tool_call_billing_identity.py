"""A tool's own model call is billed as its provider says, and its answer is never lost to that."""

from __future__ import annotations

import asyncio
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
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    InMemoryBudgetLedger,
    ModelPrice,
    PriceBook,
)
from cayu.budgets.billing import BillingIdentity
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelRequest, ModelStreamEvent, UsageDialect
from cayu.providers.bedrock import bedrock_billing_identity, completed_bedrock_billing_identity
from cayu.sessions import SessionStore
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import SQLiteSessionStore
from cayu.tools import AuxiliaryInferencePolicy, InferenceLimits

MODEL = "global.anthropic.claude-sonnet-4-6"
BOUNDS = InferenceLimits(max_input_tokens=1000, max_output_tokens=1000, timeout_seconds=60)
USAGE = {"input_tokens": 100, "output_tokens": 100}
# A token costs a dollar per million on the default tier and two on the reserved tier.
PRICES = PriceBook(
    prices=tuple(
        ModelPrice.fixed(
            provider_name="bedrock",
            model=MODEL,
            match="exact",
            input_per_million=price,
            output_per_million=price,
            pricing_context={"source_region": ("us-east-1",), "service_tier": (tier,)},
        )
        for tier, price in (("default", 1), ("reserved", 2))
    )
)


class Provider(ScriptedModelProvider):
    """Asks for the reserved tier, which falls back to the default one. ``bedrock_service_tier`` in an answer says which it got."""

    async def billing_identity_for_request(self, request: ModelRequest) -> BillingIdentity:
        return bedrock_billing_identity(
            invoked_model=MODEL,
            source_region="us-east-1",
            resource_type="inference_profile",
            profile_scope="global",
            requested_service_tier="reserved",
        )

    def billing_identity_for_completion(
        self, identity: BillingIdentity | None, payload: dict[str, Any]
    ) -> BillingIdentity | None:
        assert identity is not None
        return completed_bedrock_billing_identity(
            identity, effective_service_tier=payload["bedrock_service_tier"]
        )


class Ask(Tool):
    spec = ToolSpec(
        name="ask",
        description="Ask the model.",
        input_schema={"type": "object"},
        auxiliary_inference=AuxiliaryInferencePolicy(limits=BOUNDS, purposes=("tool.ask",)),
    )

    async def run(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
        request = ModelRequest(model=MODEL, messages=[Message.text("user", "Which?")])
        answer = await ctx.inference.invoke(request, purpose="tool.ask", limits=BOUNDS)
        return ToolResult(content=answer.text)


def done(tier: str) -> ModelStreamEvent:
    return ModelStreamEvent.completed(
        {"finish_reason": "stop", "usage": USAGE, "bedrock_service_tier": tier}
    )


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path) -> SessionStore:
    if request.param == "memory":
        return InMemorySessionStore()
    return SQLiteSessionStore(tmp_path / "state.sqlite")


@pytest.mark.parametrize(
    ("tier", "cost"),
    [
        ("reserved", "0.0004"),
        ("default", "0.0002"),  # The answer came from the cheaper tier.
        # Nobody knows which price is right: the budget counts all it held, and stops the run.
        ("no such tier", "0.004"),
    ],
)
def test_a_tools_model_call_costs_what_its_billing_identity_says(store, tier, cost) -> None:
    provider = Provider(
        [
            [ModelStreamEvent.tool_call(name="ask", id="1", arguments={}), done("default")],
            [ModelStreamEvent.text_delta("this one"), done(tier)],
            [ModelStreamEvent.text_delta("ok"), done("default")],
        ],
        billing_provider_name="bedrock",
        usage_dialect=UsageDialect.ANTHROPIC,
    )
    ledger = InMemoryBudgetLedger()
    limit = BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal("1"),
        pricing=PRICES,
        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
    )

    async def main() -> None:
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=BudgetPolicy(limits=(limit,)),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model=MODEL), tools=[Ask()])
        request = RunRequest(
            agent_name="assistant", session_id="s", messages=[Message.text("user", "go")]
        )
        events = [event async for event in app.run(request)]
        known = tier != "no such tier"
        ends = EventType.SESSION_COMPLETED if known else EventType.SESSION_INTERRUPTED
        assert events[-1].type is ends, events[-1].payload
        [result] = [e for e in events if e.type is EventType.TOOL_CALL_COMPLETED]
        assert result.payload["result"]["content"] == "this one"
        [settled] = [
            event
            for event in await store.load_events("s")
            if event.type is EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED
        ]
        assert settled.payload["billing_identity"]["resource_id"] == MODEL
        assert "billing_identity" not in settled.payload["usage_metrics"]
        calls = [
            entry
            for entry in (await ledger.list_reservations(scope="app", key=None)).entries
            if entry.record.model_attempt_id == settled.payload["model_attempt_id"]
        ]
        assert [entry.counted for entry in calls] == [Decimal(cost)]
        await app.aclose()

    asyncio.run(main())
