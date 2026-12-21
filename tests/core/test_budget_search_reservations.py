"""Hosted web searches held by a budget reservation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation, ModelPrice, PriceBook
from cayu.budgets.base import _budget_limit_definition_digest, _budget_reservation_amount
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent

# One token costs one dollar and one search costs ten.
BOOK = PriceBook(
    prices=tuple(
        ModelPrice.fixed(
            provider_name="scripted",
            model=model,
            match="exact",
            input_per_million=Decimal(1_000_000),
            output_per_million=Decimal(1_000_000),
            web_search_per_thousand=search_price,
        )
        for model, search_price in (("searching", Decimal(10_000)), ("plain", None))
    )
)


def _limit(reservation: BudgetReservation) -> BudgetLimit:
    return BudgetLimit.usd(100, scope="app", pricing=BOOK, reservation=reservation)


def _amount(reservation: BudgetReservation, model: str) -> Decimal:
    return _budget_reservation_amount(
        limit=_limit(reservation),
        provider_name="scripted",
        model=model,
        effective_at=datetime(2026, 12, 10, tzinfo=UTC),
    )


def test_a_reservation_holds_its_searches_at_the_books_price() -> None:
    tokens = BudgetReservation(max_input_tokens=1, max_output_tokens=1)
    searching = BudgetReservation(max_input_tokens=1, max_output_tokens=1, max_web_search_calls=3)
    only = BudgetReservation(max_input_tokens=0, max_output_tokens=0, max_web_search_calls=1)
    assert _amount(tokens, "searching") == Decimal(2)
    assert _amount(searching, "searching") == Decimal(32)
    assert _amount(only, "searching") == Decimal(10)


def test_searches_without_a_price_cannot_be_reserved() -> None:
    searching = BudgetReservation(max_input_tokens=1, max_output_tokens=1, max_web_search_calls=1)
    with pytest.raises(ValueError, match="cannot price hosted web searches"):
        _amount(searching, "plain")
    assert _amount(BudgetReservation(max_input_tokens=1, max_output_tokens=1), "plain") == 2


def test_a_step_on_a_model_without_a_search_price_stops_at_its_budget() -> None:
    """The run stops resumably, as for a model without prices, and sends nothing."""

    async def scenario(scope: str, reservation: BudgetReservation):
        limit = BudgetLimit.usd(
            100, scope="agent", key="assistant", pricing=BOOK, reservation=reservation
        )
        provider = ScriptedModelProvider(
            response_factory=lambda request: [
                ModelStreamEvent.text_delta("ok"),
                ModelStreamEvent.completed(
                    {"finish_reason": "stop", "usage": {"input_tokens": 1, "output_tokens": 0}}
                ),
            ],
            name="scripted",
        )
        app = CayuApp(
            enable_logging=False,
            budget_policy=BudgetPolicy(limits=(limit,)) if scope == "policy" else None,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="plain"))
        request = RunRequest(
            agent_name="assistant",
            messages=[Message.text("user", "Hi")],
            budget_limits=(limit,) if scope == "request" else (),
        )
        return [event async for event in app.run(request)], provider.requests

    searching = BudgetReservation(max_input_tokens=1, max_output_tokens=1, max_web_search_calls=1)
    for scope in ("policy", "request"):
        events, requests = asyncio.run(scenario(scope, searching))
        assert events[-1].type is EventType.SESSION_INTERRUPTED, events[-1].payload
        assert requests == []
        [reached] = [
            event.payload for event in events if event.type is EventType.SESSION_LIMIT_REACHED
        ]
        assert "no hosted web-search price" in reached["message"]

    tokens = BudgetReservation(max_input_tokens=1, max_output_tokens=1)
    events, _ = asyncio.run(scenario("policy", tokens))
    assert events[-1].type is EventType.SESSION_COMPLETED


def test_a_reservation_without_searches_keeps_its_stored_form() -> None:
    plain = BudgetReservation(max_input_tokens=1, max_output_tokens=1)
    assert "max_web_search_calls" not in plain.model_dump(mode="json")
    explicit = BudgetReservation(max_input_tokens=1, max_output_tokens=1, max_web_search_calls=0)
    searching = BudgetReservation(max_input_tokens=1, max_output_tokens=1, max_web_search_calls=1)
    digests = [
        _budget_limit_definition_digest(_limit(item), namespace="request")
        for item in (plain, explicit)
    ]
    assert (
        digests[0]
        == digests[1]
        != _budget_limit_definition_digest(_limit(searching), namespace="request")
    )
    with pytest.raises(ValidationError, match="at least one token or search"):
        BudgetReservation(max_input_tokens=0, max_output_tokens=0)
