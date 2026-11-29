"""An ordinary model step's output stays within what its budget reservations fund."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import pytest
from tests.runtime.runtime_budget_support import fake_budget_limit
from tests.runtime.runtime_session_support import collect_events

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation, InMemoryBudgetLedger
from cayu.configuration import CayuConfig, RunDefaults
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers import AnthropicProvider, ChatCompletionsProvider
from cayu.providers.base import ModelProvider, ModelProviderError, ModelRequest, ModelStreamEvent
from cayu.providers.request_controls import ModelRequestControls
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._fork_cap_requests import (
    ReservedOutputRequestRefused,
    bound_reserved_output_request,
    reserved_output_tokens,
)
from cayu.sessions.requests import RunRequest

# Without a cap the fake model writes this many output tokens.
_NATURAL_OUTPUT_TOKENS = 20_000


class CapHonouringProvider(ModelProvider):
    """Writes as much output as its request allows, as a real provider does."""

    name = "fake"

    def __init__(self, *, fail_first: bool = False) -> None:
        self.requests: list[ModelRequest] = []
        self.fail_first = fail_first

    def output_token_option_path(self) -> tuple[str, ...] | None:
        return ("fake", "max_output_tokens")

    def _cap(self, request: ModelRequest) -> int | None:
        return request.options.get("fake", {}).get("max_output_tokens")

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.requests.append(request)
        if self.fail_first and len(self.requests) == 1:
            raise ModelProviderError(
                "provider overloaded", provider=self.name, status_code=503, retryable=True
            )
        cap = self._cap(request)
        output = _NATURAL_OUTPUT_TOKENS if cap is None else min(cap, _NATURAL_OUTPUT_TOKENS)
        yield ModelStreamEvent.completed(
            {
                "finish_reason": "stop",
                "usage": {"input_tokens": 10, "output_tokens": output, "total_tokens": output + 10},
            }
        )


class CapRaisingProvider(CapHonouringProvider):
    """Reports sending a cap above any reservation, as a thinking budget can force."""

    def request_controls(self, request: ModelRequest) -> ModelRequestControls:
        return ModelRequestControls(max_output_tokens=99_999)


class UncappableProvider(CapHonouringProvider):
    def output_token_option_path(self) -> None:
        return None


def _limit(max_output_tokens: int, *, cost: str = "100") -> BudgetLimit:
    return BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal(cost),
        pricing=fake_budget_limit("10").pricing,
        reservation=BudgetReservation(max_input_tokens=1_000, max_output_tokens=max_output_tokens),
    )


def _run(
    provider: ModelProvider,
    limits: tuple[BudgetLimit, ...],
    *,
    provider_options: dict[str, Any] | None = None,
    config: CayuConfig | None = None,
) -> list[Event]:
    app = CayuApp(
        config=config,
        budget_policy=BudgetPolicy(limits=limits),
        budget_ledger=InMemoryBudgetLedger(),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model", provider_options=provider_options or {})
    )
    return asyncio.run(
        collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_reserved_output",
                messages=[Message.text("user", "hello")],
            ),
        )
    )


def _caps(provider: CapHonouringProvider) -> list[int | None]:
    return [provider._cap(request) for request in provider.requests]


def test_a_request_without_an_output_cap_gets_the_reservations() -> None:
    provider = CapHonouringProvider()
    events = _run(provider, (_limit(4_000),))

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [4_000]
    reserved = next(event for event in events if event.type is EventType.BUDGET_RESERVED)
    reconciled = next(event for event in events if event.type is EventType.BUDGET_RECONCILED)
    # The step cost no more than it reserved, so a hard cap can't be overshot.
    assert Decimal(reconciled.payload["actual_amount"]) <= Decimal(reserved.payload["requested"])


def test_a_larger_request_cap_is_lowered_to_the_reservations() -> None:
    provider = CapHonouringProvider()
    events = _run(
        provider, (_limit(4_000),), provider_options={"fake": {"max_output_tokens": 64_000}}
    )

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [4_000]


def test_a_smaller_request_cap_is_kept() -> None:
    provider = CapHonouringProvider()
    events = _run(
        provider, (_limit(4_000),), provider_options={"fake": {"max_output_tokens": 1_000}}
    )

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [1_000]


def test_the_tightest_reservation_wins() -> None:
    provider = CapHonouringProvider()
    events = _run(provider, (_limit(8_000), _limit(3_000)))

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [3_000]


def test_an_input_only_reservation_does_not_cancel_a_funded_output_figure() -> None:
    provider = CapHonouringProvider()
    events = _run(provider, (_limit(0), _limit(4_000)))

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [4_000]


def test_a_request_that_cannot_be_held_fails_before_reserving() -> None:
    provider = CapRaisingProvider()
    events = _run(provider, (_limit(4_000),))

    assert events[-1].type is EventType.SESSION_FAILED
    assert provider.requests == []
    types = [event.type for event in events]
    assert EventType.BUDGET_RESERVED not in types
    assert "budget reservation funds" in str(events[-1].payload)


def test_a_retried_attempt_stays_within_the_reservation() -> None:
    provider = CapHonouringProvider(fail_first=True)
    events = _run(
        provider,
        (_limit(4_000),),
        provider_options={"fake": {"max_output_tokens": 64_000}},
        config=CayuConfig(
            run=RunDefaults(retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0))
        ),
    )

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [4_000, 4_000]


def test_a_budget_without_a_reservation_leaves_the_request_alone() -> None:
    provider = CapHonouringProvider()
    events = _run(
        provider,
        (_limit(4_000).model_copy(update={"reservation": None}),),
        provider_options={"fake": {"max_output_tokens": 64_000}},
    )

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [64_000]


def test_a_provider_that_cannot_cap_output_still_runs() -> None:
    provider = UncappableProvider()
    events = _run(provider, (_limit(4_000),))

    assert events[-1].type is EventType.SESSION_COMPLETED
    assert _caps(provider) == [None]


def _request(options: dict[str, Any]) -> ModelRequest:
    return ModelRequest(model="m", messages=[Message.text("user", "hi")], options=options)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {"a": {"b": 100}}),
        ({"a": {"b": 500, "c": 1}}, {"a": {"b": 100, "c": 1}}),
        ({"a": {"b": 50}}, {"a": {"b": 50}}),
        # A malformed value can't be trusted to stop output, so the cap replaces it.
        ({"a": {"b": "lots"}}, {"a": {"b": 100}}),
        ({"a": "x"}, {"a": {"b": 100}}),
    ],
)
def test_the_bound_lowers_only_the_output_cap(options, expected) -> None:
    provider = CapHonouringProvider()
    provider.output_token_option_path = lambda: ("a", "b")  # type: ignore[method-assign]
    request = _request(options)
    bounded = bound_reserved_output_request(request, provider, 100)
    assert bounded.options == expected
    assert request.options == options


@pytest.mark.parametrize("cap", [None, 0])
def test_no_funded_output_leaves_the_request_alone(cap) -> None:
    request = _request({"fake": {"max_output_tokens": 64_000}})
    assert bound_reserved_output_request(request, CapHonouringProvider(), cap) is request


def test_a_smaller_chat_completions_legacy_cap_is_kept() -> None:
    provider = ChatCompletionsProvider(name="openai_chat", api_key="test-only")
    request = _request({"openai_chat": {"max_tokens": 1_000}})
    assert bound_reserved_output_request(request, provider, 4_000) is request


def test_a_larger_chat_completions_legacy_cap_is_lowered_with_the_canonical_one() -> None:
    provider = ChatCompletionsProvider(name="openai_chat", api_key="test-only")
    bounded = bound_reserved_output_request(
        _request({"openai_chat": {"max_tokens": 9_000}}), provider, 4_000
    )
    assert bounded.options == {"openai_chat": {"max_tokens": 4_000, "max_completion_tokens": 4_000}}


def test_a_thinking_budget_the_reservation_cannot_hold_is_refused() -> None:
    # Anthropic raises max_tokens above a thinking budget at or above it, so a
    # lowered cap would be sent higher than the request's own.
    provider = AnthropicProvider(api_key="test-only")
    request = _request(
        {
            "anthropic": {
                "max_tokens": 9_000,
                "thinking": {"type": "enabled", "budget_tokens": 8_000},
            }
        }
    )
    with pytest.raises(ReservedOutputRequestRefused, match="4000 output tokens"):
        bound_reserved_output_request(request, provider, 4_000)


def test_an_anthropic_default_cap_above_the_reservation_is_lowered() -> None:
    provider = AnthropicProvider(api_key="test-only")
    bounded = bound_reserved_output_request(_request({}), provider, 1_000)
    assert bounded.options == {"anthropic": {"max_tokens": 1_000}}
    assert provider.request_controls(bounded).max_output_tokens == 1_000


def test_reserved_output_tokens_takes_the_minimum() -> None:
    assert reserved_output_tokens([]) is None
    assert reserved_output_tokens([None]) is None
    # Input-only reservations set no output figure.
    assert (
        reserved_output_tokens([BudgetReservation(max_input_tokens=1, max_output_tokens=0)]) is None
    )
    assert (
        reserved_output_tokens(
            [
                BudgetReservation(max_input_tokens=1, max_output_tokens=900),
                None,
                BudgetReservation(max_input_tokens=1, max_output_tokens=300),
            ]
        )
        == 300
    )
