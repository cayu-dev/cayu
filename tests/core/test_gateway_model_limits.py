"""Context policies budget Gateway models from the limits the Gateway serves.

``GatewayProvider.served_model_catalog`` reads ``/v1/models`` through the price book's
catalog lookup on the first request that needs it, never when the provider or policy is
built, and gives each served model its ``max_input_tokens`` as the window and its
``max_output_tokens`` as the output limit. The served limits stay out of the policy's
identity.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from cayu import AgentSpec, Message
from cayu.context import (
    AdaptiveCompactionContextPolicy,
    CheckpointCompactionContextPolicy,
    CompactionRequest,
    CompactionResult,
    ContextCompactor,
    ContextRequest,
    ContextWindowFallbackWarning,
    ContextWindowSource,
    ModelCompactor,
    UnknownModelCapacityError,
)
from cayu.providers import GatewayProvider
from cayu.providers.gateway import HttpxGatewayTransport
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest

KEY = "synthetic-gateway-key"


def row(identity="example/model", **limits):
    metadata = {
        "schema_version": 1,
        "capability_id": "capability-v1",
        "protocol": "chat_completions",
    }
    metadata.update({"max_input_tokens": 1_000_000, "max_output_tokens": 64_000})
    metadata.update(limits)
    return {"id": identity, "object": "model", "owned_by": "example", "cayu": metadata}


class Gateway:
    """A Gateway that serves ``rows`` on /v1/models and records each request."""

    def __init__(self, rows=(), *, status=200):
        self.rows = list(rows)
        self.status = status
        self.requests: list[httpx.Request] = []
        self.release: asyncio.Event | None = None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.release is not None:
            await self.release.wait()
        body = json.dumps({"object": "list", "data": self.rows}).encode()
        return httpx.Response(self.status, stream=httpx.ByteStream(body))

    def provider(self, base_url: str = "https://gateway.example/v1") -> GatewayProvider:
        transport = HttpxGatewayTransport()
        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        return GatewayProvider(base_url=base_url, api_key=KEY, transport=transport)


def policy_for(provider: GatewayProvider, model: str = "example/model", **options):
    return AdaptiveCompactionContextPolicy(
        compactor=ModelCompactor(provider=provider, model=model), **options
    )


async def request_for(model: str = "example/model") -> ContextRequest:
    session = await InMemorySessionStore().create(
        RunRequest(agent_name="assistant", messages=[]),
        identity=SessionIdentity(provider_name="cayu_gateway", model=model),
    )
    return ContextRequest(
        session=session,
        agent=AgentSpec(name="assistant", model=model, provider_name="cayu_gateway"),
        messages=[Message.text("user", "Hello.")],
        step=1,
    )


@pytest.mark.anyio
async def test_the_first_request_reads_the_served_limits_and_later_ones_reuse_them():
    gateway = Gateway([row(), row("example/other", max_input_tokens=500_000)])
    provider = gateway.provider()
    policy = policy_for(provider)
    agent = AgentSpec(name="assistant", model="example/model")
    try:
        # Building the provider and the policy, or checking an agent, reads nothing.
        with pytest.raises(UnknownModelCapacityError, match="'example/model'"):
            policy.resolve_agent_budget(agent, provider)
        assert gateway.requests == []

        # The first request's context build reads them.
        result = await policy.build_with_checkpoint(await request_for(), checkpoint=None)
        assert result.messages and len(gateway.requests) == 1

        budget = policy.resolve_agent_budget(agent, provider)
        assert (budget.context_window, budget.window_source) == (
            1_000_000,
            ContextWindowSource.MODEL_CATALOG,
        )
        assert (budget.reply_reserve_tokens, budget.summary_reserve_tokens) == (64_000, 64_000)
        # A second policy on the same provider reads nothing new.
        other = policy_for(provider, "example/other")
        assert (await other.aresolve_budget(await request_for("example/other"))).context_window == (
            500_000
        )
        assert len(gateway.requests) == 1
        request = gateway.requests[0]
        assert (request.method, str(request.url)) == ("GET", "https://gateway.example/v1/models")
        assert request.headers["authorization"] == f"Bearer {KEY}"
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_concurrent_first_requests_and_the_price_book_share_one_lookup():
    gateway = Gateway([row()])
    gateway.release = asyncio.Event()
    provider = gateway.provider()
    policies = [policy_for(provider), policy_for(provider)]
    try:
        waiting = [
            asyncio.ensure_future(policy.aresolve_budget(await request_for()))
            for policy in policies
        ]
        prices = asyncio.ensure_future(provider.price_book())
        # The lookup waits on the Gateway without blocking the event loop.
        for _ in range(5):
            await asyncio.sleep(0)
        assert len(gateway.requests) == 1 and not any(task.done() for task in waiting)
        gateway.release.set()
        budgets = await asyncio.gather(*waiting)
        with pytest.raises(ValueError, match="no supported token prices"):
            await prices
    finally:
        await provider.aclose()

    assert [budget.context_window for budget in budgets] == [1_000_000, 1_000_000]
    assert len(gateway.requests) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "limits",
    [
        {"max_input_tokens": None},
        {"max_output_tokens": 0},
        {"max_input_tokens": True},
        {"max_output_tokens": "64000"},
    ],
)
async def test_a_model_without_served_limits_is_an_unknown_model(limits):
    gateway = Gateway([row(), row("example/unlimited", **limits)])
    provider = gateway.provider()
    try:
        for model in ("example/unlimited", "example/unserved"):
            # A compactor on the model has no output limit to reserve for its summary.
            with pytest.raises(UnknownModelCapacityError, match=f"cayu_gateway/{model}"):
                await policy_for(provider, model).aresolve_budget(await request_for())
            # With the compactor's limit known, the agent's window is the unknown part.
            with pytest.raises(UnknownModelCapacityError, match=f"model {model!r}"):
                await policy_for(provider).aresolve_budget(await request_for(model))
            # A fallback window applies as for any unlisted model.
            fallback = policy_for(
                provider, fallback_context_window=400_000, fallback_max_output_tokens=8_000
            )
            budget = await fallback.aresolve_budget(await request_for(model))
            assert budget.window_source is ContextWindowSource.FALLBACK
            with pytest.warns(ContextWindowFallbackWarning):
                await fallback.build_with_checkpoint(await request_for(model), checkpoint=None)
    finally:
        await provider.aclose()
    assert len(gateway.requests) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("failure", [{"status": 404}, {"rows": [{"id": ""}]}])
async def test_a_failed_read_is_logged_once_and_read_again_on_the_next_request(failure, caplog):
    gateway = Gateway(failure.get("rows", ()), status=failure.get("status", 200))
    provider = gateway.provider()
    policy = policy_for(provider)
    try:
        with caplog.at_level(logging.WARNING, logger="cayu.providers.gateway"):
            for _ in range(2):
                with pytest.raises(UnknownModelCapacityError):
                    await policy.aresolve_budget(await request_for())
        assert len(gateway.requests) == 2
        [record] = caplog.records
        assert "model limits could not be read" in record.getMessage()
        assert KEY not in record.getMessage() and "gateway.example" not in record.getMessage()

        gateway.status, gateway.rows = 200, [row()]
        budget = await policy.aresolve_budget(await request_for())
        assert budget.context_window == 1_000_000
        await policy.aresolve_budget(await request_for())
    finally:
        await provider.aclose()
    assert len(gateway.requests) == 3


@pytest.mark.anyio
async def test_a_model_the_bundled_catalog_sizes_reads_nothing():
    gateway = Gateway([row()])
    provider = gateway.provider()
    policy = AdaptiveCompactionContextPolicy(
        compactor=ModelCompactor(provider=provider, model="claude-sonnet-4-6"),
        catalog_provider_names={"cayu_gateway": "anthropic"},
    )
    try:
        budget = await policy.aresolve_budget(await request_for("claude-sonnet-4-6"))
    finally:
        await provider.aclose()
    assert budget.catalog_provider_name == "anthropic"
    assert gateway.requests == []


@pytest.mark.anyio
async def test_served_limits_are_not_part_of_the_policy_identity():
    first, second = Gateway([row()]), Gateway([row(max_input_tokens=500_000)])
    providers = [first.provider(), second.provider("https://other-gateway.example/v1")]
    policies = [policy_for(provider) for provider in providers]
    try:
        before = [policy.configuration_material() for policy in policies]
        budgets = [await policy.aresolve_budget(await request_for()) for policy in policies]
        after = [policy.configuration_material() for policy in policies]
    finally:
        for provider in providers:
            await provider.aclose()

    assert [budget.context_window for budget in budgets] == [1_000_000, 500_000]
    assert before[0] == before[1] == after[0] == after[1]


class FixedSummaryCompactor(ContextCompactor):
    """Summarizes whatever it is given as one fixed sentence."""

    def provider_budget_identity(self, session):
        del session
        return None

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        return CompactionResult(
            summary="Summary of the earlier turns.", covered_message_count=len(request.messages)
        )


@pytest.mark.anyio
async def test_uncompacted_if_unsized_runs_an_unsized_model_without_compacting(caplog):
    gateway = Gateway([row(), row("example/small", max_input_tokens=200_000)])
    provider = gateway.provider()
    policy = policy_for(provider, uncompacted_if_unsized=True)
    try:
        with caplog.at_level(logging.WARNING, logger="cayu.context.adaptive"):
            for _ in range(2):
                # Unlisted, and a window that can't hold two 64,000-token output limits
                # (reply and summary) plus recent context.
                for model in ("example/unserved", "example/small"):
                    request = await request_for(model)
                    result = await policy.build_with_checkpoint(request, checkpoint=None)
                    assert result.messages == request.messages
                    assert (result.checkpoint, result.compaction_telemetry) == (None, [])
        # A model the Gateway sizes still compacts by its budget.
        assert (await policy.aresolve_budget(await request_for())).context_window == 1_000_000
        # An explicit compaction still says why it can't run.
        forced = (await request_for("example/unserved")).model_copy(
            update={"force_compaction": True}
        )
        with pytest.raises(UnknownModelCapacityError):
            await policy.build_with_checkpoint(forced, checkpoint=None)
    finally:
        await provider.aclose()

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    assert "cayu_gateway/example/unserved runs without compaction" in messages[0]
    assert "cayu_gateway/example/small runs without compaction" in messages[1]
    assert "too small" in messages[1]


@pytest.mark.anyio
async def test_an_uncompacted_request_keeps_an_earlier_compaction_summary():
    provider = Gateway([row()]).provider()
    request = (await request_for("example/unserved")).model_copy(
        update={
            "messages": [
                Message.text("user", "The task."),
                *(
                    Message.text(role, f"Turn {turn}.")
                    for turn in range(6)
                    for role in ("assistant", "user")
                ),
            ]
        }
    )
    earlier = await CheckpointCompactionContextPolicy(
        compactor=FixedSummaryCompactor(),
        # Room for the summary and the last turns; forced, so the trigger isn't reached.
        compact_after_estimated_context_tokens=1_000,
        max_recent_context_tokens=10,
    ).build_with_checkpoint(request.model_copy(update={"force_compaction": True}), checkpoint=None)
    assert earlier.checkpoint is not None
    assert len(earlier.messages) < len(request.messages)
    try:
        result = await policy_for(provider, uncompacted_if_unsized=True).build_with_checkpoint(
            request, checkpoint=earlier.checkpoint
        )
    finally:
        await provider.aclose()

    assert [message.model_dump() for message in result.messages] == [
        message.model_dump() for message in earlier.messages
    ]
    assert "Summary of the earlier turns." in json.dumps(
        [m.model_dump(mode="json") for m in result.messages]
    )
    assert result.checkpoint is None


def test_uncompacted_if_unsized_is_not_part_of_the_policy_identity():
    provider = Gateway([row()]).provider()

    assert (
        policy_for(provider, uncompacted_if_unsized=True).configuration_material()
        == policy_for(provider).configuration_material()
    )


@pytest.mark.anyio
async def test_an_earlier_price_book_read_supplies_the_served_limits():
    gateway = Gateway([row()])
    provider = gateway.provider()
    try:
        # These rows carry no prices, but the lookup itself succeeded.
        with pytest.raises(ValueError, match="no supported token prices"):
            await provider.price_book()
        budget = await policy_for(provider).aresolve_budget(await request_for())
    finally:
        await provider.aclose()

    assert budget.context_window == 1_000_000
    assert len(gateway.requests) == 1
