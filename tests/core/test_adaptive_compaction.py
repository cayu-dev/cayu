"""AdaptiveCompactionContextPolicy sizes checkpoint compaction to the active model."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import warnings
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from tests.runtime.runtime_budget_support import fake_budget_limit
from tests.runtime.runtime_provider_support import FakeProvider

import cayu
from cayu import AgentSpec, Message
from cayu.applications import CayuApp
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation, InMemoryBudgetLedger
from cayu.budgets.pricing import ModelCatalog, ModelInfo, Provenance, default_model_catalog
from cayu.budgets.run_limits import RunLimits
from cayu.context import (
    AdaptiveCompactionContextPolicy,
    CheckpointCompactionContextPolicy,
    CompactionRequest,
    CompactionResult,
    ContextCompactor,
    ContextPolicy,
    ContextPressureSource,
    ContextRequest,
    ContextWindowFallbackWarning,
    ContextWindowSource,
    ModelCompactor,
    ReplyReserveSource,
    TranscriptDigestCompactor,
    UnknownModelCapacityError,
)
from cayu.context.base import (
    _DEFAULT_CHECKPOINT_COMPACTION_SUMMARY_PREFIX as SUMMARY_PREFIX,
)
from cayu.context.base import (
    ContextBuildError,
    ContextPressureOverhead,
    ContextUsageState,
    ObservedDeltaContextEstimator,
    _context_overhead_sha256,
    _estimate_model_facing_context_pressure,
    _model_request_overhead_sha256,
    context_build_termination_checkpoint_error,
    context_build_termination_compaction_telemetry,
    context_input_coverage,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.providers.anthropic import AnthropicProvider
from cayu.providers.base import (
    InputTokenCountConfidence,
    InputTokenCountMethod,
    InputTokenCountResult,
    ModelRequest,
    ModelStreamEvent,
    TargetedToolProjectionRequest,
    ToolDiscoveryProjectionRequest,
)
from cayu.providers.hosted import HostedTool, OpenAIWebSearch
from cayu.providers.request_controls import ModelRequestControls
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime import _execution_profile_admission as execution_profile_admission
from cayu.runtime._fork_cap_requests import (
    bound_reserved_output_request,
    request_input_token_upper_bound,
)
from cayu.runtime._model_step_executor import (
    _all_registered_tool_exposure,
    _context_pressure_overhead,
    _context_usage_state_from_model_completed_event,
)
from cayu.runtime._request_controls import output_token_cap
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import CompactSessionRequest, ResumeRequest, RunRequest
from cayu.storage import SQLiteSessionStore
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.discovery import ToolDiscoveryProjectionKind
from cayu.tools.exposure import (
    StaticToolExposurePolicy,
    ToolExposureDecision,
    ToolExposureMode,
    ToolExposurePolicy,
    ToolExposurePolicyRequest,
)
from cayu.tools.targeted_projection import TargetedToolProjectionKind

SMALL = ModelInfo(
    provider_name="fake",
    model="fake-model",
    context_window=32_000,
    max_output_tokens=4_000,
    provenance=Provenance(source="test", url="https://example.com/models", as_of="2026-01-01"),
)
CATALOG = ModelCatalog(
    catalog_version="test",
    generated_at="2026-01-01",
    models=(*default_model_catalog().models, SMALL),
)


def words(tokens: int) -> str:
    """Prose the local estimate counts as exactly ``tokens`` tokens (five characters each)."""

    return "word " * tokens


class GrowingSummaryCompactor(ContextCompactor):
    """Folds new source into a summary that grows each time, up to a token limit."""

    def __init__(self, *, limit: int, growth: int) -> None:
        self.limit = limit
        self.growth = growth
        self.requests: list[CompactionRequest] = []

    def provider_budget_identity(self, session):
        del session
        return None

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        self.requests.append(request)
        previous = 0 if request.existing_summary is None else len(request.existing_summary) // 5
        return CompactionResult(
            summary=words(min(self.limit, previous + self.growth)),
            covered_message_count=len(request.messages),
            represented_existing_summary_sha256=(
                None
                if request.existing_summary is None
                else hashlib.sha256(request.existing_summary.encode()).hexdigest()
            ),
        )


def local_count(messages: list[Message]) -> int:
    return (
        ObservedDeltaContextEstimator()
        .estimate_full_request(usage=ContextUsageState(), messages=messages)
        .estimated_context_input_tokens
    )


async def exact_counter(messages: list[Message]) -> int:
    """A provider whose tokenizer agrees with the local estimate."""

    return local_count(messages)


def _request(
    messages: list[Message],
    *,
    provider: str = "anthropic",
    model: str = "claude-haiku-4-5",
    cap: int | None = None,
    counter=exact_counter,
) -> ContextRequest:
    async def session():
        store = InMemorySessionStore()
        return await store.create(
            RunRequest(agent_name="assistant", messages=[]),
            identity=SessionIdentity(provider_name=provider, model=model),
        )

    return ContextRequest(
        session=asyncio.run(session()),
        agent=AgentSpec(name="assistant", model=model, provider_name=provider),
        messages=messages,
        step=1,
        max_output_tokens=cap,
        count_input_tokens=counter,
    )


def _estimate(request: ContextRequest, messages: list[Message]) -> int:
    return _estimate_model_facing_context_pressure(
        request=request, messages=messages
    ).estimated_context_input_tokens


def _completed(result) -> int:
    return sum(
        item.event_type is EventType.CONTEXT_COMPACTION_COMPLETED
        for item in result.compaction_telemetry
    )


@pytest.mark.parametrize(
    ("provider", "model", "cap", "compactor", "trigger"),
    [
        # The reply's request names 4,096 output tokens; the compactor's own request
        # names none, so Anthropic's adapter sends the model's own output limit.
        ("anthropic", "claude-haiku-4-5", 4_096, "anthropic", 200_000 - 4_096 - 64_000),
        ("anthropic", "claude-sonnet-5", 4_096, "anthropic", 1_000_000 - 4_096 - 128_000),
        # No caps: the model's 128,000-token limit, and the digest's 8,000 characters.
        ("openai", "gpt-6-sol", None, "digest", 1_050_000 - 128_000 - 8_000),
    ],
)
def test_trigger_is_the_window_less_what_the_next_request_needs(
    provider, model, cap, compactor, trigger
):
    built = (
        ModelCompactor(provider=AnthropicProvider(api_key="test-key"), model=model)
        if compactor == "anthropic"
        else TranscriptDigestCompactor()
    )
    policy = AdaptiveCompactionContextPolicy(compactor=built)
    budget = policy.resolve_budget(_request([], provider=provider, model=model, cap=cap))
    assert budget.trigger_tokens == trigger
    assert budget.retained_context_tokens == trigger // 2
    assert budget.window_source is ContextWindowSource.MODEL_CATALOG
    assert (
        budget.context_window
        - budget.reply_reserve_tokens
        - budget.summary_reserve_tokens
        - budget.margin_tokens
        == trigger
    )


def test_the_cap_is_the_one_the_adapter_will_send():
    provider = AnthropicProvider(api_key="test-key")
    # With no cap named, the adapter sends the model's own output limit.
    assert output_token_cap(provider, model="claude-haiku-4-5", options={}) == 64_000
    assert (
        output_token_cap(
            provider, model="claude-haiku-4-5", options={"anthropic": {"max_tokens": 2_000}}
        )
        == 2_000
    )
    # A provider that reports no controls leaves the model's own limit in charge.
    assert output_token_cap(FakeProvider([]), model="fake-model", options={}) is None


def test_an_agent_is_budgeted_as_its_requests_are():
    provider = AnthropicProvider(api_key="test-key")
    options = {"anthropic": {"max_tokens": 2_000}}
    policy = AdaptiveCompactionContextPolicy(
        compactor=ModelCompactor(provider=provider, model="claude-haiku-4-5", options=options)
    )
    agent = AgentSpec(
        name="assistant",
        model="claude-haiku-4-5",
        provider_name="anthropic",
        provider_options=options,
    )
    # The agent's provider options give the reply cap its requests will carry.
    assert policy.resolve_agent_budget(agent, provider) == policy.resolve_budget(
        _request([], cap=2_000)
    )
    # Uncapped, the reply and the summary each take the model's whole output limit.
    uncapped = AdaptiveCompactionContextPolicy(
        compactor=ModelCompactor(provider=provider, model="claude-haiku-4-5")
    )
    with pytest.raises(ValueError, match="too small"):
        uncapped.resolve_agent_budget(agent.model_copy(update={"provider_options": {}}), provider)
    # A provider that sends no cap, for a model the catalog doesn't list.
    with pytest.raises(UnknownModelCapacityError, match="no output limit for fake/unlisted"):
        AdaptiveCompactionContextPolicy(
            compactor=ModelCompactor(provider=FakeProvider([]), model="unlisted")
        )


@pytest.mark.parametrize(
    ("cap", "reserve", "source"),
    [
        (2_000, 2_000, ReplyReserveSource.REQUEST_LIMIT),
        (500_000, 64_000, ReplyReserveSource.REQUEST_LIMIT),
        (None, 64_000, ReplyReserveSource.MODEL_LIMIT),
    ],
)
def test_reply_reserve_is_the_request_cap_bounded_by_the_model(cap, reserve, source):
    policy = AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor())
    budget = policy.resolve_budget(_request([], cap=cap))
    assert (budget.reply_reserve_tokens, budget.reply_reserve_source) == (reserve, source)


def test_caps_only_lower_the_trigger():
    def trigger(**config) -> int:
        policy = AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor(), **config)
        return policy.resolve_budget(
            _request([], model="claude-sonnet-5", cap=4_096)
        ).trigger_tokens

    full = 1_000_000 - 4_096 - 8_000
    assert trigger() == full
    assert trigger(max_context_tokens=2_000_000, max_context_ratio=1.0) == full
    assert trigger(max_context_tokens=500_000) == 500_000 - 4_096 - 8_000
    assert trigger(max_context_ratio=0.5) == 500_000 - 4_096 - 8_000
    assert trigger(estimation_margin_tokens=1_000) == full - 1_000
    policy = AdaptiveCompactionContextPolicy(
        compactor=TranscriptDigestCompactor(), retained_context_tokens=10_000
    )
    assert policy.resolve_budget(_request([], cap=4_096)).retained_context_tokens == 10_000
    with pytest.raises(ValueError, match="max_context_ratio"):
        AdaptiveCompactionContextPolicy(
            compactor=TranscriptDigestCompactor(), max_context_ratio=1.5
        )


def test_unknown_capacity_raises_unless_a_fallback_is_set():
    request = _request([], provider="custom", model="custom-model")
    with pytest.raises(UnknownModelCapacityError, match="ModelInfo\\(provider_name='custom'"):
        AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor()).resolve_budget(
            request
        )
    window_only = AdaptiveCompactionContextPolicy(
        compactor=TranscriptDigestCompactor(), fallback_context_window=64_000
    )
    with pytest.raises(UnknownModelCapacityError, match="output"):
        window_only.resolve_budget(request)
    budget = window_only.resolve_budget(request.model_copy(update={"max_output_tokens": 2_000}))
    assert budget.window_source is ContextWindowSource.FALLBACK
    policy = AdaptiveCompactionContextPolicy(
        compactor=TranscriptDigestCompactor(),
        fallback_context_window=64_000,
        fallback_max_output_tokens=8_000,
    )
    budget = policy.resolve_budget(request)
    assert budget.trigger_tokens == 64_000 - 8_000 - 8_000
    assert budget.uses_fallback
    with_task = request.model_copy(update={"messages": [Message.text("user", "Task.")]})
    with pytest.warns(ContextWindowFallbackWarning, match="fallback window of 64000"):
        asyncio.run(policy.build_with_checkpoint(with_task, checkpoint=None))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        catalog_policy = AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor())
        asyncio.run(
            catalog_policy.build_with_checkpoint(
                _request([Message.text("user", "Task.")]), checkpoint=None
            )
        )


def test_summary_reserve_is_the_bound_the_compactor_is_held_to():
    anthropic = AnthropicProvider(api_key="test-key")
    capped = ModelCompactor(
        provider=anthropic, model="claude-haiku-4-5", options={"anthropic": {"max_tokens": 2_500}}
    )
    assert AdaptiveCompactionContextPolicy(compactor=capped).summary_reserve_tokens == 2_500
    # Without a cap the compactor's model limit bounds it.
    unreported = ModelCompactor(provider=FakeProvider([]), model="fake-model")
    policy = AdaptiveCompactionContextPolicy(compactor=unreported, model_catalog=CATALOG)
    assert policy.summary_reserve_tokens == 4_000
    digest = TranscriptDigestCompactor(max_summary_chars=3_000)
    assert AdaptiveCompactionContextPolicy(compactor=digest).summary_reserve_tokens == 3_000
    with pytest.raises(ValueError, match="less than the compactor's own summary bound"):
        AdaptiveCompactionContextPolicy(compactor=digest, reserved_summary_tokens=1_000)
    custom = GrowingSummaryCompactor(limit=1_000, growth=100)
    with pytest.raises(ValueError, match="reserved_summary_tokens"):
        AdaptiveCompactionContextPolicy(compactor=custom)
    with pytest.raises(ValueError, match="too small"):
        AdaptiveCompactionContextPolicy(
            compactor=custom, reserved_summary_tokens=20_000, model_catalog=CATALOG
        ).resolve_budget(_request([], provider="fake", model="fake-model"))


@pytest.mark.parametrize(
    ("provider", "model"),
    [("fake", "fake-model"), ("anthropic", "claude-haiku-4-5"), ("anthropic", "claude-sonnet-5")],
)
def test_compaction_starts_exactly_at_the_trigger(provider, model):
    compactor = GrowingSummaryCompactor(limit=2_000, growth=2_000)
    policy = AdaptiveCompactionContextPolicy(
        compactor=compactor, reserved_summary_tokens=2_000, model_catalog=CATALOG
    )
    head = [Message.text("system", "Follow the policy."), Message.text("user", "Original task.")]
    probe = _request(head, provider=provider, model=model, cap=1_000)
    budget = policy.resolve_budget(probe)
    assert budget.trigger_tokens == budget.context_window - 1_000 - 2_000
    size = budget.trigger_tokens // 8
    body: list[Message] = []
    for _ in range(8):
        body += [Message.text("assistant", "ok"), Message.text("user", words(size))]
    missing = budget.trigger_tokens - _estimate(probe, [*head, *body])
    last = size + missing
    at = probe.model_copy(
        update={"messages": [*head, *body[:-1], Message.text("user", words(last))]}
    )
    below = probe.model_copy(
        update={"messages": [*head, *body[:-1], Message.text("user", words(last - 1))]}
    )
    assert _estimate(at, at.messages) == budget.trigger_tokens
    assert _estimate(below, below.messages) == budget.trigger_tokens - 1

    untouched = asyncio.run(policy.build_with_checkpoint(below, checkpoint=None))
    assert compactor.requests == [] and untouched.checkpoint is None
    compacted = asyncio.run(policy.build_with_checkpoint(at, checkpoint=None))
    assert len(compactor.requests) == 1
    after = _estimate(at, compacted.messages)
    # The request fits its window with the reply and summary reserves intact,
    # and compaction freed at least as much as it kept.
    assert after <= budget.retained_context_tokens
    assert (
        after + budget.reply_reserve_tokens + budget.summary_reserve_tokens <= budget.context_window
    )
    assert compacted.messages[:2] == head


def test_a_growing_session_never_compacts_in_a_loop_or_fails():
    compactor = GrowingSummaryCompactor(limit=4_000, growth=900)
    policy = AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=4_000)
    messages = [
        Message.text("system", "Follow the policy."),
        Message.text("user", "Original task."),
    ]
    checkpoint = None
    budget = policy.resolve_budget(_request(messages, cap=4_096))
    compactions: list[int] = []
    for turn in range(80):
        call = f"read_{turn}"
        messages += [
            Message.tool_call(tool_call_id=call, tool_name="read", arguments={}),
            Message.tool_result(tool_call_id=call, tool_name="read", content=words(9_000)),
        ]
        request = _request(messages, cap=4_096)
        result = asyncio.run(policy.build_with_checkpoint(request, checkpoint=checkpoint))
        estimate = _estimate(request, result.messages)
        assert estimate < budget.trigger_tokens
        if _completed(result):
            compactions.append(turn)
            assert estimate <= budget.retained_context_tokens
        checkpoint = result.checkpoint or checkpoint
    assert len(compactions) >= 5
    # Between two compactions the session grows by at least the space one frees.
    gaps = [later - earlier for earlier, later in itertools.pairwise(compactions)]
    assert min(gaps) * 9_000 >= budget.trigger_tokens - budget.retained_context_tokens - 9_000
    # The summary grew to its 4,000-token bound without a failed build.
    assert len(checkpoint["context_compaction"]["summary"]) // 5 == 4_000


def test_a_switch_to_a_smaller_window_compacts_before_its_first_request():
    compactor = GrowingSummaryCompactor(limit=2_000, growth=2_000)
    policy = AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=2_000)
    messages = [
        Message.text("system", "Follow the policy."),
        Message.text("user", "Original task."),
    ]
    for _ in range(12):
        messages += [Message.text("assistant", "ok"), Message.text("user", words(25_000))]
    large = _request(messages, model="claude-sonnet-5", cap=4_096)
    assert _estimate(large, messages) > 300_000
    kept = asyncio.run(policy.build_with_checkpoint(large, checkpoint=None))
    assert compactor.requests == [] and kept.checkpoint is None
    small = _request(messages, model="claude-haiku-4-5", cap=4_096)
    budget = policy.resolve_budget(small)
    switched = asyncio.run(policy.build_with_checkpoint(small, checkpoint=kept.checkpoint))
    assert len(compactor.requests) == 1
    assert _estimate(small, switched.messages) <= budget.retained_context_tokens


def test_a_restarted_policy_rebuilds_the_same_context_from_its_checkpoint():
    def policy(compactor):
        return AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=2_000)

    messages = [
        Message.text("system", "Follow the policy."),
        Message.text("user", "Original task."),
    ]
    for _ in range(10):
        messages += [Message.text("assistant", "ok"), Message.text("user", words(20_000))]
    request = _request(messages, cap=4_096)
    first = GrowingSummaryCompactor(limit=2_000, growth=2_000)
    built = asyncio.run(policy(first).build_with_checkpoint(request, checkpoint=None))
    assert len(first.requests) == 1
    restarted = GrowingSummaryCompactor(limit=2_000, growth=2_000)
    rebuilt = asyncio.run(
        policy(restarted).build_with_checkpoint(request, checkpoint=built.checkpoint)
    )
    assert rebuilt.messages == built.messages and restarted.requests == []


def _profile_fingerprint(policy: AdaptiveCompactionContextPolicy) -> str:
    app = CayuApp()
    app.register_provider(FakeProvider([]), default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), context_policy=policy)
    return execution_profile_admission.resolve_execution_profile_identity(
        finalization=execution_profile_admission.model_finalization_material(
            max_steps=64, limits=RunLimits(), retry_policy=RetryPolicy()
        ),
        registered_agent=app._agents["assistant"],
        provider_name="fake",
        model="fake-model",
        durable_system_prompt=None,
        runtime_name="cayu",
        runtime_version="test",
        redactor=app._secret_redactor,
        process_identity=app._execution_profile_process_identity,
    ).fingerprint


def test_execution_profile_survives_a_restart_and_tracks_configuration():
    def policy(**config):
        return AdaptiveCompactionContextPolicy(
            compactor=ModelCompactor(
                provider=AnthropicProvider(api_key="test-key"), model="claude-haiku-4-5"
            ),
            model_catalog=CATALOG,
            **config,
        )

    # Each app has its own process identity, so equal fingerprints mean a paused
    # session can resume in a new process.
    assert _profile_fingerprint(policy()) == _profile_fingerprint(policy())
    assert _profile_fingerprint(policy()) != _profile_fingerprint(policy(max_context_ratio=0.5))
    assert _profile_fingerprint(policy()) != _profile_fingerprint(
        AdaptiveCompactionContextPolicy(
            compactor=ModelCompactor(
                provider=AnthropicProvider(api_key="test-key"), model="claude-haiku-4-5"
            ),
            model_catalog=ModelCatalog(
                catalog_version="other", generated_at="2026-01-01", models=CATALOG.models
            ),
        )
    )


def test_a_runtime_session_compacts_once_and_continues_after_restart():
    # A 60,000-token model with a 500-token output limit, and a model compactor
    # on a provider that reports no cap, so both reserves are the model's 500:
    # trigger = 60,000 - 500 - 500 = 59,000 input tokens. The scripted provider
    # has no count endpoint, so the decision uses the byte upper bound, which
    # for this prose is about five times the local estimate.
    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 60_000, "max_output_tokens": 500}),),
    )

    def reply(text):
        return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed({})]

    def app_with(store, provider, summaries):
        app = CayuApp(session_store=store)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=ModelCompactor(
                    provider=ScriptedModelProvider(
                        [reply(text) for text in summaries] or [reply("unused")], name="fake"
                    ),
                    model="fake-model",
                ),
                model_catalog=catalog,
            ),
        )
        return app

    async def turn(app, text):
        messages = [Message.text("user", text)]
        if await app.session_store.load("sess_adaptive") is None:
            run = app.run(
                RunRequest(agent_name="assistant", session_id="sess_adaptive", messages=messages)
            )
        else:
            run = app.resume(ResumeRequest(session_id="sess_adaptive", messages=messages))
        return [event async for event in run]

    async def exercise():
        store = InMemorySessionStore()
        provider = ScriptedModelProvider(
            [reply(f"answer {index}") for index in range(3)], name="fake"
        )
        app = app_with(store, provider, ["The user sent two long notes; both were read."])
        events = []
        for _ in range(3):
            events += await turn(app, words(4_000))
        compactions = [e for e in events if e.type is EventType.CONTEXT_COMPACTION_COMPLETED]
        assert len(compactions) == 1
        # No request went out that could exceed the window beside the reply.
        for request in provider.requests:
            bound = request_input_token_upper_bound(request, provider)
            assert bound is not None and bound + 500 <= 59_000
        # The third request (about 60,000 bytes uncompacted) went out compacted.
        summarized = provider.requests[-1].messages
        assert summarized[1].content[0].text.startswith(SUMMARY_PREFIX)

        restarted_provider = ScriptedModelProvider([reply("after restart")], name="fake")
        restarted = app_with(store, restarted_provider, ["Everything so far, summarized."])
        events = await turn(restarted, "Short follow-up.")
        assert not [e for e in events if e.type is EventType.CONTEXT_COMPACTION_STARTED]
        assert restarted_provider.requests[0].messages[: len(summarized)] == summarized

        # Explicit compaction works through the adaptive policy too.
        session = await store.load("sess_adaptive")
        cursor = (await store.load_transcript_snapshot("sess_adaptive")).cursor
        events = [
            event
            async for event in restarted.compact_session(
                CompactSessionRequest(
                    session_id="sess_adaptive",
                    idempotency_key="compact-now",
                    expected_run_epoch=session.run_epoch,
                    expected_transcript_cursor=cursor,
                )
            )
        ]
        assert [e for e in events if e.type is EventType.CONTEXT_COMPACTION_COMPLETED]

    asyncio.run(exercise())


def test_context_requests_carry_the_cap_the_provider_will_send():
    class CappedProvider(ScriptedModelProvider):
        def request_controls(self, request):
            del request
            return ModelRequestControls(max_output_tokens=777)

    class RecordingPolicy(ContextPolicy):
        caps: list[int | None] = []

        async def build(self, request):
            self.caps.append(request.max_output_tokens)
            return request.messages

    app = CayuApp()
    app.register_provider(
        CappedProvider([[ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({})]]),
        default=True,
    )
    policy = RecordingPolicy()
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), context_policy=policy)

    async def run():
        request = RunRequest(agent_name="assistant", messages=[Message.text("user", "Hi")])
        return [event async for event in app.run(request)]

    asyncio.run(run())
    assert policy.caps == [777]


class OneMessageCompactor(GrowingSummaryCompactor):
    """Covers one message per call, like a compactor whose input is bounded."""

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        result = await super().compact(request)
        return result.model_copy(update={"covered_message_count": 1})


def test_a_partial_compactor_keeps_folding_toward_the_target_in_one_build():
    compactor = OneMessageCompactor(limit=1_000, growth=100)
    policy = AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=1_000)
    messages = [
        Message.text("system", "Follow the policy."),
        Message.text("user", "Original task."),
    ]
    for _ in range(14):
        messages += [Message.text("assistant", "ok"), Message.text("user", words(14_000))]
    request = _request(messages, cap=4_096)
    budget = policy.resolve_budget(request)
    assert _estimate(request, messages) >= budget.trigger_tokens
    result = asyncio.run(policy.build_with_checkpoint(request, checkpoint=None))
    # One call frees at most one 14,000-token message. The build keeps folding
    # toward the retained target for up to max_compaction_passes calls, and
    # missing that target is not an error.
    assert len(compactor.requests) == 8
    assert _completed(result) == 8
    after = _estimate(request, result.messages)
    assert budget.retained_context_tokens < after < budget.trigger_tokens - 3 * 14_000


class FailingTurnCompactor(GrowingSummaryCompactor):
    """Covers one turn (two messages) per call and fails on a chosen call."""

    def __init__(self, *, fail_on_call: int) -> None:
        super().__init__(limit=1_000, growth=100)
        self.fail_on_call = fail_on_call

    async def compact(self, request: CompactionRequest) -> CompactionResult:
        if len(self.requests) + 1 == self.fail_on_call:
            self.requests.append(request)
            raise RuntimeError("provider overloaded")
        result = await super().compact(request)
        return result.model_copy(update={"covered_message_count": 2})


def _fourteen_long_turns() -> list[Message]:
    messages = [
        Message.text("system", "Follow the policy."),
        Message.text("user", "Original task."),
    ]
    for _ in range(14):
        messages += [Message.text("assistant", "ok"), Message.text("user", words(14_000))]
    return messages


def test_a_failed_optional_pass_keeps_the_context_the_earlier_passes_built():
    compactor = FailingTurnCompactor(fail_on_call=2)
    policy = AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=1_000)
    request = _request(_fourteen_long_turns(), cap=4_096)
    budget = policy.resolve_budget(request)
    result = asyncio.run(policy.build_with_checkpoint(request, checkpoint=None))
    assert len(compactor.requests) == 2
    # The first call folded one turn and brought the request under the trigger;
    # the second, optional, call failed.
    assert result.checkpoint["context_compaction"]["compacted_transcript_cursor"] == 4
    events = [item.event_type for item in result.compaction_telemetry]
    assert events.count(EventType.CONTEXT_COMPACTION_COMPLETED) == 1
    assert EventType.CONTEXT_COMPACTION_FAILED in events
    failed = next(
        item.payload
        for item in result.compaction_telemetry
        if item.event_type is EventType.CONTEXT_COMPACTION_FAILED
    )
    assert failed["error_type"] == "RuntimeError"
    assert _estimate(request, result.messages) < budget.trigger_tokens


def test_a_failed_first_pass_still_fails_the_build():
    compactor = FailingTurnCompactor(fail_on_call=1)
    policy = AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=1_000)
    with pytest.raises(ContextBuildError, match="provider overloaded"):
        asyncio.run(
            policy.build_with_checkpoint(
                _request(_fourteen_long_turns(), cap=4_096), checkpoint=None
            )
        )


def _growing(model: str, turns: int, tokens: int) -> list[list[Message]]:
    messages = [
        Message.text("system", "Follow the policy."),
        Message.text("user", "Original task."),
    ]
    steps = []
    for _ in range(turns):
        messages = [*messages, Message.text("assistant", "ok"), Message.text("user", words(tokens))]
        steps.append(messages)
    del model
    return steps


def test_an_estimate_that_under_counts_still_compacts_before_the_window():
    async def tokenizer(messages):
        # A provider that counts a quarter more tokens than the local estimate.
        return local_count(messages) * 5 // 4

    compactor = GrowingSummaryCompactor(limit=4_000, growth=2_000)
    policy = AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=4_000)
    budget = policy.resolve_budget(_request([], model="claude-sonnet-5", cap=4_096))
    checkpoint = None
    compacted_at = []
    for messages in _growing("claude-sonnet-5", 12, 100_000):
        request = _request(messages, model="claude-sonnet-5", cap=4_096, counter=tokenizer)
        result = asyncio.run(policy.build_with_checkpoint(request, checkpoint=checkpoint))
        real = local_count(result.messages) * 5 // 4
        assert real < budget.trigger_tokens
        assert real + budget.reply_reserve_tokens <= budget.context_window
        if _completed(result):
            # The local estimate alone was still under the trigger here.
            compacted_at.append(local_count(messages) < budget.trigger_tokens)
        checkpoint = result.checkpoint or checkpoint
    assert compacted_at and compacted_at[0] is True


def test_the_count_is_requested_only_near_the_trigger():
    calls = []

    async def counter(messages):
        calls.append(len(messages))
        return local_count(messages)

    policy = AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor())
    far = _request(_growing("claude-haiku-4-5", 3, 1_000)[-1], cap=4_096, counter=counter)
    check = asyncio.run(policy.check_pressure(far, checkpoint=None))
    assert check.source is ContextPressureSource.UPPER_BOUND_BELOW_TRIGGER
    assert calls == []
    near = _request(_growing("claude-haiku-4-5", 8, 5_000)[-1], cap=4_096, counter=counter)
    check = asyncio.run(policy.check_pressure(near, checkpoint=None))
    assert check.source is ContextPressureSource.PROVIDER_COUNT
    assert len(calls) == 1 and check.measured_input_tokens == check.estimated_input_tokens


@pytest.mark.parametrize("counter", ["none", "failing"])
def test_without_a_count_the_upper_bound_decides(counter, caplog):
    async def failing(messages):
        raise RuntimeError("count endpoint down")

    compactor = GrowingSummaryCompactor(limit=1_000, growth=1_000)
    policy = AdaptiveCompactionContextPolicy(compactor=compactor, reserved_summary_tokens=1_000)
    messages = _growing("claude-haiku-4-5", 8, 5_000)[-1]
    request = _request(messages, cap=4_096, counter=None if counter == "none" else failing)
    budget = policy.resolve_budget(request)
    # The estimate is far below the trigger, but the byte bound is not.
    assert _estimate(request, messages) < budget.trigger_tokens // 4
    check = asyncio.run(policy.check_pressure(request, checkpoint=None))
    assert check.source is (
        ContextPressureSource.UPPER_BOUND
        if counter == "none"
        else ContextPressureSource.COUNT_FAILED
    )
    assert check.measured_input_tokens == check.upper_bound_input_tokens >= budget.trigger_tokens
    with caplog.at_level("WARNING", logger="cayu.context.adaptive"):
        result = asyncio.run(policy.build_with_checkpoint(request, checkpoint=None))
    assert _completed(result) == 1
    if counter == "failing":
        assert "count" in caplog.text and "failed" in caplog.text
    after = asyncio.run(policy.check_pressure(request, checkpoint=result.checkpoint, budget=budget))
    assert after.upper_bound_input_tokens < budget.trigger_tokens


def test_a_compacted_request_that_cannot_fit_the_window_is_refused():
    async def uneven(messages):
        # The provider counts the newest, largest message four times denser
        # than the local estimate, and everything else as estimated.
        return sum(
            local_count([message]) * (4 if len(str(message.content)) > 200_000 else 1)
            for message in messages
        )

    policy = AdaptiveCompactionContextPolicy(
        compactor=GrowingSummaryCompactor(limit=1_000, growth=1_000), reserved_summary_tokens=1_000
    )
    messages = [
        *_growing("claude-haiku-4-5", 8, 5_000)[-1],
        Message.text("assistant", "ok"),
        Message.text("user", words(50_000)),
    ]
    request = _request(messages, cap=4_096, counter=uneven)
    with pytest.raises(ContextBuildError, match="more than the") as refused:
        asyncio.run(policy.build_with_checkpoint(request, checkpoint=None))
    # The compaction itself is kept as evidence; only the request is refused.
    assert refused.value.checkpoint["context_compaction"]["summary"]


def test_a_renamed_provider_resolves_through_a_mapping_or_its_billing_name():
    request = _request([], provider="primary", cap=4_096)
    policy = AdaptiveCompactionContextPolicy(compactor=TranscriptDigestCompactor())
    with pytest.raises(
        UnknownModelCapacityError,
        match=r"ModelInfo\(provider_name='primary'.*catalog_provider_names",
    ):
        policy.resolve_budget(request)
    mapped = AdaptiveCompactionContextPolicy(
        compactor=TranscriptDigestCompactor(), catalog_provider_names={"primary": "anthropic"}
    )
    budget = mapped.resolve_budget(request)
    assert (budget.catalog_provider_name, budget.context_window) == ("anthropic", 200_000)
    billed = request.model_copy(update={"billing_provider_name": "anthropic"})
    assert policy.resolve_budget(billed).context_window == 200_000
    assert mapped.configuration_material() != policy.configuration_material()


def test_every_runtime_context_request_comes_from_the_shared_builder():
    root = Path(cayu.__file__).parent
    builders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if "ContextRequest(" in path.read_text(encoding="utf-8") and path.parts[-2] != "context"
    ]
    assert builders == ["runtime/_context_request.py"]


def test_explicit_compaction_uses_the_cap_the_provider_will_send():
    class CappedProvider(ScriptedModelProvider):
        def request_controls(self, request):
            del request
            return ModelRequestControls(max_output_tokens=500)

    # With the model's 16,000-token output limit as the reply reserve this
    # 20,000-token window is too small; with the provider's 500-token cap it fits.
    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 20_000, "max_output_tokens": 16_000}),),
    )

    async def exercise():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store)
        reply = [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({})]
        app.register_provider(CappedProvider([reply, reply], name="fake"), default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=TranscriptDigestCompactor(max_summary_chars=2_000),
                model_catalog=catalog,
            ),
        )
        first = RunRequest(
            agent_name="assistant", session_id="sess_capped", messages=[Message.text("user", "A")]
        )
        _ = [event async for event in app.run(first)]
        _ = [
            event
            async for event in app.resume(
                ResumeRequest(session_id="sess_capped", messages=[Message.text("user", "B")])
            )
        ]
        session = await store.load("sess_capped")
        cursor = (await store.load_transcript_snapshot("sess_capped")).cursor
        events = [
            event
            async for event in app.compact_session(
                CompactSessionRequest(
                    session_id="sess_capped",
                    idempotency_key="compact-capped",
                    expected_run_epoch=session.run_epoch,
                    expected_transcript_cursor=cursor,
                )
            )
        ]
        assert [e for e in events if e.type is EventType.CONTEXT_COMPACTION_COMPLETED]

    asyncio.run(exercise())


def test_a_session_under_the_old_best_effort_identity_needs_adoption(monkeypatch):
    def policy():
        return CheckpointCompactionContextPolicy(
            compactor=TranscriptDigestCompactor(),
            compact_after_estimated_context_tokens=10_000,
            max_recent_context_tokens=5_000,
            enforce_recent_context_target=False,
        )

    def app_with(store):
        app = CayuApp(session_store=store)
        reply = [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({})]
        app.register_provider(ScriptedModelProvider([reply], name="fake"), default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), context_policy=policy())
        return app

    current = execution_profile_admission._cayu_context_policy_material

    def before_continuation(policy, **kwargs):
        material = current(policy, **kwargs)
        if material is not None:
            material.selection.pop("best_effort_target_version", None)
        return material

    async def exercise(session_id, *, old_first_run):
        store = InMemorySessionStore()
        with monkeypatch.context() as patch:
            if old_first_run:
                patch.setattr(
                    execution_profile_admission,
                    "_cayu_context_policy_material",
                    before_continuation,
                )
            run = RunRequest(
                agent_name="assistant", session_id=session_id, messages=[Message.text("user", "A")]
            )
            _ = [event async for event in app_with(store).run(run)]
        resume = ResumeRequest(session_id=session_id, messages=[Message.text("user", "B")])
        return [event async for event in app_with(store).resume(resume)]

    assert asyncio.run(exercise("sess_same", old_first_run=False))
    with pytest.raises(ExecutionProfileMismatchError, match="context_selection"):
        asyncio.run(exercise("sess_old", old_first_run=True))


@pytest.mark.parametrize("counted", [True, False])
@pytest.mark.parametrize(
    ("model", "window", "output"),
    [
        ("fake-model", 32_000, 4_000),
        # The smallest window in the bundled catalog.
        ("claude-haiku-4-5", 200_000, 64_000),
    ],
)
def test_small_windows_work_with_and_without_a_count(model, window, output, counted):
    provider = "fake" if model == "fake-model" else "anthropic"
    # A model-backed summary of at most 2,000 tokens that grows each compaction.
    policy = AdaptiveCompactionContextPolicy(
        compactor=GrowingSummaryCompactor(limit=2_000, growth=700),
        reserved_summary_tokens=2_000,
        model_catalog=CATALOG,
    )
    budget = policy.resolve_budget(_request([], provider=provider, model=model))
    assert budget.context_window == window and budget.reply_reserve_tokens == output
    # Each turn adds a twentieth of the trigger, so the session crosses it.
    tokens = budget.trigger_tokens // 20
    messages = [
        Message.text("system", "Follow the policy."),
        Message.text("user", "Original task."),
    ]
    checkpoint = None
    compactions = 0
    for turn in range(60):
        messages += [Message.text("assistant", f"ok {turn}"), Message.text("user", words(tokens))]
        request = _request(
            messages, provider=provider, model=model, counter=exact_counter if counted else None
        )
        result = asyncio.run(policy.build_with_checkpoint(request, checkpoint=checkpoint))
        # What is sent fits the window beside the reply by the reading in use.
        check = asyncio.run(
            policy._check_messages(
                request,
                replace(budget, trigger_tokens=window - output + 1),
                result.messages,
            )
        )
        assert check.measured_input_tokens + output <= window
        compactions += _completed(result)
        checkpoint = result.checkpoint or checkpoint
    assert compactions >= 2


def test_cancellation_during_the_fit_check_keeps_the_finished_compaction():
    calls = []

    async def cancelled_after_compaction(messages):
        calls.append(len(messages))
        if len(calls) == 2:
            raise asyncio.CancelledError
        return local_count(messages)

    policy = AdaptiveCompactionContextPolicy(
        compactor=GrowingSummaryCompactor(limit=1_000, growth=1_000), reserved_summary_tokens=1_000
    )
    # Over the trigger by the count, and the compacted request is still too
    # large in bytes to fit without a second count, which is cancelled.
    messages = _growing("claude-haiku-4-5", 8, 25_000)[-1]
    request = _request(messages, cap=4_096, counter=cancelled_after_compaction)
    with pytest.raises(asyncio.CancelledError) as cancelled:
        asyncio.run(policy.build_with_checkpoint(request, checkpoint=None))
    assert len(calls) == 2
    progress = context_build_termination_checkpoint_error(cancelled.value)
    assert progress is not None and progress.checkpoint["context_compaction"]["summary"]
    assert any(
        item.event_type is EventType.CONTEXT_COMPACTION_COMPLETED
        for item in context_build_termination_compaction_telemetry(cancelled.value)
    )


def test_after_one_response_to_the_compacted_context_the_anchor_is_back():
    class CountingProvider(ScriptedModelProvider):
        """Reports each request's input tokens and counts on request."""

        def __init__(self):
            super().__init__(response_factory=self.respond, name="fake")
            self.counted_at: list[int] = []

        def respond(self, request):
            usage = {"input_tokens": local_count(request.messages), "output_tokens": 1}
            return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"usage": usage})]

        async def count_input_tokens(self, request):
            self.counted_at.append(len(self.requests))
            return InputTokenCountResult(
                input_tokens=local_count(request.messages),
                method=InputTokenCountMethod.OFFICIAL,
                confidence=InputTokenCountConfidence.HIGH,
            )

    # trigger = 24,000 - 200 (reply) - 200 (summary) = 23,600.
    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 24_000, "max_output_tokens": 200}),),
    )
    summary = [
        ModelStreamEvent.text_delta("Earlier notes, summarized."),
        ModelStreamEvent.completed({}),
    ]

    async def exercise():
        provider = CountingProvider()
        app = CayuApp(session_store=InMemorySessionStore())
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=ModelCompactor(
                    provider=ScriptedModelProvider([summary] * 4, name="fake"), model="fake-model"
                ),
                model_catalog=catalog,
            ),
        )
        compacted_at = []
        for turn in range(15):
            messages = [Message.text("user", words(2_000))]
            run = (
                app.run(
                    RunRequest(agent_name="assistant", session_id="sess_anchor", messages=messages)
                )
                if turn == 0
                else app.resume(ResumeRequest(session_id="sess_anchor", messages=messages))
            )
            events = [event async for event in run]
            if any(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in events):
                compacted_at.append(len(provider.requests))
        return provider.counted_at, compacted_at

    counted_at, compacted_at = asyncio.run(exercise())
    assert len(compacted_at) == 1
    first = compacted_at[0]
    # Counts happen only once the anchored bound nears the trigger, and the
    # request after the compacted one is anchored again on its reported usage.
    # (A count made while building request n is recorded as n - 1.)
    assert counted_at and min(counted_at) > 3
    assert first not in counted_at and first + 1 not in counted_at


def _stand_in_text_tokens(text: str) -> int:
    """Count prose words as 1 token each and dense hex strings as 1 token per 2 chars."""

    if " " in text:
        return len(text.split())
    return (len(text) + 1) // 2


def test_equal_estimated_size_overhead_change_triggers_count_and_compaction():
    prose_description = "word " * 24_000
    hex_description = "deadbeef" * 15_000
    assert len(prose_description) == len(hex_description) == 120_000

    tool_a = [
        {
            "name": "lookup_alpha",
            "description": prose_description,
            "input_schema": {"type": "object", "properties": {}},
        }
    ]
    tool_b = [
        {
            "name": "lookup_alpha",
            "description": hex_description,
            "input_schema": {"type": "object", "properties": {}},
        }
    ]
    overhead_a = ContextPressureOverhead(
        tools=tool_a,
        request_options={"step": 1, "agent_metadata": {"note": "one"}},
    )
    overhead_a_next_step = ContextPressureOverhead(
        tools=tool_a,
        request_options={"step": 2, "agent_metadata": {"note": "two"}},
    )
    overhead_b = ContextPressureOverhead(tools=tool_b, request_options={"step": 2})

    estimator = ObservedDeltaContextEstimator()
    est_a = estimator.estimate_full_request(
        usage=ContextUsageState(), messages=[], overhead=overhead_a
    ).estimated_request_overhead_input_tokens
    est_b = estimator.estimate_full_request(
        usage=ContextUsageState(), messages=[], overhead=overhead_b
    ).estimated_request_overhead_input_tokens
    assert est_a == est_b

    prefix = [
        Message.text("system", "Follow the policy."),
        Message.text("user", words(6_000)),
        Message.text("assistant", "ok"),
        Message.text("user", words(6_000)),
        Message.text("assistant", "ok"),
        Message.text("user", words(6_000)),
        Message.text("assistant", "ok"),
        Message.text("user", words(6_000)),
        Message.text("assistant", "ok"),
        Message.text("user", words(6_000)),
    ]
    messages = [*prefix, Message.text("assistant", "ok"), Message.text("user", "next step")]
    last_input_tokens = local_count(prefix) + _stand_in_text_tokens(prose_description)

    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 100_000, "max_output_tokens": 10_000}),),
    )
    policy = AdaptiveCompactionContextPolicy(
        compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
        reserved_summary_tokens=10_000,
        model_catalog=catalog,
    )

    calls: list[int] = []

    async def counter_for_a(candidate: list[Message]) -> int:
        calls.append(len(candidate))
        return local_count(candidate) + _stand_in_text_tokens(prose_description)

    async def counter_for_b(candidate: list[Message]) -> int:
        calls.append(len(candidate))
        return local_count(candidate) + _stand_in_text_tokens(hex_description)

    anchored_usage = ContextUsageState(
        last_input_tokens=last_input_tokens,
        last_transcript_cursor=len(prefix),
        input_coverage=context_input_coverage(prefix, transcript_cursor=len(prefix)),
        last_context_overhead_input_tokens=est_a,
        last_context_overhead_sha256=_context_overhead_sha256(overhead_a),
        last_provider_name="fake",
        last_requested_model="fake-model",
        last_model="fake-model",
    )

    # Unchanged tools with incremented step and different internal metadata stay below trigger.
    request_a = _request(messages, provider="fake", model="fake-model", counter=counter_for_a)
    request_a = request_a.model_copy(
        update={"context_usage": anchored_usage, "pressure_overhead": overhead_a_next_step}
    )
    check_a = asyncio.run(policy.check_pressure(request_a, checkpoint=None))
    assert check_a.source is ContextPressureSource.UPPER_BOUND_BELOW_TRIGGER
    assert calls == []

    # Changed tools of equal integer estimated size invalidate the anchor, call the counter,
    # and compact.
    request_b = _request(messages, provider="fake", model="fake-model", counter=counter_for_b)
    request_b = request_b.model_copy(
        update={"context_usage": anchored_usage, "pressure_overhead": overhead_b}
    )
    check_b = asyncio.run(policy.check_pressure(request_b, checkpoint=None))
    assert check_b.source is ContextPressureSource.PROVIDER_COUNT
    assert len(calls) == 1
    result_b = asyncio.run(policy.build_with_checkpoint(request_b, checkpoint=None))
    assert _completed(result_b) == 1

    # Legacy or recovered usage without a stored overhead digest conservatively adds overhead bytes.
    calls.clear()
    legacy_usage = anchored_usage.model_copy(update={"last_context_overhead_sha256": None})
    request_legacy = request_a.model_copy(update={"context_usage": legacy_usage})
    check_legacy = asyncio.run(policy.check_pressure(request_legacy, checkpoint=None))
    assert check_legacy.source is ContextPressureSource.PROVIDER_COUNT
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["request_options", "structured_output_instruction"])
def test_equal_estimated_size_options_or_instruction_change_invalidates_anchor(kind: str):
    prose = "word " * 24_000
    dense = "deadbeef" * 15_000
    if kind == "request_options":
        overhead_a = ContextPressureOverhead(
            request_options={
                "step": 1,
                "structured_output": {
                    "strategy": "native",
                    "name": "answer",
                    "json_schema": {"type": "object", "description": prose},
                },
            }
        )
        overhead_b = ContextPressureOverhead(
            request_options={
                "step": 2,
                "structured_output": {
                    "strategy": "native",
                    "name": "answer",
                    "json_schema": {"type": "object", "description": dense},
                },
            }
        )
    else:
        overhead_a = ContextPressureOverhead(
            request_options={"step": 1},
            structured_output_instruction=prose,
        )
        overhead_b = ContextPressureOverhead(
            request_options={"step": 2},
            structured_output_instruction=dense,
        )

    prefix = [Message.text("user", words(30_000))]
    messages = [*prefix, Message.text("assistant", "ok"), Message.text("user", "next")]
    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 100_000, "max_output_tokens": 10_000}),),
    )
    policy = AdaptiveCompactionContextPolicy(
        compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
        reserved_summary_tokens=10_000,
        model_catalog=catalog,
    )
    estimator = ObservedDeltaContextEstimator()
    est_a = estimator.estimate_full_request(
        usage=ContextUsageState(), messages=[], overhead=overhead_a
    ).estimated_request_overhead_input_tokens
    usage = ContextUsageState(
        last_input_tokens=local_count(prefix) + 24_000,
        last_transcript_cursor=len(prefix),
        input_coverage=context_input_coverage(prefix, transcript_cursor=len(prefix)),
        last_context_overhead_input_tokens=est_a,
        last_context_overhead_sha256=_context_overhead_sha256(overhead_a),
        last_provider_name="fake",
        last_requested_model="fake-model",
        last_model="fake-model",
    )

    calls: list[int] = []

    async def counter(candidate: list[Message]) -> int:
        calls.append(len(candidate))
        return local_count(candidate) + 60_000

    request_unchanged = _request(messages, provider="fake", model="fake-model", counter=counter)
    request_unchanged = request_unchanged.model_copy(
        update={"context_usage": usage, "pressure_overhead": overhead_a}
    )
    assert (
        asyncio.run(policy.check_pressure(request_unchanged, checkpoint=None)).source
        is ContextPressureSource.UPPER_BOUND_BELOW_TRIGGER
    )
    assert calls == []

    request_changed = request_unchanged.model_copy(update={"pressure_overhead": overhead_b})
    assert (
        asyncio.run(policy.check_pressure(request_changed, checkpoint=None)).source
        is ContextPressureSource.PROVIDER_COUNT
    )
    assert len(calls) == 1


def test_model_request_overhead_sha256_handles_unrepresented_projections_and_malformed_events():
    base_tool = {
        "name": "lookup",
        "description": "look up data",
        "input_schema": {"type": "object", "properties": {}},
    }
    targeted_tool = {
        "name": "targeted",
        "description": "targeted tool",
        "input_schema": {"type": "object", "properties": {}},
    }
    plain = ModelRequest(
        model="fake-model",
        messages=[Message.text("user", "hi")],
        tools=[base_tool],
        options={"step": 1, "temperature": 0.2},
    )
    assert _model_request_overhead_sha256(plain) == _context_overhead_sha256(
        ContextPressureOverhead(tools=[base_tool], request_options={"step": 9, "temperature": 0.2})
    )
    with_targeted = plain.model_copy(
        update={
            "targeted_tool_projection": TargetedToolProjectionRequest(
                marker_id=f"sha256:{'a' * 64}",
                tools=(targeted_tool,),
            )
        }
    )
    assert _model_request_overhead_sha256(with_targeted) == _context_overhead_sha256(
        ContextPressureOverhead(
            tools=[base_tool, targeted_tool],
            request_options={"temperature": 0.2},
        )
    )
    with_hosted = plain.model_copy(update={"hosted_tools": (OpenAIWebSearch(),)})
    hosted_digest = _model_request_overhead_sha256(with_hosted)
    assert hosted_digest == _context_overhead_sha256(
        ContextPressureOverhead(
            tools=[base_tool],
            hosted_tools=[OpenAIWebSearch().model_dump(mode="json")],
            request_options={"temperature": 0.2},
        )
    )
    assert hosted_digest != _model_request_overhead_sha256(plain)
    with_hosted_high = plain.model_copy(
        update={"hosted_tools": (OpenAIWebSearch(search_context_size="high"),)}
    )
    assert _model_request_overhead_sha256(with_hosted_high) != hosted_digest
    with_discovery = plain.model_copy(
        update={"tool_discovery_projection": ToolDiscoveryProjectionRequest(loaded_tools=())}
    )
    assert _model_request_overhead_sha256(with_discovery) is None

    malformed = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_malformed",
        payload={
            "provider_name": "fake",
            "requested_model": "fake-model",
            "model": "fake-model",
            "usage_metrics": {
                "provider_name": "fake",
                "requested_model": "fake-model",
                "model": "fake-model",
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
            },
            "context_pressure": {
                "estimated_request_overhead_input_tokens": 50,
                "request_overhead_sha256": "NOT-A-VALID-DIGEST",
            },
        },
    )
    usage = _context_usage_state_from_model_completed_event(malformed)
    assert usage.last_context_overhead_input_tokens == 50
    assert usage.last_context_overhead_sha256 is None


@pytest.mark.parametrize("backend", ["memory", "sqlite_reopen"])
def test_equal_size_tool_swap_end_to_end_triggers_count_and_compaction(tmp_path, backend):
    prose_description = "word " * 24_000
    hex_description = "deadbeef" * 15_000
    assert len(prose_description) == len(hex_description) == 120_000

    class PortableGrowingSummaryCompactor(GrowingSummaryCompactor):
        @property
        def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
            return ExecutionProfileBehaviorIdentity(
                name="tests.adaptive.growing_summary_compactor",
                behavior_version="1",
                implementation_version="1",
            )

    class SchemaTool(Tool):
        def __init__(self, name: str, description: str) -> None:
            self._spec = ToolSpec(
                name=name,
                description=description,
                input_schema={"type": "object", "properties": {}},
                max_terminal_payload_bytes=1024,
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name=f"tests.adaptive.{name}",
                    behavior_version="1",
                    implementation_version="1",
                ),
            )

        @property
        def spec(self) -> ToolSpec:
            return self._spec

        async def run(self, ctx: ToolContext, args: dict[str, object]) -> ToolResult:
            del ctx, args
            return ToolResult(content="ok")

    class SwappingExposurePolicy(ToolExposurePolicy):
        @property
        def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
            return ExecutionProfileBehaviorIdentity(
                name="tests.adaptive.swapping_exposure",
                behavior_version="1",
                implementation_version="1",
            )

        def select(self, request: ToolExposurePolicyRequest) -> ToolExposureDecision:
            # Expose tool_alpha on the initial turn, then swap to equal-sized tool_bravo.
            name = "tool_alpha" if request.transcript_cursor <= 9 else "tool_bravo"
            return ToolExposureDecision(profile_id=name, tool_names=(name,))

    class DensityCountingProvider(ScriptedModelProvider):
        @property
        def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
            return ExecutionProfileBehaviorIdentity(
                name="tests.adaptive.density_counting_provider",
                behavior_version="1",
                implementation_version="1",
            )

        def __init__(self) -> None:
            super().__init__(response_factory=self.respond, name="fake")
            self.count_calls: list[int] = []

        def _tokens_for(self, request) -> int:
            tool_tokens = sum(
                _stand_in_text_tokens(str(tool.get("description", ""))) for tool in request.tools
            )
            return local_count(request.messages) + tool_tokens

        def respond(self, request):
            usage = {"input_tokens": self._tokens_for(request), "output_tokens": 1}
            return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"usage": usage})]

        async def count_input_tokens(self, request):
            self.count_calls.append(len(self.requests))
            return InputTokenCountResult(
                input_tokens=self._tokens_for(request),
                method=InputTokenCountMethod.OFFICIAL,
                confidence=InputTokenCountConfidence.HIGH,
            )

    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 100_000, "max_output_tokens": 10_000}),),
    )

    async def exercise():
        db_path = tmp_path / "sessions.sqlite"
        store = InMemorySessionStore() if backend == "memory" else SQLiteSessionStore(db_path)
        provider = DensityCountingProvider()

        def build_app(selected_store) -> CayuApp:
            app = CayuApp(session_store=selected_store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(
                AgentSpec(name="assistant", model="fake-model"),
                tools=[
                    SchemaTool("tool_alpha", prose_description),
                    SchemaTool("tool_bravo", hex_description),
                ],
                tool_exposure_policy=SwappingExposurePolicy(),
                context_policy=AdaptiveCompactionContextPolicy(
                    compactor=PortableGrowingSummaryCompactor(limit=2_000, growth=1_000),
                    reserved_summary_tokens=10_000,
                    model_catalog=catalog,
                ),
            )
            return app

        app = build_app(store)
        try:
            first_events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="sess_swap",
                        messages=[
                            Message.text("user", words(6_000)),
                            Message.text("assistant", "ok"),
                            Message.text("user", words(6_000)),
                            Message.text("assistant", "ok"),
                            Message.text("user", words(6_000)),
                            Message.text("assistant", "ok"),
                            Message.text("user", words(6_000)),
                            Message.text("assistant", "ok"),
                            Message.text("user", words(6_000)),
                        ],
                    )
                )
            ]
            first_completed = next(e for e in first_events if e.type is EventType.MODEL_COMPLETED)
            assert len(first_completed.payload["context_pressure"]["request_overhead_sha256"]) == 64
            if backend == "sqlite_reopen" and isinstance(store, SQLiteSessionStore):
                await store.close()
                store = SQLiteSessionStore(db_path)
                app = build_app(store)
            second_events = [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id="sess_swap",
                        messages=[Message.text("user", "follow up")],
                    )
                )
            ]
            return first_events, second_events, provider
        finally:
            await app.aclose()

    first_events, second_events, provider = asyncio.run(exercise())
    assert not any(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in first_events)
    assert any(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in second_events)
    assert provider.requests[0].tools[0]["name"] == "tool_alpha"
    assert provider.requests[1].tools[0]["name"] == "tool_bravo"
    assert any(step >= 1 for step in provider.count_calls)


def test_unchanged_large_tools_without_counter_do_not_compact_in_a_loop():
    prose_description = "word " * 12_000

    class LargeTool(Tool):
        def __init__(self) -> None:
            self._spec = ToolSpec(
                name="large_lookup",
                description=prose_description,
                input_schema={"type": "object", "properties": {}},
                max_terminal_payload_bytes=1024,
            )

        @property
        def spec(self) -> ToolSpec:
            return self._spec

        async def run(self, ctx: ToolContext, args: dict[str, object]) -> ToolResult:
            del ctx, args
            return ToolResult(content="ok")

    class NonCountingProvider(ScriptedModelProvider):
        def __init__(self) -> None:
            super().__init__(response_factory=self.respond, name="fake")

        def respond(self, request):
            usage = {
                "input_tokens": local_count(request.messages) + 12_000,
                "output_tokens": 1,
            }
            return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"usage": usage})]

    # Trigger is 85,000 - 5,000 - 5,000 = 75,000.
    # Tool bytes are ~60,000, while true tool tokens are 12,000.
    # Turn 0 (unanchored): ~5,000 message bytes + ~60,000 tool bytes = ~65,000 < 75,000.
    # Turns 1..3 (anchored on ~13,000..15,000 input tokens): unchanged tools add 0 bytes
    # rather than double-counting ~60,000 bytes (which would exceed 75,000 on every turn).
    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 85_000, "max_output_tokens": 5_000}),),
    )

    async def exercise():
        provider = NonCountingProvider()
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(
                name="assistant",
                model="fake-model",
                metadata={"role": "helper"},
            ),
            tools=[LargeTool()],
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
                reserved_summary_tokens=5_000,
                model_catalog=catalog,
            ),
        )
        compactions = 0
        try:
            for turn in range(4):
                run = (
                    app.run(
                        RunRequest(
                            agent_name="assistant",
                            session_id="sess_no_loop",
                            messages=[Message.text("user", words(1_000))],
                        )
                    )
                    if turn == 0
                    else app.resume(
                        ResumeRequest(
                            session_id="sess_no_loop",
                            messages=[Message.text("user", words(500))],
                        )
                    )
                )
                events = [event async for event in run]
                compactions += sum(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in events)
        finally:
            await app.aclose()
        return compactions

    assert asyncio.run(exercise()) == 0


def test_stable_catalogue_unchanged_exposure_does_not_loop_and_exposure_change_invalidates():
    prose_description = "word " * 6_000

    class CatalogueTool(Tool):
        def __init__(self, name: str) -> None:
            self._spec = ToolSpec(
                name=name,
                description=prose_description,
                input_schema={"type": "object", "properties": {}},
                max_terminal_payload_bytes=1024,
            )

        @property
        def spec(self) -> ToolSpec:
            return self._spec

        async def run(self, ctx: ToolContext, args: dict[str, object]) -> ToolResult:
            del ctx, args
            return ToolResult(content="ok")

    class NonCountingProvider(ScriptedModelProvider):
        def __init__(self) -> None:
            super().__init__(response_factory=self.respond, name="fake")

        def respond(self, request):
            usage = {
                "input_tokens": local_count(request.messages) + 12_000,
                "output_tokens": 1,
            }
            return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"usage": usage})]

    class CountingProvider(ScriptedModelProvider):
        def __init__(self) -> None:
            super().__init__(response_factory=self.respond, name="fake")
            self.count_calls: list[int] = []

        def respond(self, request):
            usage = {
                "input_tokens": local_count(request.messages) + 12_000,
                "output_tokens": 1,
            }
            return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"usage": usage})]

        async def count_input_tokens(self, request):
            self.count_calls.append(len(self.requests))
            return InputTokenCountResult(
                input_tokens=local_count(request.messages) + 12_000,
                method=InputTokenCountMethod.OFFICIAL,
                confidence=InputTokenCountConfidence.HIGH,
            )

    class SwitchingCatalogueExposurePolicy(ToolExposurePolicy):
        def select(self, request: ToolExposurePolicyRequest) -> ToolExposureDecision:
            selected = ("tool_alpha",) if request.transcript_cursor <= 1 else ("tool_bravo",)
            return ToolExposureDecision(profile_id=selected[0], tool_names=selected)

    # Trigger = 85,000 - 5,000 - 5,000 = 75,000; full catalogue bytes are ~60,000.
    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 85_000, "max_output_tokens": 5_000}),),
    )

    async def run_unchanged() -> int:
        provider = NonCountingProvider()
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[CatalogueTool("tool_alpha"), CatalogueTool("tool_bravo")],
            tool_exposure_policy=StaticToolExposurePolicy(
                profile_id="alpha-only", tools=("tool_alpha",)
            ),
            tool_exposure_mode=ToolExposureMode.STABLE_CATALOGUE,
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
                reserved_summary_tokens=5_000,
                model_catalog=catalog,
            ),
        )
        compactions = 0
        try:
            for turn in range(4):
                run = (
                    app.run(
                        RunRequest(
                            agent_name="assistant",
                            session_id="sess_stable_unchanged",
                            messages=[Message.text("user", words(1_000))],
                        )
                    )
                    if turn == 0
                    else app.resume(
                        ResumeRequest(
                            session_id="sess_stable_unchanged",
                            messages=[Message.text("user", words(500))],
                        )
                    )
                )
                events = [event async for event in run]
                compactions += sum(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in events)
        finally:
            await app.aclose()
        return compactions

    assert asyncio.run(run_unchanged()) == 0

    async def run_exposure_change() -> list[int]:
        provider = CountingProvider()
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[CatalogueTool("tool_alpha"), CatalogueTool("tool_bravo")],
            tool_exposure_policy=SwitchingCatalogueExposurePolicy(),
            tool_exposure_mode=ToolExposureMode.STABLE_CATALOGUE,
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
                reserved_summary_tokens=5_000,
                model_catalog=catalog,
            ),
        )
        try:
            _ = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="sess_stable_changed",
                        messages=[Message.text("user", words(5_000))],
                    )
                )
            ]
            # Turn 2 has a small tail (~500 bytes), anchored at ~17,000 tokens.
            # Changing callable_tool_names invalidates the digest, adding ~60,000
            # overhead bytes (~77,500 >= 75,000) and triggering count_input_tokens.
            _ = [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id="sess_stable_changed",
                        messages=[Message.text("user", "switch tools")],
                    )
                )
            ]
            return provider.count_calls
        finally:
            await app.aclose()

    count_calls = asyncio.run(run_exposure_change())
    assert 1 in count_calls


def test_openai_additional_tools_projection_matches_overhead_digest():
    class SimpleTool(Tool):
        def __init__(self, name: str) -> None:
            self._spec = ToolSpec(
                name=name,
                description="simple helper",
                input_schema={"type": "object", "properties": {}},
                max_terminal_payload_bytes=1024,
            )

        @property
        def spec(self) -> ToolSpec:
            return self._spec

        async def run(self, ctx: ToolContext, args: dict[str, object]) -> ToolResult:
            del ctx, args
            return ToolResult(content="ok")

    targeted_tool = {
        "name": "targeted_lookup",
        "description": "projected tool",
        "input_schema": {"type": "object", "properties": {}},
    }
    targeted_projection = TargetedToolProjectionRequest(
        marker_id=f"sha256:{'b' * 64}",
        tools=(targeted_tool,),
    )

    async def exercise() -> tuple[str | None, str | None]:
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(ScriptedModelProvider([], name="fake"), default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[SimpleTool("helper")],
        )
        try:
            session = await store.create(
                RunRequest(agent_name="assistant", messages=[]),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            registered_agent = app._agents["assistant"]
            registered_provider = app._get_registered_provider("fake")
            tool_exposure = _all_registered_tool_exposure(registered_agent)
            overhead = _context_pressure_overhead(
                registered_provider=registered_provider,
                registered_agent=registered_agent,
                registered_environment=None,
                structured_output=None,
                thinking=None,
                step=1,
                tool_exposure=tool_exposure,
                targeted_tool_projection_kind=TargetedToolProjectionKind.OPENAI_ADDITIONAL_TOOLS,
                targeted_tool_native=targeted_projection,
            )
            model_request = await app._model_step_executor.build_request(
                session=session,
                registered_agent=registered_agent,
                registered_environment=None,
                context_messages=[Message.text("user", "hello")],
                structured_output=None,
                thinking=None,
                step=1,
                tool_exposure=tool_exposure,
                targeted_tool_projection_kind=TargetedToolProjectionKind.OPENAI_ADDITIONAL_TOOLS,
                targeted_tool_native=targeted_projection,
            )
            return _context_overhead_sha256(overhead), _model_request_overhead_sha256(model_request)
        finally:
            await app.aclose()

    overhead_digest, request_digest = asyncio.run(exercise())
    assert overhead_digest is not None
    assert overhead_digest == request_digest


def test_request_overhead_sha256_accepts_depth_64_tools_and_options():
    # Build a valid depth-64 nested object for both options and tools.
    # For options, the outer options dict is depth 1, so 63 nested dicts inside it hit depth 64.
    deep_option_value: Any = "leaf"
    for _ in range(62):
        deep_option_value = {"nested": deep_option_value}
    deep_options = {"provider_ext": deep_option_value}

    # For tools, the outer list is depth 1 and each tool dict is depth 2, so 61 nested dicts
    # inside input_schema hit depth 64 when validating ModelRequest.tools.
    deep_schema_value: Any = "leaf"
    for _ in range(60):
        deep_schema_value = {"nested": deep_schema_value}
    deep_tools = [
        {
            "name": "deep_tool",
            "description": "deep schema",
            "input_schema": deep_schema_value,
        }
    ]

    overhead = ContextPressureOverhead(tools=deep_tools, request_options=deep_options)
    model_request = ModelRequest(
        model="fake-model",
        messages=[Message.text("user", "hi")],
        tools=deep_tools,
        options=deep_options,
    )
    overhead_digest = _context_overhead_sha256(overhead)
    request_digest = _model_request_overhead_sha256(model_request)
    assert overhead_digest is not None
    assert len(overhead_digest) == 64
    assert overhead_digest == request_digest


def test_adding_unrepresented_overhead_after_anchored_turn_invalidates_anchor():
    prose_description = "word " * 24_000
    tool_a = [
        {
            "name": "lookup_alpha",
            "description": prose_description,
            "input_schema": {"type": "object", "properties": {}},
        }
    ]
    overhead_plain = ContextPressureOverhead(tools=tool_a, request_options={"step": 1})
    overhead_unrepresented = ContextPressureOverhead(
        tools=tool_a,
        request_options={"step": 2},
        has_unrepresented_overhead=True,
    )
    assert _context_overhead_sha256(overhead_unrepresented) is None

    prefix = [Message.text("user", words(30_000))]
    messages = [*prefix, Message.text("assistant", "ok"), Message.text("user", "next")]
    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 100_000, "max_output_tokens": 10_000}),),
    )
    policy = AdaptiveCompactionContextPolicy(
        compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
        reserved_summary_tokens=10_000,
        model_catalog=catalog,
    )
    usage = ContextUsageState(
        last_input_tokens=local_count(prefix) + 24_000,
        last_transcript_cursor=len(prefix),
        input_coverage=context_input_coverage(prefix, transcript_cursor=len(prefix)),
        last_context_overhead_sha256=_context_overhead_sha256(overhead_plain),
        last_provider_name="fake",
        last_requested_model="fake-model",
        last_model="fake-model",
    )
    calls: list[int] = []

    async def counter(candidate: list[Message]) -> int:
        calls.append(len(candidate))
        return local_count(candidate) + 24_000

    request = _request(messages, provider="fake", model="fake-model", counter=counter)
    request = request.model_copy(
        update={"context_usage": usage, "pressure_overhead": overhead_unrepresented}
    )
    check = asyncio.run(policy.check_pressure(request, checkpoint=None))
    assert check.source is ContextPressureSource.PROVIDER_COUNT
    assert len(calls) == 1

    # Verify _context_pressure_overhead hashes hosted tools directly and marks
    # tool discovery as unrepresented.
    app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
    app.register_provider(ScriptedModelProvider([], name="fake"), default=True)
    app.register_agent(
        AgentSpec(name="hosted_agent", model="fake-model"),
        hosted_tools=(OpenAIWebSearch(),),
    )
    app.register_agent(AgentSpec(name="plain_agent", model="fake-model"))
    registered_provider = app._get_registered_provider("fake")
    hosted_agent = app._agents["hosted_agent"]
    plain_agent = app._agents["plain_agent"]
    hosted_exposure = _all_registered_tool_exposure(hosted_agent)
    plain_exposure = _all_registered_tool_exposure(plain_agent)
    hosted_overhead = _context_pressure_overhead(
        registered_provider=registered_provider,
        registered_agent=hosted_agent,
        registered_environment=None,
        structured_output=None,
        thinking=None,
        step=1,
        tool_exposure=hosted_exposure,
    )
    plain_overhead = _context_pressure_overhead(
        registered_provider=registered_provider,
        registered_agent=plain_agent,
        registered_environment=None,
        structured_output=None,
        thinking=None,
        step=1,
        tool_exposure=plain_exposure,
    )
    discovery_overhead = _context_pressure_overhead(
        registered_provider=registered_provider,
        registered_agent=plain_agent,
        registered_environment=None,
        structured_output=None,
        thinking=None,
        step=1,
        tool_exposure=plain_exposure,
        tool_discovery_projection_kind=ToolDiscoveryProjectionKind.OPENAI_TOOL_SEARCH_HOSTED,
    )
    assert hosted_overhead.has_unrepresented_overhead is False
    assert hosted_overhead.hosted_tools == [OpenAIWebSearch().model_dump(mode="json")]
    hosted_digest = _context_overhead_sha256(hosted_overhead)
    assert hosted_digest is not None
    assert hosted_digest != _context_overhead_sha256(plain_overhead)
    assert hosted_digest == _model_request_overhead_sha256(
        ModelRequest(
            model="fake-model",
            messages=[Message.text("user", "hi")],
            hosted_tools=(OpenAIWebSearch(),),
        )
    )
    assert discovery_overhead.has_unrepresented_overhead is True
    assert _context_overhead_sha256(discovery_overhead) is None


def test_unchanged_hosted_tools_do_not_loop_and_hosted_tool_changes_invalidate_anchor():
    prose_description = "word " * 12_000

    class LargeTool(Tool):
        def __init__(self) -> None:
            self._spec = ToolSpec(
                name="large_lookup",
                description=prose_description,
                input_schema={"type": "object", "properties": {}},
                max_terminal_payload_bytes=1024,
            )

        @property
        def spec(self) -> ToolSpec:
            return self._spec

        async def run(self, ctx: ToolContext, args: dict[str, object]) -> ToolResult:
            del ctx, args
            return ToolResult(content="ok")

    class NonCountingHostedProvider(ScriptedModelProvider):
        def __init__(self) -> None:
            super().__init__(response_factory=self.respond, name="fake")

        def preflight_hosted_tools(
            self,
            *,
            model: str,
            hosted_tools: tuple[HostedTool, ...],
            options: dict[str, Any],
        ) -> None:
            del model, hosted_tools, options

        def respond(self, request):
            usage = {
                "input_tokens": local_count(request.messages) + 12_000,
                "output_tokens": 1,
            }
            return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"usage": usage})]

    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 85_000, "max_output_tokens": 5_000}),),
    )

    # (a) Unchanged hosted tools with a large ordinary tool catalogue on a non-counting
    # provider must keep their anchor and produce 0 compactions across follow-up turns.
    async def run_unchanged_hosted() -> int:
        provider = NonCountingHostedProvider()
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[LargeTool()],
            hosted_tools=(OpenAIWebSearch(),),
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
                reserved_summary_tokens=5_000,
                model_catalog=catalog,
            ),
        )
        compactions = 0
        try:
            for turn in range(4):
                run = (
                    app.run(
                        RunRequest(
                            agent_name="assistant",
                            session_id="sess_hosted_no_loop",
                            messages=[Message.text("user", words(1_000))],
                        )
                    )
                    if turn == 0
                    else app.resume(
                        ResumeRequest(
                            session_id="sess_hosted_no_loop",
                            messages=[Message.text("user", words(500))],
                        )
                    )
                )
                events = [event async for event in run]
                compactions += sum(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in events)
        finally:
            await app.aclose()
        return compactions

    assert asyncio.run(run_unchanged_hosted()) == 0

    # (b) Adding, removing, or modifying hosted tools invalidates the anchor and triggers a count.
    tool_a = [
        {
            "name": "lookup_alpha",
            "description": "word " * 24_000,
            "input_schema": {"type": "object", "properties": {}},
        }
    ]
    hosted_low = [OpenAIWebSearch(search_context_size="low").model_dump(mode="json")]
    hosted_high = [OpenAIWebSearch(search_context_size="high").model_dump(mode="json")]
    overhead_none = ContextPressureOverhead(tools=tool_a, request_options={"step": 1})
    overhead_low = ContextPressureOverhead(
        tools=tool_a, hosted_tools=hosted_low, request_options={"step": 2}
    )
    overhead_high = ContextPressureOverhead(
        tools=tool_a, hosted_tools=hosted_high, request_options={"step": 3}
    )

    prefix = [Message.text("user", words(30_000))]
    messages = [*prefix, Message.text("assistant", "ok"), Message.text("user", "next")]
    check_catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 100_000, "max_output_tokens": 10_000}),),
    )
    policy = AdaptiveCompactionContextPolicy(
        compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
        reserved_summary_tokens=10_000,
        model_catalog=check_catalog,
    )

    for previous_overhead, next_overhead, expect_match in (
        (overhead_low, overhead_low, True),
        (overhead_none, overhead_low, False),
        (overhead_low, overhead_none, False),
        (overhead_low, overhead_high, False),
    ):
        calls: list[int] = []

        async def counter(candidate: list[Message], *, _calls=calls) -> int:
            _calls.append(len(candidate))
            return local_count(candidate) + 24_000

        usage = ContextUsageState(
            last_input_tokens=local_count(prefix) + 24_000,
            last_transcript_cursor=len(prefix),
            input_coverage=context_input_coverage(prefix, transcript_cursor=len(prefix)),
            last_context_overhead_sha256=_context_overhead_sha256(previous_overhead),
            last_provider_name="fake",
            last_requested_model="fake-model",
            last_model="fake-model",
        )
        request = _request(messages, provider="fake", model="fake-model", counter=counter)
        request = request.model_copy(
            update={"context_usage": usage, "pressure_overhead": next_overhead}
        )
        check = asyncio.run(policy.check_pressure(request, checkpoint=None))
        if expect_match:
            assert check.source is ContextPressureSource.UPPER_BOUND_BELOW_TRIGGER
            assert calls == []
        else:
            assert check.source is ContextPressureSource.PROVIDER_COUNT
            assert len(calls) == 1


@pytest.mark.parametrize("provider_options", [{}, {"fake": {}}], ids=["empty", "empty_provider"])
def test_budget_reservation_output_cap_clamping_keeps_anchored_overhead_digest(
    provider_options: dict[str, Any],
):
    # Unit check: clamping output-token caps on any provider path — including explicitly empty
    # provider option containers — keeps the input overhead digest stable.
    base_tool = {
        "name": "large_lookup",
        "description": "word " * 12_000,
        "input_schema": {"type": "object", "properties": {}},
    }
    pre_clamp_overhead = ContextPressureOverhead(
        tools=[base_tool],
        request_options={"step": 1, "temperature": 0.2},
    )
    pre_clamp_empty_openai = ContextPressureOverhead(
        tools=[base_tool],
        request_options={"step": 1, "temperature": 0.2, "openai": {}},
    )
    pre_clamp_empty_bedrock = ContextPressureOverhead(
        tools=[base_tool],
        request_options={"step": 1, "temperature": 0.2, "bedrock": {"inferenceConfig": {}}},
    )
    pre_clamp_request = ModelRequest(
        model="fake-model",
        messages=[Message.text("user", "hello")],
        tools=[base_tool],
        options={"step": 1, "temperature": 0.2},
    )
    clamped = bound_reserved_output_request(
        pre_clamp_request, ScriptedModelProvider([], name="fake"), 500
    )
    assert clamped.options["fake"]["max_output_tokens"] == 500
    expected_digest = _context_overhead_sha256(pre_clamp_overhead)
    assert _model_request_overhead_sha256(clamped) == expected_digest
    assert _context_overhead_sha256(pre_clamp_empty_openai) == expected_digest
    assert _context_overhead_sha256(pre_clamp_empty_bedrock) == expected_digest

    # Bedrock 3-level nested path and OpenAI clamped path normalize identically to empty containers.
    openai_clamped = pre_clamp_request.model_copy(
        update={
            "options": {
                "step": 2,
                "temperature": 0.2,
                "openai": {"max_output_tokens": 1_000},
            }
        }
    )
    bedrock_clamped = pre_clamp_request.model_copy(
        update={
            "options": {
                "step": 2,
                "temperature": 0.2,
                "bedrock": {"inferenceConfig": {"maxTokens": 500}},
            }
        }
    )
    assert _model_request_overhead_sha256(openai_clamped) == expected_digest
    assert _model_request_overhead_sha256(bedrock_clamped) == expected_digest

    # End-to-end: a budget reservation clamping max_output_tokens on a non-counting provider
    # must not cause perpetual digest mismatch or compaction loops on unchanged tools.
    prose_description = "word " * 12_000

    class LargeTool(Tool):
        def __init__(self) -> None:
            self._spec = ToolSpec(
                name="large_lookup",
                description=prose_description,
                input_schema={"type": "object", "properties": {}},
                max_terminal_payload_bytes=1024,
            )

        @property
        def spec(self) -> ToolSpec:
            return self._spec

        async def run(self, ctx: ToolContext, args: dict[str, object]) -> ToolResult:
            del ctx, args
            return ToolResult(content="ok")

    class NonCountingCappedProvider(ScriptedModelProvider):
        def __init__(self) -> None:
            super().__init__(response_factory=self.respond, name="fake")

        def respond(self, request):
            usage = {
                "input_tokens": local_count(request.messages) + 12_000,
                "output_tokens": 1,
            }
            return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"usage": usage})]

    catalog = ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(SMALL.model_copy(update={"context_window": 85_000, "max_output_tokens": 5_000}),),
    )
    budget_limit = BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal("100"),
        pricing=fake_budget_limit("10").pricing,
        reservation=BudgetReservation(max_input_tokens=50_000, max_output_tokens=1_000),
    )

    async def exercise() -> tuple[int, list[dict[str, Any]]]:
        provider = NonCountingCappedProvider()
        app = CayuApp(
            session_store=InMemorySessionStore(),
            budget_policy=BudgetPolicy(limits=(budget_limit,)),
            budget_ledger=InMemoryBudgetLedger(),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(
                name="assistant",
                model="fake-model",
                provider_options=provider_options,
            ),
            tools=[LargeTool()],
            context_policy=AdaptiveCompactionContextPolicy(
                compactor=GrowingSummaryCompactor(limit=2_000, growth=1_000),
                reserved_summary_tokens=5_000,
                model_catalog=catalog,
            ),
        )
        compactions = 0
        try:
            for turn in range(4):
                run = (
                    app.run(
                        RunRequest(
                            agent_name="assistant",
                            session_id="sess_clamped_no_loop",
                            messages=[Message.text("user", words(1_000))],
                        )
                    )
                    if turn == 0
                    else app.resume(
                        ResumeRequest(
                            session_id="sess_clamped_no_loop",
                            messages=[Message.text("user", words(500))],
                        )
                    )
                )
                events = [event async for event in run]
                compactions += sum(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in events)
            return compactions, [request.options for request in provider.requests]
        finally:
            await app.aclose()

    compactions, seen_options = asyncio.run(exercise())
    assert compactions == 0
    assert all(opts.get("fake", {}).get("max_output_tokens") == 1_000 for opts in seen_options)
