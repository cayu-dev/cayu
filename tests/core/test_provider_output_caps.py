from __future__ import annotations

from typing import Any

import pytest

from cayu import Message
from cayu.budgets import default_model_catalog
from cayu.context.thinking import ThinkingConfig, thinking_config_payload
from cayu.providers import AnthropicProvider, BedrockProvider, ModelRequest, VertexProvider
from cayu.providers.anthropic import DEFAULT_ANTHROPIC_MAX_TOKENS, build_anthropic_payload
from cayu.providers.bedrock import (
    DEFAULT_BEDROCK_CLAUDE_MAX_TOKENS,
    DEFAULT_BEDROCK_MAX_TOKENS,
    bedrock_default_max_tokens,
    build_bedrock_converse_payload,
)
from cayu.providers.vertex import DEFAULT_VERTEX_MAX_TOKENS


def _request(model: str, **options: Any) -> ModelRequest:
    return ModelRequest(model=model, messages=[Message.text("user", "hi")], options=options)


def _catalog_cap(provider_name: str, model: str) -> int:
    info = default_model_catalog().resolve(provider_name=provider_name, model=model)
    assert info is not None and info.max_output_tokens is not None
    return info.max_output_tokens


def _vertex(**kwargs: Any) -> VertexProvider:
    return VertexProvider(project_id="example-project", credentials=object(), **kwargs)


def test_anthropic_default_cap_is_the_catalogued_model_ceiling() -> None:
    provider = AnthropicProvider(api_key="test-key")
    request = _request("claude-sonnet-4-6")
    expected = _catalog_cap("anthropic", "claude-sonnet-4-6")

    assert provider.max_tokens is None
    assert build_anthropic_payload(request)["max_tokens"] == expected
    assert provider.request_controls(request).max_output_tokens == expected
    assert provider.request_fingerprint_options(request)["anthropic"]["max_tokens"] == expected
    assert provider.request_footprint_options(request)["anthropic"]["max_tokens"] == expected


def test_anthropic_default_cap_falls_back_for_an_uncatalogued_model() -> None:
    provider = AnthropicProvider(api_key="test-key")
    request = _request("claude-example-model")

    assert provider.request_controls(request).max_output_tokens == DEFAULT_ANTHROPIC_MAX_TOKENS
    assert DEFAULT_ANTHROPIC_MAX_TOKENS > 4096


def test_configured_and_request_caps_win_over_the_catalog() -> None:
    configured = AnthropicProvider(api_key="test-key", max_tokens=1234)
    request = _request("claude-sonnet-4-6")
    assert configured.request_controls(request).max_output_tokens == 1234

    per_request = _request("claude-sonnet-4-6", anthropic={"max_tokens": 777})
    assert (
        AnthropicProvider(api_key="test-key").request_controls(per_request).max_output_tokens == 777
    )


def test_thinking_budget_stays_below_the_default_cap() -> None:
    request = _request(
        "claude-sonnet-4-6",
        thinking=thinking_config_payload(ThinkingConfig(max_tokens=8000)),
    )
    payload = build_anthropic_payload(request)
    assert payload["thinking"]["budget_tokens"] == 8000
    assert payload["max_tokens"] == _catalog_cap("anthropic", "claude-sonnet-4-6")

    # A cap at or below the budget is raised by bounded headroom, not by the full default.
    capped = _request(
        "claude-sonnet-4-6",
        thinking=thinking_config_payload(ThinkingConfig(max_tokens=8000)),
        anthropic={"max_tokens": 2000},
    )
    assert build_anthropic_payload(capped)["max_tokens"] == 8000 + 4096


def test_vertex_default_cap_uses_the_vertex_catalog_and_fallback() -> None:
    provider = _vertex()
    dated = "claude-sonnet-4-6@20250101"

    assert provider.request_controls(_request(dated)).max_output_tokens == _catalog_cap(
        "vertex", dated
    )
    assert (
        provider.request_controls(_request("claude-example-model")).max_output_tokens
        == DEFAULT_VERTEX_MAX_TOKENS
    )
    assert _vertex(max_tokens=2048).request_controls(_request(dated)).max_output_tokens == 2048


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            "global.anthropic.claude-opus-5",
            _catalog_cap("bedrock", "global.anthropic.claude-opus-5"),
        ),
        ("us.anthropic.claude-example-v1:0", DEFAULT_BEDROCK_CLAUDE_MAX_TOKENS),
        ("anthropic.claude-example-v1:0", DEFAULT_BEDROCK_CLAUDE_MAX_TOKENS),
        (
            "arn:aws:bedrock:region:account:inference-profile/eu.anthropic.claude-example",
            DEFAULT_BEDROCK_CLAUDE_MAX_TOKENS,
        ),
        ("example.text-model-v1:0", DEFAULT_BEDROCK_MAX_TOKENS),
        (
            "arn:aws:bedrock:region:account:application-inference-profile/example",
            DEFAULT_BEDROCK_MAX_TOKENS,
        ),
    ],
)
def test_bedrock_default_cap_by_model(model: str, expected: int) -> None:
    assert bedrock_default_max_tokens(model) == expected
    request = _request(model)
    assert build_bedrock_converse_payload(request)["inferenceConfig"]["maxTokens"] == expected
    provider = BedrockProvider(client=object())
    assert provider.request_controls(request).max_output_tokens == expected
    assert (
        provider.request_fingerprint_options(request)["bedrock"]["inferenceConfig"]["maxTokens"]
        == expected
    )


def test_bedrock_configured_cap_wins() -> None:
    provider = BedrockProvider(client=object(), max_tokens=1500)
    request = _request("global.anthropic.claude-opus-5")
    assert provider.request_controls(request).max_output_tokens == 1500


@pytest.mark.parametrize("bad", [0, -1, 1.5, "100", True])
def test_providers_reject_invalid_max_tokens(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        AnthropicProvider(api_key="test-key", max_tokens=bad)
    with pytest.raises((TypeError, ValueError)):
        BedrockProvider(client=object(), max_tokens=bad)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-3-5-haiku-20241022", 8192),
        ("claude-3-haiku-20240307", 4096),
        ("claude-3-7-sonnet-20250219", 64_000),
    ],
)
def test_older_claude_generations_keep_their_lower_ceiling(model: str, expected: int) -> None:
    assert (
        AnthropicProvider(api_key="test-key").request_controls(_request(model)).max_output_tokens
        == expected
    )
    vertex_model = model.replace("-2024", "@2024").replace("-2025", "@2025")
    assert _vertex().request_controls(_request(vertex_model)).max_output_tokens == expected
    assert bedrock_default_max_tokens(f"us.anthropic.{model}-v1:0") == expected
    assert bedrock_default_max_tokens(f"anthropic.{model}-v1:0") == expected
