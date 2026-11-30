from __future__ import annotations

import hashlib
import json

import pytest

from cayu.evals.testing import ScriptedModelProvider
from cayu.providers.anthropic import AnthropicProvider
from cayu.providers.bedrock import BedrockProvider
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.providers.openai import OpenAIProvider
from cayu.runtime._execution_profile_admission import _cayu_provider_material


def cases():
    return {
        "openai": OpenAIProvider(api_key="test-key"),
        "openai-background": OpenAIProvider(api_key="test-key", background=True),
        "openai-search": OpenAIProvider(
            api_key="test-key", hosted_tool_search_models=("test-model",)
        ),
        "chat": ChatCompletionsProvider(api_key="test-key"),
        "openrouter": ChatCompletionsProvider(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            openrouter_http_referer="https://test.example",
            openrouter_app_title="test",
            openrouter_router_metadata=True,
        ),
        "anthropic": AnthropicProvider(api_key="test-key"),
        "anthropic-tokens": AnthropicProvider(api_key="test-key", max_tokens=8192),
        "bedrock": BedrockProvider(region_name="us-east-1"),
        "bedrock-route": BedrockProvider(
            region_name="us-west-2", endpoint_url="https://bedrock.test.example"
        ),
        "scripted": ScriptedModelProvider([]),
        "scripted-background": ScriptedModelProvider([], background=True),
    }


# Pinned digests of each built-in provider's material, so a change to what a
# provider's identity covers is made on purpose. The material leaves out what
# only bounds how long a call runs (timeouts and stream deadlines); update a
# digest here when a behaviour setting or a default it covers changes.
_BASE_MATERIAL_SHA256 = {
    "anthropic": "5a91273512b35c8848133543ea663fb44f1dbd69931c7cc7fdbfd50a7a1d72f6",
    "anthropic-tokens": "c3e76435222dec8d4dddc5b46126fed19925b1566fc167ac873506a7348fa89d",
    "bedrock": "41f4e5e8403bbccb5f4e41f6708dbc1f170bcc04f49e675c4159b9046735ce0c",
    "bedrock-route": "bb85137812552fb3674301505c283ba489889bb7c21933519ae5d209acbc7474",
    "chat": "08626c29c16103466023fc1eafeff7abbfa9a71b3712783d696934923f8de1bc",
    "openai": "d15f13f4b324d4598c300ac0a8746fd5776f78aee1ceea967e7867683b9590c7",
    "openai-background": "c20582b0821fc4c9d967dc78a39cc7e616831d7c06d3093fda5336c952f872c7",
    "openai-search": "dbc813aabf7bbdf14f0c47003251309d246b69c814ccd1c95b7b91e659f110c0",
    "openrouter": "1aecec416eacefaeacf8dddaf222a7e012657fa6c3f2da3e6e16da2b0dea04a1",
    "scripted": "06548d202a0bac8275f5b0440ef995d442f547383da12717e99a84d23d30e803",
    "scripted-background": "019d2934ee5f333b455cd092d2adb2ca99d8c7d399253444befad745921ada5a",
}


@pytest.mark.parametrize("name", tuple(_BASE_MATERIAL_SHA256))
def test_builtin_provider_material_matches_its_pinned_digest(name):
    material = _cayu_provider_material(cases()[name])
    digest = hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == _BASE_MATERIAL_SHA256[name]


@pytest.mark.parametrize(
    "baseline,changed",
    [
        ("openai", "openai-background"),
        ("openai", "openai-search"),
        ("chat", "openrouter"),
        ("anthropic", "anthropic-tokens"),
        ("bedrock", "bedrock-route"),
        ("scripted", "scripted-background"),
    ],
)
def test_behavior_changes_invalidate_builtin_provider_material(baseline, changed):
    providers = cases()
    assert _cayu_provider_material(providers[baseline]) != _cayu_provider_material(
        providers[changed]
    )


def test_provider_subclasses_and_opaque_transports_cannot_claim_builtin_identity():
    class CustomProvider(OpenAIProvider):
        def _execution_profile_material(self):
            raise AssertionError("Untrusted provider hook was invoked")

    assert _cayu_provider_material(CustomProvider(api_key="test-key")) is None
    assert _cayu_provider_material(OpenAIProvider(api_key="test-key", transport=object())) is None
    assert (
        _cayu_provider_material(AnthropicProvider(api_key="test-key", transport=object())) is None
    )
    assert (
        _cayu_provider_material(ChatCompletionsProvider(api_key="test-key", transport=object()))
        is None
    )
    assert (
        _cayu_provider_material(BedrockProvider(client=object(), region_name="us-east-1")) is None
    )
    assert (
        _cayu_provider_material(
            OpenAIProvider(api_key="test-key", extra_headers={"x-private": "secret"})
        )
        is None
    )
