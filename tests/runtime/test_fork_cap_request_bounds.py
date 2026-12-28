"""A capped fork's input bound covers everything a request carries to its adapter."""

from __future__ import annotations

import pytest

from cayu.messages import Message
from cayu.providers import (
    AnthropicProvider,
    BedrockProvider,
    ChatCompletionsProvider,
    GatewayProvider,
    OpenAIProvider,
    OpenAISubscriptionProvider,
    VertexProvider,
)
from cayu.providers._output_caps import bundled_model_catalog
from cayu.providers.base import ModelRequest
from cayu.providers.hosted import OpenAIWebSearch
from cayu.runtime import _fork_cap_requests
from cayu.runtime._fork_cap_requests import (
    ForkCapRequestRefused,
    bound_fork_cap_request,
    request_input_token_upper_bound,
)

_SCHEMA_BYTES = 60_000


_OPENAI = OpenAIProvider(api_key="example")
_PROVIDERS = {
    "openai": _OPENAI,
    "anthropic": AnthropicProvider(api_key="example"),
    "bedrock": BedrockProvider(client=object()),
    "example": ChatCompletionsProvider(
        name="example", api_key="example", base_url="https://example.com/v1"
    ),
}


def _request(**fields) -> ModelRequest:
    return ModelRequest(model="fake-model", messages=[Message.text("user", "Answer.")], **fields)


def test_a_native_structured_output_schema_counts_toward_the_bound() -> None:
    # The runtime puts the schema in options, and a native adapter sends it
    # (for example as OpenAI's text.format); it is never copied into messages.
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string", "description": "x" * _SCHEMA_BYTES}},
    }
    request = _request(options={"structured_output": {"json_schema": schema, "strategy": "native"}})
    bound = request_input_token_upper_bound(request, _OPENAI)
    assert bound is not None and bound > _SCHEMA_BYTES


def test_tool_projections_count_toward_the_bound() -> None:
    tool = {
        "name": "lookup",
        "description": "y" * _SCHEMA_BYTES,
        "input_schema": {"type": "object", "properties": {}},
    }
    request = _request(
        targeted_tool_projection={"marker_id": "sha256:" + "0" * 64, "tools": [tool]}
    )
    bound = request_input_token_upper_bound(request, _PROVIDERS["example"])
    assert bound is not None and bound > _SCHEMA_BYTES


def test_hosted_tools_cannot_be_bounded_by_request_bytes() -> None:
    # A provider-run search adds input the request itself never carries.
    request = _request(hosted_tools=(OpenAIWebSearch(),))
    assert request_input_token_upper_bound(request, _OPENAI) is None


@pytest.mark.parametrize(
    "options",
    [
        *({"openai": {name: "example"}} for name in ("conversation", "prompt")),
        *({"anthropic": {name: ["example"]}} for name in ("mcp_servers", "container")),
        {"example": {"web_search_options": {}}},
        {"example": {"plugins": ["example"]}},
        {"example": {"data_sources": ["example"]}},
        {"example": {"extra_body": {"google": {"cached_content": "example"}}}},
        {"bedrock": {"additionalModelRequestFields": {"mcp_servers": ["example"]}}},
    ],
)
def test_input_a_service_adds_cannot_be_bounded_by_request_bytes(options) -> None:
    provider = _PROVIDERS[next(iter(options))]
    assert request_input_token_upper_bound(_request(options=options), provider) is None


_ADAPTERS = {
    **_PROVIDERS,
    "vertex": VertexProvider(project_id="example", credentials=object()),
    "openai_subscription": OpenAISubscriptionProvider(),
    "gateway": GatewayProvider(base_url="https://example.com", api_key="example"),
    "gateway responses": GatewayProvider(
        base_url="https://example.com", api_key="example", api="responses"
    ),
}
_NAMES = (
    *_fork_cap_requests._NAMED_INPUT_OPTIONS,
    *_fork_cap_requests._SERVICE_TOOL_OPTIONS,
)


@pytest.mark.parametrize("adapter", _ADAPTERS)
@pytest.mark.parametrize("name", _NAMES)
def test_only_an_option_the_adapter_sends_takes_the_bound_away(adapter, name) -> None:
    provider = _ADAPTERS[adapter]
    own = provider.output_token_option_path()[0]

    def bound(section: str, value: object = "example") -> int | None:
        request = _request(options={section: {name: value}})
        return request_input_token_upper_bound(request, provider)

    # Labels in metadata, and the sections of providers the agent can fail over to.
    others = {"agent_metadata", "environment_metadata", *_PROVIDERS} - {own}
    assert all(bound(section) is not None for section in others)
    assert bound(own) is None
    assert bound(own, None) is not None
    assert bound(own, []) is not None
    # An empty object is how Chat Completions services take web search with its defaults.
    assert bound(own, {}) is None


def test_metadata_leaves_a_capped_fork_its_bound(monkeypatch) -> None:
    request = _request(options={"agent_metadata": {name: "example" for name in _NAMES}})
    bound = request_input_token_upper_bound(request, _OPENAI)
    monkeypatch.setattr(_fork_cap_requests, "fork_cap_reservation", lambda limits: (bound, 100))
    capped = bound_fork_cap_request(request, _OPENAI, ())
    assert capped.options["openai"] == {"max_output_tokens": 100}


@pytest.mark.parametrize(
    ("option", "model", "short_by", "refusal"),
    [
        ("conversation", "gpt-6-luna", 0, None),
        ("conversation", "gpt-6-luna", 1, "may use up to"),
        ("conversation", "example-model", 0, "without a known context window"),
        # A service that runs tools can count the window more than once.
        ("mcp_servers", "gpt-6-luna", 0, "cannot run under a fork's cap"),
    ],
)
def test_a_capped_fork_counts_named_input_as_the_context_window(
    option, model, short_by, refusal, monkeypatch
) -> None:
    info = bundled_model_catalog().resolve(provider_name="openai", model="gpt-6-luna")
    reserved = (info.context_window - short_by, 1_000)
    monkeypatch.setattr(_fork_cap_requests, "fork_cap_reservation", lambda limits: reserved)
    request = ModelRequest(
        model=model,
        messages=[Message.text("user", "Answer.")],
        options={"openai": {option: "example"}},
    )
    if refusal is None:
        assert bound_fork_cap_request(request, _OPENAI, ()).options["openai"][option] == "example"
    else:
        with pytest.raises(ForkCapRequestRefused, match=refusal):
            bound_fork_cap_request(request, _OPENAI, ())


def test_a_plain_request_is_still_bounded_by_its_bytes() -> None:
    bound = request_input_token_upper_bound(_request(), _OPENAI)
    assert bound is not None and len("Answer.") < bound < 1_000
