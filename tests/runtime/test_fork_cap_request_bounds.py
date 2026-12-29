"""A capped fork's input bound covers everything a request carries to its adapter."""

from __future__ import annotations

import pytest

from cayu.artifacts.attachments import FileAttachment, FileAttachmentKind
from cayu.context.base import ContextUsageState, context_input_coverage
from cayu.messages import FilePart, Message, MessageRole, ProviderStatePart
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
from cayu.providers.hosted import HostedTool, OpenAIWebSearch
from cayu.runtime import _fork_cap_requests
from cayu.runtime._fork_cap_requests import (
    ForkCapRequestRefused,
    bound_fork_cap_request,
    call_size,
    counted_input_prefix,
    request_input_token_upper_bound,
    require_fork_cap_request,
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


def _response_ref(response_id: str = "resp_example") -> ProviderStatePart:
    return ProviderStatePart(provider="openai", state={"type": "response_ref", "id": response_id})


def _server_kept_request(
    *,
    model: str = "gpt-6-luna",
    options: dict[str, object] | None = None,
    extra_messages: list[Message] | None = None,
    hosted_tools: tuple[HostedTool, ...] = (),
) -> ModelRequest:
    messages = [
        Message.text("user", "First turn."),
        Message(role=MessageRole.ASSISTANT, content=(_response_ref("resp_turn_1"),)),
        Message.text("user", "Second turn."),
        *(extra_messages or []),
    ]
    return ModelRequest(
        model=model,
        messages=messages,
        options=options or {},
        hosted_tools=hosted_tools,
    )


def test_provider_kept_response_ref_cannot_be_bounded_by_request_bytes() -> None:
    request = _server_kept_request()
    assert request_input_token_upper_bound(request, _OPENAI) is None


@pytest.mark.parametrize(
    ("model", "max_input_tokens", "refusal"),
    [
        ("gpt-6-luna", 10_000, "may use up to"),
        ("gpt-6-luna", None, None),
        ("example-model", 10_000, "without a known context window"),
    ],
)
def test_a_capped_fork_falls_back_to_context_window_for_uncounted_response_ref(
    model, max_input_tokens, refusal, monkeypatch
) -> None:
    info = bundled_model_catalog().resolve(provider_name="openai", model="gpt-6-luna")
    assert info is not None and info.context_window is not None
    limit = info.context_window if max_input_tokens is None else max_input_tokens
    monkeypatch.setattr(_fork_cap_requests, "fork_cap_reservation", lambda limits: (limit, 1_000))
    request = _server_kept_request(model=model)
    if refusal is None:
        bounded = bound_fork_cap_request(request, _OPENAI, ())
        assert bounded.options["openai"]["max_output_tokens"] == 1_000
    else:
        with pytest.raises(ForkCapRequestRefused, match=refusal):
            bound_fork_cap_request(request, _OPENAI, ())


def test_a_capped_fork_uses_counted_prefix_for_response_ref(monkeypatch) -> None:
    import asyncio

    info = bundled_model_catalog().resolve(provider_name="openai", model="gpt-6-luna")
    assert info is not None and info.context_window is not None
    monkeypatch.setattr(_fork_cap_requests, "fork_cap_reservation", lambda limits: (10_000, 1_000))
    request = _server_kept_request()

    # Fits well below context_window when counted prefix + tail bytes <= 10,000.
    bounded = bound_fork_cap_request(request, _OPENAI, (), counted=(5_000, 1))
    assert bounded.options["openai"]["max_output_tokens"] == 1_000
    require_fork_cap_request(bounded, _OPENAI, (), counted=(5_000, 1))

    # Refused when counted prefix + tail bytes > 10,000, even though JSON bytes are small.
    with pytest.raises(ForkCapRequestRefused, match="may use up to"):
        bound_fork_cap_request(request, _OPENAI, (), counted=(11_000, 1))

    # Named input option in rest invalidates counted -> falls back to context_window (> 10,000).
    named = _server_kept_request(options={"openai": {"conversation": "conv_example"}})
    with pytest.raises(ForkCapRequestRefused, match=f"up to {info.context_window}"):
        bound_fork_cap_request(named, _OPENAI, (), counted=(5_000, 1))

    # FilePart in rest invalidates counted -> falls back to context_window (> 10,000).
    attachment = FileAttachment(
        artifact_id="art_" + "1" * 32,
        kind=FileAttachmentKind.DOCUMENT,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=1_024,
    )
    with_file = _server_kept_request(
        extra_messages=[
            Message(
                role=MessageRole.USER,
                content=(FilePart(attachment=attachment.model_dump(mode="json")),),
            )
        ]
    )
    with pytest.raises(ForkCapRequestRefused, match=f"up to {info.context_window}"):
        bound_fork_cap_request(with_file, _OPENAI, (), counted=(5_000, 1))

    # Extra response_ref in rest[1:] invalidates counted in both fork cap and call_size.
    extra_ref = _server_kept_request(
        extra_messages=[
            Message(role=MessageRole.ASSISTANT, content=(_response_ref("resp_turn_2"),))
        ]
    )
    with pytest.raises(ForkCapRequestRefused, match=f"up to {info.context_window}"):
        bound_fork_cap_request(extra_ref, _OPENAI, (), counted=(5_000, 1))
    size = asyncio.run(call_size(_OPENAI, "openai", extra_ref, counted=(5_000, 1)))
    assert size.max_input_tokens == info.context_window

    # Non-leading response_ref (rest[0] is a user message) or multiple response_refs on rest[0]
    # invalidate counted.
    non_leading_ref = ModelRequest(
        model="gpt-6-luna",
        messages=[
            Message.text("user", "First turn."),
            Message.text("user", "Intervening user message."),
            Message(role=MessageRole.ASSISTANT, content=(_response_ref("resp_later"),)),
        ],
    )
    with pytest.raises(ForkCapRequestRefused, match=f"up to {info.context_window}"):
        bound_fork_cap_request(non_leading_ref, _OPENAI, (), counted=(5_000, 1))

    double_ref = ModelRequest(
        model="gpt-6-luna",
        messages=[
            Message.text("user", "First turn."),
            Message(
                role=MessageRole.ASSISTANT,
                content=(_response_ref("resp_a"), _response_ref("resp_b")),
            ),
            Message.text("user", "Second turn."),
        ],
    )
    with pytest.raises(ForkCapRequestRefused, match=f"up to {info.context_window}"):
        bound_fork_cap_request(double_ref, _OPENAI, (), counted=(5_000, 1))

    # response_ref only in the already-counted prefix with none in tail is not trusted.
    earlier_ref_only = ModelRequest(
        model="gpt-6-luna",
        messages=[
            Message.text("user", "First turn."),
            Message(role=MessageRole.ASSISTANT, content=(_response_ref("resp_turn_1"),)),
            Message.text("user", "Second turn."),
            Message.text("assistant", "Inline reply."),
            Message.text("user", "Third turn."),
        ],
    )
    with pytest.raises(ForkCapRequestRefused, match=f"up to {info.context_window}"):
        bound_fork_cap_request(earlier_ref_only, _OPENAI, (), counted=(5_000, 3))

    # Hosted tools and service-run tools are still refused even when counted is small.
    hosted = _server_kept_request(hosted_tools=(OpenAIWebSearch(),))
    with pytest.raises(ForkCapRequestRefused, match="cannot run under a fork's cap"):
        bound_fork_cap_request(hosted, _OPENAI, (), counted=(5_000, 1))
    service_tool = _server_kept_request(options={"openai": {"mcp_servers": ["example"]}})
    with pytest.raises(ForkCapRequestRefused, match="cannot run under a fork's cap"):
        bound_fork_cap_request(service_tool, _OPENAI, (), counted=(5_000, 1))


def test_counted_input_prefix_validates_response_ref_and_output_tokens() -> None:
    request = _server_kept_request()
    coverage = context_input_coverage(request.messages[:1], transcript_cursor=1)

    usage = ContextUsageState(
        last_input_tokens=1_200,
        last_output_tokens=3_800,
        input_coverage=coverage,
        last_provider_name="openai",
        last_requested_model="gpt-6-luna",
    )
    assert counted_input_prefix(usage, request, provider_name="openai", model="gpt-6-luna") == (
        5_000,
        1,
    )

    # Missing last_output_tokens must return None when response_ref is present.
    no_output = usage.model_copy(update={"last_output_tokens": None})
    assert (
        counted_input_prefix(no_output, request, provider_name="openai", model="gpt-6-luna") is None
    )

    # Extra response_ref later in tail must return None.
    extra_ref = _server_kept_request(
        extra_messages=[
            Message(role=MessageRole.ASSISTANT, content=(_response_ref("resp_turn_2"),))
        ]
    )
    assert (
        counted_input_prefix(usage, extra_ref, provider_name="openai", model="gpt-6-luna") is None
    )

    # Non-leading response_ref (tail[0] is not the assistant response_ref) must return None.
    non_leading_ref = ModelRequest(
        model="gpt-6-luna",
        messages=[
            request.messages[0],
            Message.text("user", "Intervening user message."),
            Message(role=MessageRole.ASSISTANT, content=(_response_ref("resp_later"),)),
        ],
    )
    assert (
        counted_input_prefix(usage, non_leading_ref, provider_name="openai", model="gpt-6-luna")
        is None
    )

    # Plain request without response_ref still works even when last_output_tokens is None.
    plain = ModelRequest(
        model="gpt-6-luna",
        messages=[
            request.messages[0],
            Message.text("assistant", "Reply."),
            Message.text("user", "Follow-up."),
        ],
    )
    assert counted_input_prefix(no_output, plain, provider_name="openai", model="gpt-6-luna") == (
        1_200,
        1,
    )
    assert counted_input_prefix(usage, plain, provider_name="openai", model="gpt-6-luna") == (
        5_000,
        1,
    )

    # Shifted trailing layer (such as a fork overlay appended after history on every step)
    # still matches the previous completion's input_coverage.
    overlay = Message.text(
        "user",
        '<cayu_fork_overlay version="1">{"scope":"this_fork_only"}</cayu_fork_overlay>',
    )
    overlay_coverage = context_input_coverage([request.messages[0], overlay], transcript_cursor=1)
    overlay_usage = usage.model_copy(update={"input_coverage": overlay_coverage})
    with_overlay = ModelRequest(
        model="gpt-6-luna",
        messages=[
            request.messages[0],
            Message(role=MessageRole.ASSISTANT, content=(_response_ref("resp_turn_1"),)),
            Message.text("user", "Second turn."),
            overlay,
        ],
    )
    assert counted_input_prefix(
        overlay_usage, with_overlay, provider_name="openai", model="gpt-6-luna"
    ) == (5_000, 1)
    assert (
        counted_input_prefix(
            overlay_usage.model_copy(update={"last_output_tokens": None}),
            with_overlay,
            provider_name="openai",
            model="gpt-6-luna",
        )
        is None
    )

    # Zero (unreported) input_tokens must never be treated as a free prefix, for either
    # plain requests or response_ref requests.
    zero_input = usage.model_copy(update={"last_input_tokens": 0, "last_output_tokens": 100})
    assert (
        counted_input_prefix(zero_input, plain, provider_name="openai", model="gpt-6-luna") is None
    )
    assert (
        counted_input_prefix(zero_input, request, provider_name="openai", model="gpt-6-luna")
        is None
    )

    # Zero (unreported) output_tokens on a response_ref request cannot bound provider-kept
    # reasoning/output, so counted_input_prefix returns None (falling back to context_window).
    zero_output = usage.model_copy(update={"last_output_tokens": 0})
    assert (
        counted_input_prefix(zero_output, request, provider_name="openai", model="gpt-6-luna")
        is None
    )
    # On a plain request (no response_ref), zero output_tokens still has all tail bytes sized.
    assert counted_input_prefix(zero_output, plain, provider_name="openai", model="gpt-6-luna") == (
        1_200,
        1,
    )


def test_a_capped_fork_ignores_zero_token_counted_prefix(monkeypatch) -> None:
    info = bundled_model_catalog().resolve(provider_name="openai", model="gpt-6-luna")
    assert info is not None and info.context_window is not None
    monkeypatch.setattr(_fork_cap_requests, "fork_cap_reservation", lambda limits: (10_000, 1_000))

    # Plain follow-up whose combined bytes exceed 10,000 while tail alone fits below 10,000:
    # neither a zero nor a smaller positive counted prefix may weaken the full-request byte bound.
    plain_large = ModelRequest(
        model="gpt-6-luna",
        messages=[
            Message.text("user", "a" * 5_500),
            Message.text("assistant", "ok"),
            Message.text("user", "b" * 5_500),
        ],
    )
    with pytest.raises(ForkCapRequestRefused, match="may use up to"):
        bound_fork_cap_request(plain_large, _OPENAI, (), counted=(0, 1))
    with pytest.raises(ForkCapRequestRefused, match="may use up to"):
        bound_fork_cap_request(plain_large, _OPENAI, (), counted=(1_000, 1))

    # response_ref with zero counted prefix falls back to context_window (> 10,000).
    kept = _server_kept_request()
    with pytest.raises(ForkCapRequestRefused, match=f"up to {info.context_window}"):
        bound_fork_cap_request(kept, _OPENAI, (), counted=(0, 1))
