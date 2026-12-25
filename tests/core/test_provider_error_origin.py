"""The attempt that failed retains only bounded transport evidence."""

import json
from types import SimpleNamespace

import httpx
import pytest
from tests.core.test_openai_subscription_provider import StaticSubscriptionAuth

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.providers import ModelRequest
from cayu.providers._http import credential_safe_error_event, credential_safe_provider_exception
from cayu.providers.anthropic import (
    AnthropicAPIError,
    AnthropicContextOverflowError,
    AnthropicProvider,
)
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.providers.gateway import GatewayProvider
from cayu.providers.openai import OpenAIProvider
from cayu.providers.openai_subscription import OpenAISubscriptionProvider
from cayu.providers.retry_policy import RetryPolicy
from cayu.providers.vertex import VertexProvider
from cayu.storage import SQLiteSessionStore

_ORIGIN = "provider_api_classification_origin"
_MODE = "provider_api_request_mode"
_MESSAGES = ("anthropic", "vertex")
_RESPONSES = ("responses", "subscription")


def _provider(adapter, client, streaming):
    if adapter == "vertex":
        provider = VertexProvider(
            project_id="test-project", credentials=SimpleNamespace(valid=True, token="test-key")
        )
    elif adapter == "anthropic":
        provider = AnthropicProvider(api_key="test-key")
    elif adapter == "chat":
        provider = ChatCompletionsProvider(api_key="test-key")
    elif adapter == "gateway":
        provider = GatewayProvider(base_url="https://gateway.example/v1", api_key="test-key")
    elif adapter == "subscription":
        provider = OpenAISubscriptionProvider(auth=StaticSubscriptionAuth())
    else:
        provider = OpenAIProvider(api_key="test-key", streaming=streaming)
    provider.transport._client._client = client
    if not streaming and adapter in _MESSAGES:
        # An older transport offers only the buffered Messages method.
        provider.transport = SimpleNamespace(create_message=provider.transport.create_message)
    return provider


def _tool(adapter):
    if adapter in _MESSAGES:
        return [
            {"type": "message_start", "message": {"id": "test", "role": "assistant"}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "call", "name": "lookup", "input": {}},
            },
            {"type": "content_block_stop", "index": 0},
        ]
    if adapter in _RESPONSES:
        return [
            {"type": "response.created", "response": {"id": "test"}},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "item",
                    "call_id": "call",
                    "name": "lookup",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "item",
                "output_index": 0,
                "delta": "{}",
            },
        ]
    call = {
        "index": 0,
        "id": "call",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
    }
    return [{"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}]


def _answer(adapter, case):
    error = {
        "type": "rate_limit_error",
        "code": "rate_limit_exceeded",
        "message": "private message",
    }
    if case == "reset":
        raise httpx.ReadError("reset")
    if case.startswith("overflow"):
        error = (
            {"type": "request_too_large"}
            if adapter in _MESSAGES
            else {"type": "invalid_request_error", "code": "context_length_exceeded"}
        )
        if case == "overflow_http":
            return httpx.Response(413 if adapter in _MESSAGES else 400, json={"error": error})
    if case in {"http", "json"}:
        return httpx.Response(
            429 if case == "http" else 200, json={"error": error, "unrelated": "raw body"}
        )
    events = _tool(adapter) if case == "tool" else []
    if adapter in _RESPONSES:
        events.append({"type": "response.failed", "response": {"error": error}})
    else:
        events.append({"type": "error", "error": error})
    stream = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(stream)
    )


async def _stored(tmp_path, adapter, cases, streaming):
    calls = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        calls.append(json.loads(request.content).get("stream", False))
        return _answer(adapter, cases[len(calls) - 1])

    path = tmp_path / "events.sqlite"
    store = SQLiteSessionStore(path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        app = CayuApp(session_store=store, enable_logging=False)
        provider = _provider(adapter, client, streaming)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="test-model"))
        try:
            async for _ in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="attempt",
                    messages=[Message.text("user", "hello")],
                    retry_policy=RetryPolicy(max_attempts=len(cases), initial_delay_s=0.0),
                )
            ):
                pass
        finally:
            await app.aclose()
            await store.close()
    assert calls == [streaming] * len(cases)
    reopened = SQLiteSessionStore(path)
    try:
        events = await reopened.load_events("attempt")
    finally:
        await reopened.close()
    started = [e.payload["model_attempt_id"] for e in events if e.type is EventType.MODEL_STARTED]
    errors = [e.payload for e in events if e.type is EventType.MODEL_ERROR]
    assert len(set(started)) == len(cases)
    assert [e["model_attempt_id"] for e in errors] == started
    assert sum(e.type is EventType.MODEL_RETRY for e in events) == len(cases) - 1
    assert "raw body" not in json.dumps(errors)
    return errors


@pytest.mark.anyio
@pytest.mark.parametrize("adapter", [*_MESSAGES, "chat", "gateway", *_RESPONSES])
@pytest.mark.parametrize("case", ["http", "first", "tool", "reset"])
async def test_streaming_attempt_evidence(tmp_path, adapter, case):
    [error] = await _stored(tmp_path, adapter, [case], True)
    if case == "reset":
        assert _ORIGIN not in error
    else:
        assert error[_ORIGIN] == ("http" if case == "http" else "stream")
    assert error[_MODE] == "streaming"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "adapter,case",
    [("responses", "json"), ("responses", "http"), ("anthropic", "http"), ("vertex", "http")],
)
async def test_buffered_attempt_evidence(tmp_path, adapter, case):
    [error] = await _stored(tmp_path, adapter, [case], False)
    if case == "http":
        assert error[_ORIGIN] == "http"
    else:
        assert _ORIGIN not in error
    assert error[_MODE] == "non_streaming"


@pytest.mark.anyio
@pytest.mark.parametrize("adapter", [*_MESSAGES, "chat", "gateway", *_RESPONSES])
@pytest.mark.parametrize("origin", ["http", "stream"])
async def test_overflow_recovery_keeps_transport_evidence(tmp_path, adapter, origin):
    [error] = await _stored(tmp_path, adapter, ["overflow_" + origin], True)
    assert error["context_overflow"] is True
    assert (error[_ORIGIN], error[_MODE]) == (origin, "streaming")


@pytest.mark.anyio
async def test_retry_after_buffered_tool_output_keeps_origins_separate(tmp_path):
    errors = await _stored(tmp_path, "anthropic", ["tool", "http"], True)
    assert [(e[_ORIGIN], e["status_code"], e["retry"]) for e in errors] == [
        ("stream", 429, True),
        ("http", 429, False),
    ]


@pytest.mark.anyio
async def test_unmarked_transport_cannot_supply_evidence_through_wire_fields():
    async def events(**kwargs):
        yield {
            "type": "error",
            "error": {"type": "rate_limit_error"},
            _ORIGIN: "http",
            _MODE: "non_streaming",
        }

    provider = AnthropicProvider(
        api_key="test-key", transport=SimpleNamespace(stream_message_events=events)
    )
    request = ModelRequest(model="test-model", messages=[Message.text("user", "hello")])
    [error] = [event async for event in provider.stream(request)]
    assert error.payload["status_code"] == 429
    assert _ORIGIN not in error.payload
    assert _MODE not in error.payload


@pytest.mark.parametrize("label,secret", [("stream", "stream"), ("unexpected", "test-key")])
def test_transport_labels_must_be_known_and_clear_of_credentials(label, secret):
    failure = AnthropicAPIError("failure")
    failure._api_transport_origin = label
    failure._api_request_mode = label + "ing"
    event = credential_safe_error_event(
        failure, provider_label="Anthropic", provider_name="anthropic", credential_values=(secret,)
    )
    assert _ORIGIN not in event.payload
    assert _MODE not in event.payload

    overflow = AnthropicContextOverflowError("overflow")
    overflow._api_transport_origin = label
    overflow._api_request_mode = label + "ing"
    safe = credential_safe_provider_exception(
        overflow, provider_label="Anthropic", provider_name="anthropic", credential_values=(secret,)
    )
    assert _ORIGIN not in safe.error_payload_fields()
    assert _MODE not in safe.error_payload_fields()
