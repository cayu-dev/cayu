"""A request a limit refuses: the server's "do not retry" is final, and the limit is kept.

OpenAI-compatible services may answer a request that a limit refuses with an error body
naming the limit's scope, when its period resets and who can change it, and mark it as
not retryable in the body (``"retryable": false``) or with ``x-should-retry: false``.
"""

from __future__ import annotations

import asyncio
import gzip
import json

import httpx
import pytest

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers._http import credential_safe_error_event, credential_safe_provider_exception
from cayu.providers.anthropic import (
    AnthropicProvider,
    HttpxAnthropicTransport,
)
from cayu.providers.base import ModelProviderError
from cayu.providers.chat_completions import (
    ChatCompletionsProvider,
    HttpxChatCompletionsTransport,
    _chat_api_error_from_response,
    _stream_error_chunk_exception,
)
from cayu.providers.openai import (
    HttpxOpenAITransport,
    OpenAIProvider,
    _openai_api_error_from_response,
    _openai_stream_error_exception,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._model_errors import (
    copy_model_provider_error_control,
    model_provider_error_from_payload,
)
from cayu.sessions.requests import RunRequest
from cayu.storage.sqlite import SQLiteSessionStore


def refusal_error(**overrides):
    error = {
        "code": "budget_exceeded",
        "message": "A spending limit prevents this request.",
        "request_id": "req_example",
        "retryable": False,
        "scope": "organization",
        "reset_at": "2026-12-06T00:00:00Z",
        "refused_by": {"limit": "policy-1:organization.daily", "changed_by": "organization_admin"},
    }
    error.update(overrides)
    return {key: value for key, value in error.items() if value is not None}


LIMIT_FIELDS = {
    "provider_limit_scope": "organization",
    "provider_limit_reset_at": "2026-12-06T00:00:00Z",
    "provider_limit_name": "policy-1:organization.daily",
    "provider_limit_changed_by": "organization_admin",
}
HTTP_FACTORIES = [
    (_openai_api_error_from_response, "openai"),
    (_chat_api_error_from_response, "chat_completions"),
]
RETRY_POLICY = RetryPolicy(max_attempts=3, initial_delay_s=0.0, max_delay_s=0.0, jitter_s=0.0)


def limit_payload(payload):
    return {key: value for key, value in payload.items() if key.startswith("provider_limit_")}


def provider_for(protocol):
    if protocol == "anthropic":
        transport = HttpxAnthropicTransport()
        return transport, AnthropicProvider(api_key="synthetic-key", transport=transport)
    if protocol == "chat_completions":
        transport = HttpxChatCompletionsTransport()
        return transport, ChatCompletionsProvider(
            api_key="synthetic-key",
            base_url="https://provider.invalid/v1",
            transport=transport,
        )
    transport = HttpxOpenAITransport()
    return transport, OpenAIProvider(
        api_key="synthetic-key",
        transport=transport,
        streaming=protocol == "openai_streaming",
    )


def run_once(tmp_path, protocol, answer):
    calls = []

    def handle(request):
        calls.append(request)
        return answer(request)

    async def run():
        store = SQLiteSessionStore(tmp_path / "refusal.sqlite")
        transport, provider = provider_for(protocol)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            transport._client._client = client
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="probe", model="example-model"))
            try:
                events = [
                    event
                    async for event in app.run(
                        RunRequest(
                            agent_name="probe",
                            session_id="refusal",
                            messages=[Message.text("user", "hello")],
                            retry_policy=RETRY_POLICY,
                        )
                    )
                ]
                stored = await store.load_events("refusal")
            finally:
                await store.close()
        return events, stored

    events, stored = asyncio.run(run())
    return calls, events, stored


@pytest.mark.parametrize("protocol", ["openai", "openai_streaming", "chat_completions"])
@pytest.mark.parametrize("signal", ["body", "header", "both"])
def test_refused_call_fails_the_step_once_with_the_limit(tmp_path, protocol, signal):
    error = refusal_error(retryable=None if signal == "header" else False)
    headers = {"retry-after": "3600"}
    if signal != "body":
        headers["x-should-retry"] = "false"
    calls, events, stored = run_once(
        tmp_path,
        protocol,
        lambda request: httpx.Response(429, json={"error": error}, headers=headers),
    )
    assert len(calls) == 1
    for collection in (events, stored):
        assert not any(event.type is EventType.MODEL_RETRY for event in collection)
        errors = [event for event in collection if event.type is EventType.MODEL_ERROR]
        assert len(errors) == 1
        payload = errors[0].payload
        assert payload["status_code"] == 429
        assert payload["provider_error_code"] == "budget_exceeded"
        assert payload["retryable"] is False
        assert payload["retry_disposition"] == "explicit_nonretryable"
        assert payload["retry_after_s"] == 3600
        assert limit_payload(payload) == LIMIT_FIELDS
        assert collection[-1].type is EventType.SESSION_FAILED


def test_anthropic_follows_a_no_retry_header_without_reading_message_text(tmp_path):
    # An Anthropic-shaped error has no field for a limit; its message text is never parsed.
    body = {
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": "budget_exceeded: A spending limit prevents this request.",
        },
        "request_id": "req_example",
    }
    headers = {"x-should-retry": "false", "retry-after": "3600"}
    calls, events, _ = run_once(
        tmp_path, "anthropic", lambda request: httpx.Response(429, json=body, headers=headers)
    )
    assert len(calls) == 1
    assert not any(event.type is EventType.MODEL_RETRY for event in events)
    payload = next(event for event in events if event.type is EventType.MODEL_ERROR).payload
    assert payload["retryable"] is False
    assert payload["retry_disposition"] == "explicit_nonretryable"
    assert limit_payload(payload) == {}
    assert events[-1].type is EventType.SESSION_FAILED


@pytest.mark.parametrize("protocol", ["openai", "chat_completions", "anthropic"])
def test_a_yes_from_the_server_does_not_make_a_final_error_retryable(tmp_path, protocol):
    # Only "do not retry" is followed; whether another request is safe stays the client's call.
    body = {"error": {"type": "invalid_request_error", "message": "bad", "retryable": True}}
    if protocol == "anthropic":
        body = {"type": "error", **body}
    calls, events, _ = run_once(
        tmp_path,
        protocol,
        lambda request: httpx.Response(400, json=body, headers={"x-should-retry": "true"}),
    )
    assert len(calls) == 1
    payload = next(event for event in events if event.type is EventType.MODEL_ERROR).payload
    assert payload["retryable"] is False


@pytest.mark.parametrize("protocol", ["openai", "chat_completions", "anthropic"])
def test_a_rate_limit_without_a_verdict_is_still_retried(tmp_path, protocol):
    answers = iter(
        [
            httpx.Response(
                429,
                json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}
                if protocol == "anthropic"
                else {"error": {"code": "rate_limit_exceeded", "message": "slow"}},
            ),
            httpx.Response(500, json={"error": {"message": "still failing"}}),
            httpx.Response(500, json={"error": {"message": "still failing"}}),
        ]
    )
    calls, events, _ = run_once(tmp_path, protocol, lambda request: next(answers))
    assert len(calls) > 1
    assert any(event.type is EventType.MODEL_RETRY for event in events)


@pytest.mark.parametrize("factory,provider", HTTP_FACTORIES)
@pytest.mark.parametrize("credentials", [("synthetic-key",), ("organization_admin",)])
def test_limit_survives_detachment_and_replay(factory, provider, credentials):
    failure = factory(httpx.Response(429, json={"error": refusal_error()}), "refused", None)
    assert failure.retryable is False
    assert failure.limit_refusal == LIMIT_FIELDS
    event = credential_safe_error_event(
        failure, provider_label=provider, provider_name=provider, credential_values=credentials
    )
    safe = credential_safe_provider_exception(
        failure, provider_label=provider, provider_name=provider, credential_values=credentials
    )
    copied = copy_model_provider_error_control(safe)
    rebuilt = model_provider_error_from_payload(event.payload, fallback_provider=provider)
    assert rebuilt is not None
    # A known credential inside the limit's fields drops them all.
    expected = {} if "organization_admin" in credentials else LIMIT_FIELDS
    assert limit_payload(event.payload) == expected
    for detached in (safe, copied, rebuilt):
        assert detached.retryable is False
        assert detached.limit_refusal == expected
        assert limit_payload(detached.error_payload_fields()) == expected


def test_limit_is_not_kept_before_credentials_are_known():
    failure = _openai_api_error_from_response(
        httpx.Response(429, json={"error": refusal_error()}), "refused", None
    )
    event = credential_safe_error_event(
        failure, provider_label="OpenAI", provider_name="openai", credential_values=()
    )
    assert event.payload["retryable"] is False
    assert limit_payload(event.payload) == {}


@pytest.mark.parametrize(
    "stream_failure",
    [
        lambda error: _openai_stream_error_exception({"type": "error", "error": error}),
        lambda error: _stream_error_chunk_exception(error),
    ],
    ids=["openai", "chat_completions"],
)
def test_stream_error_event_follows_the_verdict_and_keeps_the_limit(stream_failure):
    failure = stream_failure(refusal_error())
    assert isinstance(failure, ModelProviderError)
    assert failure.retryable is False
    assert failure.limit_refusal == LIMIT_FIELDS


@pytest.mark.parametrize("factory,provider", HTTP_FACTORIES)
@pytest.mark.parametrize(
    "overrides,expected",
    [
        (
            {"scope": 7, "reset_at": "tomorrow", "refused_by": ["limit"]},
            {},
        ),
        (
            {"reset_at": "2026-12-06T00:00:00", "refused_by": {"limit": "a b", "changed_by": 1}},
            {"provider_limit_scope": "organization"},
        ),
        (
            {
                "scope": "Organization Admins",
                "reset_at": "2026-12-06T06:00:00+06:00",
                "refused_by": {"limit": "x" * 129, "changed_by": "an admin"},
            },
            {"provider_limit_reset_at": "2026-12-06T00:00:00Z"},
        ),
        (
            {"scope": "x" * 65, "reset_at": "9" * 200, "refused_by": {"changed_by": "operator"}},
            {"provider_limit_changed_by": "operator"},
        ),
        (
            {"scope": None, "reset_at": None, "refused_by": None, "retryable": "false"},
            {},
        ),
        (
            {"reset_at": "9999-12-31T23:59:59-08:00", "refused_by": None},
            {"provider_limit_scope": "organization"},
        ),
    ],
    ids=[
        "wrong_types",
        "naive_time_and_bad_names",
        "offset_time",
        "oversized",
        "absent",
        "time_past_the_range",
    ],
)
def test_unknown_or_malformed_limit_fields_are_left_out(factory, provider, overrides, expected):
    failure = factory(
        httpx.Response(429, json={"error": refusal_error(**overrides)}), "refused", None
    )
    assert failure.status_code == 429
    assert failure.error_code == "budget_exceeded"
    assert failure.limit_refusal == expected
    if overrides.get("retryable") == "false":
        # Only a JSON false is a verdict.
        assert failure.retryable is None


def test_limit_fields_are_revalidated_when_set_directly():
    failure = ModelProviderError(
        "refused",
        provider="example",
        limit_refusal={
            "provider_limit_scope": "organization",
            "provider_limit_name": "contains spaces",
            "provider_limit_other": "ignored",
        },
    )
    assert failure.limit_refusal == {"provider_limit_scope": "organization"}
    failure.limit_refusal = {"provider_limit_changed_by": "Not An Identifier"}
    assert limit_payload(failure.error_payload_fields()) == {}


def test_gateway_style_service_keeps_the_limit_through_its_transport():
    from cayu.providers.gateway import HttpxGatewayTransport

    failure = HttpxGatewayTransport()._api_error_from_response(
        httpx.Response(429, json={"error": refusal_error()}, headers={"x-should-retry": "false"}),
        "refused",
        3600.0,
    )
    assert failure.retryable is False
    assert failure.limit_refusal == LIMIT_FIELDS
    assert json.loads(json.dumps(limit_payload(failure.error_payload_fields()))) == LIMIT_FIELDS


class _UnreadableStreamingErrorBody(httpx.AsyncByteStream):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.yielded_chunks = 0
        self.closed = False

    async def __aiter__(self):
        self.yielded_chunks += 1
        if self.kind == "gzip":
            yield gzip.compress(b'{"error":{"type":"rate_limit_error","message":"slow down"}}')
        else:
            yield b"x" * 65_537

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize("protocol", ["anthropic", "openai_streaming", "chat_completions"])
@pytest.mark.parametrize("status_code", [429, 503])
@pytest.mark.parametrize("kind", ["gzip", "oversized"])
def test_streaming_unreadable_error_obeys_no_retry_header(tmp_path, protocol, status_code, kind):
    observed_streams: list[_UnreadableStreamingErrorBody] = []

    def answer(_request):
        stream = _UnreadableStreamingErrorBody(kind)
        observed_streams.append(stream)
        headers = {
            "content-type": "application/json",
            "x-should-retry": "false",
            "retry-after": "12",
        }
        if kind == "gzip":
            headers["content-encoding"] = "gzip"
        return httpx.Response(status_code, headers=headers, stream=stream)

    calls, events, stored = run_once(tmp_path, protocol, answer)
    assert len(calls) == 1
    assert observed_streams[0].closed is True
    if kind == "gzip":
        assert observed_streams[0].yielded_chunks == 0
    for collection in (events, stored):
        assert not any(event.type is EventType.MODEL_RETRY for event in collection)
        [error] = [event.payload for event in collection if event.type is EventType.MODEL_ERROR]
        assert error["status_code"] == status_code
        assert error["retryable"] is False
        assert error["retry_disposition"] == "explicit_nonretryable"
        assert error["retry_after_s"] == 12
        assert error["provider_rejection_unavailable_reason"] == "body_unavailable"
        assert error["provider_api_classification_origin"] == "http"
        assert collection[-1].type is EventType.SESSION_FAILED


@pytest.mark.parametrize("protocol", ["anthropic", "openai_streaming", "chat_completions"])
@pytest.mark.parametrize("status_code", [400, 409])
def test_streaming_unreadable_error_ignores_should_retry_true_for_non_gateway_adapters(
    tmp_path, protocol, status_code
):
    observed_streams: list[_UnreadableStreamingErrorBody] = []

    def answer(_request):
        stream = _UnreadableStreamingErrorBody("gzip")
        observed_streams.append(stream)
        return httpx.Response(
            status_code,
            headers={
                "content-type": "application/json",
                "content-encoding": "gzip",
                "x-should-retry": "true",
            },
            stream=stream,
        )

    calls, events, _ = run_once(tmp_path, protocol, answer)
    assert len(calls) == 1
    assert observed_streams[0].yielded_chunks == 0
    assert observed_streams[0].closed is True
    [error] = [event.payload for event in events if event.type is EventType.MODEL_ERROR]
    assert error["status_code"] == status_code
    assert error.get("retryable") is not True
    assert error["provider_rejection_unavailable_reason"] == "body_unavailable"
    assert error["provider_api_classification_origin"] == "http"
    assert events[-1].type is EventType.SESSION_FAILED
