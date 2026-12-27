"""Every provider on the shared HTTP transport says how its request got no answer."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from tests.core.failure_kind_readers import READERS, switched
from tests.core.test_openai_subscription_provider import StaticSubscriptionAuth
from tests.core.test_vertex_provider import FakeCredentials

from cayu import Message
from cayu.providers import (
    AnthropicProvider,
    ChatCompletionsProvider,
    ModelRequest,
    OpenAIProvider,
    OpenAISubscriptionProvider,
    VertexProvider,
)
from cayu.providers._http import credential_safe_error_event
from cayu.providers._sse import SseEventTimeoutError
from cayu.providers.base import ModelProviderError, ModelStreamEvent, ModelStreamEventType
from cayu.providers.gateway import GatewayProvider
from cayu.runtime.retry_policy import RetryPolicy, retry_decision

_CANARY = "private-transport-canary"
_PROVIDERS = {
    "anthropic": lambda: AnthropicProvider(api_key="test-key"),
    "openai": lambda: OpenAIProvider(api_key="test-key"),
    "openai-not-streaming": lambda: OpenAIProvider(api_key="test-key", streaming=False),
    "chat-completions": lambda: ChatCompletionsProvider(
        api_key="test-key", base_url="https://api.example.com/v1"
    ),
    "gateway": lambda: GatewayProvider(
        api_key="test-key", base_url="https://gateway.example.com/v1"
    ),
    "subscription": lambda: OpenAISubscriptionProvider(auth=StaticSubscriptionAuth()),
    "vertex": lambda: VertexProvider(project_id="example", credentials=FakeCredentials()),
}
_KINDS = {
    # Sent, at least in part, so it may have been processed and billed.
    httpx.ReadTimeout: "timeout",
    httpx.WriteTimeout: "timeout",
    # Never connected, so nothing was processed.
    httpx.ConnectTimeout: "connection",
    httpx.PoolTimeout: "connection",
    httpx.ConnectError: "connection",
    # The connection broke before an answer.
    httpx.ReadError: "connection",
    httpx.RemoteProtocolError: "connection",
}
_TEXT = {"connection": "connection error", "timeout": "request timed out"}


async def _event(
    monkeypatch: pytest.MonkeyPatch, provider: str, error: type[httpx.RequestError]
) -> ModelStreamEvent:
    async def send(self, request, **options):
        raise error(_CANARY, request=request)

    with monkeypatch.context() as patch:
        patch.setattr(httpx.AsyncClient, "send", send)
        request = ModelRequest(model="test-model", messages=[Message.text("user", "Say hello.")])
        [event] = [event async for event in _PROVIDERS[provider]().stream(request)]
    assert event.type is ModelStreamEventType.ERROR
    return event


@pytest.mark.parametrize("error", _KINDS, ids=lambda error: error.__name__)
@pytest.mark.parametrize("provider", _PROVIDERS)
def test_the_event_names_the_kind(monkeypatch, provider, error):
    payload = asyncio.run(_event(monkeypatch, provider, error)).payload
    assert payload["error"].endswith(_TEXT[_KINDS[error]])
    assert payload["provider_error_type"] == error.__name__
    # The Gateway repeats only a request that has a key, which a run gives it.
    assert payload["retryable"] is (provider != "gateway")
    assert "status_code" not in payload
    assert _CANARY not in str(payload)


@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError])
@pytest.mark.parametrize(
    ("provider", "reader"),
    [
        *((provider, READERS[0]) for provider in _PROVIDERS if provider != "gateway"),
        # The event is the same for every reader.
        *(("anthropic", reader) for reader in READERS[1:]),
    ],
)
def test_the_switch_of_its_kind_decides(monkeypatch, provider, reader, error, enabled):
    async def scenario():
        event = await _event(monkeypatch, provider, error)
        requests = await reader(event, switched(_KINDS[error], enabled))
        assert requests == (2 if enabled else 1)

    asyncio.run(scenario())


def test_an_event_that_stops_halfway_is_a_timeout(monkeypatch):
    def slow(*args, **options):
        raise SseEventTimeoutError("one event took too long")

    monkeypatch.setattr("cayu.providers._http.aiter_sse_json_events", slow)
    answer = httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"")
    monkeypatch.setattr(
        "cayu.providers._http.new_async_client",
        lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(lambda request: answer)),
    )
    request = ModelRequest(model="test-model", messages=[Message.text("user", "Say hello.")])

    async def events():
        return [event async for event in _PROVIDERS["anthropic"]().stream(request)]

    [event] = asyncio.run(events())
    assert event.payload["provider_error_type"] == "SseEventTimeoutError"
    assert event.payload["error"].endswith("request timed out")


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError])
@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("anthropic", AnthropicProvider),
        ("openai", OpenAIProvider),
        ("subscription", OpenAISubscriptionProvider),
    ],
)
def test_a_header_value_inside_the_fixed_words_hides_no_kind(monkeypatch, name, make, error):
    own = {"auth": StaticSubscriptionAuth()} if name == "subscription" else {"api_key": "test-key"}
    headers = {"X-Region": "me", "X-Zone": "on"}  # As in "timed" and "connection".
    monkeypatch.setitem(_PROVIDERS, name, lambda: make(**own, extra_headers=headers))
    payload = asyncio.run(_event(monkeypatch, name, error)).payload
    assert payload["error"].endswith(_TEXT[_KINDS[error]])


@pytest.mark.parametrize("credentials", [(), ("test-key",)], ids=["unknown", "known"])
def test_a_providers_own_error_type_names_no_kind(credentials):
    """A provider's answer can carry any type; only the transport knows how a request ended."""
    event = credential_safe_error_event(
        ModelProviderError("x", provider="openai", error_type="ReadTimeout"),
        provider_label="OpenAI",
        provider_name="openai",
        credential_values=credentials,
    )
    assert event.payload["error"].endswith("OpenAI provider failed")


@pytest.mark.parametrize(
    ("policy", "text", "reason"),
    [
        ({"retry_on_timeout": False}, "request timed out", None),
        ({"retry_on_rate_limit": False}, "rate limit reached", None),
        ({"retry_on_connection_error": False}, "request timed out", "timeout"),
        # No kind is named, so the provider's own word is what there is.
        ({"retry_on_timeout": False}, "provider failed", "connection"),
    ],
)
def test_a_providers_yes_does_not_undo_a_switch(policy, text, reason):
    decision = retry_decision(policy=RetryPolicy(**policy), attempt=1, error=text, retryable=True)
    assert (decision.reason and decision.reason.value) == reason
    assert decision.retry is (reason is not None)
    if reason is None:
        assert decision.disposition.value == "policy_disallowed"
