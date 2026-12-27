"""Every reader of a Bedrock error event leaves its repeat to the switch of its kind."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.failure_kind_readers import READERS, switched

from cayu import Message
from cayu.providers import BedrockProvider, ModelRequest
from cayu.providers.base import ModelStreamEvent, ModelStreamEventType
from cayu.runtime._model_errors import model_provider_error_from_payload

sdk = pytest.importorskip("botocore.exceptions")

_URL = {"endpoint_url": "http://localhost", "error": "x"}
_FAILURES = {
    "connection": sdk.ConnectionClosedError(**_URL),
    "timeout": sdk.ReadTimeoutError(**_URL),
}


class _Client:
    """An SDK client whose request gets no answer."""

    def __init__(self, failure: Exception) -> None:
        self.failure = failure

    def converse_stream(self, **request: object) -> object:
        raise self.failure


async def _event(kind: str) -> ModelStreamEvent:
    """What ``BedrockProvider`` emits for the failure."""
    request = ModelRequest(
        model="anthropic.claude-test", messages=[Message.text("user", "Say hello.")]
    )
    provider = BedrockProvider(client=_Client(_FAILURES[kind]))
    [event] = [event async for event in provider.stream(request)]
    assert event.type is ModelStreamEventType.ERROR
    return event


@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
@pytest.mark.parametrize("kind", _FAILURES)
@pytest.mark.parametrize("reader", READERS)
def test_the_switch_of_its_kind_decides(reader, kind, enabled):
    async def scenario():
        assert await reader(await _event(kind), switched(kind, enabled)) == (2 if enabled else 1)

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", _FAILURES)
def test_the_event_is_a_typed_provider_error(kind):
    event = asyncio.run(_event(kind))
    error = model_provider_error_from_payload(event.payload, fallback_provider="bedrock")
    assert error.error_type == type(_FAILURES[kind]).__name__
    assert (error.status_code, error.retryable) == (None, None)
    assert "localhost" not in str(event.payload)
