"""A Gateway request with a model slot or native structured output keeps peer content."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from tests.core.test_gateway_prices import gateway
from tests.core.test_peer_content import _request

from cayu.collaboration.peer_content import PeerContentUnavailable
from cayu.messages import Message
from cayu.providers.base import ModelRequest

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def _sse(*chunks: dict) -> bytes:
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _completion() -> bytes:
    return _sse(
        {
            "id": "c",
            "model": "example/model",
            "choices": [{"index": 0, "delta": {"content": "ok"}}],
        },
        {
            "id": "c",
            "model": "example/model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
    )


@pytest.mark.parametrize(
    ("slot", "structured"),
    [(None, False), ("primary", False), (None, True), ("primary", True)],
)
def test_the_request_the_runtime_built_is_the_one_serialized(slot, structured) -> None:
    async def run() -> None:
        bodies: list[dict] = []

        def handle(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200, content=_completion(), headers={"content-type": "text/event-stream"}
            )

        provider = gateway(handle)
        delivery = _request()
        part = delivery.occurrence.to_message_part(
            append_key=delivery.append_key,
            projection_id="peer-text",
            operation_key=delivery.operation_key,
        )
        options: dict = {}
        if structured:
            options["structured_output"] = {
                "strategy": "native",
                "name": "answer",
                "schema": SCHEMA,
            }
        request = ModelRequest(
            model="example/model",
            messages=[Message(role="assistant", content=(part,)), Message.text("user", "go")],
            options=options,
            model_slot=slot,
        )
        expected = request.model_dump_json()
        seen: list[str] = []

        async def serialized(actual: ModelRequest) -> None:
            # The runtime's own check: the very request it built, unchanged.
            if actual is not request or actual.model_dump_json() != expected:
                raise PeerContentUnavailable()
            seen.append("serialized")

        request._peer_serialization_observer = serialized
        events = provider.runtime_stream(request)
        try:
            async for _ in events:
                pass
        finally:
            await events.aclose()
        assert seen == ["serialized"]
        [body] = bodies
        assert "finding" in json.dumps(body)
        if slot is None:
            assert "cayu" not in body
        else:
            assert body["cayu"] == {"schema_version": 1, "model_slot": slot}
        if structured:
            assert body["response_format"]["type"] == "json_schema"
            assert body["response_format"]["json_schema"]["schema"] == SCHEMA
        else:
            assert "response_format" not in body
        # Nothing was written into the caller's request.
        assert request.model_dump_json() == expected

    asyncio.run(run())
