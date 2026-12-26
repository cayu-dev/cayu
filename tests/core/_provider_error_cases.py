"""Provider error answers on the wire, and what an application sees of each.

Used by the retry tests. It imports nothing newer than the answers themselves, so it can
also run against an earlier source tree to record what that tree made of them.
"""

from __future__ import annotations

import asyncio
import json

import httpx

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.providers import (
    AnthropicProvider,
    ChatCompletionsProvider,
    GatewayProvider,
    ModelRequest,
    OpenAIProvider,
)
from cayu.providers.retry_policy import RetryPolicy

CODE = "upstream_error"
BODY = {"error": {"type": "server_error", "code": CODE, "message": "upstream failed"}}


def answers(kind: str, streaming: bool) -> httpx.Response:
    """A completed answer on the wire each provider reads."""
    if kind == "responses":
        body = {
            "id": "resp_example",
            "model": "test-model",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_example",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        }
        if not streaming:
            return httpx.Response(200, json=body)
        return sse(
            {"type": "response.output_text.delta", "output_index": 0, "delta": "Done."},
            {"type": "response.completed", "response": body},
        )
    chunk = {"id": "chat_example", "model": "test-model", "object": "chat.completion.chunk"}
    return sse(
        {**chunk, "choices": [{"index": 0, "delta": {"content": "Done."}}]},
        {
            **chunk,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
        done=True,
    )


def sse(*events: dict, done: bool = False) -> httpx.Response:
    text = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=httpx.ByteStream((text + ("data: [DONE]\n\n" if done else "")).encode()),
    )


def build(kind: str, streaming: bool = True):
    if kind == "responses":
        return OpenAIProvider(
            api_key="fake", base_url="https://gateway.example", streaming=streaming
        )
    return ChatCompletionsProvider(
        name="chat", api_key="fake", base_url="https://gateway.example/v1"
    )


def refused(status: int = 403, body: dict | None = BODY, **headers: str):
    return lambda: httpx.Response(
        status, json={"error": {"message": "no"}} if body is None else body, headers=headers
    )


class FailsToClose(httpx.ByteStream):
    async def aclose(self) -> None:
        raise RuntimeError("close failed")


REASONING = {
    "type": "response.output_item.added",
    "output_index": 0,
    "item": {"type": "reasoning", "id": "rs_1", "summary": []},
}
CREATED = {"type": "response.created", "response": {"id": "resp_1", "model": "test-model"}}


def chat_chunk(**delta) -> dict:
    return {"id": "c", "model": "test-model", "choices": [{"index": 0, "delta": delta}]}


CALL = {
    "index": 0,
    "id": "call_1",
    "type": "function",
    "function": {"name": "act", "arguments": '{"a'},
}
WIRE = {
    "responses": {
        "error": {"type": "error", "status_code": 403, "error": BODY["error"]},
        "failed": {
            "type": "response.failed",
            "status_code": 403,
            "response": {"id": "resp_1", "status": "failed", "error": BODY["error"]},
        },
        "text": [{"type": "response.output_text.delta", "output_index": 0, "delta": "Par"}],
        "reasoning": [CREATED, REASONING],
        "tool fragment": [
            CREATED,
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "act",
                    "arguments": "",
                },
            },
        ],
    },
    "chat": {
        "error": {"error": {**BODY["error"], "http_status": 403}},
        "text": [chat_chunk(content="Par")],
        "reasoning": [chat_chunk(reasoning_content="Hm")],
        "tool fragment": [chat_chunk(tool_calls=[CALL])],
    },
    "anthropic": {
        "error": {"type": "error", "error": BODY["error"]},
        "text": [
            {
                "type": "message_start",
                "message": {"id": "m", "model": "test-model", "usage": {"input_tokens": 1}},
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Par"},
            },
        ],
    },
}
WIRE["anthropic"]["reasoning"] = [
    WIRE["anthropic"]["text"][0],
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "Hm"},
    },
]
WIRE["anthropic"]["tool fragment"] = [
    WIRE["anthropic"]["text"][0],
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "tool_use", "id": "call_1", "name": "act", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"a'},
    },
]


STATUSES = (400, 401, 402, 403, 404, 429, 408, 409, 413, 422, 424, 499, 500, 502, 503, 504, 529)
ADAPTERS = ("responses", "responses, not streaming", "chat", "anthropic", "gateway")
# ``error.code`` values that are not a Gateway code, and an ``error`` that is no object.
ODD_GATEWAY_ERRORS = {
    "number": {"code": 429, "message": "x"},
    "null": {"code": None, "message": "x"},
    "list": {"code": ["a"], "message": "x"},
    "object": {"code": {"a": 1}, "message": "x"},
    "text error": "refused",
    "list error": ["refused"],
}


def cases():
    """Every (adapter, name, answer) whose outcome without named codes must not change."""
    for adapter in ADAPTERS:
        for status in STATUSES:
            yield adapter, f"HTTP {status}", refused(status, BODY, **{"retry-after": "7"})
        yield (
            adapter,
            "close fails",
            lambda: httpx.Response(
                403,
                headers={"content-type": "application/json"},
                stream=FailsToClose(json.dumps(BODY).encode()),
            ),
        )
        wire = WIRE["chat" if adapter == "gateway" else adapter.split(",")[0]]
        if adapter == "responses, not streaming":
            continue
        for name, before in wire.items():
            if name in {"error", "failed"}:
                yield adapter, f"{name} first", lambda event=before: sse(event)
            else:
                yield adapter, f"after {name}", lambda b=before, w=wire: sse(*b, w["error"])
    for status in (403, 429, 503):
        for name, error in ODD_GATEWAY_ERRORS.items():
            answer = refused(status, {"error": error}, **{"retry-after": "7"})
            yield "gateway", f"{name}, HTTP {status}", answer
    for code in ("rate_limited", "gateway_unavailable", "upstream_overloaded", "outcome_unknown"):
        body = {"error": {"code": code, "provider_code": "supplier_busy", "message": "x"}}
        yield "gateway", code, refused(503, body)


def provider_for(adapter: str):
    if adapter == "gateway":
        return GatewayProvider(base_url="https://gateway.example/v1", api_key="fake")
    if adapter == "anthropic":
        return AnthropicProvider(api_key="fake", base_url="https://gateway.example")
    return build(adapter.split(",")[0], "," not in adapter)


async def observe(adapter: str, answer, retry_policy: RetryPolicy | None = None) -> dict:
    """The adapter's own last event (an unkeyed request) and the published ``model.error``
    events of a run (a keyed one), without ids and the per-session profile fingerprint."""
    provider = provider_for(adapter)
    calls = []

    def handler(request):
        calls.append(request)
        return answer()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider.transport._client._client = client
        request = ModelRequest(model="test-model", messages=[Message.text("user", "hello")])
        try:
            direct = dict([event async for event in provider.stream(request)][-1].payload)
        except Exception as exc:
            direct = {"raised": type(exc).__name__, "text": str(exc)}
        calls.clear()
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="test-model"))
        run = RunRequest(
            agent_name="assistant",
            messages=[Message.text("user", "hello")],
            retry_policy=retry_policy
            or RetryPolicy(max_attempts=2, initial_delay_s=0.0, max_delay_s=0.001, jitter_s=0.0),
        )
        errors = [
            {
                key: value
                for key, value in event.payload.items()
                if not key.endswith("_id") and key != "execution_profile_fingerprint"
            }
            async for event in app.run(run)
            if event.type is EventType.MODEL_ERROR
        ]
    return {"adapter": direct, "published": errors, "requests": len(calls)}


def observe_all() -> dict[str, dict]:
    return {
        f"{adapter}: {name}": asyncio.run(observe(adapter, answer))
        for adapter, name, answer in cases()
    }
