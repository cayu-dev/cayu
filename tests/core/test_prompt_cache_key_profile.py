"""A prompt cache key leaves a session's execution profile alone."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.providers import GatewayProvider, HttpxGatewayTransport
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.runtime import _execution_profile_continuation as continuation
from cayu.runtime.execution_profiles import ExecutionProfileDecisionKind
from cayu.storage.sqlite import SQLiteSessionStore

_BASE_URL = "https://gateway.example/v1"


def _completion_stream() -> httpx.Response:
    chunks = [
        {
            "id": "req_example",
            "object": "chat.completion.chunk",
            "model": "example/model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        for delta, finish in (({"content": "done"}, None), ({}, "stop"))
    ]
    body = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=httpx.ByteStream(body + b"data: [DONE]\n\n"),
    )


class _Gateway:
    """A GatewayProvider on its default transport type, answered locally."""

    def __init__(self, **kwargs: Any) -> None:
        self.bodies: list[dict[str, Any]] = []
        transport = HttpxGatewayTransport()

        def handle(request: httpx.Request) -> httpx.Response:
            self.bodies.append(json.loads(request.content))
            return _completion_stream()

        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self.provider = GatewayProvider(
            base_url=_BASE_URL, api_key="test-gateway-key", transport=transport, **kwargs
        )


def _app(store: SQLiteSessionStore, gateway: _Gateway, options: dict[str, Any]) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(gateway.provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="example/model", provider_options=options))
    return app


async def _collect(stream) -> list:
    return [event async for event in stream]


def _agent_key(key: str) -> dict[str, Any]:
    return {"cayu_gateway": {"prompt_cache_key": key, "temperature": 0}}


# Each case: the first app's provider setting and agent options, then the second's.
_OFF = {"prompt_cache_key": False}
_ON = {"prompt_cache_key": True}
_CASES = {
    "agent key": (_OFF, _agent_key("judge"), _OFF, _agent_key("judge")),
    "agent key changed": (_OFF, _agent_key("judge"), _OFF, _agent_key("analyst")),
    "provider setting": (_ON, {}, _ON, {}),
    "provider setting turned on": (_OFF, {}, _ON, {}),
    "provider setting turned off": (_ON, {}, _OFF, {}),
    "provider default": ({}, {}, {}, {}),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_second_app_resumes_a_session_whatever_its_cache_key(tmp_path, case: str) -> None:
    first_setting, first_options, second_setting, second_options = _CASES[case]

    async def exercise() -> None:
        store = SQLiteSessionStore(tmp_path / "cache-key.sqlite")
        first, second = _Gateway(**first_setting), _Gateway(**second_setting)
        try:
            await _collect(
                _app(store, first, first_options).run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="cache-key",
                        messages=[Message.text("user", "first")],
                    )
                )
            )
            # A new CayuApp is a new process identity, as after a worker restart or a deploy.
            events = await _collect(
                _app(store, second, second_options).resume(
                    ResumeRequest(session_id="cache-key", messages=[Message.text("user", "again")])
                )
            )
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert all(
                event.payload.get("decision") != ExecutionProfileDecisionKind.ADOPTED
                for event in events
                if event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
            )
            # The key still reaches the Gateway: only the profile leaves it out.
            for gateway, setting, options in (
                (first, first_setting, first_options),
                (second, second_setting, second_options),
            ):
                [body] = gateway.bodies
                agent_key = options.get("cayu_gateway", {}).get("prompt_cache_key")
                if agent_key is not None:
                    assert body["prompt_cache_key"] == agent_key
                elif setting.get("prompt_cache_key", True):
                    assert body["prompt_cache_key"]
                else:
                    assert "prompt_cache_key" not in body
        finally:
            await store.close()
            await first.provider.aclose()
            await second.provider.aclose()

    asyncio.run(exercise())


def test_a_cache_key_option_keeps_the_profile_portable() -> None:
    provider = ChatCompletionsProvider(api_key="test-key", base_url="https://models.example/v1")
    with_key = {"openai_chat": {"prompt_cache_key": "judge", "temperature": 0}}
    without_key = {"openai_chat": {"temperature": 0}}
    profiles = [
        continuation._execution_profile_provider_options(
            options, provider=provider, model="example/model", process_identity=process
        )
        for options, process in ((with_key, "process-a"), (without_key, "process-b"))
    ]
    assert profiles[0] == profiles[1]
    assert profiles[0][1] is False
    assert "judge" not in json.dumps(profiles[0][0])
    # Other options that are not portable still keep the profile to one process.
    metadata, opaque = continuation._execution_profile_provider_options(
        {"openai_chat": {"prompt_cache_key": "judge", "metadata": {"route": "a"}}},
        provider=provider,
        model="example/model",
        process_identity="process-a",
    )
    assert opaque is True
    assert "judge" not in json.dumps(metadata)
