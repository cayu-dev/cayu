from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.context.structured_output import StructuredOutputSpec
from cayu.providers import GatewayProvider, HttpxGatewayTransport
from cayu.providers.base import (
    ModelProviderError,
    ModelRequest,
    ModelStreamEventType,
    NativeStructuredOutputSchemaInvalid,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec


class EchoTool(Tool):
    spec = ToolSpec(
        name="echo",
        description="Return a deterministic answer.",
        effect=ToolEffect.NONE,
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    )

    async def run(self, ctx, args):
        return ToolResult(content="tool answer")


def test_gateway_native_preflight_leaves_pattern_lookaround_to_the_selected_model():
    provider = provider_for(lambda request: pytest.fail("preflight must not send a request"))
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string", "pattern": "^(?!x).*$"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    provider.preflight_native_structured_output_schema(schema)
    with pytest.raises(NativeStructuredOutputSchemaInvalid, match="missing: x"):
        provider.preflight_native_structured_output_schema({**schema, "required": []})


def chunk(delta=None, finish=None, **extra):
    return {
        "id": "req_example",
        "object": "chat.completion.chunk",
        "model": "example/model",
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
    } | extra


def wire(*chunks):
    return (
        b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
    )


def provider_for(handler):
    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GatewayProvider(
        base_url="https://gateway.example/v1", api_key="private-key-canary", transport=transport
    )


def response(body, *, status=200, content_type="application/json", **headers):
    return httpx.Response(
        status, headers={"content-type": content_type, **headers}, stream=httpx.ByteStream(body)
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cost,status", [(None, "pending"), ("0.000000000", "reported"), ("0.001234567", "reported")]
)
async def test_gateway_completion_observations_survive_sqlite_reopen(tmp_path, cost, status):
    calls = []
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "cost": cost,
        "cost_currency": "USD",
        "cost_status": status,
    }

    def handle(request):
        calls.append(request)
        return response(
            wire(chunk({"content": "Hello"}), chunk(finish="stop"), chunk(choices=[], usage=usage)),
            content_type="text/event-stream",
        )

    provider = provider_for(handle)
    path = tmp_path / "session.sqlite3"
    store = SQLiteSessionStore(path)
    app = CayuApp(session_store=store)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="example/model"))
    try:
        events = [
            e
            async for e in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="gateway-usage",
                    messages=[Message.text("user", "Hello")],
                )
            )
        ]
        assert events[-1].type is EventType.SESSION_COMPLETED
    finally:
        await store.close()
        await provider.aclose()
    reopened = SQLiteSessionStore(path)
    try:
        events = await reopened.load_events("gateway-usage")
        completed = next(e for e in events if e.type is EventType.MODEL_COMPLETED)
        assert completed.payload["id"] == "req_example"
        assert completed.payload["usage"] == usage
        from datetime import timedelta

        from cayu.sessions.usage import UsageRollupQuery

        rollup = await reopened.aggregate_usage(
            UsageRollupQuery(
                start_at=completed.timestamp - timedelta(seconds=1),
                end_at=completed.timestamp + timedelta(seconds=1),
            )
        )
        observed = rollup.reported_costs.records[0]
        assert observed.request_id == "req_example"
        assert observed.cost == cost and observed.status == status
    finally:
        await reopened.close()
    assert len(calls) == 1
    payload = json.loads(calls[0].content)
    assert payload["stream_options"] == {"include_usage": True}
    assert calls[0].headers["authorization"] == "Bearer private-key-canary"
    assert calls[0].url.path == "/v1/chat/completions"


@pytest.mark.anyio
async def test_tools_reasoning_and_native_schema_use_normal_chat_protocol():
    calls = []

    def handle(request):
        calls.append(json.loads(request.content))
        return response(
            wire(
                chunk(
                    {
                        "reasoning_content": "Think",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {"name": "echo", "arguments": '{"x":1}'},
                            }
                        ],
                    }
                ),
                chunk(finish="tool_calls"),
                chunk(choices=[], usage={"cost": None, "cost_status": "pending"}),
            ),
            content_type="text/event-stream",
        )

    provider = provider_for(handle)
    schema = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    request = ModelRequest(
        model="example/model",
        messages=[Message.text("user", "Go")],
        options={
            "structured_output": {"strategy": "native", "schema": schema},
            "cayu_gateway": {"max_completion_tokens": 128},
        },
    )
    try:
        provider.preflight_native_structured_output_schema(schema)
        events = [e async for e in provider.stream(request)]
        assert any(e.type is ModelStreamEventType.THINKING for e in events)
        assert any(e.type is ModelStreamEventType.TOOL_CALL for e in events)
        assert events[-1].type is ModelStreamEventType.COMPLETED
        assert calls[0]["response_format"]["json_schema"]["schema"] == schema
        assert calls[0]["max_completion_tokens"] == 128
        assert (
            provider.request_fingerprint_options(request)["cayu_gateway"]["response_format"]
            == calls[0]["response_format"]
        )
        assert "response_format" not in request.options["cayu_gateway"]
    finally:
        await provider.aclose()


def ok_stream():
    return response(
        wire(chunk({"content": "Hello"}), chunk(finish="stop")), content_type="text/event-stream"
    )


async def run_failing_then_ok(tmp_path, first, **policy):
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return first(request)
        return ok_stream()

    provider = provider_for(handle)
    store = SQLiteSessionStore(tmp_path / "failure.sqlite3")
    app = CayuApp(session_store=store)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="example/model"))
    try:
        events = [
            e
            async for e in app.run(
                RunRequest(
                    agent_name="assistant",
                    messages=[Message.text("user", "Hello")],
                    retry_policy=RetryPolicy(max_attempts=3, initial_delay_s=0.0, **policy),
                )
            )
        ]
    finally:
        await store.close()
        await provider.aclose()
    return calls, events


def connection_reset(request):
    raise httpx.ReadError("connection reset", request=request)


def read_timeout(request):
    raise httpx.ReadTimeout("no answer in time", request=request)


def gateway_error(code, status, *, retryable=None, should_retry=None):
    error = {"code": code, "message": "Gateway error.", "request_id": "req_example"}
    if retryable is not None:
        error["retryable"] = retryable
    headers = {} if should_retry is None else {"x-should-retry": should_retry}
    return lambda request: response(json.dumps({"error": error}).encode(), status=status, **headers)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first", "switch"),
    [
        (connection_reset, "retry_on_connection_error"),
        (read_timeout, "retry_on_timeout"),
    ],
)
async def test_a_switch_that_is_off_keeps_the_gateway_at_one_request(tmp_path, first, switch):
    calls, events = await run_failing_then_ok(tmp_path, first, **{switch: False})
    assert events[-1].type is EventType.SESSION_FAILED
    assert len(calls) == 1


ADMISSION_STALE = gateway_error("admission_stale", 409, retryable=True, should_retry="true")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "first",
    [
        lambda r: response(b'{"error":{"code":"gateway_unavailable"}}', status=503),
        lambda r: response(b'{"error":{"code":"rate_limited"}}', status=429),
        lambda r: response(b"bad gateway", status=502, content_type="text/plain"),
        connection_reset,
        read_timeout,
        ADMISSION_STALE,
        gateway_error("admission_stale", 409, should_retry="true"),
        gateway_error("capacity_exhausted", 503, retryable=True),
        gateway_error("capacity_exhausted", 503),
        gateway_error("upstream_overloaded", 503, retryable=True),
    ],
    ids=[
        "gateway_unavailable",
        "rate_limited",
        "proxy_502",
        "connection_reset",
        "read_timeout",
        "admission_stale",
        "should_retry_header_only",
        "retryable_body_only",
        "capacity_exhausted_no_verdict",
        "upstream_overloaded_with_verdict",
    ],
)
async def test_gateway_retries_a_safe_failure_as_a_replay_of_the_same_key(tmp_path, first):
    calls, events = await run_failing_then_ok(tmp_path, first)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert len(calls) == 2
    keys = [call.headers["idempotency-key"] for call in calls]
    assert keys[0] == keys[1] and keys[0].startswith("cayu-") and len(keys[0]) <= 128
    assert calls[0].content == calls[1].content


@pytest.mark.anyio
@pytest.mark.parametrize(
    "first",
    [
        gateway_error("gateway_unavailable", 503, should_retry="false"),
        gateway_error("admission_stale", 409, retryable=True, should_retry="false"),
        gateway_error("admission_stale", 409, retryable=False, should_retry="true"),
        lambda r: response(
            b"bad gateway", status=502, content_type="text/plain", **{"x-should-retry": "false"}
        ),
        # A Gateway that gives neither verdict keeps today's code rule: final.
        gateway_error("admission_stale", 409),
        gateway_error("upstream_overloaded", 503),
        gateway_error("upstream_overloaded", 503, retryable=False),
    ],
    ids=[
        "code_retryable",
        "header_no",
        "body_no",
        "proxy_502",
        "no_verdict",
        "upstream_overloaded_no_verdict",
        "upstream_overloaded_body_no",
    ],
)
async def test_gateway_verdict_against_retrying_is_final(tmp_path, first):
    calls, events = await run_failing_then_ok(tmp_path, first)
    assert len(calls) == 1
    assert not any(e.type is EventType.MODEL_RETRY for e in events)
    assert events[-1].type is EventType.SESSION_FAILED


@pytest.mark.anyio
async def test_retry_after_an_unanswered_request_takes_the_gateway_replay(tmp_path):
    # The Gateway may have run the first request: the same key replays its stored answer.
    calls, events = await run_failing_then_ok(tmp_path, read_timeout)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert calls[0].headers["idempotency-key"] == calls[1].headers["idempotency-key"]
    # The failed attempt produced no content, so the replay is the only answer.
    assert [e.type for e in events].count(EventType.MODEL_COMPLETED) == 1
    assert "".join(e.payload["delta"] for e in events if e.type is EventType.MODEL_TEXT_DELTA) == (
        "Hello"
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "code,status",
    [
        ("upstream_unavailable", 502),
        ("outcome_unknown", 409),
        ("response_unavailable", 409),
        ("idempotency_conflict", 409),
    ],
)
async def test_gateway_final_failure_does_not_retry_a_new_billable_request(tmp_path, code, status):
    body = json.dumps({"error": {"code": code, "retryable": False}}).encode()
    calls, events = await run_failing_then_ok(tmp_path, lambda r: response(body, status=status))
    assert len(calls) == 1
    assert not any(e.type is EventType.MODEL_RETRY for e in events)
    assert events[-1].type is EventType.SESSION_FAILED
    if code == "response_unavailable":
        error = next(e for e in events if e.type is EventType.MODEL_ERROR)
        assert "Idempotency-Key" in error.payload["error"]
        assert "get_generation" in error.payload["error"]


async def stream_once(handler, **request):
    provider = provider_for(handler)
    try:
        return [
            e
            async for e in provider.stream(
                ModelRequest(
                    model="example/model", messages=[Message.text("user", "Go")], **request
                )
            )
        ]
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_unkeyed_request_retries_only_gateway_codes_that_admitted_nothing():
    seen = []

    def reset(request):
        seen.append(request)
        raise httpx.ReadError("connection reset", request=request)

    events = await stream_once(reset)
    assert "idempotency-key" not in seen[0].headers
    assert events[-1].payload["retryable"] is False
    events = await stream_once(lambda r: response(b'{"error":{"code":"rate_limited"}}', status=429))
    assert events[-1].payload["retryable"] is True
    # Without a key the Gateway's yes is not enough, and its no is final.
    events = await stream_once(ADMISSION_STALE)
    assert events[-1].payload["retryable"] is False
    events = await stream_once(gateway_error("rate_limited", 429, should_retry="false"))
    assert events[-1].payload["retryable"] is False


@pytest.mark.anyio
@pytest.mark.parametrize(
    "where,code,status,retryable,should_retry,expected",
    [
        # Supplier overload may be an unpriced stream decline, so never retry unkeyed.
        ("http", "upstream_overloaded", 503, None, None, False),
        ("http", "upstream_overloaded", 503, True, None, False),
        ("http", "upstream_overloaded", 503, True, "true", False),
        ("http", "upstream_overloaded", 503, False, None, False),
        ("stream", "upstream_overloaded", 503, None, None, False),
        ("stream", "upstream_overloaded", 503, True, None, False),
        ("stream", "upstream_overloaded", 503, False, None, False),
        # Admission stale requires keyed replay under the same Idempotency-Key.
        ("http", "admission_stale", 409, True, "true", False),
        ("stream", "admission_stale", 409, True, None, False),
        # Codes proven to fail before dispatch stay retryable unkeyed unless refused.
        ("http", "rate_limited", 429, None, None, True),
        ("http", "rate_limited", 429, True, "true", True),
        ("http", "rate_limited", 429, False, None, False),
        ("http", "rate_limited", 429, None, "false", False),
        ("stream", "rate_limited", 429, None, None, True),
        ("stream", "rate_limited", 429, True, None, True),
        ("stream", "rate_limited", 429, False, None, False),
        ("http", "gateway_unavailable", 503, None, None, True),
        ("http", "gateway_unavailable", 503, True, "true", True),
        ("http", "gateway_unavailable", 503, False, None, False),
        ("http", "gateway_unavailable", 503, None, "false", False),
        ("stream", "gateway_unavailable", 503, None, None, True),
        ("stream", "gateway_unavailable", 503, True, None, True),
        ("stream", "gateway_unavailable", 503, False, None, False),
        ("http", "capacity_exhausted", 503, None, None, True),
        ("http", "capacity_exhausted", 503, True, "true", True),
        ("http", "capacity_exhausted", 503, False, None, False),
        ("http", "capacity_exhausted", 503, None, "false", False),
        ("stream", "capacity_exhausted", 503, None, None, True),
        ("stream", "capacity_exhausted", 503, True, None, True),
        ("stream", "capacity_exhausted", 503, False, None, False),
    ],
)
async def test_unkeyed_gateway_retryability_excludes_upstream_overloaded(
    where, code, status, retryable, should_retry, expected
):
    if where == "http":
        handler = gateway_error(code, status, retryable=retryable, should_retry=should_retry)
    else:
        error: dict[str, object] = {
            "code": code,
            "message": "Gateway error.",
            "request_id": "req_example",
        }
        if retryable is not None:
            error["retryable"] = retryable

        def handler(request):
            return response(wire({"error": error}), content_type="text/event-stream")

    events = await stream_once(handler)
    assert events[-1].type is ModelStreamEventType.ERROR
    assert events[-1].payload["retryable"] is expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error,retryable",
    [
        ({"code": "outcome_unknown", "type": "server_error", "message": "x"}, False),
        ({"code": "internal_error", "message": "x"}, False),
        ({"code": "upstream_unavailable", "retryable": False, "type": "server_error"}, False),
        ({"code": "upstream_overloaded", "retryable": True}, True),
        ({"code": "capacity_exhausted", "retryable": True}, True),
    ],
)
async def test_keyed_stream_error_event_follows_the_gateway_not_generic_tables(error, retryable):
    # An error event before any content: the Gateway's retryable or code decides, never
    # what a generic Chat Completions type or code would imply.
    def handle(request):
        return response(wire({"error": error}), content_type="text/event-stream")

    events = await stream_once(handle, step_key="step-a")
    assert events[-1].type is ModelStreamEventType.ERROR
    assert events[-1].payload["retryable"] is retryable


@pytest.mark.anyio
async def test_gateway_error_after_the_finish_fails_the_stream_without_a_completion():
    def handle(request):
        return response(
            wire(
                chunk({"content": "Hello"}),
                chunk(finish="stop"),
                {"error": {"code": "outcome_unknown", "message": "x", "retryable": False}},
            ),
            content_type="text/event-stream",
        )

    events = await stream_once(handle, step_key="step-a")
    assert not any(e.type is ModelStreamEventType.COMPLETED for e in events)
    assert events[-1].type is ModelStreamEventType.ERROR
    assert events[-1].payload["error_type"] == "ChatCompletionsProtocolError"
    assert events[-1].payload["retryable"] is False


@pytest.mark.anyio
async def test_keyed_error_after_content_is_never_retryable():
    def handle(request):
        return response(
            wire(chunk({"content": "Partial"}), {"error": {"message": "stream broke"}}),
            content_type="text/event-stream",
        )

    events = await stream_once(handle, step_key="step-a")
    assert events[-1].type is ModelStreamEventType.ERROR
    assert events[-1].payload["retryable"] is False


@pytest.mark.anyio
async def test_idempotency_key_follows_step_and_body_and_leaves_fingerprint_alone():
    seen = []

    def handle(request):
        seen.append(request.headers["idempotency-key"])
        return ok_stream()

    await stream_once(handle, step_key="step-a")
    await stream_once(handle, step_key="step-a")
    await stream_once(handle, step_key="step-b")
    provider = provider_for(handle)
    try:
        await anext(
            provider.stream(
                ModelRequest(
                    model="example/model",
                    messages=[Message.text("user", "Other")],
                    step_key="step-a",
                )
            )
        )
    finally:
        await provider.aclose()
    assert seen[0] == seen[1]
    assert len(set(seen)) == 3
    base = ModelRequest(model="example/model", messages=[Message.text("user", "Go")])
    keyed = base.model_copy(update={"step_key": "step-a"})
    assert provider.request_fingerprint_options(base) == provider.request_fingerprint_options(keyed)
    assert base.model_dump(mode="json") == keyed.model_dump(mode="json")


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["tool", "native"])
async def test_gateway_public_runtime_tool_and_native_output(mode):
    calls = []

    def handle(request):
        packet = json.loads(request.content)
        calls.append(packet)
        if mode == "tool" and len(calls) == 1:
            events = [
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_echo",
                                "type": "function",
                                "function": {"name": "echo", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                chunk(finish="tool_calls"),
            ]
        else:
            events = [chunk({"content": '{"answer":"OK"}'}), chunk(finish="stop")]
        return response(wire(*events), content_type="text/event-stream")

    provider = provider_for(handle)
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="example/model"),
        tools=[EchoTool()] if mode == "tool" else [],
    )
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    try:
        events = [
            e
            async for e in app.run(
                RunRequest(
                    agent_name="assistant",
                    messages=[Message.text("user", "Answer")],
                    structured_output=StructuredOutputSpec(strategy="native", json_schema=schema)
                    if mode == "native"
                    else None,
                )
            )
        ]
        assert events[-1].type is EventType.SESSION_COMPLETED
        if mode == "tool":
            assert len(calls) == 2
            assert any(e.type is EventType.TOOL_CALL_COMPLETED for e in events)
            assert any(
                m["role"] == "tool" and "tool answer" in m["content"] for m in calls[1]["messages"]
            )
        else:
            assert len(calls) == 1
            assert calls[0]["response_format"]["json_schema"]["schema"] == schema
            assert any(e.type is EventType.STRUCTURED_OUTPUT_VALIDATED for e in events)
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_lookup_is_authenticated_get_and_unknown_cost_remains_unknown():
    calls = []

    def handle(request):
        calls.append(request)
        data = {
            "id": "req_example",
            "status": "unknown",
            "usage": {"cost": None, "cost_status": "pending"},
        }
        if request.url.path.endswith("models"):
            data = [{"id": "example/model"}]
        return response(json.dumps({"data": data}).encode())

    provider = provider_for(handle)
    try:
        assert (await provider.get_generation("req_example"))["usage"]["cost"] is None
        assert await provider.get_models() == [{"id": "example/model"}]
    finally:
        await provider.aclose()
    assert all(
        c.method == "GET" and c.headers["authorization"] == "Bearer private-key-canary"
        for c in calls
    )
    assert calls[0].url.params["id"] == "req_example"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "kind", ["redirect", "oversized", "invalid", "wrong_id", "encoded", "exception"]
)
async def test_lookup_bounds_and_diagnostics(kind):
    calls = []

    def handle(request):
        calls.append(request)
        if kind == "exception":
            raise RuntimeError("private-key-canary")
        if kind == "redirect":
            return response(b"private-key-canary", status=302, location="https://foreign.example")
        if kind == "oversized":
            return response(b" " * 1_048_577)
        if kind == "encoded":
            return response(b"private-key-canary", **{"content-encoding": "gzip"})
        return response(b"{}" if kind == "invalid" else b'{"data":{"id":"other"}}')

    provider = provider_for(handle)
    try:
        with pytest.raises(ModelProviderError) as failure:
            await provider.get_generation("req_example")
        assert "private-key-canary" not in str(failure.value)
        assert len(calls) == 1
    finally:
        await provider.aclose()


def test_gateway_requires_https_and_explicit_endpoint():
    with pytest.raises(ValueError):
        GatewayProvider(api_key="test", base_url="http://gateway.example/v1")
    with pytest.raises(ValueError):
        GatewayProvider(api_key="test", base_url="https://gateway.example/v1?key=bad")


@pytest.mark.anyio
async def test_stream_error_preserves_uncertainty_without_completion_or_retry():
    def handle(request):
        return response(
            wire(
                chunk({"content": "Partial"}),
                {
                    "error": {
                        "code": "outcome_unknown",
                        "message": "Request outcome is unknown.",
                        "request_id": "req_example",
                        "retryable": False,
                    },
                },
            ),
            content_type="text/event-stream",
        )

    provider = provider_for(handle)
    try:
        events = [
            e
            async for e in provider.stream(
                ModelRequest(
                    model="example/model",
                    messages=[Message.text("user", "Go")],
                )
            )
        ]
        assert events[-1].type is ModelStreamEventType.ERROR
        # Reuse the normal provider privacy boundary, which omits untrusted
        # error request IDs. The service still owns the uncertain request.
        assert events[-1].payload["request_id"] == "req_example"
        assert events[-1].payload["retryable"] is False
        assert not any(e.type is ModelStreamEventType.COMPLETED for e in events)
    finally:
        await provider.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("caller_cancels", [False, True])
async def test_lookup_deadline_and_cancellation_close_response(caller_cancels):
    entered = asyncio.Event()
    closed = asyncio.Event()

    class SlowBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield b"{}"

        async def aclose(self):
            closed.set()

    provider = provider_for(lambda _: httpx.Response(200, stream=SlowBody()))
    provider.timeout_s = 1.0 if caller_cancels else 0.01
    task = asyncio.create_task(provider.get_generation("req_example"))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        if caller_cancels:
            task.cancel("private-key-canary")
            with pytest.raises(asyncio.CancelledError) as failure:
                await task
            assert "private-key-canary" not in str(failure.value)
            assert task.cancelled()
            assert task.cancelling() == 1
        else:
            with pytest.raises(ModelProviderError):
                await task
            assert not task.cancelled()
        assert closed.is_set()
    finally:
        await provider.aclose()


_TOOL = {
    "name": "lookup",
    "description": "Look a thing up.",
    "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
}


async def _gateway_bodies(requests, **kwargs):
    from cayu.providers.gateway import _execution_profile_material

    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        return ok_stream()

    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    provider = GatewayProvider(
        base_url="https://gateway.example/v1",
        api_key="private-key-canary",
        transport=transport,
        **kwargs,
    )
    try:
        for request in requests:
            async for _ in provider.stream(request):
                pass
        material = _execution_profile_material(provider)
    finally:
        await provider.aclose()
    assert "prompt_cache_key" not in material["chat_completions"]
    return [body.get("prompt_cache_key") for body in bodies]


def _request(system, question, *, lineage, tools=(_TOOL,), model="example/model", **kwargs):
    return ModelRequest(
        model=model,
        messages=[Message.text("system", system), Message.text("user", question)],
        tools=list(tools),
        cache_affinity_key=lineage,
        **kwargs,
    )


@pytest.mark.anyio
async def test_gateway_sends_one_prompt_cache_key_per_stable_prefix():
    keys = await _gateway_bodies(
        [
            # Two one-call sessions of one agent: other lineages, other questions.
            _request("Judge the answer.", "first answer", lineage="cayu-lineage-a"),
            _request("Judge the answer.", "second answer", lineage="cayu-lineage-b"),
            # What starts the prefix differs, so no cached prefix could be shared.
            _request("Summarize the answer.", "first answer", lineage="cayu-lineage-a"),
            _request("Judge the answer.", "first answer", lineage="cayu-lineage-a", tools=()),
            _request(
                "Judge the answer.", "first answer", lineage="cayu-lineage-a", model="other/model"
            ),
        ]
    )
    assert all(key is not None and key.startswith("cayu-") for key in keys)
    assert keys[0] == keys[1]
    assert len(set(keys)) == 4
    # The key is a digest: neither the lineage nor the prompt reaches the wire through it.
    assert "lineage" not in keys[0] and "Judge" not in keys[0]


@pytest.mark.anyio
async def test_gateway_turns_of_one_session_share_the_prefix_key():
    first = _request("Judge the answer.", "first answer", lineage="cayu-lineage-a")
    later = ModelRequest(
        model="example/model",
        messages=[
            *first.messages,
            Message.text("assistant", "A verdict."),
            Message.text("user", "And this one?"),
        ],
        tools=[_TOOL],
        cache_affinity_key="cayu-lineage-a",
    )
    keys = await _gateway_bodies([first, later])
    assert keys[0] is not None and keys[0] == keys[1]


@pytest.mark.anyio
async def test_gateway_prompt_cache_key_option_wins_and_the_setting_turns_it_off():
    explicit = _request(
        "Judge the answer.",
        "first answer",
        lineage="cayu-lineage-a",
        options={"cayu_gateway": {"prompt_cache_key": "judge"}},
    )
    plain = _request("Judge the answer.", "first answer", lineage="cayu-lineage-a")
    assert await _gateway_bodies([explicit]) == ["judge"]
    assert await _gateway_bodies([plain], prompt_cache_key=False) == [None]


@pytest.mark.anyio
async def test_gateway_continuation_state_survives_a_new_gateway_url(tmp_path):
    details = [{"type": "reasoning.encrypted", "data": "opaque-state", "format": "example-v1"}]
    sent = []
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    def gateway(base_url, handle):
        transport = HttpxGatewayTransport()
        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        return GatewayProvider(base_url=base_url, api_key="k", transport=transport)

    def first(request):
        return response(
            wire(
                chunk({"reasoning_details": details, "content": "first"}),
                chunk(finish="stop"),
                chunk(choices=[], usage=usage),
            ),
            content_type="text/event-stream",
        )

    def second(request):
        sent.append(json.loads(request.content))
        return response(
            wire(
                chunk({"content": "second"}), chunk(finish="stop"), chunk(choices=[], usage=usage)
            ),
            content_type="text/event-stream",
        )

    store = SQLiteSessionStore(tmp_path / "session.sqlite3")
    try:
        for base_url, handle, request in (
            ("https://gateway-a.example/v1", first, RunRequest),
            ("https://gateway-b.example/v1", second, ResumeRequest),
        ):
            provider = gateway(base_url, handle)
            app = CayuApp(session_store=store)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="example/model"))
            arguments = {"session_id": "moved", "messages": [Message.text("user", "go")]}
            if request is RunRequest:
                arguments["agent_name"] = "assistant"
            events = (
                [e async for e in app.run(request(**arguments))]
                if request is RunRequest
                else [e async for e in app.resume(request(**arguments))]
            )
            await provider.aclose()
            assert events[-1].type is EventType.SESSION_COMPLETED
    finally:
        await store.close()

    # The Gateway's URL is operational, so the state recorded through the old one still replays.
    assistant = next(m for m in sent[0]["messages"] if m["role"] == "assistant")
    assert assistant["reasoning_details"] == details


@pytest.mark.anyio
async def test_gateway_prompt_cache_key_leaves_the_observed_request_unchanged():
    # The runtime's peer-serialization observer requires the very request it handed over,
    # serialized as it was; the cache key must be chosen without rewriting it.
    request = _request("Judge the answer.", "first answer", lineage="cayu-lineage-a")
    expected = request.model_dump_json()
    seen = []

    async def observe(actual):
        seen.append((actual is request, actual.model_dump_json() == expected))

    request._peer_serialization_observer = observe
    keys = await _gateway_bodies([request])
    assert seen == [(True, True)]
    assert keys[0] is not None and keys[0] != "cayu-lineage-a"


async def _gateway_payloads(requests, **kwargs):
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        return ok_stream()

    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    provider = GatewayProvider(
        base_url="https://gateway.example/v1",
        api_key="private-key-canary",
        transport=transport,
        **kwargs,
    )
    try:
        for request in requests:
            async for _ in provider.stream(request):
                pass
    finally:
        await provider.aclose()
    return bodies


@pytest.mark.anyio
async def test_gateway_asks_for_no_prompt_cache_when_the_setting_is_off():
    plain = _request("Judge the answer.", "first answer", lineage="cayu-lineage-a")
    slotted = _request(
        "Judge the answer.", "first answer", lineage="cayu-lineage-a", model_slot="primary"
    )
    keyed = _request(
        "Judge the answer.",
        "first answer",
        lineage="cayu-lineage-a",
        options={"cayu_gateway": {"prompt_cache_key": "judge"}},
    )
    chosen = _request(
        "Judge the answer.",
        "first answer",
        lineage="cayu-lineage-a",
        options={"cayu_gateway": {"cayu": {"schema_version": 1, "prompt_cache": True}}},
    )
    off, with_slot, with_key, with_choice = await _gateway_payloads(
        [plain, slotted, keyed, chosen], prompt_cache_key=False
    )
    assert off["cayu"] == {"schema_version": 1, "prompt_cache": False}
    assert "prompt_cache_key" not in off
    # The model slot and the cache choice share the one extension.
    assert with_slot["cayu"] == {
        "schema_version": 1,
        "model_slot": "primary",
        "prompt_cache": False,
    }
    # A caller that names a key or makes the choice itself is left alone.
    assert with_key["prompt_cache_key"] == "judge" and "cayu" not in with_key
    assert with_choice["cayu"] == {"schema_version": 1, "prompt_cache": True}
    # On by default, the Gateway gets the key and no extension.
    [default] = await _gateway_payloads([plain])
    assert default["prompt_cache_key"].startswith("cayu-") and "cayu" not in default
