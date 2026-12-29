"""``GatewayProvider(api="responses")``: the same Gateway rules on the Responses API.

Most tests run over both APIs, so a rule that holds on Chat Completions and not on
Responses fails here.
"""

from __future__ import annotations

import asyncio
import gzip
import inspect
import json
import re
from decimal import Decimal
from itertools import product
from types import SimpleNamespace

import httpx
import pytest
from tests.core.test_gateway_provider import EchoTool, chunk, connection_reset, read_timeout, wire
from tests.core.test_gateway_provider_identity import (
    _use_extractors_without_gateway,
    _use_runtime_build,
)
from tests.core.test_model_failover_recovery import _RecoveryProvider

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy
from cayu.context import CompactionRequest, ModelCompactor
from cayu.context.structured_output import StructuredOutputSpec
from cayu.providers import GatewayProvider, HttpxGatewayTransport, OpenAIProvider
from cayu.providers import openai as openai_module
from cayu.providers._gateway_pricing import catalog_model_limits, catalog_price_book
from cayu.providers.base import (
    HostedToolCapabilityError,
    ModelRequest,
    ModelStreamEventType,
    ProviderOperationMode,
)
from cayu.providers.deadlines import ProviderStreamDeadlines
from cayu.providers.openai import OpenAIWebSearch
from cayu.providers.openai_websocket import WebSocketOpenAITransport
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions import InMemorySessionStore, ModelFailoverPolicy, ModelTarget
from cayu.storage.sqlite import SQLiteSessionStore

APIS = ["chat_completions", "responses"]
KEY = "test-key-000"
BASE_URL = "https://gateway.example/v1"
MODEL = "example/model"
both_apis = pytest.mark.parametrize("api", APIS)


class StableEchoTool(EchoTool):
    spec = EchoTool.spec.model_copy(
        update={
            "execution_profile_identity": ExecutionProfileBehaviorIdentity(
                name="test:echo", behavior_version="1", implementation_version="1"
            )
        }
    )


# --- A Gateway answered locally ---------------------------------------------------------


class Body(httpx.AsyncByteStream):
    """An event stream that can break, or wait to be closed, after its last event."""

    def __init__(self, body: bytes, *, then: str = "end") -> None:
        self.body, self.then, self.closed = body, then, False

    async def __aiter__(self):
        yield self.body
        if self.then == "break":
            raise httpx.ReadError("connection reset")
        if self.then == "wait":
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def sse(*events, then="end", before=b""):
    body = before + b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Body(body, then=then)
    )


def created():
    response = {"id": "req_1", "model": MODEL, "status": "in_progress", "output": []}
    return {"type": "response.created", "response": response}


def completed(*output):
    usage = {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}
    body = {"id": "req_1", "model": MODEL, "status": "completed", "usage": usage}
    return {"type": "response.completed", "response": body | {"output": list(output)}}


def text_item(text):
    content = [{"type": "output_text", "text": text, "annotations": []}]
    return {"type": "message", "role": "assistant", "content": content}


def answer(api, text="Hello", *, then="end", finish=True):
    if api == "responses":
        delta = {"type": "response.output_text.delta", "delta": text}
        return sse(delta, *([completed(text_item(text))] if finish else []), then=then)
    chunks = [chunk({"content": text}), *([chunk(finish="stop")] if finish else [])]
    if not finish:
        return sse(*chunks, then=then)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Body(wire(*chunks))
    )


def failure(api, where, code, *, retryable=None, **fields):
    error = {"code": code, "message": "Gateway error.", **fields}
    if retryable is not None:
        error["retryable"] = retryable
    if where == "http":
        headers = {} if retryable is None else {"x-should-retry": str(retryable).lower()}
        return httpx.Response(409, json={"error": error}, headers=headers)
    if api == "chat_completions":
        return sse({"error": error})
    if where == "failed":
        return sse(created(), {"type": "response.failed", "response": {"error": error}})
    return sse(created(), {"type": "error", "param": None, **error})


class Gateway:
    """Answers the n-th POST with ``answers[n]`` and any later one with the last."""

    def __init__(self, api, *answers, rows=(), **options) -> None:
        self.api, self.answers, self.rows = api, answers or (answer,), list(rows)
        self.posts: list[httpx.Request] = []
        self.answered: list[Body] = []
        transport = HttpxGatewayTransport()
        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        self.provider = GatewayProvider(
            base_url=BASE_URL, api_key=KEY, transport=transport, api=api, **options
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            body = json.dumps({"object": "list", "data": self.rows}).encode()
            return httpx.Response(200, stream=httpx.ByteStream(body))
        self.posts.append(request)
        reply = self.answers[min(len(self.posts), len(self.answers)) - 1]
        response = reply(request) if reply in (connection_reset, read_timeout) else reply(self.api)
        self.answered.append(response.stream)
        return response

    @property
    def keys(self):
        return [post.headers.get("idempotency-key") for post in self.posts]

    @property
    def bodies(self):
        return [json.loads(post.content) for post in self.posts]

    async def stream(self, **request):
        fields = {"model": MODEL, "messages": [Message.text("user", "Go")]} | request
        return [event async for event in self.provider.stream(ModelRequest(**fields))]


def app_for(gateway, *, store=None, options=None, tools=(), **app_options):
    app = CayuApp(
        session_store=store or InMemorySessionStore(), enable_logging=False, **app_options
    )
    app.register_provider(gateway.provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model=MODEL, provider_options=options or {}),
        tools=list(tools),
    )
    return app


async def run(app, session_id="session", **request):
    request.setdefault("retry_policy", RetryPolicy(max_attempts=3, initial_delay_s=0))
    messages = [Message.text("user", "Hello")]
    stream = app.run(
        RunRequest(agent_name="assistant", session_id=session_id, messages=messages, **request)
    )
    return [event async for event in stream]


async def resume(app, session_id="session"):
    messages = [Message.text("user", "Again")]
    stream = app.resume(ResumeRequest(session_id=session_id, messages=messages))
    return [event async for event in stream]


# --- What may be sent again -------------------------------------------------------------


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("where", ["http", "stream", "failed"])
@pytest.mark.parametrize(
    "code,retryable,posts",
    [
        # The Gateway's verdict is obeyed, whatever the code.
        ("admission_stale", True, 2),
        ("made_up_code", True, 2),
        ("upstream_overloaded", True, 2),
        ("upstream_overloaded", False, 1),
        ("made_up_code", False, 1),
        # Without one the code decides: only a code that says nothing ran is sent again.
        ("rate_limited", None, 2),
        ("gateway_unavailable", None, 2),
        ("capacity_exhausted", None, 2),
        ("upstream_overloaded", None, 1),
        ("admission_stale", None, 1),
        ("outcome_unknown", None, 1),
        ("response_unavailable", None, 1),
        ("upstream_unavailable", None, 1),
        ("made_up_code", None, 1),
        # Codes the generic OpenAI tables would send again.
        ("server_error", None, 1),
        ("internal_error", None, 1),
        ("rate_limit_exceeded", None, 1),
    ],
)
async def test_a_failure_is_sent_again_as_often_and_with_the_same_key(
    api, where, code, retryable, posts
):
    gateway = Gateway(api, lambda api: failure(api, where, code, retryable=retryable), answer)
    events = await run(app_for(gateway))
    assert len(gateway.posts) == posts
    assert len(set(gateway.keys)) == 1 and gateway.keys[0].startswith("cayu-")
    assert len({post.content for post in gateway.posts}) == 1
    end = EventType.SESSION_COMPLETED if posts == 2 else EventType.SESSION_FAILED
    assert events[-1].type is end


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("where", ["http", "stream", "failed"])
@pytest.mark.parametrize(
    "code,status,retryable,expected",
    [
        ("upstream_overloaded", 503, None, False),
        ("upstream_overloaded", 503, True, False),
        ("upstream_overloaded", 503, False, False),
        ("admission_stale", 409, True, False),
        ("rate_limited", 429, None, True),
        ("rate_limited", 429, True, True),
        ("rate_limited", 429, False, False),
        ("gateway_unavailable", 503, None, True),
        ("gateway_unavailable", 503, True, True),
        ("gateway_unavailable", 503, False, False),
        ("capacity_exhausted", 503, None, True),
        ("capacity_exhausted", 503, True, True),
        ("capacity_exhausted", 503, False, False),
    ],
)
async def test_unkeyed_stream_never_retries_upstream_overloaded_on_either_api(
    api, where, code, status, retryable, expected
):
    def reply(api_name):
        if where == "http":
            error = {"code": code, "message": "Gateway error."}
            if retryable is not None:
                error["retryable"] = retryable
            headers = {} if retryable is None else {"x-should-retry": str(retryable).lower()}
            return httpx.Response(status, json={"error": error}, headers=headers)
        return failure(api_name, where, code, retryable=retryable)

    gateway = Gateway(api, reply)
    events = await gateway.stream()
    assert gateway.keys == [None]
    assert events[-1].type is ModelStreamEventType.ERROR
    assert events[-1].payload["retryable"] is expected


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize(
    "lost,posts",
    [
        # No answer came back: replayed with the same key.
        (read_timeout, 2),
        (connection_reset, 2),
        # An answer began, so the request ran.
        (lambda api: sse(*([created()] if api == "responses" else []), then="break"), 1),
        (lambda api: answer(api, "Partial", finish=False, then="break"), 1),
        (lambda api: answer(api, "Partial", finish=False), 1),
    ],
    ids=["timeout", "reset", "before_content", "after_content", "ended_without_finish"],
)
async def test_a_lost_answer_is_replayed_only_when_none_began(api, lost, posts):
    gateway = Gateway(api, lost, answer)
    events = await run(app_for(gateway))
    assert len(gateway.posts) == posts and len(set(gateway.keys)) == 1
    end = EventType.SESSION_COMPLETED if posts == 2 else EventType.SESSION_FAILED
    assert events[-1].type is end


# Every event type the Responses parser names, read from its source so a new one is tested too,
# and one it doesn't know. The error and the finishing events are not the start of an answer.
RESPONSE_TYPES = sorted(
    set(
        re.findall(
            r'"(response\.[a-z_.]+)"', inspect.getsource(openai_module._openai_stream_events_impl)
        )
    )
    - {"response.completed", "response.incomplete", "response.failed"}
    | {"response.queued", "response.in_progress", "response.not_known_yet"}
)
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "echo", "arguments": ""}
REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "sealed"}
# What some types carry; the others are sent bare. The parser yields nothing for most.
RESPONSE_FIELDS = {
    "response.created": created(),
    "response.output_text.delta": {"delta": "Hi"},
    "response.refusal.delta": {"delta": "No"},
    "response.reasoning_text.delta": {"delta": "Hm"},
    "response.reasoning_summary_text.delta": {"delta": "Hm"},
    "response.output_item.added": {"output_index": 0, "item": CALL},
    "response.output_item.done": {"output_index": 0, "item": REASONING},
    "response.function_call_arguments.delta": {"item_id": "fc_1", "delta": "{"},
}
CHAT_CHUNKS = {
    "role": chunk({"role": "assistant"}),
    "role_and_empty_content": chunk({"role": "assistant", "content": ""}),
    "content": chunk({"content": "Hi"}),
    "tool_call": chunk(
        {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "echo", "arguments": "{"}}]}
    ),
    "reasoning": chunk({"reasoning_content": "Hm"}),
    "reasoning_details": chunk(
        {"reasoning_details": [{"type": "reasoning.encrypted", "data": "sealed", "index": 0}]}
    ),
    "no_choices": {"id": "req_1", "model": MODEL, "choices": []},
    "error_is_null": chunk({"role": "assistant"}) | {"error": None},
}
FIRST_EVENTS = [
    *(
        pytest.param("responses", {"type": kind} | RESPONSE_FIELDS.get(kind, {}), id=kind)
        for kind in RESPONSE_TYPES
    ),
    *(pytest.param("chat_completions", event, id=name) for name, event in CHAT_CHUNKS.items()),
]
# These only open a response: they carry no output, so an error with a Gateway code that
# follows still says whether the request may be sent again.
OPENS = {"response.created", "response.queued", "response.in_progress"}
OPENING_CHUNKS = ("role", "role_and_empty_content", "no_choices", "error_is_null")


def in_stream_error(api, code="admission_stale", **fields):
    error = {"message": "Gateway error.", "retryable": True, **fields}
    if code is not None:
        error["code"] = code
    return {"error": error} if api == "chat_completions" else {"type": "error", **error}


@pytest.mark.anyio
@pytest.mark.parametrize("then", ["end", "break", "error", "error_without_code"])
@pytest.mark.parametrize("api,first", FIRST_EVENTS)
async def test_any_first_event_starts_the_answer(api, first, then):
    def lost(api):
        if then == "error":
            return sse(first, in_stream_error(api))
        if then == "error_without_code":
            return sse(first, in_stream_error(api, None, type="server_error"))
        return sse(first, then=then)

    gateway = Gateway(api, lost, answer)
    events = await run(app_for(gateway, tools=[EchoTool()]))
    opens = first.get("type") in OPENS or any(first == CHAT_CHUNKS[c] for c in OPENING_CHUNKS)
    posts = 2 if then == "error" and opens else 1
    assert len(gateway.posts) == posts
    end = EventType.SESSION_COMPLETED if posts == 2 else EventType.SESSION_FAILED
    assert events[-1].type is end


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("then,posts", [("error", 2), ("end", 1), ("break", 1)])
async def test_a_keep_alive_line_does_not_start_the_answer(api, then, posts):
    def lost(api):
        events = [in_stream_error(api)] if then == "error" else []
        return sse(*events, before=b": keep-alive\n\n", then="end" if events else then)

    gateway = Gateway(api, lost, answer)
    await run(app_for(gateway))
    # The Gateway's error decides. A stream that was accepted and then ended or dropped with
    # no event at all is final, as on every provider's HTTP stream.
    assert len(gateway.posts) == posts and len(set(gateway.keys)) == 1


class PlainTransport:
    """A transport that only yields decoded events and knows nothing of the Gateway's rules."""

    def __init__(self, *events, then=()):
        self.events, self.then, self.posts = events, then, 0

    async def read_json(self, **request):
        return {}

    async def stream_chat_completions(self, **request):
        self.posts += 1
        for event in self.then if self.then and self.posts > 1 else self.events:
            yield event

    stream_response_events = stream_chat_completions


async def last_event(api, *events, step_key="a"):
    provider = GatewayProvider(
        api=api, base_url=BASE_URL, api_key=KEY, transport=PlainTransport(*events)
    )
    request = ModelRequest(model=MODEL, messages=[Message.text("user", "Go")], step_key=step_key)
    return [event async for event in provider.stream(request)][-1].payload


@pytest.mark.anyio
@both_apis
async def test_a_custom_transport_gets_the_same_stream_rules(api):
    def coded(code, **fields):
        event = in_stream_error(api, code, **fields)
        (event if api == "responses" else event["error"]).pop("retryable")
        return event

    assert (await last_event(api, in_stream_error(api)))["retryable"] is True
    assert (await last_event(api, coded("server_error")))["retryable"] is False
    assert (await last_event(api, coded("rate_limited"), step_key=None))["retryable"] is True
    refused = await last_event(api, coded("upstream_unavailable", upstream_code="cyber_policy"))
    assert refused["provider_refusal_code"] == "cyber_policy" and refused["retryable"] is False
    quiet = (
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "{"}
        if api == "responses"
        else CHAT_CHUNKS["tool_call"]
    )
    assert (await last_event(api, quiet))["retryable"] is False


# What the raw error may name, with what the Gateway's own code says when it gives no verdict.
OWN_CODES = {None: None, "rate_limited": True, "outcome_unknown": False}


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("custom", [False, True], ids=["built_in", "custom"])
@pytest.mark.parametrize("after", ["nothing", "opening", "output"])
async def test_only_the_gateways_own_code_can_have_a_stream_sent_again(api, custom, after):
    if api == "responses":
        output = {"type": "response.function_call_arguments.delta", "item_id": "f", "delta": "{"}
        before = {"nothing": [], "opening": [created()], "output": [created(), output]}[after]
        done = [completed(text_item("Hello"))]
    else:
        opening = CHAT_CHUNKS["role"]
        output = CHAT_CHUNKS["tool_call"]
        before = {"nothing": [], "opening": [opening], "output": [opening, output]}[after]
        done = [chunk({"content": "Hello"}), chunk(finish="stop")]
    for own, supplier, verdict in product(OWN_CODES, (None, "upstream_code"), (True, False, None)):
        error = {"message": "Gateway error."}
        if own is not None:
            error["code"] = own
        if supplier is not None:
            error[supplier] = "rate_limited"
        if verdict is not None:
            error["retryable"] = verdict
        failed = {"error": error} if api == "chat_completions" else {"type": "error", **error}
        if custom:
            transport = PlainTransport(*before, failed, then=done)
            gateway = SimpleNamespace(
                provider=GatewayProvider(
                    api=api, base_url=BASE_URL, api_key=KEY, transport=transport
                )
            )
        else:
            gateway = Gateway(api, lambda api, events=(*before, failed): sse(*events), answer)
        await run(app_for(gateway, tools=[EchoTool()]))
        posts = transport.posts if custom else len(gateway.posts)
        if after == "output" or (own is None and (after == "opening" or supplier is not None)):
            again = False
        elif own is not None:
            again = OWN_CODES[own] if verdict is None else verdict
        else:
            # Nothing answered and no code at all: as for any provider, under the same key.
            again = verdict is not False
        assert posts == (2 if again else 1), (own, supplier, verdict)


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("step_key", ["a", None], ids=["keyed", "unkeyed"])
@pytest.mark.parametrize("where", ["http", "stream"])
async def test_a_suppliers_code_is_not_reported_and_never_decides_a_retry(api, where, step_key):
    """``rate_limited`` allows a retry as the Gateway's code, not as the supplier's."""
    request = ModelRequest(model=MODEL, messages=[Message.text("user", "Go")], step_key=step_key)
    for own, supplier, again in (
        ("outcome_unknown", "rate_limited", False),
        (None, "rate_limited", False),
        ("rate_limited", "supplier_busy", True),
        ("rate_limited", None, True),
    ):
        error = {"message": "Gateway error."}
        error |= {} if own is None else {"code": own}
        error |= {} if supplier is None else {"upstream_code": supplier}
        in_stream = {"error": error} if api == "chat_completions" else {"type": "error", **error}
        response = httpx.Response(503, json={"error": error}) if where == "http" else None
        gateway = Gateway(api, lambda api, r=response, e=in_stream: r or sse(e))
        events = [event async for event in gateway.provider.stream(request)]
        payload = events[-1].payload
        assert payload["retryable"] is again, (own, supplier)
        assert payload.get("provider_error_code") == own


@pytest.mark.anyio
@both_apis
async def test_streams_running_at_once_do_not_share_whether_an_answer_began(api):
    gateway = Gateway(
        api,
        lambda api: answer(api, "Partial", finish=False),
        lambda api: sse(in_stream_error(api)),
    )
    request = ModelRequest(model=MODEL, messages=[Message.text("user", "Go")], step_key="a")
    first = gateway.provider.stream(request)
    assert (await anext(first)).type is ModelStreamEventType.TEXT_DELTA
    second = [event async for event in gateway.provider.stream(request)]
    assert second[-1].payload["retryable"] is True
    assert [event async for event in first][-1].payload["retryable"] is False


@pytest.mark.anyio
@both_apis
async def test_cancelling_while_reading_closes_the_answer_and_a_resume_is_a_new_step(api):
    gateway = Gateway(api, lambda api: answer(api, "Partial", finish=False, then="wait"), answer)
    app = app_for(gateway)
    reading = asyncio.Event()

    async def consume():
        messages = [Message.text("user", "Hello")]
        request = RunRequest(agent_name="assistant", session_id="session", messages=messages)
        async for event in app.run(request):
            if event.type is EventType.MODEL_TEXT_DELTA:
                reading.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(reading.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(gateway.posts) == 1 and gateway.answered[0].closed
    events = await resume(app)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert len(gateway.posts) == 2 and len(set(gateway.keys)) == 2


@pytest.mark.anyio
@both_apis
async def test_the_key_follows_the_step_and_the_body(api):
    gateway = Gateway(api)
    for step, text in (("a", "Go"), ("a", "Go"), ("b", "Go"), ("a", "Other")):
        await gateway.stream(step_key=step, messages=[Message.text("user", text)])
    assert gateway.keys[0] == gateway.keys[1]
    # Two steps with the same body are two requests, and so is one step with another body.
    assert len(set(gateway.keys)) == 3
    assert gateway.bodies[0] == gateway.bodies[2]


@pytest.mark.anyio
@both_apis
async def test_a_request_without_a_step_is_sent_again_only_when_nothing_ran(api):
    verdicts = {}
    for name, reply in {
        "reset": connection_reset,
        "stale": lambda api: failure(api, "stream", "admission_stale", retryable=True),
        "limited": lambda api: failure(api, "stream", "rate_limited"),
        "refused": lambda api: failure(api, "http", "rate_limited", retryable=False),
    }.items():
        gateway = Gateway(api, reply)
        verdicts[name] = (await gateway.stream())[-1].payload["retryable"]
        assert gateway.keys == [None]
    assert verdicts == {"reset": False, "stale": False, "limited": True, "refused": False}


@pytest.mark.anyio
@both_apis
async def test_a_compaction_request_carries_no_key(api):
    gateway = Gateway(api)
    session = await _session()
    result = await ModelCompactor(provider=gateway.provider, model=MODEL).compact(
        CompactionRequest(
            session=session,
            agent=AgentSpec(name="assistant", model=MODEL),
            messages=[Message.text("user", "One"), Message.text("assistant", "Two")],
        )
    )
    assert "Hello" in str(result)
    assert gateway.keys == [None]


async def _session():
    from cayu.sessions.records import SessionIdentity

    return await InMemorySessionStore().create(
        RunRequest(agent_name="assistant", messages=[]),
        identity=SessionIdentity(provider_name="cayu_gateway", model=MODEL),
    )


@pytest.mark.anyio
@both_apis
async def test_a_structured_output_repair_turn_has_its_own_key(api):
    gateway = Gateway(api, lambda api: answer(api, "{}"), lambda api: answer(api, '{"x": 1}'))
    schema = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    spec = StructuredOutputSpec(json_schema=schema, strategy="native")
    events = await run(app_for(gateway), structured_output=spec)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert len(gateway.posts) == 2 and len(set(gateway.keys)) == 2
    if api == "responses":
        assert gateway.bodies[0]["text"]["format"]["schema"] == schema


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("where", ["http", "stream"])
async def test_a_policy_refusal_fails_over_and_is_never_sent_again(api, where):
    def refused(api):
        return failure(api, where, "upstream_unavailable", upstream_code="cyber_policy")

    gateway = Gateway(api, refused)
    app, backup = app_for(gateway), _RecoveryProvider("backup")
    app.register_provider(backup)
    target = ModelTarget(provider_name="backup", model="large")
    events = await run(app, failover=ModelFailoverPolicy(fallbacks=(target,)))
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert len(gateway.posts) == 1 and len(backup.requests) == 1
    error = next(event for event in events if event.type is EventType.MODEL_ERROR)
    assert error.payload["provider_refusal_code"] == "cyber_policy"
    assert error.payload["provider_name"] == "cayu_gateway"


@pytest.mark.anyio
@both_apis
async def test_failover_to_the_gateway_sends_a_keyed_request(api):
    gateway = Gateway(api)
    app = CayuApp(enable_logging=False)
    app.register_provider(_RecoveryProvider("primary"), default=True)
    app.register_provider(gateway.provider)
    app.register_agent(AgentSpec(name="assistant", model="small"))
    target = ModelTarget(provider_name="cayu_gateway", model=MODEL)
    events = await run(app, failover=ModelFailoverPolicy(fallbacks=(target,)))
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert len(gateway.posts) == 1 and gateway.keys[0].startswith("cayu-")
    assert gateway.bodies[0]["model"] == MODEL


@pytest.mark.anyio
@both_apis
async def test_a_redirect_never_carries_the_key_to_another_host(api):
    elsewhere = httpx.Response(307, headers={"location": "https://other.example/v1/x"})
    gateway = Gateway(api, lambda api: elsewhere)
    events = await gateway.stream(step_key="a")
    assert events[-1].type is ModelStreamEventType.ERROR
    assert [post.url.host for post in gateway.posts] == ["gateway.example"]


@pytest.mark.anyio
@both_apis
async def test_an_error_after_the_finish_fails_the_run_and_is_never_sent_again(api):
    def late(api):
        error = {"code": "gateway_unavailable", "message": "late"}
        if api == "responses":
            return sse(completed(text_item("Hello")), {"type": "error", **error})
        return sse(chunk({"content": "Hello"}), chunk(finish="stop"), {"error": error})

    gateway = Gateway(api, late, answer)
    events = await run(app_for(gateway))
    assert events[-1].type is EventType.SESSION_FAILED
    assert len(gateway.posts) == 1


# --- What a Responses request holds -----------------------------------------------------


@pytest.mark.anyio
async def test_the_request_goes_to_the_responses_endpoint_with_openai_options():
    gateway = Gateway("responses")
    options = {"openai": {"max_output_tokens": 32, "service_tier": "priority"}}
    request = ModelRequest(
        model=MODEL, messages=[Message.text("user", "Go")], options=options, model_slot="primary"
    )
    events = await gateway.stream(options=options, model_slot="primary", step_key="a")
    # A named slot isn't sent and doesn't stop the call.
    assert events[-1].type is ModelStreamEventType.COMPLETED
    [post], [body] = gateway.posts, gateway.bodies
    assert str(post.url) == f"{BASE_URL}/responses"
    assert post.headers["authorization"] == f"Bearer {KEY}"
    assert (body["max_output_tokens"], body["store"], body["stream"]) == (32, False, True)
    assert "cayu" not in body and "primary" not in post.content.decode()
    assert gateway.provider.output_token_option_path() == ("openai", "max_output_tokens")
    assert gateway.provider.request_controls(request).max_output_tokens == 32
    tier = await gateway.provider.billing_identity_for_request(request)
    assert tier is not None
    assert [context.dimensions for context in tier.pricing_contexts] == [
        {"service_tier": "priority"}
    ]


@pytest.mark.anyio
async def test_prompt_cache_key_is_the_prefix_the_option_or_none():
    chat, on = Gateway("chat_completions"), Gateway("responses")
    off = Gateway("responses", prompt_cache_key=False)
    for gateway in (chat, on, off):
        await gateway.stream(cache_affinity_key="cayu-lineage")
    assert on.bodies[0]["prompt_cache_key"] == chat.bodies[0]["prompt_cache_key"]
    assert "prompt_cache_key" not in off.bodies[0] and "cayu" not in off.bodies[0]
    await off.stream(options={"openai": {"prompt_cache_key": "mine"}})
    assert off.bodies[1]["prompt_cache_key"] == "mine"


@pytest.mark.anyio
async def test_a_tool_choice_that_allows_every_tool_is_sent_as_its_mode():
    tools = [
        {"name": name, "description": name, "input_schema": {"type": "object", "properties": {}}}
        for name in ("one", "two")
    ]
    gateway = Gateway("responses")
    for names in (["one", "two"], ["one"]):
        await gateway.stream(tools=tools, options={"callable_tool_names": names})
        # What is recorded as sent is what is sent.
        request = ModelRequest(
            model=MODEL,
            messages=[Message.text("user", "Go")],
            tools=tools,
            options={"callable_tool_names": names},
        )
        sent = {"openai": {"tool_choice": gateway.bodies[-1]["tool_choice"]}}
        assert gateway.provider.request_fingerprint_options(request) == sent
        footprint = json.dumps(gateway.provider.request_footprint_options(request))
        assert ("allowed_tools" in footprint) is (names == ["one"])
    every, some = (body["tool_choice"] for body in gateway.bodies)
    assert every == "auto"
    assert some["type"] == "allowed_tools" and [tool["name"] for tool in some["tools"]] == ["one"]


@pytest.mark.anyio
async def test_encrypted_reasoning_returns_after_a_tool_call_and_after_a_restart(tmp_path):
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "sealed"}
    call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "echo",
        "arguments": "{}",
        "status": "completed",
    }
    store = SQLiteSessionStore(tmp_path / "session.sqlite")
    tool = StableEchoTool()
    first = Gateway("responses", lambda api: sse(completed(reasoning, call)), answer)
    second = Gateway("responses")
    try:
        events = await run(app_for(first, store=store, tools=[tool]))
        assert events[-1].type is EventType.SESSION_COMPLETED
        events = await resume(app_for(second, store=store, tools=[tool]))
        assert events[-1].type is EventType.SESSION_COMPLETED
    finally:
        await store.close()
    assert len(set(first.keys)) == 2
    for body in (first.bodies[1], second.bodies[0]):
        assert body["include"] == ["reasoning.encrypted_content"]
        assert [i["encrypted_content"] for i in body["input"] if i.get("type") == "reasoning"] == [
            "sealed"
        ]
        assert any(item.get("type") == "function_call_output" for item in body["input"])


# --- What is refused, and when ----------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "options,named",
    [
        ({"cayu_gateway": {"max_completion_tokens": 32}}, ["cayu_gateway", "max_output_tokens"]),
        (
            {"openai": {"cayu": {"schema_version": 1, "prompt_cache": False}}},
            ["cayu", "prompt_cache_key=False", "BudgetPolicy"],
        ),
    ],
)
async def test_options_of_the_other_api_are_refused_before_a_session_exists(options, named):
    gateway, store = Gateway("responses"), InMemorySessionStore()
    with pytest.raises(ValueError) as refused:
        await run(app_for(gateway, store=store, options=options))
    assert all(name in str(refused.value) for name in named)
    assert await store.load("session") is None
    assert gateway.posts == []
    # A direct request gets an error event and sends nothing either.
    assert (await gateway.stream(options=options))[-1].type is ModelStreamEventType.ERROR
    assert gateway.posts == []


def test_construction_refuses_an_unknown_api_and_a_transport_without_responses():
    with pytest.raises(ValueError, match="'chat_completions' or 'responses'"):
        GatewayProvider(base_url=BASE_URL, api_key=KEY, api="messages")

    class ChatOnly:
        stream_chat_completions = read_json = lambda self, **request: None

    for transport in (ChatOnly(), WebSocketOpenAITransport()):
        with pytest.raises(TypeError, match="HttpxGatewayTransport"):
            GatewayProvider(base_url=BASE_URL, api_key=KEY, transport=transport, api="responses")
    # Chat Completions asks no more of a transport than before.
    assert GatewayProvider(base_url=BASE_URL, api_key=KEY, transport=ChatOnly()).api == APIS[0]


# Every public name ``OpenAIProvider`` defines: answered from the Responses adapter, or
# the Gateway's own answer.
DELEGATED = {
    "context_pressure_profile",
    "output_token_option_path",
    "preflight_portable_messages",
    "preflight_thinking",
    "request_controls",
    "request_fingerprint_options",
    "request_footprint_options",
    "stream",
    "streams_requests",
}
OWN_ANSWER = {
    "aclose",
    "count_input_tokens",
    "embed_texts",
    "name",
    "preflight_hosted_tools",
    "preflight_native_structured_output_schema",
    "preflight_targeted_tool_projection",
    "preflight_tool_discovery_projection",
    "prepare_auxiliary_request",
    "provider_operation_mode",
    "provider_operations",
    "stream_deadlines",
    "supports_native_structured_output",
    "supports_targeted_tool_projection",
    "supports_tool_discovery_projection",
    "usage_dialect",
}


@pytest.mark.anyio
async def test_every_openai_hook_is_delegated_or_answered_by_the_gateway():
    hooks = {name for name in vars(OpenAIProvider) if not name.startswith("_")}
    # A new hook on OpenAIProvider has to be placed in one of the two sets.
    assert hooks == DELEGATED | OWN_ANSWER
    assert vars(GatewayProvider).keys() >= DELEGATED
    provider = Gateway("responses").provider
    adapter = provider._responses
    assert provider.context_pressure_profile == adapter.context_pressure_profile
    assert provider.streams_requests is True
    assert provider.stream_deadlines is adapter.stream_deadlines
    assert provider.usage_dialect is adapter.usage_dialect
    assert provider.supports_native_structured_output
    assert not hasattr(provider, "embed_texts")
    assert provider.provider_operation_mode is ProviderOperationMode.SYNCHRONOUS
    assert provider.provider_operations is None
    for supports in (
        provider.supports_targeted_tool_projection,
        provider.supports_tool_discovery_projection,
    ):
        assert not supports(model=MODEL, protocol="any-protocol")
    request = ModelRequest(model=MODEL, messages=[Message.text("user", "Go")])
    assert await provider.count_input_tokens(request) is None
    prepared = provider.prepare_auxiliary_request(request, max_output_tokens=7)
    assert prepared.options["openai"]["max_output_tokens"] == 7
    with pytest.raises(HostedToolCapabilityError):
        provider.preflight_hosted_tools(model=MODEL, hosted_tools=(OpenAIWebSearch(),), options={})


# --- Prices and limits ------------------------------------------------------------------


def row(identity=MODEL, *, wire_apis=None):
    def rate(dimension, nano_usd):
        return {"schema_version": 1, "dimension": dimension, "nano_usd": nano_usd, "per_units": 1}

    metadata = {
        "schema_version": 1,
        "protocol": "chat_completions",
        "price_id": "price-v1",
        "capability_id": "capability-v1",
        "currency": "USD",
        "max_input_tokens": 1000,
        "max_output_tokens": 100,
        "components": [rate("input_tokens", 1000), rate("output_tokens", 2000)],
    }
    if wire_apis is not None:
        metadata["wire_apis"] = wire_apis
    return {"schema_version": 1, "id": identity, "object": "model", "cayu": metadata}


def test_prices_and_limits_come_from_rows_that_serve_the_api():
    rows = [
        row("both", wire_apis=["chat_completions", "openai_responses"]),
        row("chat", wire_apis=["chat_completions"]),
        row("silent"),
    ]
    for wire_api, models in (
        ("openai_responses", {"both"}),
        ("chat_completions", {"both", "chat", "silent"}),
    ):
        book = catalog_price_book(rows, url="https://gateway.example", wire_api=wire_api)
        limits = catalog_model_limits(rows, wire_api=wire_api)
        assert {price.model for price in book.prices} == models
        assert limits is not None and {info.model for info in limits.models} == models


@pytest.mark.anyio
@pytest.mark.parametrize("served", [True, False])
async def test_a_cost_budget_refuses_a_model_without_a_price_for_the_api(served):
    rows = [row(wire_apis=["openai_responses" if served else "chat_completions"]), row("x")]
    gateway = Gateway("responses", rows=rows)
    limits = (BudgetLimit.usd(Decimal(5), scope="app"),)
    events = await run(app_for(gateway, budget_policy=BudgetPolicy(limits=limits)))
    assert len(gateway.posts) == int(served)
    end = EventType.SESSION_COMPLETED if served else EventType.SESSION_INTERRUPTED
    assert events[-1].type is end


# --- A stored session keeps its API -----------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("first,second", [APIS, APIS[::-1]])
async def test_a_stored_session_is_not_moved_to_the_other_api(first, second):
    store = InMemorySessionStore()
    await run(app_for(Gateway(first), store=store))
    other = Gateway(second)
    with pytest.raises(ExecutionProfileMismatchError, match="provider_adapter"):
        await resume(app_for(other, store=store))
    assert other.posts == []


@pytest.mark.anyio
async def test_a_session_of_an_earlier_build_is_adopted_on_chat_and_not_on_responses(monkeypatch):
    # An earlier build could only name the provider per process, and spoke only Chat.
    _use_runtime_build(monkeypatch, "0.4.0", "a")
    _use_extractors_without_gateway(monkeypatch)
    store = InMemorySessionStore()
    await run(app_for(Gateway("chat_completions"), store=store))
    monkeypatch.undo()
    _use_runtime_build(monkeypatch, "0.4.1", "b")
    other = Gateway("responses")
    with pytest.raises(ExecutionProfileMismatchError):
        await resume(app_for(other, store=store))
    assert other.posts == []
    events = await resume(app_for(Gateway("chat_completions"), store=store))
    assert events[-1].type is EventType.SESSION_COMPLETED


# --- Unreadable HTTP error bodies keep response headers ---------------------------------


class _TrackedUnreadableBody(httpx.AsyncByteStream):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.yielded_chunks = 0
        self.closed = False

    async def __aiter__(self):
        if self.kind == "gzip":
            self.yielded_chunks += 1
            yield gzip.compress(b'{"error":{"code":"rate_limited","retryable":true}}')
        elif self.kind == "oversized":
            self.yielded_chunks += 1
            yield b"x" * 65_537
        elif self.kind == "stalled":
            await asyncio.Event().wait()
            yield b""  # pragma: no cover
        else:
            self.yielded_chunks += 1
            yield b'{"error":'
            raise httpx.ReadError("error body disconnected")

    async def aclose(self) -> None:
        self.closed = True


def _unreadable_http_response(
    status_code: int,
    *,
    kind: str,
    should_retry: str | None = None,
    request_id: str = "req-header-example",
) -> tuple[httpx.Response, _TrackedUnreadableBody]:
    stream = _TrackedUnreadableBody(kind)
    headers = {
        "content-type": "application/json",
        "x-cayu-request-id": request_id,
    }
    if should_retry is not None:
        headers["x-should-retry"] = should_retry
    if kind == "gzip":
        headers["content-encoding"] = "gzip"
    return httpx.Response(status_code, headers=headers, stream=stream), stream


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("status_code", [429, 503])
@pytest.mark.parametrize("kind", ["gzip", "oversized", "stalled", "read_error"])
async def test_keyed_unreadable_error_obeys_no_retry_header_and_keeps_request_id(
    api, status_code, kind
):
    observed_streams: list[_TrackedUnreadableBody] = []

    def unreadable(_api):
        response, stream = _unreadable_http_response(status_code, kind=kind, should_retry="false")
        observed_streams.append(stream)
        return response

    options = (
        {
            "timeout_s": 5.0,
            "stream_deadlines": ProviderStreamDeadlines(
                transport_idle_timeout_s=0.1,
                protocol_idle_timeout_s=5.0,
                semantic_progress_timeout_s=5.0,
                absolute_stream_timeout_s=5.0,
            ),
        }
        if kind == "stalled"
        else {}
    )
    gateway = Gateway(api, unreadable, answer, **options)
    events = await run(app_for(gateway))
    assert len(gateway.posts) == 1
    assert events[-1].type is EventType.SESSION_FAILED
    [error] = [event.payload for event in events if event.type is EventType.MODEL_ERROR]
    assert error["status_code"] == status_code
    assert error["retryable"] is False
    assert error["request_id"] == "req-header-example"
    assert error["provider_rejection_unavailable_reason"] == "body_unavailable"
    assert error["provider_api_classification_origin"] == "http"
    assert observed_streams[0].closed is True
    if kind == "gzip":
        assert observed_streams[0].yielded_chunks == 0


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("kind", ["gzip", "oversized"])
async def test_keyed_unreadable_409_obeys_should_retry_true_header(api, kind):
    observed_streams: list[_TrackedUnreadableBody] = []

    def unreadable(_api):
        response, stream = _unreadable_http_response(409, kind=kind, should_retry="true")
        observed_streams.append(stream)
        return response

    gateway = Gateway(api, unreadable, answer)
    events = await run(app_for(gateway))
    assert len(gateway.posts) == 2
    assert len(set(gateway.keys)) == 1 and gateway.keys[0].startswith("cayu-")
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert observed_streams[0].closed is True
    if kind == "gzip":
        assert observed_streams[0].yielded_chunks == 0


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("status_code", [409, 503])
async def test_unkeyed_unreadable_error_never_retries_from_should_retry_true(api, status_code):
    observed_streams: list[_TrackedUnreadableBody] = []

    def unreadable(_api):
        response, stream = _unreadable_http_response(status_code, kind="gzip", should_retry="true")
        observed_streams.append(stream)
        return response

    gateway = Gateway(api, unreadable, answer)
    events = await gateway.stream(step_key=None)
    assert len(gateway.posts) == 1
    assert events[-1].type is ModelStreamEventType.ERROR
    assert events[-1].payload["retryable"] is False
    assert events[-1].payload["request_id"] == "req-header-example"
    assert events[-1].payload["provider_rejection_unavailable_reason"] == "body_unavailable"
    assert observed_streams[0].yielded_chunks == 0
    assert observed_streams[0].closed is True


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("status_code", [429, 503])
@pytest.mark.parametrize("kind", ["gzip", "oversized"])
async def test_keyed_unreadable_retryable_status_without_header_falls_back_to_status(
    api, status_code, kind
):
    observed_streams: list[_TrackedUnreadableBody] = []

    def unreadable(_api):
        response, stream = _unreadable_http_response(status_code, kind=kind, should_retry=None)
        observed_streams.append(stream)
        return response

    gateway = Gateway(api, unreadable, answer)
    events = await run(app_for(gateway))
    assert len(gateway.posts) == 2
    assert len(set(gateway.keys)) == 1 and gateway.keys[0].startswith("cayu-")
    assert events[-1].type is EventType.SESSION_COMPLETED
    [error] = [event.payload for event in events if event.type is EventType.MODEL_ERROR]
    assert error["status_code"] == status_code
    assert error["request_id"] == "req-header-example"
    assert error["provider_rejection_unavailable_reason"] == "body_unavailable"
    assert error["provider_api_classification_origin"] == "http"
    assert observed_streams[0].closed is True
    if kind == "gzip":
        assert observed_streams[0].yielded_chunks == 0


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("kind", ["gzip", "oversized"])
async def test_keyed_unreadable_409_without_header_does_not_retry(api, kind):
    observed_streams: list[_TrackedUnreadableBody] = []

    def unreadable(_api):
        response, stream = _unreadable_http_response(409, kind=kind, should_retry=None)
        observed_streams.append(stream)
        return response

    gateway = Gateway(api, unreadable, answer)
    events = await run(app_for(gateway))
    assert len(gateway.posts) == 1
    assert events[-1].type is EventType.SESSION_FAILED
    [error] = [event.payload for event in events if event.type is EventType.MODEL_ERROR]
    assert error["status_code"] == 409
    assert error["request_id"] == "req-header-example"
    assert error["provider_rejection_unavailable_reason"] == "body_unavailable"
    assert error["provider_api_classification_origin"] == "http"
    assert observed_streams[0].closed is True
    if kind == "gzip":
        assert observed_streams[0].yielded_chunks == 0


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("status_code", [429, 503])
async def test_unkeyed_unreadable_error_without_header_does_not_retry(api, status_code):
    observed_streams: list[_TrackedUnreadableBody] = []

    def unreadable(_api):
        response, stream = _unreadable_http_response(status_code, kind="gzip", should_retry=None)
        observed_streams.append(stream)
        return response

    gateway = Gateway(api, unreadable, answer)
    events = await gateway.stream(step_key=None)
    assert len(gateway.posts) == 1
    assert events[-1].type is ModelStreamEventType.ERROR
    assert events[-1].payload["status_code"] == status_code
    assert events[-1].payload["retryable"] is False
    assert events[-1].payload["request_id"] == "req-header-example"
    assert events[-1].payload["provider_rejection_unavailable_reason"] == "body_unavailable"
    assert events[-1].payload["provider_api_classification_origin"] == "http"
    assert observed_streams[0].yielded_chunks == 0
    assert observed_streams[0].closed is True
