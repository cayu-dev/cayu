"""A request the Gateway lost is redispatched once, as the step's next attempt."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from tests.core.test_gateway_provider import EchoTool, chunk, connection_reset, read_timeout
from tests.core.test_gateway_responses import CALL, Gateway, answer, app_for, both_apis, run, sse

from cayu import EventType, Message, RunRequest
from cayu.providers.retry_policy import RetryPolicy

LOST, AGAIN = "req_lost", "req_again"
FINAL = {"budget_exceeded": 429, "idempotency_conflict": 409, "response_unavailable": 409}


def refused(code, status=409, *, request_id=LOST, retryable=False, **headers):
    """The Gateway's answer in place of a stream."""
    error = {"code": code, "message": "Gateway error."}
    error |= {} if request_id is None else {"request_id": request_id}
    headers |= {"x-should-retry": str(retryable).lower(), "x-request-id": "from-a-proxy"}
    body = {"error": error | {"retryable": retryable}}
    return lambda api: httpx.Response(status, json=body, headers=headers)


def lost_after(*before, request_id=LOST, **fields):
    """A stream that ends in the Gateway's error, as each API sends it."""

    def reply(api):
        error = {"code": "outcome_unknown", "message": "Gateway error."}
        if api == "chat_completions":
            error |= {"request_id": request_id, "retryable": False}
            return sse(*before, {"error": error | fields})
        # The Responses error event has no request id, so only the header names the request.
        response = sse(*before, {"type": "error", "param": None, **error})
        response.headers["x-cayu-request-id"] = request_id
        response.headers["x-request-id"] = "from-a-proxy"
        return response

    return reply


def lost_in_tool_arguments(api):
    if api == "chat_completions":
        call = {"index": 0, "id": "call_1", "function": {"name": "echo", "arguments": '{"te'}}
        return lost_after(chunk({"tool_calls": [call]}))(api)
    added = {"type": "response.output_item.added", "output_index": 0, "item": CALL}
    delta = {"type": "response.function_call_arguments.delta", "output_index": 0}
    return lost_after(added, delta | {"item_id": "fc_1", "delta": '{"te'})(api)


def lost_after_text(api):
    text = {"type": "response.output_text.delta", "delta": "Partial"}
    return lost_after(chunk({"content": "Partial"}) if api == "chat_completions" else text)(api)


PENDING = refused("outcome_pending", retryable=True, **{"retry-after": "60"})


def bad_gateway(api):
    """A proxy's answer: no Gateway code and no verdict, so the policy's statuses decide."""
    return httpx.Response(502, text="bad gateway")


def named(gateway):
    return [post.headers.get("cayu-redispatch-of") for post in gateway.posts]


def payloads(events, kind):
    return [event.payload for event in events if event.type is kind]


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize(
    "lost",
    [
        refused("outcome_unknown"),
        refused("outcome_unknown", request_id=None, **{"x-cayu-request-id": LOST}),
        lost_after(),
        lost_in_tool_arguments,
    ],
    ids=["http", "http_header", "stream", "tool_arguments_not_passed_on"],
)
async def test_a_lost_request_is_redispatched_as_the_next_attempt(api, lost):
    gateway = Gateway(api, lost, answer)
    events = await run(app_for(gateway, tools=[EchoTool()]))
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert named(gateway) == [None, LOST]
    assert len(set(gateway.keys)) == 1 and gateway.posts[0].content == gateway.posts[1].content
    (error,) = payloads(events, EventType.MODEL_ERROR)
    assert (error["request_id"], error["provider_error_code"]) == (LOST, "outcome_unknown")
    (retry,) = payloads(events, EventType.MODEL_RETRY)
    assert (retry["attempt"], retry["provider_error_code"]) == (1, "outcome_unknown")
    (completed,) = payloads(events, EventType.MODEL_COMPLETED)
    assert completed["attempt"] == 2 and gateway.provider._lost_requests == {}


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize(
    "lost", [refused("outcome_unknown"), lost_after(type="server_error")], ids=["http", "stream"]
)
async def test_only_the_connection_switch_allows_a_redispatch(api, lost):
    # It may be a second charge, so a status the policy retries doesn't allow it.
    policy = RetryPolicy(
        initial_delay_s=0, retry_on_connection_error=False, retry_on_status_codes=(409, 500)
    )
    gateway = Gateway(api, lost, answer)
    events = await run(app_for(gateway), retry_policy=policy)
    assert events[-1].type is EventType.SESSION_FAILED and named(gateway) == [None]


@pytest.mark.anyio
@both_apis
async def test_output_already_passed_on_is_not_resent(api):
    gateway = Gateway(api, lost_after_text, answer)
    events = await run(app_for(gateway))
    assert events[-1].type is EventType.SESSION_FAILED
    assert named(gateway) == [None]
    assert payloads(events, EventType.MODEL_ERROR)[0]["retryable"] is False


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("where", ["http", "stream"])
async def test_a_lost_redispatch_is_final(api, where):
    again = (
        refused("outcome_unknown", request_id=AGAIN)
        if where == "http"
        else lost_after(request_id=AGAIN)
    )
    gateway = Gateway(api, lost_after(), again, answer)
    events = await run(app_for(gateway))
    assert events[-1].type is EventType.SESSION_FAILED
    assert named(gateway) == [None, LOST]
    last = payloads(events, EventType.MODEL_ERROR)[-1]
    assert last["request_id"] == AGAIN and last["retryable"] is False
    assert gateway.provider._lost_requests == {}


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize("code,status", FINAL.items())
async def test_a_refused_redispatch_is_final(api, code, status):
    gateway = Gateway(api, lost_after(), refused(code, status), answer)
    events = await run(app_for(gateway))
    assert events[-1].type is EventType.SESSION_FAILED
    assert named(gateway) == [None, LOST] and gateway.provider._lost_requests == {}
    assert payloads(events, EventType.MODEL_ERROR)[-1]["provider_error_code"] == code


@pytest.mark.anyio
@both_apis
@pytest.mark.parametrize(
    "first,then",
    [
        # Too early, or another call is running it: the same redispatch after the Gateway's wait.
        (PENDING, LOST),
        # Its answer was lost on the way: the Gateway replays it to the same redispatch.
        (connection_reset, LOST),
        (bad_gateway, LOST),
        # Nothing ran, and only the key without the header runs it again.
        (refused("upstream_overloaded", 503, retryable=True), None),
    ],
    ids=["pending", "reset", "bad_gateway", "overloaded"],
)
async def test_a_redispatch_that_may_be_sent_again(api, first, then):
    gateway = Gateway(api, lost_after(), first, answer)
    policy = RetryPolicy(max_attempts=3, initial_delay_s=0, max_delay_s=0.01)
    events = await run(app_for(gateway), retry_policy=policy)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert named(gateway) == [None, LOST, then] and len(set(gateway.keys)) == 1
    if first is PENDING:
        assert payloads(events, EventType.MODEL_ERROR)[-1]["retry_after_s"] == 60


@pytest.mark.anyio
@both_apis
async def test_a_replay_that_finds_its_request_in_progress_waits_for_it(api):
    pending = refused("outcome_pending", retryable=True)
    gateway = Gateway(api, read_timeout, refused("outcome_unknown"), pending, answer)
    policy = RetryPolicy(max_attempts=4, initial_delay_s=0)
    events = await run(app_for(gateway), retry_policy=policy)
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert named(gateway) == [None, None, LOST, LOST]


@pytest.mark.anyio
@both_apis
async def test_a_request_without_a_key_or_a_second_attempt_is_not_redispatched(api):
    gateway = Gateway(api, lost_after(), answer)
    (event,) = await gateway.stream()
    assert event.payload["retryable"] is False and gateway.provider._lost_requests == {}
    gateway = Gateway(api, lost_after(), answer)
    events = await run(app_for(gateway), retry_policy=RetryPolicy(max_attempts=1))
    assert events[-1].type is EventType.SESSION_FAILED and named(gateway) == [None]


@pytest.mark.anyio
@both_apis
async def test_a_redispatch_names_only_its_own_steps_request(api):
    gateway = Gateway(api, lost_after(), answer)
    await gateway.stream(step_key="a")
    await gateway.stream(step_key="b")
    await gateway.stream(step_key="a", messages=[Message.text("user", "Other")])
    await gateway.stream(step_key="a")
    await gateway.stream(step_key="a")
    assert named(gateway) == [None, None, None, LOST, None]


@pytest.mark.anyio
@both_apis
async def test_cancelling_the_redispatch_closes_it_and_sends_nothing_more(api):
    gateway = Gateway(
        api, lost_after(), lambda api: answer(api, "Partial", finish=False, then="wait"), answer
    )
    app, reading = app_for(gateway), asyncio.Event()

    async def consume():
        messages = [Message.text("user", "Hello")]
        policy = RetryPolicy(initial_delay_s=0)
        request = RunRequest(agent_name="assistant", messages=messages, retry_policy=policy)
        async for event in app.run(request):
            if event.type is EventType.MODEL_TEXT_DELTA:
                reading.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(reading.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert named(gateway) == [None, LOST] and gateway.answered[1].closed
    assert gateway.provider._lost_requests == {}
    original, redispatch = gateway.bodies
    assert redispatch == original
