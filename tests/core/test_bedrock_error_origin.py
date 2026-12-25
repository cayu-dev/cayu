"""ConverseStream attempt evidence across the worker thread and SQLite."""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
from tests.core.test_bedrock_provider import FakeBedrockClient, FakeClientError, _tool_block
from tests.core.test_compaction_provider_rejection import _app, _compaction_events, _run

import cayu.providers.bedrock as bedrock
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation, ModelPrice, PriceBook
from cayu.providers import BedrockProvider, ModelRequest
from cayu.providers.retry_policy import RetryPolicy
from cayu.storage import SQLiteSessionStore

_ORIGIN = "provider_api_classification_origin"
_MODE = "provider_api_request_mode"
_PRIVATE = "private provider detail"


def _sdk_error(
    *, event=False, status=429, operation="ConverseStream", overflow=False, sdk_retries=0
):
    sdk = pytest.importorskip("botocore.exceptions")
    error = sdk.EventStreamError if event else sdk.ClientError
    return error(
        {
            "Error": {
                "Code": "ValidationException" if overflow else "ThrottlingException",
                "Message": "maximum context window exceeded" if overflow else _PRIVATE,
            },
            "ResponseMetadata": {
                "HTTPStatusCode": status,
                "RequestId": _PRIVATE,
                "RetryAttempts": sdk_retries,
            },
            "body": "unpublished response body",
        },
        operation,
    )


class _Client(FakeBedrockClient):
    def __init__(self, *attempts):
        super().__init__([])
        self.attempts = iter(attempts)

    def converse_stream(self, **kwargs):
        self.converse_calls.append(kwargs)
        attempt = next(self.attempts)
        if isinstance(attempt, Exception):
            raise attempt
        return {"stream": self._events(attempt)}

    @staticmethod
    def _events(items):
        for item in items:
            if isinstance(item, Exception):
                raise item
            yield item


async def _stored(tmp_path, *attempts):
    client = _Client(*attempts)
    provider = BedrockProvider(client=client)
    assert provider.streams_requests is None
    path = tmp_path / "attempts.sqlite"
    store = SQLiteSessionStore(path)
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="anthropic.claude-test"))
    try:
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id="attempt",
                messages=[Message.text("user", "hello")],
                retry_policy=RetryPolicy(max_attempts=len(attempts), initial_delay_s=0.0),
            )
        ):
            pass
    finally:
        await app.aclose()
        await store.close()

    reopened = SQLiteSessionStore(path)
    try:
        events = await reopened.load_events("attempt")
    finally:
        await reopened.close()
    assert len(client.converse_calls) == len(attempts)
    assert _PRIVATE not in repr(events)
    assert "unpublished response body" not in repr(events)
    assert not any(event.type.value.startswith("tool.call") for event in events)
    started = [e.payload["model_attempt_id"] for e in events if e.type is EventType.MODEL_STARTED]
    errors = [e.payload for e in events if e.type is EventType.MODEL_ERROR]
    assert len(set(started)) == len(attempts)
    assert [error["model_attempt_id"] for error in errors] == started
    assert sum(e.type is EventType.MODEL_RETRY for e in events) == len(attempts) - 1
    return errors


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["http", "first", "tool", "reset"])
async def test_bedrock_attempt_evidence(tmp_path, case):
    if case == "http":
        attempt = _sdk_error()
    elif case == "reset":
        attempt = [ConnectionResetError(_PRIVATE)]
    elif case == "first":
        attempt = [_sdk_error(event=True)]
    else:
        attempt = [
            {"messageStart": {"role": "assistant"}},
            *_tool_block(0, "call", "{}"),
            {"throttlingException": {"message": _PRIVATE}},
        ]
    [error] = await _stored(tmp_path, attempt)
    if case == "reset":
        assert _ORIGIN not in error
    else:
        assert error["status_code"] == 429
        assert error[_ORIGIN] == ("http" if case == "http" else "stream")
    assert error[_MODE] == "streaming"


@pytest.mark.anyio
async def test_bedrock_stream_retry_does_not_relabel_the_first_attempt(tmp_path):
    first, second = await _stored(tmp_path, [_sdk_error(event=True)], _sdk_error())
    assert [(e[_ORIGIN], e["retry"]) for e in (first, second)] == [
        ("stream", True),
        ("http", False),
    ]


@pytest.mark.anyio
async def test_an_answer_after_the_sdks_own_retries_proves_no_refusal(tmp_path):
    # An earlier send of the same call may have run.
    [error] = await _stored(tmp_path, _sdk_error(sdk_retries=2))
    assert error["status_code"] == 429
    assert _ORIGIN not in error


@pytest.mark.anyio
@pytest.mark.parametrize("origin", ["http", "stream"])
async def test_bedrock_overflow_keeps_its_origin(tmp_path, origin):
    attempt = (
        _sdk_error(status=400, overflow=True)
        if origin == "http"
        else [{"validationException": {"message": "Input exceeds the maximum context window"}}]
    )
    [error] = await _stored(tmp_path, attempt)
    assert error["context_overflow"] is True
    assert (error[_ORIGIN], error[_MODE]) == (origin, "streaming")


@pytest.mark.anyio
async def test_bedrock_requires_the_right_sdk_failure_at_the_right_boundary():
    lookalike = FakeClientError(
        code="ThrottlingException", message=_PRIVATE, status=429, request_id=_PRIVATE
    )
    lookalike.operation_name = "ConverseStream"
    for attempt in (
        lookalike,
        _sdk_error(operation="AssumeRole"),
        _sdk_error(status=200),
        _sdk_error(status=None),
        _sdk_error(status="429"),
        _sdk_error(event=True),
        [_sdk_error()],
        [_sdk_error(event=True, operation="Other")],
        [ConnectionResetError(_PRIVATE)],
    ):
        provider = BedrockProvider(client=_Client(attempt))
        request = ModelRequest(
            model="anthropic.claude-test", messages=[Message.text("user", "hello")]
        )
        [error] = [event async for event in provider.stream(request)]
        assert _ORIGIN not in error.payload
        assert _PRIVATE not in repr(error)


@pytest.mark.parametrize("origin", ["http", "stream"])
def test_bedrock_compaction_decisions_are_independent_of_transport_labels(monkeypatch, origin):
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="fake",
                model="fake-model",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
            ModelPrice.fixed(
                provider_name="bedrock",
                model="summary-model",
                match="exact",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
                pricing_context={"source_region": ("us-east-1",), "service_tier": ("default",)},
            ),
        )
    )
    policy = BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1"),
                pricing=pricing,
                reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
            ),
        )
    )

    def decisions(expected):
        client = _Client(_sdk_error() if origin == "http" else [_sdk_error(event=True)])
        app = _app(BedrockProvider(client=client), max_attempts=2, budget_policy=policy)
        events = _run(app, "compaction")
        [error] = _compaction_events(events, EventType.MODEL_ERROR)
        [completed] = _compaction_events(events, EventType.MODEL_COMPLETED)
        assert error.payload["model_attempt_id"] == completed.payload["model_attempt_id"]
        assert error.payload.get(_ORIGIN) == expected
        assert error.payload.get(_MODE) == ("streaming" if expected else None)
        budget = asyncio.run(app.session_store.inspect_summary("compaction")).budget
        return (
            error.payload["retry"],
            error.payload["retry_disposition"],
            completed.payload["compaction_outcome"],
            budget.reservation_count,
            budget.conservative_reconciliation_count,
            budget.cost_state,
        )

    with monkeypatch.context() as baseline:
        baseline.setattr(bedrock._ConverseAttempt, "labels", lambda *args: {})
        before = decisions(None)
    assert before == decisions(origin)
    assert before[2:] == ("provider_error", 1, 1, "unpriced")
