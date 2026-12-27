"""Provider rejections during automatic compaction keep their classification."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from tests.core.test_openai_subscription_provider import StaticSubscriptionAuth

import cayu
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.budgets.pricing import ModelPrice, PriceBook, estimate_session_cost
from cayu.context.base import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent, OpenAIAPIError
from cayu.providers._http import credential_safe_error_event, retry_after_seconds
from cayu.providers.openai import (
    OpenAIProvider,
    _openai_api_error_from_response,
    openai_response_events,
)
from cayu.providers.openai_subscription import OpenAISubscriptionProvider
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._model_completion_contracts import ModelCompletionManualRecoveryRequired
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.sessions.requests import RunRequest
from cayu.sessions.store import SessionStore
from cayu.storage import SQLiteSessionStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import TaskStatus
from cayu.tasks.store import TaskStore
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor


class AssistantProvider(ModelProvider):
    name = "fake"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:compaction-rejection-assistant",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        yield ModelStreamEvent.completed({})


class RejectingCompactionProvider(ModelProvider):
    name = "openai"

    def __init__(self, error: OpenAIAPIError) -> None:
        self.error = error
        self.requests: list[ModelRequest] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:compaction-rejection-provider",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.requests.append(request)
        raise self.error
        yield


def _rate_limit() -> OpenAIAPIError:
    return OpenAIAPIError(
        "Rate limit reached for requests",
        status_code=429,
        error_type="rate_limit_error",
        error_code="rate_limit_exceeded",
        retryable=True,
        retry_after_s=0.05,
    )


def _app(
    provider: ModelProvider,
    *,
    max_attempts: int,
    budget_policy: BudgetPolicy | None = None,
    session_store: SessionStore | None = None,
    task_store: TaskStore | None = None,
    secret_redactor: SecretRedactor | None = None,
) -> CayuApp:
    app = CayuApp(
        enable_logging=False,
        budget_policy=budget_policy,
        session_store=session_store,
        task_store=task_store,
        secret_redactor=secret_redactor,
    )
    app.register_provider(AssistantProvider(), default=True)
    app.register_provider(provider)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        context_policy=CheckpointCompactionContextPolicy(
            compactor=ModelCompactor(
                provider=provider,
                model="summary-model",
                retry_policy=RetryPolicy(max_attempts=max_attempts, initial_delay_s=0.0),
            ),
            max_user_turns=1,
            compact_after_messages=2,
        ),
    )
    return app


def _run(app: CayuApp, session_id: str, *, task_id: str | None = None) -> list[Event]:
    async def run() -> list[Event]:
        return [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    task_id=task_id,
                    messages=[
                        Message.text("user", "old"),
                        Message.text("assistant", "old answer"),
                        Message.text("user", "current"),
                    ],
                )
            )
        ]

    return asyncio.run(run())


def _compaction_events(events: list[Event], event_type: EventType) -> list[Event]:
    return [
        event
        for event in events
        if event.type is event_type and event.payload.get("purpose") == "context_compaction"
    ]


def test_retryable_compaction_rejection_is_classified_and_backs_off() -> None:
    provider = RejectingCompactionProvider(_rate_limit())
    app = _app(provider, max_attempts=3)

    returned = _run(app, "sess_compaction_rate_limited")
    durable = asyncio.run(app.session_store.load_events("sess_compaction_rate_limited"))

    assert len(provider.requests) == 3
    for events in (returned, durable):
        started = _compaction_events(events, EventType.MODEL_STARTED)
        completed = _compaction_events(events, EventType.MODEL_COMPLETED)
        errors = _compaction_events(events, EventType.MODEL_ERROR)
        assert len(started) == len(completed) == len(errors) == 3
        # Each dispatched attempt keeps its unknown-usage accounting record.
        for record in completed:
            assert record.payload["compaction_outcome"] == "provider_error"
            assert record.payload["usage_unavailable_reason"]
            assert "status_code" not in record.payload
        for attempt, (start, error) in enumerate(zip(started, errors, strict=True), start=1):
            assert error.payload["model_attempt_id"] == start.payload["model_attempt_id"]
            assert {
                key: error.payload[key]
                for key in (
                    "attempt",
                    "max_attempts",
                    "status_code",
                    "provider_error_type",
                    "provider_error_code",
                    "retryable",
                    "retry_after_s",
                    "provider_retryable",
                    "reason",
                    "retry",
                    "retry_disposition",
                )
            } == {
                "attempt": attempt,
                "max_attempts": 3,
                "status_code": 429,
                "provider_error_type": "rate_limit_error",
                "provider_error_code": "rate_limit_exceeded",
                "retryable": True,
                "retry_after_s": 0.05,
                "provider_retryable": True,
                "reason": "http_status",
                "retry": attempt < 3,
                "retry_disposition": (
                    "retry_scheduled" if attempt < 3 else "configured_attempt_exhaustion"
                ),
            }
            assert "Rate limit reached" not in error.payload["error"]
        # The next dispatch waits for the provider's Retry-After directive.
        for error, next_start in zip(errors, started[1:], strict=False):
            assert (next_start.timestamp - error.timestamp).total_seconds() >= 0.05

        [failed] = [event for event in events if event.type is EventType.CONTEXT_COMPACTION_FAILED]
        assert {
            key: failed.payload[key]
            for key in (
                "phase",
                "reason",
                "provider_dispatch_disposition",
                "status_code",
                "provider_error_type",
                "provider_error_code",
                "provider_retryable",
                "retry_disposition",
                "chunk_count",
            )
        } == {
            "phase": "provider_dispatch",
            "reason": "provider_failed",
            "provider_dispatch_disposition": "dispatched",
            "status_code": 429,
            "provider_error_type": "rate_limit_error",
            "provider_error_code": "rate_limit_exceeded",
            "provider_retryable": True,
            "retry_disposition": "configured_attempt_exhaustion",
            "chunk_count": 3,
        }
        terminal = events[-1]
        assert terminal.type is EventType.SESSION_FAILED
        for key in (
            "status_code",
            "provider_error_type",
            "provider_error_code",
            "provider_retryable",
            "retry_disposition",
        ):
            assert terminal.payload["compaction_failure"][key] == failed.payload[key]
    terminal = returned[-1]
    assert terminal.type is EventType.SESSION_FAILED
    assert terminal.payload["compaction_failure"]["reason"] == "provider_failed"
    assert terminal.payload["compaction_failure"]["provider_dispatch_disposition"] == ("dispatched")


def test_permanent_compaction_rejection_is_classified_without_retry() -> None:
    provider = RejectingCompactionProvider(
        OpenAIAPIError(
            "Request too large",
            status_code=400,
            error_type="invalid_request_error",
            error_code="context_length_exceeded",
            retryable=False,
        )
    )
    app = _app(provider, max_attempts=5)

    events = _run(app, "sess_compaction_rejected")

    assert len(provider.requests) == 1
    [error] = _compaction_events(events, EventType.MODEL_ERROR)
    assert error.payload["status_code"] == 400
    assert error.payload["provider_error_code"] == "context_length_exceeded"
    assert error.payload["retry"] is False
    assert error.payload["retry_disposition"] == "explicit_nonretryable"
    [failed] = [event for event in events if event.type is EventType.CONTEXT_COMPACTION_FAILED]
    assert failed.payload["reason"] == "provider_failed"
    assert failed.payload["status_code"] == 400
    assert failed.payload["provider_error_type"] == "invalid_request_error"
    assert failed.payload["provider_retryable"] is False
    assert failed.payload["retry_disposition"] == "explicit_nonretryable"


@pytest.mark.parametrize("secret", [None, "context_compaction", "purpose"])
def test_compaction_rejection_error_does_not_contradict_budget_settlement(
    secret: str | None,
) -> None:
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="fake",
                model="fake-model",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
            ModelPrice.fixed(
                provider_name="openai",
                model="summary-model",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
        )
    )
    budget_policy = BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1"),
                pricing=pricing,
                reservation=BudgetReservation(max_input_tokens=1_000, max_output_tokens=1_000),
            ),
        )
    )
    provider = RejectingCompactionProvider(_rate_limit())
    app = _app(
        provider,
        max_attempts=2,
        budget_policy=budget_policy,
        secret_redactor=SecretRedactor(secret),
    )

    events = _run(app, "sess_budgeted_compaction_rejection")
    summary = asyncio.run(app.session_store.inspect_summary("sess_budgeted_compaction_rejection"))

    assert len(_compaction_events(events, EventType.MODEL_ERROR)) == 1
    assert summary.budget is not None
    assert summary.budget.reservation_count == 1
    assert summary.budget.conservative_reconciliation_count == 1
    # The compaction model.error is diagnostic; the completion settles the attempt.
    assert summary.budget.cost_state == "unpriced"


def test_terminal_compaction_provider_fields_keep_lifecycle_bounds() -> None:
    provider = RejectingCompactionProvider(
        OpenAIAPIError(
            "provider rejected request",
            status_code=400,
            error_type="x" * 513,
            error_code="invalid_request",
            request_id="provider-request-id",
            retryable=False,
        )
    )
    app = _app(provider, max_attempts=2)
    returned = _run(app, "sess_bounded_rejection")
    durable = asyncio.run(app.session_store.load_events("sess_bounded_rejection"))
    for events in (returned, durable):
        [failed] = [event for event in events if event.type is EventType.CONTEXT_COMPACTION_FAILED]
        for payload in (failed.payload, events[-1].payload["compaction_failure"]):
            assert payload["status_code"] == 400
            assert payload["provider_error_code"] == "invalid_request"
            assert payload["provider_retryable"] is False
            assert payload["retry_disposition"] == "explicit_nonretryable"
            assert "provider_error_type" not in payload
            assert "request_id" not in payload


@pytest.mark.parametrize("field", ["error_type", "error_code"])
def test_linked_task_compaction_failure_redacts_provider_fields_before_persistence(
    field: str,
) -> None:
    secret = "synthetic-compaction-provider-secret-2065"
    provider = RejectingCompactionProvider(
        OpenAIAPIError(
            "provider rejected request",
            status_code=400,
            retryable=False,
            error_type=secret if field == "error_type" else None,
            error_code=secret if field == "error_code" else None,
        )
    )
    task_store = InMemoryTaskStore()
    asyncio.run(
        task_store.create_task(
            TaskCreate(task_id="compaction-task", type="review", assigned_agent_name="assistant")
        )
    )
    app = _app(
        provider,
        max_attempts=1,
        task_store=task_store,
        secret_redactor=SecretRedactor(secret),
    )
    returned = _run(app, "sess_task_rejection", task_id="compaction-task")
    durable = asyncio.run(app.session_store.load_events("sess_task_rejection"))
    task = asyncio.run(task_store.load_task("compaction-task"))
    checkpoint = asyncio.run(app.session_store.load_checkpoint("sess_task_rejection"))

    assert task is not None and task.status is TaskStatus.FAILED
    assert task.error is not None
    assert task.error["compaction_failure"][f"provider_{field}"] == REDACTED_SECRET
    for events in (returned, durable):
        assert events[-1].type is EventType.SESSION_FAILED
        assert events[-1].payload["compaction_failure"][f"provider_{field}"] == REDACTED_SECRET
        assert secret not in json.dumps([event.model_dump(mode="json") for event in events])
    assert secret not in json.dumps(task.error)
    assert secret not in json.dumps(checkpoint)


@pytest.mark.parametrize("boundary", ["completion_precommit", "completion_ack", "promotion_ack"])
def test_compaction_rejection_publication_failure_keeps_diagnostic(
    boundary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = RejectingCompactionProvider(_rate_limit())
    app = _app(provider, max_attempts=3)
    store = app.session_store
    method = (
        "promote_model_completion_stage"
        if boundary == "promotion_ack"
        else "complete_model_completion_stage"
    )
    original = getattr(store, method)
    failures = 0

    async def fail_once(*args, **kwargs):
        nonlocal failures
        if failures:
            return await original(*args, **kwargs)
        failures += 1
        if boundary != "completion_precommit":
            await original(*args, **kwargs)
        raise ConnectionError("injected compaction publication failure")

    monkeypatch.setattr(store, method, fail_once)
    returned = _run(app, "sess_rejection_publication_failure")
    durable = asyncio.run(store.load_events("sess_rejection_publication_failure"))

    assert failures == 1
    assert len(provider.requests) == 1
    assert returned[-1].type is EventType.SESSION_FAILED
    for events in (returned, durable):
        [completion] = _compaction_events(events, EventType.MODEL_COMPLETED)
        [error] = _compaction_events(events, EventType.MODEL_ERROR)
        assert error.payload["model_attempt_id"] == completion.payload["model_attempt_id"]
        assert error.payload["status_code"] == 429
        assert error.payload["provider_error_code"] == "rate_limit_exceeded"
    assert asyncio.run(store.load_active_model_completion_stage(returned[-1].session_id)) is None


def _run_rejection_until_process_exit(database: str, crash_point: str) -> None:
    from tests.runtime.runtime_compaction_support import ProcessLossAutomaticCompactionStore

    store = ProcessLossAutomaticCompactionStore(database, crash_point=crash_point)
    _run(
        _app(RejectingCompactionProvider(_rate_limit()), max_attempts=3, session_store=store),
        "sess_rejection_process_loss",
    )
    raise AssertionError("the child did not reach the compaction crash point")


@pytest.mark.parametrize("crash_point", ["completed", "promoted"])
def test_compaction_rejection_diagnostic_survives_process_loss(
    tmp_path: Path, crash_point: str
) -> None:
    from tests.runtime.runtime_compaction_support import _AUTOMATIC_COMPACTION_PROCESS_EXIT_CODE

    database = tmp_path / "rejection.sqlite"
    root = Path(__file__).resolve().parents[2]
    child_environment = os.environ.copy()
    child_environment["PYTHONPATH"] = os.pathsep.join(
        path
        for path in (
            str(Path(cayu.__file__).resolve().parent.parent),
            child_environment.get("PYTHONPATH"),
        )
        if path
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.core.test_compaction_provider_rejection import "
            "_run_rejection_until_process_exit as run; "
            f"run({str(database)!r}, {crash_point!r})",
        ],
        cwd=root,
        env=child_environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert child.returncode == _AUTOMATIC_COMPACTION_PROCESS_EXIT_CODE, child.stderr

    async def recover() -> None:
        clock = [datetime.now(UTC)]
        store = SQLiteSessionStore(database, ownership_clock=lambda: clock[0])
        try:
            execution = await store.inspect_session_execution("sess_rejection_process_loss")
            assert execution.lease_expires_at is not None
            # The child has exited; expire its lease using the store's test clock.
            clock[0] = execution.lease_expires_at + timedelta(seconds=1)
            provider = RejectingCompactionProvider(_rate_limit())
            restarted = _app(provider, max_attempts=3, session_store=store)
            active = await store.load_active_model_completion_stage("sess_rejection_process_loss")
            if crash_point == "completed":
                assert active is not None
                assert active.stage.publication is not None
                [staged_error] = _compaction_events(
                    list(active.stage.publication.events), EventType.MODEL_ERROR
                )
                assert staged_error.payload["status_code"] == 429
            else:
                assert active is None
            with suppress(ModelCompletionManualRecoveryRequired):
                await restarted.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(
                        session_id="sess_rejection_process_loss", inactive_for_seconds=0
                    )
                )
            durable = await store.load_events("sess_rejection_process_loss")
            [completion] = _compaction_events(durable, EventType.MODEL_COMPLETED)
            [error] = _compaction_events(durable, EventType.MODEL_ERROR)
            assert error.payload["status_code"] == 429
            assert error.payload["provider_error_code"] == "rate_limit_exceeded"
            assert error.payload["model_attempt_id"] == completion.payload["model_attempt_id"]
            assert provider.requests == []
        finally:
            await store.close()

    asyncio.run(recover())


_SUMMARY_PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="fake",
            model="fake-model",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("1"),
        ),
        ModelPrice.fixed(
            provider_name="openai",
            model="summary-model",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("1"),
        ),
    )
)


class PricedAssistantProvider(AssistantProvider):
    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        yield ModelStreamEvent.completed({"usage": {"input_tokens": 2, "output_tokens": 1}})


class ScriptedResponsesTransport:
    """Answers each Responses request the way a real endpoint does.

    An ``httpx.Response`` is an HTTP error answer, raised before any stream event
    as the HTTP transport raises it. ``"summary"`` streams a completed summary,
    ``"failed_in_stream"`` opens the stream and then fails it with a rate-limit
    code, and ``"cut_off"`` opens the stream and ends it without a terminal event.
    """

    def __init__(self, *answers: httpx.Response | str) -> None:
        self.answers = list(answers)
        self.requests = 0

    async def stream_response_events(self, **_: object) -> AsyncIterator[dict[str, object]]:
        self.requests += 1
        answer = self.answers.pop(0)
        if isinstance(answer, httpx.Response):
            raise _openai_api_error_from_response(
                answer, "OpenAI request failed", retry_after_seconds(answer)
            )
        yield {"type": "response.created", "response": {"id": "resp-summary"}}
        if answer == "failed_in_stream":
            yield {
                "type": "response.failed",
                "response": {"id": "resp-summary", "error": {"code": "rate_limit_exceeded"}},
            }
            return
        yield {"type": "response.output_text.delta", "delta": "summary"}
        if answer == "cut_off":
            return
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp-summary",
                "model": "summary-model",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg-summary",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "summary", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 9, "output_tokens": 1, "total_tokens": 10},
            },
        }

    async def create_response(self, **_: object) -> dict[str, object]:
        # A non-streaming request: the error status is the whole answer.
        self.requests += 1
        answer = self.answers.pop(0)
        assert isinstance(answer, httpx.Response)
        raise _openai_api_error_from_response(
            answer, "OpenAI request failed", retry_after_seconds(answer)
        )

    async def aclose(self) -> None:
        return None


def _http_answer(status: int, *, retry_after: str | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"type": "request_refused", "code": "request_refused", "message": "no"}},
        headers={} if retry_after is None else {"retry-after": retry_after},
        request=httpx.Request("POST", "https://example.invalid/v1/responses"),
    )


def _responses_compaction_app(
    transport: ScriptedResponsesTransport,
    *,
    max_attempts: int,
    streaming: bool = True,
    subscription: bool = False,
    provider: ModelProvider | None = None,
    pricing: PriceBook | None = None,
) -> CayuApp:
    app = CayuApp(
        enable_logging=False,
        budget_policy=BudgetPolicy(
            limits=(
                BudgetLimit(
                    scope="app",
                    max_estimated_cost=Decimal("1"),
                    pricing=pricing or _SUMMARY_PRICES,
                    reservation=BudgetReservation(max_input_tokens=1_000, max_output_tokens=1_000),
                ),
            )
        ),
    )
    if provider is None:
        provider = (
            OpenAISubscriptionProvider(auth=StaticSubscriptionAuth(), transport=transport)
            if subscription
            else OpenAIProvider(api_key="test-key", transport=transport, streaming=streaming)
        )
    app.register_provider(PricedAssistantProvider(), default=True)
    app.register_provider(provider)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        context_policy=CheckpointCompactionContextPolicy(
            compactor=ModelCompactor(
                provider=provider,
                model="summary-model",
                retry_policy=RetryPolicy(max_attempts=max_attempts, initial_delay_s=0.0),
            ),
            max_user_turns=1,
            compact_after_messages=2,
        ),
    )
    return app


def _unpriced_steps(app: CayuApp, session_id: str) -> tuple[int, int]:
    events = asyncio.run(app.session_store.load_events(session_id))
    summary = estimate_session_cost(session_id=session_id, events=events, pricing=_SUMMARY_PRICES)
    return summary.missing_usage_model_steps, summary.unpriced_model_steps


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(_http_answer(429, retry_after="1"), id="429-retry-after"),
        pytest.param(_http_answer(429), id="429"),
        pytest.param(_http_answer(400), id="400"),
        pytest.param(_http_answer(401), id="401"),
        pytest.param(_http_answer(402), id="402"),
        pytest.param(_http_answer(403), id="403"),
        pytest.param(_http_answer(404), id="404"),
    ],
)
def test_http_refusal_before_stream_is_priced_and_keeps_the_scope_open(
    answer: httpx.Response,
) -> None:
    transport = ScriptedResponsesTransport(answer, "summary")
    app = _responses_compaction_app(transport, max_attempts=2)

    returned = _run(app, "sess_refused")
    durable = asyncio.run(app.session_store.load_events("sess_refused"))

    retried = answer.status_code == 429
    assert transport.requests == (2 if retried else 1)
    for events in (returned, durable):
        completions = _compaction_events(events, EventType.MODEL_COMPLETED)
        [refused] = [c for c in completions if c.payload.get("compaction_outcome")]
        [error] = _compaction_events(events, EventType.MODEL_ERROR)
        # The refusal is recorded with zero usage, not as unknown usage.
        assert refused.payload["compaction_outcome"] == "provider_refused"
        assert "usage_unavailable_reason" not in refused.payload
        assert refused.payload["usage_metrics"]["input_tokens"] == 0
        assert refused.payload["usage_metrics"]["output_tokens"] == 0
        assert all(
            "usage_metrics" in completion.payload or "usage" in completion.payload
            for completion in completions
        )
        assert error.payload["model_attempt_id"] == refused.payload["model_attempt_id"]
        assert error.payload["status_code"] == answer.status_code
        assert error.payload["compaction_outcome"] == "provider_refused"
        assert error.payload["retry"] is retried
        if retried:
            # The retry was admitted under the same budget and completed.
            assert len(completions) == 2
            assert any(e.type is EventType.CONTEXT_COMPACTION_COMPLETED for e in events)
            assert events[-1].type is EventType.SESSION_COMPLETED
        else:
            assert events[-1].type is EventType.SESSION_FAILED
    assert _unpriced_steps(app, "sess_refused") == (0, 0)

    # A later model step in the same budget scope is still verified and allowed.
    later = asyncio.run(_run_single(app, "sess_after_refusal"))
    assert later[-1].type is EventType.SESSION_COMPLETED
    assert not [
        e
        for e in later
        if e.type in {EventType.BUDGET_LIMIT_REACHED, EventType.SESSION_INTERRUPTED}
    ]


def test_refused_compaction_costs_no_fee() -> None:
    fee = ModelPrice.fixed(
        provider_name="openai",
        model="summary-model",
        input_per_million=Decimal("1"),
        output_per_million=Decimal("1"),
        per_request=Decimal("0.01"),
    )
    book = PriceBook(prices=(_SUMMARY_PRICES.prices[0], fee))
    app = _responses_compaction_app(
        ScriptedResponsesTransport(_http_answer(400), "summary"), max_attempts=1, pricing=book
    )

    events = _run(app, "sess_refused_fee")

    [refused] = [
        item
        for item in estimate_session_cost(
            session_id="sess_refused_fee", events=events, pricing=book
        ).line_items
        if item.model == "summary-model"
    ]
    assert refused.priced
    assert refused.total_cost == 0
    # The ledger charges a compaction call that ended without usage all it held.
    [settled] = [event.payload for event in events if event.type is EventType.BUDGET_RECONCILED]
    assert Decimal(settled["actual_amount"]) == Decimal("0.012")


async def _run_single(app: CayuApp, session_id: str) -> list[Event]:
    return [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "next")],
            )
        )
    ]


@pytest.mark.parametrize(
    "answer,streaming",
    [
        pytest.param(_http_answer(500), True, id="500"),
        pytest.param(_http_answer(503, retry_after="1"), True, id="503"),
        # A gateway can answer 409 for a generation that ran, or whose outcome
        # it does not know, before it opens the stream.
        pytest.param(_http_answer(409), True, id="409"),
        # A buffering proxy can answer these after forwarding the request.
        pytest.param(_http_answer(413), True, id="413"),
        pytest.param(_http_answer(422), True, id="422"),
        # A non-streaming request's error status can follow model work.
        pytest.param(_http_answer(429), False, id="429-not-streamed"),
        pytest.param(_http_answer(400), False, id="400-not-streamed"),
        # The same 429 inside an opened stream may follow model work.
        pytest.param("failed_in_stream", True, id="429-in-stream"),
        pytest.param("cut_off", True, id="cut-off"),
    ],
)
def test_failure_that_may_follow_model_work_keeps_unknown_usage(
    answer: httpx.Response | str, streaming: bool
) -> None:
    transport = ScriptedResponsesTransport(answer)
    app = _responses_compaction_app(transport, max_attempts=1, streaming=streaming)

    events = _run(app, "sess_unknown")

    assert transport.requests == 1
    [completion] = _compaction_events(events, EventType.MODEL_COMPLETED)
    assert completion.payload["compaction_outcome"] == "provider_error"
    assert completion.payload["usage_unavailable_reason"]
    assert "usage_metrics" not in completion.payload
    assert "usage" not in completion.payload
    assert _unpriced_steps(app, "sess_unknown") == (1, 1)


def test_refused_compaction_error_matches_the_assistant_turn_error() -> None:
    def assistant_app(transport: ScriptedResponsesTransport) -> CayuApp:
        app = CayuApp(enable_logging=False)
        app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
        app.register_agent(AgentSpec(name="assistant", model="summary-model"))
        return app

    assistant_transport = ScriptedResponsesTransport(_http_answer(429, retry_after="1"))
    assistant = assistant_app(assistant_transport)

    async def assistant_turn() -> list[Event]:
        return [
            event
            async for event in assistant.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_assistant_refused",
                    messages=[Message.text("user", "hello")],
                    retry_policy=RetryPolicy(max_attempts=1),
                )
            )
        ]

    assistant_events = asyncio.run(assistant_turn())
    compaction_events = _run(
        _responses_compaction_app(
            ScriptedResponsesTransport(_http_answer(429, retry_after="1")), max_attempts=1
        ),
        "sess_compaction_refused",
    )

    [assistant_error] = [e for e in assistant_events if e.type is EventType.MODEL_ERROR]
    [compaction_error] = _compaction_events(compaction_events, EventType.MODEL_ERROR)
    assert not [
        e
        for e in assistant_events
        if e.type is EventType.MODEL_COMPLETED and "usage_metrics" not in e.payload
    ]
    shared = (
        "status_code",
        "provider_error_type",
        "provider_error_code",
        "retryable",
        "retry_after_s",
        "provider_retryable",
        "reason",
        "retry",
        "retry_disposition",
    )
    assert {key: compaction_error.payload.get(key) for key in shared} == {
        key: assistant_error.payload.get(key) for key in shared
    }
    assert compaction_error.payload["status_code"] == 429
    assert compaction_error.payload["retry_after_s"] == 1.0


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(_http_answer(429), id="429"),
        pytest.param(_http_answer(401), id="401"),
    ],
)
def test_always_streaming_subscription_adapter_refusal_is_priced(answer: httpx.Response) -> None:
    # The subscription adapter streams every request; it says so explicitly.
    assert OpenAISubscriptionProvider.streams_requests is True
    transport = ScriptedResponsesTransport(answer, "summary")
    app = _responses_compaction_app(transport, max_attempts=2, subscription=True)

    events = _run(app, "sess_subscription_refused")

    retried = answer.status_code == 429
    assert transport.requests == (2 if retried else 1)
    completions = _compaction_events(events, EventType.MODEL_COMPLETED)
    [refused] = [c for c in completions if c.payload.get("compaction_outcome")]
    assert refused.payload["compaction_outcome"] == "provider_refused"
    assert refused.payload["usage_metrics"]["input_tokens"] == 0
    assert "usage_unavailable_reason" not in refused.payload
    assert events[-1].type is (EventType.SESSION_COMPLETED if retried else EventType.SESSION_FAILED)
    assert _unpriced_steps(app, "sess_subscription_refused") == (0, 0)


class UndeclaredRefusingProvider(ModelProvider):
    """Emits the same first event as a refused streamed request, but does not
    declare whether it streams its requests."""

    name = "openai"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:compaction-undeclared-provider",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        answer = _http_answer(429)
        yield credential_safe_error_event(
            _openai_api_error_from_response(
                answer, "OpenAI request failed", retry_after_seconds(answer)
            ),
            provider_label="OpenAI",
            provider_name=self.name,
            credential_values=(),
        )


@pytest.mark.parametrize(
    "streaming,prior,current",
    [
        (None, None, "http"),
        (None, None, "stream"),
        (False, "stream", None),
        (True, "http", "http"),
    ],
)
def test_transport_diagnostics_do_not_change_retry_or_compaction_billing(
    streaming, prior, current
) -> None:
    def decisions(origin, mode):
        class Refusing(UndeclaredRefusingProvider):
            streams_requests = streaming

            async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
                if streaming is False:
                    with pytest.raises(OpenAIAPIError) as raised:
                        openai_response_events({"error": {"code": "rate_limit_exceeded"}})
                    event = credential_safe_error_event(
                        raised.value,
                        provider_label="OpenAI",
                        provider_name=self.name,
                        credential_values=(),
                    )
                else:
                    [event] = [item async for item in super().stream(request)]
                payload = dict(event.payload)
                payload.pop("provider_api_classification_origin", None)
                if origin:
                    payload["provider_api_classification_origin"] = origin
                if mode:
                    payload["provider_api_request_mode"] = mode
                yield event.model_copy(update={"payload": payload})

        app = _responses_compaction_app(
            ScriptedResponsesTransport(), max_attempts=2, provider=Refusing()
        )
        events = _run(app, "compaction")
        errors = _compaction_events(events, EventType.MODEL_ERROR)
        completions = _compaction_events(events, EventType.MODEL_COMPLETED)
        assert errors and completions
        assert [e.payload["model_attempt_id"] for e in errors] == [
            e.payload["model_attempt_id"] for e in completions
        ]
        for error in errors:
            assert error.payload.get("provider_api_classification_origin") == origin
            assert error.payload.get("provider_api_request_mode") == mode
        return (
            [(e.payload["retry"], e.payload["retry_disposition"]) for e in errors],
            [e.payload["compaction_outcome"] for e in completions],
            _unpriced_steps(app, "compaction"),
        )

    before = decisions(prior, None)
    after = decisions(current, "non_streaming" if streaming is False else "streaming")
    assert before == after
    assert after[2] == ((0, 0) if streaming else (1, 1))


def test_adapter_that_does_not_declare_streaming_keeps_unknown_usage() -> None:
    provider = UndeclaredRefusingProvider()
    assert provider.streams_requests is None
    app = _responses_compaction_app(ScriptedResponsesTransport(), max_attempts=1, provider=provider)

    events = _run(app, "sess_undeclared")

    [error] = _compaction_events(events, EventType.MODEL_ERROR)
    assert error.payload["status_code"] == 429
    [completion] = _compaction_events(events, EventType.MODEL_COMPLETED)
    assert completion.payload["compaction_outcome"] == "provider_error"
    assert completion.payload["usage_unavailable_reason"]
    assert _unpriced_steps(app, "sess_undeclared") == (1, 1)
