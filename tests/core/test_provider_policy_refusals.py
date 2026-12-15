"""A provider's refusal of a request on policy grounds: classified, final, and failover-eligible.

A provider may decline a request because of what it asks for. OpenAI says so with an
error code such as ``cyber_policy``, on an HTTP error or a stream's ``response.failed``;
a Cayu Gateway passes the same refusal on as a refusal of its model supplier. Every
adapter maps it to ``provider_refusal: "policy"`` with the provider's code as evidence.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from tests.core.test_model_failover_recovery import _RecoveryProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.providers import GatewayProvider, HttpxGatewayTransport
from cayu.providers._http import credential_safe_error_event, credential_safe_provider_exception
from cayu.providers.base import ModelProviderError, ModelRequest, ModelStreamEventType
from cayu.providers.chat_completions import (
    _chat_api_error_from_response,
    _stream_error_chunk_exception,
)
from cayu.providers.openai import (
    OpenAIProvider,
    _openai_api_error_from_response,
    _openai_stream_error_exception,
)
from cayu.providers.openai_subscription import _safe_subscription_error_event
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._model_errors import (
    copy_model_provider_error_control,
    model_provider_error_from_payload,
)
from cayu.runtime._model_failover import (
    FailoverDisposition,
    FailoverObservation,
    FailoverSuppression,
    decide_model_failover,
)
from cayu.runtime.retry_policy import RetrySuppression, retry_decision
from cayu.sessions import ModelFailoverPolicy, ModelTarget
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.outcomes import run_to_completion
from cayu.storage.sqlite import SQLiteSessionStore

REFUSAL = {"provider_refusal": "policy", "provider_refusal_code": "cyber_policy"}
POLICY_ERROR = {
    "type": "invalid_request",
    "code": "cyber_policy",
    "message": "This request was declined. Request id req_example.",
}
SUPPLIER_REFUSAL = "The model supplier refused this request before running it."


def refusal_payload(payload):
    return {key: value for key, value in payload.items() if key.startswith("provider_refusal")}


# --- OpenAI ---------------------------------------------------------------------------


def test_responses_stream_failure_is_a_final_policy_refusal():
    failure = _openai_stream_error_exception(
        {"type": "response.failed", "response": {"error": POLICY_ERROR}}
    )
    assert failure.provider_refusal == REFUSAL
    assert failure.retryable is False
    # A recognised identity, not an unsupported one; the stream reported no status.
    assert failure.classification_reason == "recognized_identity"
    assert failure.status_code is None
    event = credential_safe_error_event(
        failure, provider_label="OpenAI", provider_name="openai", credential_values=("key",)
    )
    assert refusal_payload(event.payload) == REFUSAL
    assert event.payload["provider_error_code"] == "cyber_policy"


@pytest.mark.parametrize(
    "code", ["cyber_policy", "content_policy_violation", "invalid_prompt", "content_filter"]
)
def test_http_policy_refusal_keeps_its_status(code):
    failure = _openai_api_error_from_response(
        httpx.Response(
            400, json={"error": {"type": "invalid_request_error", "code": code, "message": "no"}}
        ),
        "refused",
        None,
    )
    assert failure.status_code == 400
    assert failure.retryable is False
    assert failure.provider_refusal == {"provider_refusal": "policy", "provider_refusal_code": code}


@pytest.mark.parametrize(
    "error",
    [
        {"type": "invalid_request_error", "code": "unsupported_parameter", "param": "top_p"},
        {"type": "invalid_request", "code": "some_new_policy"},
        {"code": "cyber_policy", "type": "content_policy_violation"},
        {"message": "cyber_policy"},
        {"code": ["cyber_policy"]},
    ],
    ids=["parameter", "unknown_code", "conflicting_codes", "message_only", "wrong_type"],
)
def test_only_one_known_code_is_a_refusal(error):
    for failure in (
        _openai_stream_error_exception({"type": "response.failed", "response": {"error": error}}),
        _openai_api_error_from_response(httpx.Response(400, json={"error": error}), "x", None),
        _stream_error_chunk_exception(error),
        _chat_api_error_from_response(httpx.Response(400, json={"error": error}), "x", None),
    ):
        assert failure.provider_refusal == {}
        assert refusal_payload(failure.error_payload_fields()) == {}


# --- Chat Completions -----------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        POLICY_ERROR,
        {"code": 400, "message": "declined", "metadata": {"provider_code": "cyber_policy"}},
        {"code": "provider_error", "provider_code": "cyber_policy"},
    ],
    ids=["code", "router_metadata", "provider_code"],
)
def test_chat_completions_policy_refusal(error):
    for failure in (
        _stream_error_chunk_exception(error),
        _chat_api_error_from_response(httpx.Response(400, json={"error": error}), "x", None),
    ):
        assert failure.provider_refusal == REFUSAL
        assert failure.retryable is False


# --- Detachment and replay ------------------------------------------------------------


@pytest.mark.parametrize("credentials", [("synthetic-key",), ()])
def test_refusal_survives_detachment_replay_and_the_subscription_projection(credentials):
    failure = _openai_api_error_from_response(
        httpx.Response(400, json={"error": POLICY_ERROR}), "refused", None
    )
    event = credential_safe_error_event(
        failure, provider_label="OpenAI", provider_name="openai", credential_values=credentials
    )
    safe = credential_safe_provider_exception(
        failure, provider_label="OpenAI", provider_name="openai", credential_values=credentials
    )
    rebuilt = model_provider_error_from_payload(event.payload, fallback_provider="openai")
    assert rebuilt is not None
    subscription = _safe_subscription_error_event(failure, None, provider_name="subscription")
    # A fixed vocabulary needs no credential check, so it is kept before credentials are known.
    assert refusal_payload(event.payload) == REFUSAL
    assert refusal_payload(subscription.payload) == REFUSAL
    for detached in (safe, copy_model_provider_error_control(safe), rebuilt):
        assert detached.provider_refusal == REFUSAL
        assert detached.retryable is False


def test_refusal_fields_are_revalidated_and_dropped_on_credential_overlap():
    failure = ModelProviderError(
        "refused",
        provider="example",
        provider_refusal={"provider_refusal": "policy", "provider_refusal_code": "made_up"},
    )
    assert failure.provider_refusal == {}
    failure.provider_refusal = {
        "provider_refusal": "safety",
        "provider_refusal_code": "cyber_policy",
    }
    assert refusal_payload(failure.error_payload_fields()) == {}
    failure.provider_refusal = dict(REFUSAL)
    event = credential_safe_error_event(
        failure, provider_label="Example", provider_name="example", credential_values=("cyber",)
    )
    assert refusal_payload(event.payload) == {}


# --- Cayu Gateway ---------------------------------------------------------------------


def gateway_refusal(**fields):
    error = {
        "code": "upstream_unavailable",
        "message": f"{SUPPLIER_REFUSAL} Upstream error: cyber_policy",
        "request_id": "req_example",
        "retryable": False,
    }
    error.update(fields)
    return {key: value for key, value in error.items() if value is not None}


@pytest.mark.parametrize(
    "error,expected",
    [
        (gateway_refusal(), REFUSAL),
        (
            gateway_refusal(message=f"{SUPPLIER_REFUSAL} Upstream error: cyber_policy: declined"),
            REFUSAL,
        ),
        (gateway_refusal(message=SUPPLIER_REFUSAL, upstream_code="cyber_policy"), REFUSAL),
        (
            gateway_refusal(
                message=f"{SUPPLIER_REFUSAL} Upstream error: provider_error: no",
                supplier_code="cyber_policy",
            ),
            REFUSAL,
        ),
        (gateway_refusal(provider_code="cyber_policy"), REFUSAL),
        (
            gateway_refusal(
                code="unsupported_request",
                message="Refused: declined",
                upstream_code="cyber_policy",
            ),
            REFUSAL,
        ),
        # An outcome the Gateway doesn't know is no refusal, whatever code it carries.
        (
            gateway_refusal(
                code="outcome_unknown", message="Unknown.", provider_code="cyber_policy"
            ),
            {},
        ),
        (gateway_refusal(message=f"{SUPPLIER_REFUSAL} Upstream error: invalid_api_key"), {}),
        (gateway_refusal(upstream_code="cyber_policy", provider_code="content_filter"), {}),
        (gateway_refusal(code="unsupported_request", message="Refused: cyber_policy"), {}),
        (gateway_refusal(message="Upstream error: cyber_policy " + "x" * 600), {}),
    ],
    ids=[
        "message_reason",
        "message_reason_with_words",
        "upstream_code",
        "supplier_code_over_message",
        "provider_code",
        "unsupported_request_with_field",
        "outcome_unknown",
        "other_supplier_code",
        "codes_disagree",
        "refused_message_only",
        "oversized_message",
    ],
)
def test_gateway_refusal_names_the_supplier_policy_code(error, expected):
    transport = HttpxGatewayTransport()
    failure = transport._api_error_from_response(
        httpx.Response(
            502 if error["code"] == "upstream_unavailable" else 409, json={"error": error}
        ),
        "refused",
        None,
    )
    assert failure.provider_refusal == expected
    assert failure.retryable is False


def gateway_provider(handler):
    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GatewayProvider(
        base_url="https://gateway.example/v1", api_key="private-key-canary", transport=transport
    )


def sse(*events):
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=httpx.ByteStream(body + b"data: [DONE]\n\n"),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize(
    "envelope,error,expected",
    [
        ({}, gateway_refusal(), REFUSAL),
        ({"choices": []}, gateway_refusal(), REFUSAL),
        ({"id": "chatcmpl-1"}, gateway_refusal(), REFUSAL),
        # A supplier code on an unknown outcome is no refusal, however the chunk is shaped.
        (
            {"choices": []},
            {"code": "outcome_unknown", "provider_code": "cyber_policy", "retryable": False},
            {},
        ),
        (
            {"id": "chatcmpl-1"},
            {"code": "outcome_unknown", "provider_code": "cyber_policy", "retryable": False},
            {},
        ),
        ({}, {"code": ["upstream_unavailable"], "message": "unavailable"}, {}),
    ],
    ids=["bare", "in_chunk", "with_id", "unknown_in_chunk", "unknown_with_id", "list_code"],
)
async def test_gateway_stream_error_event_follows_the_gateway_refusal_rule(
    keyed, envelope, error, expected
):
    provider = gateway_provider(lambda request: sse({**envelope, "error": error}))
    try:
        events = [
            event
            async for event in provider.stream(
                ModelRequest(
                    model="example/model",
                    messages=[Message.text("user", "Go")],
                    step_key="step-a" if keyed else None,
                )
            )
        ]
    finally:
        await provider.aclose()
    assert events[-1].type is ModelStreamEventType.ERROR
    assert refusal_payload(events[-1].payload) == expected
    # A malformed code is no Gateway answer, so it keeps its ordinary verdict.
    assert events[-1].payload.get("retryable") is not True


def test_constructed_refusal_is_final_without_a_retry_verdict():
    failure = ModelProviderError("declined", provider="custom", provider_refusal=dict(REFUSAL))
    assert failure.retryable is False


# --- Retry, failover and the run outcome ----------------------------------------------


def run_openai(tmp_path):
    calls = []

    class Transport:
        async def stream_response_events(self, **kwargs):
            calls.append(kwargs)
            yield {"type": "response.failed", "response": {"error": POLICY_ERROR}}

    async def scenario():
        store = SQLiteSessionStore(tmp_path / "refusal.sqlite")
        try:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(
                OpenAIProvider(api_key="synthetic-key", transport=Transport()), default=True
            )
            app.register_agent(AgentSpec(name="hunter", model="example-model"))
            outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="hunter",
                    session_id="refusal",
                    messages=[Message.text("user", "hello")],
                    retry_policy=RetryPolicy(max_attempts=3, initial_delay_s=0),
                ),
            )
            stored = await store.load_events("refusal")
        finally:
            await store.close()
        return outcome, stored

    outcome, stored = asyncio.run(scenario())
    return calls, outcome, stored


def test_refusal_is_not_retried_and_reaches_the_run_outcome(tmp_path):
    calls, outcome, stored = run_openai(tmp_path)
    assert len(calls) == 1
    for events in (outcome.events, stored):
        assert not any(event.type is EventType.MODEL_RETRY for event in events)
        error = next(event for event in events if event.type is EventType.MODEL_ERROR)
        assert refusal_payload(error.payload) == REFUSAL
        assert error.payload["retryable"] is False
        assert error.payload["retry_disposition"] == "explicit_nonretryable"
        assert error.payload["provider_api_classification_reason"] == "recognized_identity"
    assert outcome.failure is not None
    assert outcome.failure.provider_refusal == "policy"
    assert outcome.failure.provider_refusal_code == "cyber_policy"
    assert outcome.failure.retryable is False


def refusal_inputs(**overrides):
    failure = ModelProviderError(
        "declined", provider="primary", retryable=False, provider_refusal=dict(REFUSAL)
    )
    inputs = {
        "failure": failure,
        "provider_name": "primary",
        "retry": retry_decision(
            policy=RetryPolicy(max_attempts=3),
            attempt=1,
            error="declined",
            status_code=None,
            retryable=False,
        ),
        "observation": FailoverObservation(
            provider_name="primary",
            caller_cancelled=False,
            completion_observed=False,
            provider_effect_observed=False,
            provider_operation_owned=False,
            cleanup_settled=True,
        ),
        "candidate_index": 0,
        "candidate_count": 2,
        "attempts_used": 1,
        "max_total_attempts": 20,
    }
    inputs.update(overrides)
    return inputs


def test_refusal_selects_the_next_target_without_local_retries():
    assert decide_model_failover(**refusal_inputs()).disposition is FailoverDisposition.SELECT_NEXT
    # The same failure without the refusal stays final on its own.
    inputs = refusal_inputs()
    inputs["failure"] = ModelProviderError("declined", provider="primary", retryable=False)
    decision = decide_model_failover(**inputs)
    assert decision.suppression is FailoverSuppression.NONRETRYABLE_OR_UNKNOWN


@pytest.mark.parametrize("overrides", [{"candidate_index": 1}, {"attempts_used": 20}])
def test_refusal_on_the_last_target_or_attempt_exhausts_the_chain(overrides):
    decision = decide_model_failover(**refusal_inputs(**overrides))
    assert decision.disposition is FailoverDisposition.EXHAUSTED


@pytest.mark.parametrize(
    "field,reason",
    [
        ("provider_effect_observed", FailoverSuppression.PROVIDER_EFFECT_OBSERVED),
        ("completion_observed", FailoverSuppression.COMPLETION_OBSERVED),
        ("caller_cancelled", FailoverSuppression.CANCELLATION),
    ],
)
def test_refusal_after_output_or_cancellation_does_not_fail_over(field, reason):
    inputs = refusal_inputs()
    inputs["observation"] = replace(inputs["observation"], **{field: True})
    assert decide_model_failover(**inputs).suppression is reason


def test_refusal_cannot_bypass_retry_suppression():
    inputs = refusal_inputs()
    inputs["retry"] = retry_decision(
        policy=RetryPolicy(max_attempts=3),
        attempt=1,
        error="declined",
        status_code=None,
        retryable=False,
        suppression=RetrySuppression.DEADLINE,
    )
    assert decide_model_failover(**inputs).suppression is FailoverSuppression.RETRY_SUPPRESSED


class RefusingProvider(_RecoveryProvider):
    async def stream(self, request):
        if self.name == "primary":
            self.requests.append(request)
            # No retry verdict: a refusal is final by itself.
            raise ModelProviderError("declined", provider=self.name, provider_refusal=dict(REFUSAL))
        async for event in super().stream(request):
            yield event


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("fallbacks", [1, 0])
def test_refusal_fails_over_to_the_configured_target(tmp_path, backend, fallbacks):
    async def scenario():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "failover.sqlite")
        )
        try:
            primary, backup = RefusingProvider("primary"), RefusingProvider("backup")
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(primary, default=True)
            app.register_provider(backup)
            app.register_agent(AgentSpec(name="agent", model="small"))
            policy = ModelFailoverPolicy(
                fallbacks=(ModelTarget(provider_name="backup", model="large"),)
            )
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="agent",
                        session_id="refusal-failover",
                        messages=[Message.text("user", "answer")],
                        retry_policy=RetryPolicy(max_attempts=3, initial_delay_s=0),
                        failover=policy if fallbacks else None,
                    )
                )
            ]
            return primary, backup, events
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    primary, backup, events = asyncio.run(scenario())
    # Never sent to the refusing model again.
    assert len(primary.requests) == 1
    assert not any(event.type is EventType.MODEL_RETRY for event in events)
    error = next(event for event in events if event.type is EventType.MODEL_ERROR)
    assert refusal_payload(error.payload) == REFUSAL
    if not fallbacks:
        assert backup.requests == []
        assert events[-1].type is EventType.SESSION_FAILED
        return
    assert len(backup.requests) == 1
    assert events[-1].type is EventType.SESSION_COMPLETED
    selected = [event for event in events if event.type is EventType.MODEL_FAILOVER_SELECTED]
    assert [event.payload["reason"] for event in selected] == ["initial", "fallback"]
    assert selected[-1].payload["provider"] == "backup"
    assert selected[-1].payload["previous_provider"] == "primary"


@pytest.mark.parametrize("answer", ["http", "stream"])
def test_gateway_refusal_fails_over_from_the_gateway(tmp_path, answer):
    calls = []

    def handle(request):
        calls.append(request)
        if answer == "stream":
            return sse({"error": gateway_refusal()})
        return httpx.Response(502, json={"error": gateway_refusal()})

    async def scenario():
        store = SQLiteSessionStore(tmp_path / "gateway-failover.sqlite")
        gateway = gateway_provider(handle)
        backup = _RecoveryProvider("backup")
        try:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(gateway, default=True)
            app.register_provider(backup)
            app.register_agent(AgentSpec(name="agent", model="example/model"))
            outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="agent",
                    session_id="gateway-failover",
                    messages=[Message.text("user", "answer")],
                    retry_policy=RetryPolicy(max_attempts=3, initial_delay_s=0),
                    failover=ModelFailoverPolicy(
                        fallbacks=(ModelTarget(provider_name="backup", model="large"),)
                    ),
                ),
            )
            return backup, outcome
        finally:
            await store.close()
            await gateway.aclose()

    backup, outcome = asyncio.run(scenario())
    assert len(calls) == 1
    assert len(backup.requests) == 1
    assert outcome.ok
    error = next(event for event in outcome.events if event.type is EventType.MODEL_ERROR)
    assert error.payload["provider_name"] == "cayu_gateway"
    assert error.payload["provider_error_code"] == "upstream_unavailable"
    assert refusal_payload(error.payload) == REFUSAL
    assert not any(event.type is EventType.MODEL_RETRY for event in outcome.events)
