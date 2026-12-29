"""`RetryPolicy.retry_on_error_codes`: a named provider error code wins over its verdict."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from tests._session_provenance import fixture_session_invocation
from tests.core._provider_error_cases import (
    ADAPTERS,
    BODY,
    CODE,
    ODD_GATEWAY_ERRORS,
    STATUSES,
    WIRE,
    FailsToClose,
    answers,
    build,
    cases,
    observe,
    provider_for,
    refused,
    sse,
)
from tests.core.test_bedrock_error_origin import _Client as BedrockClient
from tests.core.test_bedrock_error_origin import _sdk_error
from tests.core.test_openai_subscription_provider import StaticSubscriptionAuth
from tests.core.test_vertex_provider import FakeCredentials

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation, RunLimits
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.context.base import CompactionRequest, ModelCompactor
from cayu.providers import (
    BedrockProvider,
    GatewayProvider,
    OpenAISubscriptionProvider,
    VertexProvider,
)
from cayu.providers._http import stream_sse_json_events
from cayu.providers._retry_codes import (
    OTHER_RECOVERY_ERROR_CODES,
    policy_retryable_error_code,
)
from cayu.providers.base import (
    ModelContextOverflowError,
    ModelProvider,
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
    ModelStreamEventType,
)
from cayu.providers.openai import OpenAIAPIError, OpenAIProtocolError
from cayu.providers.retry_policy import RetryErrorCode, RetryPolicy
from cayu.runtime._execution_profile_admission import model_finalization_material
from cayu.runtime._model_errors import (
    copy_model_provider_error_control,
    model_provider_error_from_payload,
)
from cayu.runtime.retry_policy import (
    RetryDisposition,
    RetryReason,
    RetrySuppression,
    classify_retryable_error,
    retry_decision,
)
from cayu.sessions.records import Session
from cayu.storage import SQLiteSessionStore

NAMED = RetryErrorCode(code=CODE, status_code=403)


def policy(*codes: RetryErrorCode, **fields) -> RetryPolicy:
    return RetryPolicy(
        **{"initial_delay_s": 0.0, "jitter_s": 0.0, "retry_on_error_codes": codes, **fields}
    )


def decide(retry_policy: RetryPolicy, **fields):
    return retry_decision(
        **{
            "policy": retry_policy,
            "attempt": 1,
            "error": "provider failed",
            "status_code": 403,
            "retryable": False,
            "error_code": CODE,
            **fields,
        }
    )


async def run(provider, responses, retry_policy, *, store=None, app_options=None, **request):
    calls: list[httpx.Request] = []

    def handler(sent: httpx.Request) -> httpx.Response:
        calls.append(sent)
        return responses[min(len(calls), len(responses)) - 1]()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider.transport._client._client = client
        app = CayuApp(enable_logging=False, session_store=store, **(app_options or {}))
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="test-model"))
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="coded",
                    messages=[Message.text("user", "hello")],
                    retry_policy=retry_policy,
                    **request,
                )
            )
        ]
    return calls, events


def of(events, event_type):
    return [event for event in events if event.type is event_type]


PATHS = [("responses", True), ("chat", True)]
OTHER_PATHS = [*PATHS, ("responses", False)]


@pytest.mark.parametrize(("kind", "streaming"), PATHS)
def test_named_code_retries_a_passed_through_403(tmp_path, kind, streaming):
    async def scenario():
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        try:
            calls, events = await run(
                build(kind, streaming),
                [refused(), lambda: answers(kind, streaming)],
                policy(NAMED),
                store=store,
            )
            return calls, events, await store.load_events("coded")
        finally:
            await store.close()

    calls, events, stored = asyncio.run(scenario())
    assert len(calls) == 2
    assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
    for observed in (events, stored):
        (retry,) = of(observed, EventType.MODEL_RETRY)
        assert retry.payload["matched_error_code"] == CODE
        assert retry.payload["reason"] == "error_code"
        assert retry.payload["status_code"] == 403
        assert retry.payload["provider_retryable"] is False
        (error,) = of(observed, EventType.MODEL_ERROR)
        assert error.payload["matched_error_code"] == CODE
        assert error.payload["provider_error_code"] == CODE


@pytest.mark.parametrize(("kind", "streaming"), OTHER_PATHS)
@pytest.mark.parametrize(
    ("retry_policy", "answer"),
    [
        pytest.param(policy(), refused(), id="no-code-named"),
        pytest.param(policy(retry_on_status_codes=(403,)), refused(), id="status-only"),
        pytest.param(policy(NAMED), refused(body=None), id="error-without-code"),
        pytest.param(policy(RetryErrorCode(code="upstream")), refused(), id="not-a-prefix"),
        pytest.param(
            policy(RetryErrorCode(code=CODE, status_code=401)), refused(), id="other-status"
        ),
    ],
)
def test_other_refusals_stay_final(kind, streaming, retry_policy, answer):
    calls, events = asyncio.run(run(build(kind, streaming), [answer], retry_policy))
    assert len(calls) == 1
    assert not of(events, EventType.MODEL_RETRY)
    assert events[-1].type is EventType.SESSION_FAILED
    assert "matched_error_code" not in of(events, EventType.MODEL_ERROR)[0].payload


def test_attempt_limit_and_retry_after_apply():
    calls, events = asyncio.run(
        run(
            build("responses"),
            [refused(**{"retry-after": "30"})],
            policy(NAMED, max_attempts=3, max_delay_s=0.01),
        )
    )
    assert len(calls) == 3
    retries = of(events, EventType.MODEL_RETRY)
    # The server's 30 seconds, held to the policy's max_delay_s.
    assert [event.payload["delay_seconds"] for event in retries] == [0.01, 0.01]
    last = of(events, EventType.MODEL_ERROR)[-1].payload
    assert last["retry_disposition"] == "configured_attempt_exhaustion"
    assert last["matched_error_code"] == CODE
    assert events[-1].type is EventType.SESSION_FAILED


def test_each_retry_reserves_budget():
    limits = BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("0.0025"),
                pricing=PriceBook(
                    prices=(
                        ModelPrice.fixed(
                            provider_name="openai",
                            model="test-model",
                            input_per_million=1,
                            output_per_million=1,
                        ),
                    )
                ),
                reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
            ),
        )
    )
    calls, events = asyncio.run(
        run(
            build("responses"),
            [refused(), lambda: answers("responses", True)],
            policy(NAMED),
            app_options={"budget_policy": limits},
        )
    )
    assert len(calls) == 2
    assert len(of(events, EventType.BUDGET_RESERVED)) == 2


def test_time_budget_and_ordinary_reason_are_kept_for_a_rate_limit():
    named = policy(RetryErrorCode(code="slow_down"), max_retry_elapsed_s=10.0)
    fields = {"status_code": 429, "retryable": True, "error_code": "slow_down"}
    decision = decide(named, elapsed_s=1.0, **fields)
    assert (decision.reason, decision.matched_error_code) == (RetryReason.HTTP_STATUS, "slow_down")
    assert decide(named, elapsed_s=10.0, **fields).retry is False
    # The same holds when only the code makes the status retryable.
    refused_429 = {**fields, "retryable": False}
    assert decide(named, elapsed_s=1.0, **refused_429).reason is RetryReason.ERROR_CODE
    assert decide(named, elapsed_s=10.0, **refused_429).retry is False


def test_a_rate_limit_message_keeps_the_time_budget_when_only_the_code_allowed_the_retry():
    named = policy(NAMED, max_retry_elapsed_s=10.0)
    for elapsed_s, retried in ((1.0, True), (10.0, False)):
        decision = decide(named, error="Rate limit reached", elapsed_s=elapsed_s)
        assert (decision.reason, decision.retry) == (RetryReason.ERROR_CODE, retried)
        assert decision.matched_error_code == CODE
    assert decide(named, elapsed_s=10.0).retry


def test_code_without_status_matches_any_status_and_an_unclassified_error():
    named = policy(RetryErrorCode(code=CODE), max_attempts=5)
    for status in (400, 403, None):
        assert decide(named, status_code=status).retry
    unclassified = decide(
        named, attempt=4, status_code=None, retryable=None, unknown_provider_error=True
    )
    # Not held to max_unknown_attempts: the caller said what the error is.
    assert unclassified.retry
    # A status in the message is not the provider's typed status.
    assert not decide(policy(NAMED), status_code=None, error="HTTP 403").retry
    assert classify_retryable_error(
        policy=named, error="failed", status_code=403, retryable=False, error_code=CODE
    ) == (RetryReason.ERROR_CODE, 403)


@pytest.mark.parametrize("suppression", list(RetrySuppression))
def test_named_code_never_overrides_runtime_authority(suppression):
    decision = decide(policy(NAMED), suppression=suppression)
    assert decision.retry is False
    assert decision.disposition is RetryDisposition.SUPPRESSED
    assert decision.matched_error_code is None


@pytest.mark.parametrize("code", sorted(OTHER_RECOVERY_ERROR_CODES | {"insufficient_quota"}))
def test_final_codes_are_not_retried_when_named(code):
    decision = decide(policy(RetryErrorCode(code=code)), error_code=code)
    assert (decision.retry, decision.matched_error_code) == (False, None)


def test_quota_message_is_final_whatever_the_code():
    assert not decide(policy(NAMED), error="You exceeded your current quota").retry


def failure(*, refused: bool | None = True, **fields) -> ModelProviderError:
    error = ModelProviderError(
        "failed", provider="fake", status_code=403, error_code=CODE, retryable=False, **fields
    )
    error._request_refused = refused
    return error


def through_payload(error: ModelProviderError) -> ModelProviderError | None:
    event = ModelStreamEvent.error("failed", cause=error)
    return model_provider_error_from_payload(event.payload, fallback_provider="fake")


def test_only_a_refusal_with_no_recovery_of_its_own_offers_its_code():
    assert policy_retryable_error_code(failure()) == CODE
    for unproven in (failure(refused=None), failure(refused=False), RuntimeError("failed")):
        assert policy_retryable_error_code(unproven) is None
    overflow = ModelContextOverflowError("too long", provider="fake", error_code=CODE)
    overflow._request_refused = True
    for other in (
        overflow,
        failure(limit_refusal={"provider_limit_scope": "organization"}),
        failure(error_type="insufficient_quota"),
        failure(
            provider_refusal={
                "provider_refusal": "policy",
                "provider_refusal_code": "cyber_policy",
            }
        ),
    ):
        assert policy_retryable_error_code(other) is None


def test_evidence_survives_a_copy_and_an_event_payload_and_is_not_an_error_field():
    for rebuild in (copy_model_provider_error_control, through_payload):
        assert policy_retryable_error_code(rebuild(failure())) == CODE
        for unproven in (None, False):
            assert policy_retryable_error_code(rebuild(failure(refused=unproven))) is None
    assert "request_refused" not in failure().error_payload_fields()


# ---- The table: how the error arrived, by adapter ----


def answer_as(kind: str, arrival: str):
    """One failed answer on the wire, and the code it offers a retry policy."""
    if arrival == "http error":
        return refused(), CODE
    if arrival == "http error, close fails":
        return (
            lambda: httpx.Response(
                403,
                headers={"content-type": "application/json"},
                stream=FailsToClose(json.dumps(BODY).encode()),
            ),
            None,
        )
    wire = WIRE[kind]
    if arrival == "response.failed first":
        return lambda: sse(wire["failed"]), None
    before = [] if arrival == "error first in the stream" else wire[arrival.removeprefix("after ")]
    return lambda: sse(*before, wire["error"]), None


ARRIVALS = [
    "http error",
    "http error, close fails",
    "error first in the stream",
    "after tool fragment",
    "after reasoning",
    "after text",
]


async def last_error(provider, answer, *, step_key=None) -> ModelProviderError | None:
    """The error the runtime rebuilds from an adapter's last event."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: answer())) as client:
        provider.transport._client._client = client
        request = ModelRequest(
            model="test-model", messages=[Message.text("user", "hello")], step_key=step_key
        )
        events = [event async for event in provider.stream(request)]
    assert events[-1].type is ModelStreamEventType.ERROR, events
    return model_provider_error_from_payload(events[-1].payload, fallback_provider="fake")


@pytest.mark.parametrize(
    ("adapter", "arrival"),
    [
        *(
            (adapter, arrival)
            for adapter in ("responses", "chat", "anthropic")
            for arrival in ARRIVALS
        ),
        ("responses", "response.failed first"),
    ],
)
def test_only_an_http_refusal_offers_its_code(adapter, arrival):
    answer, expected = answer_as(adapter, arrival)
    error = asyncio.run(last_error(provider_for(adapter), answer))
    assert error is not None
    assert policy_retryable_error_code(error) == expected


REFUSING_STATUSES = {400, 401, 402, 403, 404, 429}


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("status", STATUSES)
def test_only_a_status_that_refuses_a_streamed_request_offers_its_code(adapter, status):
    """A proxy can answer the others, and any status of a request that does not stream,
    after the model ran. A Gateway's status proves nothing without its own code."""
    error = asyncio.run(last_error(provider_for(adapter), refused(status)))
    assert error is not None and error.error_code == CODE
    proves = status in REFUSING_STATUSES and adapter in {"responses", "chat", "anthropic"}
    assert policy_retryable_error_code(error) == (CODE if proves else None)


RECORDED = json.loads(
    (Path(__file__).parents[1] / "fixtures/provider_errors_without_named_codes.json").read_text()
)


def summary(seen: dict) -> list:
    adapter, first = seen["adapter"], seen["published"][0]
    return [
        adapter.get("error_type"),
        adapter.get("status_code"),
        adapter.get("retry_after_s"),
        adapter.get("retryable"),
        first["provider_retryable"],
        first["retry_disposition"],
        first.get("provider_error_code"),
        seen["requests"],
        sorted(first),
    ]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_without_named_codes_every_error_keeps_its_recorded_outcome(adapter):
    """The fixture was recorded from the source before named codes existed."""
    seen = {
        f"{name}: {case}": summary(asyncio.run(observe(name, answer)))
        for name, case, answer in cases()
        if name == adapter
    }
    # Only these streams produced output before failing. They now carry
    # accounting evidence in addition to their original retry diagnostics.
    marked = {f"{name}: after text" for name in ("chat", "anthropic", "gateway", "responses")}
    marked.update({"chat: after reasoning", "gateway: after reasoning"})

    def expected_fields(case, fields):
        names = RECORDED["published_fields"][fields]
        return sorted([*names, "output_before_failure"]) if case in marked else names

    assert seen == {
        case: [*outcome, expected_fields(case, fields)]
        for case, (*outcome, fields) in RECORDED["cases"].items()
        if case.split(": ")[0] == adapter
    }


@pytest.mark.parametrize("status", [403, 429, 503])
@pytest.mark.parametrize("odd", ODD_GATEWAY_ERRORS)
def test_an_odd_gateway_error_is_classified_as_without_named_codes(odd, status):
    answer = refused(status, {"error": ODD_GATEWAY_ERRORS[odd]}, **{"retry-after": "7"})
    fields = {"max_attempts": 2, "max_delay_s": 0.001}
    named = policy(*(RetryErrorCode(code=code) for code in (CODE, "429", "a")), **fields)
    seen = asyncio.run(observe("gateway", answer, named))
    assert seen == asyncio.run(observe("gateway", answer, policy(**fields)))
    assert seen["adapter"]["status_code"] == status
    assert seen["adapter"]["retry_after_s"] == 7


def test_vertex_supplies_the_evidence_and_bedrock_and_the_subscription_do_not():
    """Without evidence from the adapter, a named code changes nothing."""

    async def last(provider, model, client=None):
        if client is not None:
            provider.transport._client._client = client
        request = ModelRequest(model=model, messages=[Message.text("user", "hello")])
        event = [event async for event in provider.stream(request)][-1]
        assert event.type is ModelStreamEventType.ERROR
        return event.payload.get("request_refused")

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: refused()())
        ) as client:
            vertex = VertexProvider(project_id="demo-project", credentials=FakeCredentials())
            subscription = OpenAISubscriptionProvider(auth=StaticSubscriptionAuth())
            bedrock = BedrockProvider(client=BedrockClient(_sdk_error(status=403)))
            return (
                await last(vertex, "claude-sonnet-4-6", client),
                await last(subscription, "gpt-5.4", client),
                await last(bedrock, "anthropic.claude-test"),
            )

    assert asyncio.run(scenario()) == (True, None, None)


def test_a_read_that_is_refused_says_nothing_about_the_request():
    """A background response is reread with GET; the request had already been accepted."""

    async def scenario(method):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: refused()())
        ) as client:
            events = stream_sse_json_events(
                client=client,
                method=method,
                url="https://gateway.example/v1/responses",
                headers={},
                payload={},
                timeout_s=1.0,
                transport_idle_timeout_s=1.0,
                protocol_idle_timeout_s=1.0,
                semantic_progress_timeout_s=1.0,
                absolute_stream_timeout_s=1.0,
                request_label="Example",
                response_label="Example",
                api_error=OpenAIAPIError,
                protocol_error=OpenAIProtocolError,
                error_response_text=lambda response: "refused",
            )
            with pytest.raises(ModelProviderError) as caught:
                [event async for event in events]
            return caught.value._request_refused

    assert asyncio.run(scenario("POST")) is True
    assert asyncio.run(scenario("GET")) is False


GATEWAY_CODES = {
    "gateway_unavailable": True,
    "capacity_exhausted": True,
    "admission_stale": True,
    "rate_limited": False,
    "upstream_overloaded": False,
    "outcome_unknown": False,
    "upstream_unavailable": False,
    None: False,
}


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize("arrived", ["in the stream", 403, 429, 503])
@pytest.mark.parametrize("own", GATEWAY_CODES)
@pytest.mark.parametrize("supplier", [None, "supplier_busy"])
def test_the_gateways_own_code_says_whether_a_request_may_have_run(keyed, arrived, own, supplier):
    error = {"message": "x", "retryable": False}
    if own is not None:
        error["code"] = own
    if supplier is not None:
        error["upstream_code"] = supplier
    in_stream = arrived == "in the stream"
    answer = (lambda: sse({"error": error})) if in_stream else refused(arrived, {"error": error})
    provider = GatewayProvider(base_url="https://gateway.example/v1", api_key="fake")
    failed = asyncio.run(last_error(provider, answer, step_key="step" if keyed else None))
    assert failed is not None and failed.error_code == own
    ran_nothing = GATEWAY_CODES[own] and not in_stream
    assert policy_retryable_error_code(failed) == (own if ran_nothing else None)


# ---- The surfaces ---------------------------------------------------------------------


@pytest.mark.parametrize("arrival", ARRIVALS)
def test_model_step_retries_only_a_refusal(arrival):
    answer, expected = answer_as("chat", arrival)
    calls, events = asyncio.run(
        run(build("chat"), [answer, lambda: answers("chat", True)], policy(NAMED))
    )
    assert len(calls) == (2 if expected else 1)
    # The evidence is the runtime's own; no event carries it.
    assert "request_refused" not in json.dumps([event.model_dump(mode="json") for event in events])


@pytest.mark.parametrize("arrival", ARRIVALS)
def test_compaction_retries_only_a_refusal(arrival):
    answer, expected = answer_as("chat", arrival)
    responses = [answer, lambda: answers("chat", True)]
    calls = []

    def handler(sent):
        calls.append(sent)
        return responses[len(calls) - 1]()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = build("chat")
            provider.transport._client._client = client
            return await ModelCompactor(
                provider=provider, model="test-model", retry_policy=policy(NAMED)
            ).compact(
                CompactionRequest(
                    session=Session(
                        id="s",
                        agent_name="assistant",
                        provider_name="chat",
                        model="test-model",
                        invocation=fixture_session_invocation("s"),
                    ),
                    agent=AgentSpec(name="assistant", model="test-model"),
                    messages=[Message.text("user", "old request")],
                )
            )

    if expected:
        assert asyncio.run(scenario()).summary == "Done."
    else:
        with pytest.raises(ModelProviderError):
            asyncio.run(scenario())
    assert len(calls) == (2 if expected else 1)


@pytest.mark.parametrize("evidence", [True, None])
def test_a_raised_refusal_needs_the_same_evidence(evidence):
    class Provider(ModelProvider):
        name = "fake"
        calls = 0

        async def stream(self, request):
            self.calls += 1
            if self.calls == 1:
                raise failure(refused=evidence)
            yield ModelStreamEvent.text_delta("Done.")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})

    async def scenario():
        provider = Provider()
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="test-model"))
        request = RunRequest(
            agent_name="assistant",
            messages=[Message.text("user", "hello")],
            retry_policy=policy(NAMED),
        )
        async for _ in app.run(request):
            pass
        return provider.calls

    assert asyncio.run(scenario()) == (2 if evidence else 1)


def test_policy_without_codes_serializes_and_fingerprints_as_before():
    fields = {
        "max_attempts",
        "max_unknown_attempts",
        "initial_delay_s",
        "max_delay_s",
        "max_retry_elapsed_s",
        "backoff_multiplier",
        "jitter_s",
        "retry_on_status_codes",
        "retry_on_timeout",
        "retry_on_connection_error",
        "retry_on_rate_limit",
    }
    assert set(RetryPolicy().model_dump(mode="json")) == fields
    assert set(RetryPolicy(retry_on_error_codes=()).model_dump()) == fields
    material = model_finalization_material(
        max_steps=None, limits=RunLimits(), retry_policy=RetryPolicy()
    )
    assert set(material["retry_policy"]) == fields
    assert "matched_error_code" not in decide(policy()).model_dump(mode="json")

    named = policy(NAMED)
    assert named.model_dump(mode="json")["retry_on_error_codes"] == [
        {"code": CODE, "status_code": 403}
    ]
    assert RetryPolicy.model_validate_json(named.model_dump_json()) == named


@pytest.mark.parametrize(
    "fields", [{"code": ""}, {"code": " x"}, {"code": 7}, {"code": "x", "status_code": 99}]
)
def test_invalid_codes_are_rejected(fields):
    with pytest.raises(ValidationError):
        RetryErrorCode(**fields)
