from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests._session_provenance import fixture_session_invocation

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event
from cayu.observability import OpenTelemetryEventSink, otel
from cayu.providers import ModelStreamEvent
from cayu.runtime._approval_support import public_policy_denial_result
from cayu.sessions.records import Session, SessionStatus
from cayu.tools import (
    ApprovalFloorToolPolicy,
    StaticToolPolicy,
    TaintAwareToolPolicy,
    ToolEffect,
    ToolPolicyDecision,
)
from cayu.tools.policy import ToolPolicyRequest, ToolPolicyResult


class _Tool(Tool):
    def __init__(self, name: str, effect: ToolEffect) -> None:
        self.spec = ToolSpec(
            name=name,
            description=f"The {name} tool.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            effect=effect,
        )

    async def run(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content="done")


def _call(call_id: str, name: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(id=call_id, name=name, arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _sink(reader: InMemoryMetricReader | None) -> OpenTelemetryEventSink:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
    return OpenTelemetryEventSink(
        tracer=provider.get_tracer("test"),
        meter_provider=None if reader is None else MeterProvider(metric_readers=[reader]),
    )


def _points(reader: InMemoryMetricReader) -> dict[str, list[tuple[dict[str, Any], Any]]]:
    data = reader.get_metrics_data()
    found: dict[str, list[tuple[dict[str, Any], Any]]] = {}
    if data is None:
        return found
    for resource in data.resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                for point in metric.data.data_points:
                    value = getattr(point, "value", None)
                    if value is None:
                        value = (point.count, point.sum)
                    found.setdefault(metric.name, []).append((dict(point.attributes), value))
    return found


def _counts(reader: InMemoryMetricReader, name: str) -> dict[tuple, int]:
    return {
        tuple(sorted(attributes.items())): value
        for attributes, value in _points(reader).get(name, [])
        if value
    }


def _run_session(sink: OpenTelemetryEventSink) -> None:
    """One allowed call, one approved, one denied and one blocked by a taint policy."""

    app = CayuApp(enable_logging=False, event_sinks=[sink])
    app.register_provider(
        ScriptedModelProvider(
            [
                _call("send-1", "send_note"),
                _call("send-2", "send_note"),
                _call("read-1", "read_inbox"),
                _call("send-3", "post_reply"),
                [
                    ModelStreamEvent.text_delta("Done."),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        ),
        default=True,
    )
    policy = ApprovalFloorToolPolicy(
        {"send_note": "A person approves every note."},
        TaintAwareToolPolicy(
            taint_sources={"read_inbox": ["untrusted"]},
            protected_tools={"post_reply": ["untrusted"]},
            decision=ToolPolicyDecision.DENY,
        ),
    )
    app.register_agent(
        AgentSpec(name="assistant", model="scripted-model"),
        tools=[
            _Tool("send_note", ToolEffect.EXTERNAL),
            _Tool("read_inbox", ToolEffect.NONE),
            _Tool("post_reply", ToolEffect.EXTERNAL),
        ],
        tool_policy=policy,
    )

    async def resolve(events: list[Event], decision: ToolApprovalDecision) -> list[Event]:
        requested = next(e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        return [
            event
            async for event in app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="metrics",
                    approval_id=requested.payload["approval_id"],
                    tool_round_id=requested.payload["tool_round_id"],
                    tool_call_id=requested.payload["tool_call_id"],
                    decision=decision,
                )
            )
        ]

    async def scenario() -> list[Event]:
        first = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="metrics",
                    messages=[Message.text("user", "Handle the inbox.")],
                )
            )
        ]
        second = await resolve(first, ToolApprovalDecision.APPROVE)
        return await resolve(second, ToolApprovalDecision.DENY)

    events = asyncio.run(scenario())
    assert events[-1].type is EventType.SESSION_COMPLETED


def _labels(**values: str) -> tuple:
    names = {
        "agent": otel.GEN_AI_AGENT_NAME,
        "tool": otel.GEN_AI_TOOL_NAME,
        "effect": otel.CAYU_TOOL_EFFECT,
        "outcome": otel.CAYU_TOOL_OUTCOME,
        "approval": otel.CAYU_APPROVAL_OUTCOME,
        "policy": otel.CAYU_POLICY_NAME,
        "limit": otel.CAYU_LIMIT_NAME,
    }
    return tuple(sorted((names[key], value) for key, value in values.items()))


def test_a_session_counts_each_tool_call_approval_and_block_once() -> None:
    reader = InMemoryMetricReader()
    _run_session(_sink(reader))

    assert _counts(reader, otel.CAYU_TOOL_CALLS) == {
        _labels(agent="assistant", tool="send_note", effect="external", outcome="completed"): 1,
        _labels(agent="assistant", tool="send_note", outcome="denied"): 1,
        _labels(agent="assistant", tool="read_inbox", effect="none", outcome="completed"): 1,
        _labels(agent="assistant", tool="post_reply", effect="external", outcome="blocked"): 1,
    }
    assert _counts(reader, otel.CAYU_TOOL_APPROVALS) == {
        _labels(agent="assistant", tool="send_note", approval="requested"): 2,
        _labels(agent="assistant", tool="send_note", approval="approved"): 1,
        _labels(agent="assistant", tool="send_note", approval="denied"): 1,
    }
    assert _counts(reader, otel.CAYU_TOOL_POLICY_BLOCKS) == {
        _labels(agent="assistant", tool="post_reply", policy="taint_aware"): 1,
    }
    assert _counts(reader, otel.CAYU_LIMIT_REFUSALS) == {}
    # Five model calls.
    durations = _points(reader)[otel.GEN_AI_CLIENT_OPERATION_DURATION]
    assert sum(count for _, (count, _sum) in durations) == 5
    assert {attributes[otel.GEN_AI_OPERATION_NAME] for attributes, _ in durations} == {"chat"}
    # The scripted provider reports no usage, so no token counts.
    assert otel.GEN_AI_CLIENT_TOKEN_USAGE not in _points(reader)


def test_metrics_stay_off_without_a_meter_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    # Even a configured global provider is not used: the app has to pass one.
    monkeypatch.setattr("opentelemetry.metrics.get_meter_provider", lambda: provider)
    sink = _sink(None)
    _run_session(sink)

    assert _points(reader) == {}
    assert sink._metrics is None


def _events() -> list[Event]:
    session = "replayed"
    return [
        Event(type=EventType.SESSION_STARTED, session_id=session, agent_name="a", payload={}),
        Event(
            type=EventType.MODEL_STARTED,
            session_id=session,
            agent_name="a",
            payload={"provider": "anthropic", "model": "m", "step": 0},
        ),
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id=session,
            agent_name="a",
            payload={"usage_metrics": {"model": "m", "input_tokens": 7, "output_tokens": 3}},
        ),
        Event(
            type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
            session_id=session,
            agent_name="a",
            tool_name="send",
            payload={"tool_call_id": "c1"},
        ),
        Event(
            type=EventType.TOOL_CALL_APPROVED,
            session_id=session,
            agent_name="a",
            tool_name="send",
            payload={"tool_call_id": "c1"},
        ),
        Event(
            type=EventType.TOOL_CALL_STARTED,
            session_id=session,
            agent_name="a",
            tool_name="send",
            payload={"tool_call_id": "c1", "effect": "idempotent"},
        ),
        Event(
            type=EventType.TOOL_CALL_COMPLETED,
            session_id=session,
            agent_name="a",
            tool_name="send",
            payload={"tool_call_id": "c1"},
        ),
        Event(
            type=EventType.TOOL_CALL_BLOCKED,
            session_id=session,
            agent_name="a",
            tool_name="drop",
            payload={
                "tool_call_id": "c2",
                "denied_by": "tool_policy",
                "decision": "deny",
                "reason": "denied",
                "metadata": {"policy": "static"},
            },
        ),
        Event(
            type=EventType.TOOL_CALL_APPROVAL_EXPIRED,
            session_id=session,
            agent_name="a",
            tool_name="send",
            payload={"tool_call_id": "c3"},
        ),
        Event(
            type=EventType.TOOL_CALL_APPROVAL_DENIED,
            session_id=session,
            agent_name="a",
            tool_name="send",
            payload={"tool_call_id": "c3", "expired": True, "approval_required": True},
        ),
        Event(
            type=EventType.SESSION_LIMIT_REACHED,
            session_id=session,
            agent_name="a",
            payload={"limit": "tool_calls"},
        ),
        Event(type=EventType.SESSION_COMPLETED, session_id=session, payload={}),
    ]


def _drive(sink: OpenTelemetryEventSink, events: list[Event]) -> None:
    async def go() -> None:
        for event in events:
            await sink.emit(event)

    asyncio.run(go())


def test_a_duplicated_event_counts_once() -> None:
    reader = InMemoryMetricReader()
    sink = _sink(reader)
    events = _events()
    # At-least-once delivery: every event arrives twice, the second time right
    # after the first and again after the whole session.
    _drive(sink, [event for event in events for _ in range(2)] + events)

    assert _counts(reader, otel.CAYU_TOOL_CALLS) == {
        _labels(agent="a", tool="send", effect="idempotent", outcome="completed"): 1,
        _labels(agent="a", tool="drop", outcome="blocked"): 1,
        _labels(agent="a", tool="send", outcome="denied"): 1,
    }
    assert _counts(reader, otel.CAYU_TOOL_APPROVALS) == {
        _labels(agent="a", tool="send", approval="requested"): 1,
        _labels(agent="a", tool="send", approval="approved"): 1,
        # The expiry marker isn't counted; the denial that closes the call counts it.
        _labels(agent="a", tool="send", approval="expired"): 1,
    }
    assert _counts(reader, otel.CAYU_TOOL_POLICY_BLOCKS) == {
        _labels(agent="a", tool="drop", policy="static"): 1,
    }
    assert _counts(reader, otel.CAYU_LIMIT_REFUSALS) == {_labels(agent="a", limit="tool_calls"): 1}
    tokens = {
        attributes[otel.GEN_AI_TOKEN_TYPE]: value
        for attributes, value in _points(reader)[otel.GEN_AI_CLIENT_TOKEN_USAGE]
    }
    assert tokens == {"input": (1, 7), "output": (1, 3)}


def test_an_event_counted_before_its_span_can_open_still_traces_on_retry() -> None:
    reader = InMemoryMetricReader()
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    sink = OpenTelemetryEventSink(
        tracer=tracer_provider.get_tracer("test"),
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    events = _events()
    started, tool_started, tool_completed = events[0], events[5], events[6]
    # The terminal arrives before its session and start, then again in order.
    _drive(sink, [tool_completed, started, tool_started, tool_completed])

    assert [span.name for span in exporter.get_finished_spans()] == ["execute_tool send"]
    assert sum(_counts(reader, otel.CAYU_TOOL_CALLS).values()) == 1


def test_policy_label_falls_back_to_the_denial_source_for_a_non_name() -> None:
    reader = InMemoryMetricReader()
    sink = _sink(reader)
    _drive(
        sink,
        [
            Event(
                type=EventType.TOOL_CALL_BLOCKED,
                session_id="s",
                agent_name="a",
                tool_name="run",
                payload={
                    "tool_call_id": "c1",
                    "denied_by": "command_policy",
                    "decision": "deny",
                    "reason": "denied",
                    "metadata": {"policy": "rm -rf / was requested"},
                },
            ),
            Event(
                type=EventType.SESSION_LIMIT_REACHED,
                session_id="s",
                agent_name="a",
                payload={"limit": "not a limit"},
            ),
        ],
    )

    assert _counts(reader, otel.CAYU_TOOL_POLICY_BLOCKS) == {
        _labels(agent="a", tool="run", policy="command_policy"): 1,
    }
    assert _counts(reader, otel.CAYU_LIMIT_REFUSALS) == {_labels(agent="a", limit="_OTHER"): 1}


def test_cayu_policies_name_themselves_in_published_denials() -> None:
    request = ToolPolicyRequest(
        session=Session(
            id="s",
            agent_name="a",
            provider_name="fake",
            model="fake-model",
            invocation=fixture_session_invocation("s"),
            status=SessionStatus.RUNNING,
        ),
        agent=AgentSpec(name="a", model="fake-model"),
        tool_name="drop",
        tool_call_id="call_1",
        arguments={},
    )
    denied = asyncio.run(StaticToolPolicy(deny=["drop"]).authorize(request))
    assert denied.metadata == {"policy": "static"}

    taint = ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason="protected",
        metadata={"policy": "taint_aware", "taint_labels": ["untrusted"]},
    )
    # Where the rest of the metadata is withheld, the policy's name stays.
    published = public_policy_denial_result(secret_resolution_scope="dynamic", policy_result=taint)
    assert published.metadata == {"policy": "taint_aware"}


def test_mirrored_names_match_the_installed_semantic_conventions() -> None:
    gen_ai_attributes = pytest.importorskip(
        "opentelemetry.semconv._incubating.attributes.gen_ai_attributes"
    )
    gen_ai_metrics = pytest.importorskip("opentelemetry.semconv._incubating.metrics.gen_ai_metrics")
    error_attributes = pytest.importorskip("opentelemetry.semconv.attributes.error_attributes")

    assert otel.GEN_AI_AGENT_NAME == gen_ai_attributes.GEN_AI_AGENT_NAME
    assert otel.GEN_AI_TOKEN_TYPE == gen_ai_attributes.GEN_AI_TOKEN_TYPE
    assert otel.GEN_AI_TOOL_NAME == gen_ai_attributes.GEN_AI_TOOL_NAME
    assert otel.GEN_AI_OPERATION_NAME == gen_ai_attributes.GEN_AI_OPERATION_NAME
    assert otel.GEN_AI_PROVIDER_NAME == gen_ai_attributes.GEN_AI_PROVIDER_NAME
    assert otel.GEN_AI_REQUEST_MODEL == gen_ai_attributes.GEN_AI_REQUEST_MODEL
    assert otel.GEN_AI_RESPONSE_MODEL == gen_ai_attributes.GEN_AI_RESPONSE_MODEL
    assert otel.GEN_AI_CLIENT_TOKEN_USAGE == gen_ai_metrics.GEN_AI_CLIENT_TOKEN_USAGE
    assert otel.GEN_AI_CLIENT_OPERATION_DURATION == gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION
    assert otel.ERROR_TYPE == error_attributes.ERROR_TYPE
    assert error_attributes.ErrorTypeValues.OTHER.value == otel.ERROR_TYPE_OTHER


def _approval_round(session: str, decision: EventType) -> list[Event]:
    """A round with two calls that need approval and one allowed sibling."""

    calls = [("c1", "send", "require_approval"), ("c2", "post", "require_approval")]
    calls.append(("c3", "read", "allow"))
    events = [
        Event(
            type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
            session_id=session,
            agent_name="a",
            tool_name="send",
            payload={
                "tool_call_id": "c1",
                "approval": {
                    "tool_calls": [
                        {"tool_call_id": call, "tool_name": tool, "policy_decision": policy}
                        for call, tool, policy in calls
                    ]
                },
            },
        )
    ]
    for call, tool, policy in calls:
        required = policy == "require_approval"
        if decision == EventType.TOOL_CALL_APPROVED and not required:
            continue
        payload = {"tool_call_id": call}
        if decision == EventType.TOOL_CALL_APPROVAL_DENIED:
            payload["approval_required"] = required
        events.append(
            Event(
                type=decision, session_id=session, agent_name="a", tool_name=tool, payload=payload
            )
        )
    return events


def test_approvals_count_per_call_that_needed_one() -> None:
    reader = InMemoryMetricReader()
    _drive(
        _sink(reader),
        _approval_round("approved", EventType.TOOL_CALL_APPROVED)
        + _approval_round("denied", EventType.TOOL_CALL_APPROVAL_DENIED),
    )

    # One pause lists both gated calls; the allowed sibling skipped by the denial
    # is not an approval decision.
    assert _counts(reader, otel.CAYU_TOOL_APPROVALS) == {
        _labels(agent="a", tool="send", approval="requested"): 2,
        _labels(agent="a", tool="post", approval="requested"): 2,
        _labels(agent="a", tool="send", approval="approved"): 1,
        _labels(agent="a", tool="post", approval="approved"): 1,
        _labels(agent="a", tool="send", approval="denied"): 1,
        _labels(agent="a", tool="post", approval="denied"): 1,
    }


class _Collector:
    """A local OTLP/HTTP endpoint that keeps each request body by path."""

    def __init__(self) -> None:
        import http.server
        import threading

        received: dict[str, list[bytes]] = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.setdefault(self.path, []).append(body)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                return None

        self.received = received
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


_OTEL_VARIABLES = (
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_PROTOCOL",
    "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
    "OTEL_EXPORTER_OTLP_METRICS_PROTOCOL",
    "OTEL_SDK_DISABLED",
    "OTEL_TRACES_EXPORTER",
    "OTEL_METRICS_EXPORTER",
    "OTEL_SERVICE_NAME",
    "OTEL_RESOURCE_ATTRIBUTES",
)


@pytest.fixture
def otel_environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in _OTEL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_from_environment_is_none_without_an_endpoint(
    otel_environment: pytest.MonkeyPatch,
) -> None:
    assert OpenTelemetryEventSink.from_environment() is None
    otel_environment.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    otel_environment.setenv("OTEL_SDK_DISABLED", "true")
    assert OpenTelemetryEventSink.from_environment() is None
    otel_environment.delenv("OTEL_SDK_DISABLED")
    otel_environment.setenv("OTEL_TRACES_EXPORTER", "none")
    otel_environment.setenv("OTEL_METRICS_EXPORTER", "none")
    assert OpenTelemetryEventSink.from_environment() is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc"),
        ("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", "http/json"),
        ("OTEL_TRACES_EXPORTER", "console"),
    ],
)
def test_from_environment_refuses_a_transport_it_does_not_build(
    otel_environment: pytest.MonkeyPatch, name: str, value: str
) -> None:
    otel_environment.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    otel_environment.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        OpenTelemetryEventSink.from_environment()


def test_from_environment_reads_each_enabled_signals_own_protocol(
    otel_environment: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    otel_environment.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    otel_environment.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    otel_environment.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/protobuf")
    otel_environment.setenv("OTEL_METRICS_EXPORTER", "none")
    # Traces override the general protocol; metrics are off, so their protocol isn't read.
    sink = OpenTelemetryEventSink.from_environment()
    assert sink is not None
    asyncio.run(sink.aclose())
    otel_environment.delenv("OTEL_METRICS_EXPORTER")
    with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_PROTOCOL"):
        OpenTelemetryEventSink.from_environment()


def test_from_environment_exports_traces_and_counts_with_the_resource(
    otel_environment: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    collector = _Collector()
    try:
        otel_environment.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector.endpoint)
        otel_environment.setenv("OTEL_SERVICE_NAME", "example-agent")
        otel_environment.setenv("OTEL_RESOURCE_ATTRIBUTES", "deployment.environment=test")
        sink = OpenTelemetryEventSink.from_environment()
        assert sink is not None
        _run_session(sink)
        # Closing the sink flushes its providers, as the app does when it closes;
        # a second close does nothing.
        asyncio.run(sink.aclose())
        asyncio.run(sink.aclose())
    finally:
        collector.close()

    def resource(attributes: Any) -> dict[str, str]:
        return {item.key: item.value.string_value for item in attributes}

    traces = [
        ExportTraceServiceRequest.FromString(body) for body in collector.received["/v1/traces"]
    ]
    spans = [
        (resource(spans.resource.attributes), span.name)
        for request in traces
        for spans in request.resource_spans
        for scope in spans.scope_spans
        for span in scope.spans
    ]
    assert spans
    assert all(
        found["service.name"] == "example-agent" and found["deployment.environment"] == "test"
        for found, _ in spans
    )
    metrics = [
        ExportMetricsServiceRequest.FromString(body) for body in collector.received["/v1/metrics"]
    ]
    names = {
        metric.name
        for request in metrics
        for resource_metrics in request.resource_metrics
        if resource(resource_metrics.resource.attributes)["service.name"] == "example-agent"
        for scope in resource_metrics.scope_metrics
        for metric in scope.metrics
    }
    assert {otel.CAYU_TOOL_CALLS, otel.CAYU_TOOL_APPROVALS, otel.CAYU_TOOL_POLICY_BLOCKS} <= names
