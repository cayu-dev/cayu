from __future__ import annotations

import asyncio
import importlib
import os
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime
from types import ModuleType
from typing import Any

from cayu.events import Event, EventType, copy_event, event_durable_sequence
from cayu.observability.events import EventSink, _EventSinkDelivery
from cayu.observability.timing import RuntimeTimingRecord, ToolRoundTiming
from cayu.runtime._event_projection import project_runtime_event, public_event_sequence
from cayu.runtime.stop_policy import StopLimit
from cayu.tools.base import ToolEffect
from cayu.tools.outcomes import tool_call_held
from cayu.tools.policy import policy_name_from_metadata
from cayu.tools.result_projection import (
    tool_result_projection_suppresses_result_content,
)
from cayu.vaults.redaction import SecretRedactor

# GenAI attribute and metric names, mirrored as plain strings from the OpenTelemetry
# GenAI semantic conventions so the sink does not import (or couple to the version of)
# `opentelemetry-semantic-conventions`, whose GenAI module is marked as moved to its
# own repository. A test compares them with the installed package.
GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS = "gen_ai.usage.cache_creation.input_tokens"
GEN_AI_USAGE_REASONING_OUTPUT_TOKENS = "gen_ai.usage.reasoning.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_TOKEN_TYPE = "gen_ai.token.type"
ERROR_TYPE = "error.type"
ERROR_TYPE_OTHER = "_OTHER"
# GenAI client metrics, with the units the conventions give them.
GEN_AI_CLIENT_TOKEN_USAGE = "gen_ai.client.token.usage"
GEN_AI_CLIENT_OPERATION_DURATION = "gen_ai.client.operation.duration"

# Cayu metrics (no GenAI equivalent). Each is a counter; labels are names the
# application declared, the tool's declared effect, and a closed outcome.
CAYU_TOOL_CALLS = "cayu.tool.calls"
CAYU_TOOL_APPROVALS = "cayu.tool.approvals"
CAYU_TOOL_POLICY_BLOCKS = "cayu.tool.policy_blocks"
CAYU_LIMIT_REFUSALS = "cayu.limit.refusals"
CAYU_TOOL_EFFECT = "cayu.tool.effect"
CAYU_TOOL_OUTCOME = "cayu.tool.outcome"
CAYU_APPROVAL_OUTCOME = "cayu.approval.outcome"
CAYU_POLICY_NAME = "cayu.policy.name"
CAYU_LIMIT_NAME = "cayu.limit.name"

# cayu-specific span attributes (no GenAI equivalent).
CAYU_SESSION_ID = "cayu.session.id"
CAYU_AGENT_NAME = "cayu.agent.name"
CAYU_ENVIRONMENT_NAME = "cayu.environment.name"
CAYU_MODEL_STEP = "cayu.model.step"
CAYU_TOOL_DENIED_BY = "cayu.tool.denied_by"
CAYU_TOOL_POLICY_DECISION = "cayu.tool.policy_decision"
CAYU_TOOL_RESULT_PROJECTION_STATUS = "cayu.tool_result.projection.status"
CAYU_TOOL_RESULT_PROJECTION_POLICY_ID = "cayu.tool_result.projection.policy_id"
CAYU_TOOL_RESULT_ORIGINAL_BYTES = "cayu.tool_result.original_bytes"
CAYU_TOOL_RESULT_PROJECTED_BYTES = "cayu.tool_result.projected_bytes"
CAYU_TOOL_RESULT_ORIGINAL_TOKEN_ESTIMATE = "cayu.tool_result.original_token_estimate"
CAYU_TOOL_RESULT_PROJECTED_TOKEN_ESTIMATE = "cayu.tool_result.projected_token_estimate"
CAYU_TOOL_RESULT_TOKEN_ESTIMATION_METHOD = "cayu.tool_result.token_estimation_method"
CAYU_TOOL_RESULT_ARTIFACT_ID = "cayu.tool_result.artifact_id"
CAYU_TOOL_RESULT_ARTIFACT_SHA256 = "cayu.tool_result.artifact_sha256"
CAYU_TOOL_RESULT_PROJECTION_FAILURE_TYPE = "cayu.tool_result.projection.failure_type"
CAYU_ARTIFACT_WRITE_SETTLEMENT_STATUS = "cayu.artifact_write.settlement.status"
CAYU_ARTIFACT_WRITE_SETTLEMENT_OPERATION_ID = "cayu.artifact_write.settlement.operation_id"
CAYU_ARTIFACT_WRITE_SETTLEMENT_ARTIFACT_ID = "cayu.artifact_write.settlement.artifact_id"
CAYU_ARTIFACT_WRITE_SETTLEMENT_STORE_IDENTITY = (
    "cayu.artifact_write.settlement.store_identity_sha256"
)
CAYU_ARTIFACT_WRITE_SETTLEMENT_PHASE = "cayu.artifact_write.settlement.phase"
CAYU_ARTIFACT_WRITE_SETTLEMENT_OBSERVATION = "cayu.artifact_write.settlement.observation"
CAYU_ARTIFACT_WRITE_SETTLEMENT_ELAPSED_MS = "cayu.artifact_write.settlement.elapsed_ms"
# Marks a span force-closed without its own completion event (e.g. an in-flight
# model/tool span when the session was interrupted) so it is not mistaken for a
# clean success.
CAYU_INCOMPLETE = "cayu.incomplete"

DEFAULT_TRACER_NAME = "cayu"
# Safety net against unbounded growth if the runtime ever fails to emit a terminal
# event for a session (e.g. a bare task cancellation). The real fix is runtime-side.
_MAX_OPEN_SESSIONS = 10_000
# At-least-once event fan-out can replay a span event after another sink fails.
# Keep recent identities bounded while covering ordinary in-process retry bursts.
_MAX_RECENT_EVENT_IDENTITIES = 100_000
_MAX_RECENT_TIMING_CONTEXTS = 10_000
# Timing records waiting for their session/tool span contexts.
_MAX_PENDING_TIMING_RECORDS = 1_000

_OPERATION_CHAT = "chat"
_OPERATION_EXECUTE_TOOL = "execute_tool"

_SESSION_START_EVENTS = frozenset({EventType.SESSION_STARTED, EventType.SESSION_RESUMED})
_SESSION_END_EVENTS = frozenset(
    {
        EventType.SESSION_COMPLETED,
        EventType.SESSION_FAILED,
        EventType.SESSION_INTERRUPTED,
    }
)
# Tool-call events that terminate a tool span with a non-success outcome. Most close
# a preceding TOOL_CALL_STARTED span. A canonical policy BLOCKED event may instead be
# terminal-only when a planned denial is resumed beside an approved sibling; the sink
# synthesizes that denial observation rather than dropping it from tracing.
_TOOL_CALL_ERROR_EVENTS = frozenset(
    {
        EventType.TOOL_CALL_FAILED,
        EventType.TOOL_CALL_BLOCKED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
    }
)
# Tool terminal event -> cayu.tool.outcome.
_TOOL_CALL_OUTCOMES: dict[str, str] = {
    EventType.TOOL_CALL_COMPLETED: "completed",
    EventType.TOOL_CALL_FAILED: "failed",
    EventType.TOOL_CALL_BLOCKED: "blocked",
    EventType.TOOL_CALL_APPROVAL_DENIED: "denied",
}
# Approvals count per call that needed one. A round pauses on one
# APPROVAL_REQUESTED listing every call (each with its policy decision); then each
# call that required approval gets its own APPROVED, or an APPROVAL_DENIED with
# approval_required=true (and expired=true when the approval ran out). Allowed
# siblings of a denied round are skipped with approval_required=false.
_APPROVAL_EVENTS = frozenset(
    {
        EventType.TOOL_CALL_APPROVAL_REQUESTED,
        EventType.TOOL_CALL_APPROVED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
    }
)
_STOP_LIMITS = frozenset(limit.value for limit in StopLimit)
_TOOL_EFFECTS = frozenset(effect.value for effect in ToolEffect)
_METRIC_EVENT_TYPES = frozenset(
    {*_TOOL_CALL_OUTCOMES, *_APPROVAL_EVENTS, EventType.SESSION_LIMIT_REACHED}
)
_TRACED_EVENT_TYPES = frozenset(
    {
        *_SESSION_START_EVENTS,
        *_SESSION_END_EVENTS,
        *_TOOL_CALL_ERROR_EVENTS,
        EventType.MODEL_STARTED,
        EventType.MODEL_COMPLETED,
        EventType.MODEL_ERROR,
        EventType.MODEL_AUXILIARY_ATTEMPT_STARTED,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
        EventType.TOOL_CALL_STARTED,
        EventType.TOOL_CALL_COMPLETED,
    }
)


def _import_otel(module_name: str) -> ModuleType | Any:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        # Only remap to the optional-dependency hint when the OpenTelemetry module
        # (or an ancestor of it) is absent. A deeper/unrelated missing module must
        # surface as its own error rather than be masked.
        if not (missing == module_name or module_name.startswith(f"{missing}.")):
            raise
        raise RuntimeError(
            "OpenTelemetryEventSink requires the optional OpenTelemetry packages. "
            "Install them with `pip install cayu[otel]`."
        ) from exc


# The OTLP transport `from_environment()` builds: the specification's default
# protocol, and the exporter the `otel` extra installs.
_OTLP_PROTOCOL = "http/protobuf"


def _require_http_protocol(signal: str) -> None:
    """Refuse a signal whose effective OTLP protocol isn't the one the exporter speaks."""

    for name in (f"OTEL_EXPORTER_OTLP_{signal}_PROTOCOL", "OTEL_EXPORTER_OTLP_PROTOCOL"):
        protocol = os.environ.get(name, "").strip()
        if not protocol:
            continue
        if protocol != _OTLP_PROTOCOL:
            raise ValueError(
                f"{name}={protocol!r} is not supported: "
                f"OpenTelemetryEventSink.from_environment() exports {_OTLP_PROTOCOL}."
            )
        return


def _signal_enabled(name: str) -> bool:
    """Read ``OTEL_TRACES_EXPORTER``/``OTEL_METRICS_EXPORTER``: ``otlp`` (the default) or ``none``."""

    value = os.environ.get(name, "").strip().lower() or "otlp"
    if value not in {"otlp", "none"}:
        raise ValueError(
            f"{name}={value!r} is not supported: "
            "OpenTelemetryEventSink.from_environment() exports otlp or none."
        )
    return value == "otlp"


class _SessionSpans:
    """Open spans for one session: the root, the in-flight model step, and tools.

    Ordinary model calls use ``model``; nested auxiliary calls have a separate
    exact-attempt slot, since runtime admission serializes them within a session.
    Concurrent tool spans are keyed by private ``tool_call_id``.
    Keeping spans per-session (rather than in one flat dict keyed by formatted
    strings) avoids cross-session key collisions and bounds session-end cleanup to
    that session's own spans.

    ``last_activity_ns`` records the event timestamp (epoch nanoseconds) of the most
    recent event that touched this session. The staleness safety net evicts the
    least-recently-active session, so a long-lived but still-progressing trace is
    never the one truncated.
    """

    def __init__(self, root: Any, last_activity_ns: int) -> None:
        self.root = root
        self.model: Any | None = None
        self.auxiliary: tuple[str, Any] | None = None
        self.tools: dict[str, Any] = {}
        self.last_activity_ns = last_activity_ns
        # With metrics on: each open model call's start and metric attributes,
        # and each started tool call's declared effect until its terminal event.
        self.model_metrics: tuple[int, dict[str, str]] | None = None
        self.auxiliary_metrics: tuple[int, dict[str, str]] | None = None
        self.tool_effects: dict[str, str] = {}


class _SinkMetrics:
    """The sink's instruments, created from the meter provider the app passed."""

    def __init__(self, meter: Any) -> None:
        self.token_usage = meter.create_histogram(
            GEN_AI_CLIENT_TOKEN_USAGE,
            unit="{token}",
            description="Number of input and output tokens used.",
        )
        self.operation_duration = meter.create_histogram(
            GEN_AI_CLIENT_OPERATION_DURATION,
            unit="s",
            description="GenAI operation duration.",
        )
        self.tool_calls = meter.create_counter(
            CAYU_TOOL_CALLS, unit="{call}", description="Tool calls, by outcome."
        )
        self.approvals = meter.create_counter(
            CAYU_TOOL_APPROVALS,
            unit="{approval}",
            description="Tool approvals, by outcome.",
        )
        self.policy_blocks = meter.create_counter(
            CAYU_TOOL_POLICY_BLOCKS,
            unit="{block}",
            description="Tool calls a policy blocked, by policy.",
        )
        self.limit_refusals = meter.create_counter(
            CAYU_LIMIT_REFUSALS,
            unit="{refusal}",
            description="Runs a limit or budget stopped, by limit.",
        )


@dataclass(frozen=True, slots=True)
class _OtelCorrelation:
    """Private span-routing identity kept outside the public event payload."""

    private_session_id: str
    public_session_id: str
    private_tool_call_id: str | None = None
    private_parent_session_id: str | None = None
    private_model_attempt_id: str | None = None
    private_auxiliary_tool_call_id: str | None = None


class OpenTelemetryEventSink(EventSink):
    """Convert cayu runtime events into OpenTelemetry spans.

    Produces a root span per session, a child span per model step and per tool
    call, with token usage in the GenAI semantic conventions. Spans are managed
    manually (started on ``*_STARTED`` events, ended on ``*_COMPLETED``/``*_FAILED``)
    because events arrive as discrete callbacks, not nested context-manager scopes.

    Notes:
        - Opt-in: register it via ``CayuApp(event_sinks=[...])``. Nothing is traced
          unless the sink is registered.
        - Propagation: the session root span is parented from ``parent_session_id``
          (in-process subagents) or a W3C ``traceparent`` carried in the session
          metadata (inbound HTTP). With no explicit parent the session starts a fresh
          trace root rather than inheriting any ambient span. For cross-process
          dispatched work, the caller injects :meth:`traceparent_for` into the child
          ``DispatchRequest.metadata`` (cayu does not inject it automatically).
        - Spans are closed by the matching terminal event. A session that ends without
          one (e.g. a bare task cancellation that re-raises without emitting a terminal
          ``session.*`` event) leaves its open spans unflushed; the sink relies on the
          runtime emitting a terminal event per session. As a bounded safety net, once
          more than ``_MAX_OPEN_SESSIONS`` are open a new session evicts the
          least-recently-active one (by event timestamp), incrementing
          :attr:`evicted_sessions`.
        - Timing: span ``start_time``/``end_time`` come from ``Event.timestamp`` (when
          the work happened), not from when the sink processes the event, so a buffered
          event bus or a slow downstream sink does not skew latency traces.
        - Metrics: off unless ``meter_provider`` is given. The sink then counts tool
          calls, approvals, policy blocks and limit refusals, and records GenAI token
          usage and model-call duration, from the same events it traces. Labels are
          names the application declared and closed outcomes, never call content. A
          replayed event counts once, through the same identity cache as spans.
    """

    def __init__(
        self,
        *,
        tracer_name: str = DEFAULT_TRACER_NAME,
        tracer: Any | None = None,
        redactor: SecretRedactor | None = None,
        meter_provider: Any | None = None,
    ) -> None:
        if type(tracer_name) is not str or not tracer_name.strip():
            raise ValueError("OpenTelemetryEventSink tracer_name must be a non-empty string.")
        if redactor is not None and not isinstance(redactor, SecretRedactor):
            raise TypeError("OpenTelemetryEventSink redactor must be a SecretRedactor.")
        if meter_provider is not None and not callable(getattr(meter_provider, "get_meter", None)):
            raise TypeError("OpenTelemetryEventSink meter_provider must be a MeterProvider.")
        self._trace = _import_otel("opentelemetry.trace")
        status_module = _import_otel("opentelemetry.trace.status")
        self._status = status_module.Status
        self._status_error = status_module.StatusCode.ERROR
        self._empty_context = _import_otel("opentelemetry.context").Context()
        self._tracer = tracer if tracer is not None else self._trace.get_tracer(tracer_name)
        self._redactor = redactor or SecretRedactor()
        self._propagator_instance: Any | None = None
        self._sessions: dict[str, _SessionSpans] = {}
        self._recent_event_identities: OrderedDict[tuple[str, str], bool] = OrderedDict()
        self._timing_contexts: OrderedDict[tuple[str, str | None], Any] = OrderedDict()
        self._pending_timing: deque[tuple[RuntimeTimingRecord, str, tuple[str, ...]]] = deque()
        self._evicted_sessions = 0
        # Providers from_environment() built for this sink; the app passed none.
        self._owned_providers: tuple[Any, ...] = ()
        # Metrics are off unless the app passes its own meter provider; the sink
        # never falls back to the global one or picks an exporter.
        self._metrics = (
            None if meter_provider is None else _SinkMetrics(meter_provider.get_meter(tracer_name))
        )

    @classmethod
    def from_environment(
        cls, *, redactor: SecretRedactor | None = None
    ) -> OpenTelemetryEventSink | None:
        """Build a sink that exports traces and metrics over OTLP, set by ``OTEL_*``.

        Returns ``None`` when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is unset or
        ``OTEL_SDK_DISABLED`` is ``true``, so an application can call it
        unconditionally. Otherwise it builds its own tracer and meter providers (it
        never touches the global ones) with the OTLP over HTTP exporters. The
        OpenTelemetry SDK reads the rest of the standard variables itself:
        ``OTEL_SERVICE_NAME`` and ``OTEL_RESOURCE_ATTRIBUTES`` for the resource,
        ``OTEL_EXPORTER_OTLP_*`` for the exporters, ``OTEL_METRIC_EXPORT_INTERVAL``
        and ``OTEL_BSP_*`` for batching. ``OTEL_TRACES_EXPORTER`` or
        ``OTEL_METRICS_EXPORTER`` set to ``none`` turns that signal off. :meth:`aclose`
        flushes and stops the providers; the app that owns the sink closes it.
        """

        if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
            return None
        if os.environ.get("OTEL_SDK_DISABLED", "").strip().lower() == "true":
            return None
        traces = _signal_enabled("OTEL_TRACES_EXPORTER")
        metrics = _signal_enabled("OTEL_METRICS_EXPORTER")
        # Each exported signal's own protocol, else the general one, as the SDK reads them.
        for signal, enabled in (("TRACES", traces), ("METRICS", metrics)):
            if enabled:
                _require_http_protocol(signal)
        if not traces and not metrics:
            return None
        resource = _import_otel("opentelemetry.sdk.resources").Resource.create()
        if traces:
            sdk_trace = _import_otel("opentelemetry.sdk.trace")
            span_export = _import_otel("opentelemetry.sdk.trace.export")
            span_exporter = _import_otel(
                "opentelemetry.exporter.otlp.proto.http.trace_exporter"
            ).OTLPSpanExporter()
            tracer_provider = sdk_trace.TracerProvider(resource=resource)
            tracer_provider.add_span_processor(span_export.BatchSpanProcessor(span_exporter))
            tracer = tracer_provider.get_tracer(DEFAULT_TRACER_NAME)
        else:
            tracer = _import_otel("opentelemetry.trace").NoOpTracer()
        owned: list[Any] = [] if not traces else [tracer_provider]
        meter_provider = None
        if metrics:
            sdk_metrics = _import_otel("opentelemetry.sdk.metrics")
            metric_export = _import_otel("opentelemetry.sdk.metrics.export")
            metric_exporter = _import_otel(
                "opentelemetry.exporter.otlp.proto.http.metric_exporter"
            ).OTLPMetricExporter()
            meter_provider = sdk_metrics.MeterProvider(
                resource=resource,
                metric_readers=[metric_export.PeriodicExportingMetricReader(metric_exporter)],
            )
            owned.append(meter_provider)
        sink = cls(tracer=tracer, redactor=redactor, meter_provider=meter_provider)
        sink._owned_providers = tuple(owned)
        return sink

    async def aclose(self) -> None:
        """Flush and stop the providers ``from_environment()`` built; nothing otherwise.

        A graceful stop (``cayu serve`` on SIGTERM) ends the process without running
        the SDK's exit hooks, so an app that owns this sink closes it with the app
        (``CayuApp(owned_resources=...)``) and the last spans and counts are sent.
        """

        providers, self._owned_providers = self._owned_providers, ()
        for provider in providers:
            # The SDK's shutdown blocks on the export; keep it off the event loop.
            await asyncio.to_thread(provider.shutdown)

    @property
    def evicted_sessions(self) -> int:
        """Number of sessions force-closed by the staleness safety net.

        A non-zero value means the runtime failed to emit a terminal ``session.*``
        event for that many sessions (their spans were orphaned and swept). Surface
        it in health checks: it points at a runtime-side event leak, not a bug here.
        """
        return self._evicted_sessions

    async def emit(self, event: Event) -> None:
        if type(event) is not Event:
            raise TypeError("OpenTelemetryEventSink requires Event instances.")
        durable_sequence = event_durable_sequence(event)
        public_sequence = public_event_sequence(event.id)
        if durable_sequence is not None and not self._redactor.has_values:
            public_event = project_runtime_event(
                event,
                sequence=durable_sequence,
                redactor=self._redactor,
            )
        elif durable_sequence is not None:
            # A standalone sink has no deployment keyring or reverse-index
            # owner. Content-only redaction is safe; fabricating an unresolvable
            # authority alias is not.
            public_event = _redact_event_for_otel(event, redactor=self._redactor)
        elif public_sequence is not None:
            # Runtime delivery has already assigned the record's public identity.
            # Applying project_runtime_event() again can reinterpret redaction
            # markers or aliases as private authority. A sink may still have a
            # stricter redactor than the runtime, so apply content-only redaction.
            public_event = _redact_event_for_otel(event, redactor=self._redactor)
        else:
            # Direct sink use has no durable record identity from which to derive
            # public authority aliases. Keep private correlation out-of-band and
            # redact only exported content instead of fabricating sequence 1.
            public_event = _redact_event_for_otel(event, redactor=self._redactor)
        correlation = _OtelCorrelation(
            private_session_id=event.session_id,
            public_session_id=public_event.session_id,
            private_tool_call_id=_payload_string(event, "tool_call_id"),
            private_parent_session_id=_payload_string(event, "parent_session_id"),
            private_model_attempt_id=_payload_string(event, "model_attempt_id"),
            private_auxiliary_tool_call_id=_auxiliary_tool_call_id(event),
        )
        await self._emit_correlated(
            public_event,
            identity=(event.session_id, event.id),
            correlation=correlation,
        )

    async def emit_timing(self, record: RuntimeTimingRecord) -> None:
        self._emit_timing(record, private_session_id=record.session_id)

    def _remember_timing_context(self, session_id: str, call_id: str | None, span: Any) -> None:
        key = (session_id, call_id)
        self._timing_contexts[key] = self._trace.set_span_in_context(
            self._trace.NonRecordingSpan(span.get_span_context())
        )
        self._timing_contexts.move_to_end(key)
        while len(self._timing_contexts) > _MAX_RECENT_TIMING_CONTEXTS:
            self._timing_contexts.popitem(last=False)
        if self._pending_timing:
            self._flush_pending_timing(session_id)

    def _timing_call_ids(self, record, private_call_ids) -> tuple[str, ...]:
        if not isinstance(record, ToolRoundTiming):
            return ()
        return tuple(
            private_call_ids[index] if index < len(private_call_ids) else call.tool_call_id
            for index, call in enumerate(record.calls)
        )

    def _timing_ready(self, record, private_session_id, private_call_ids) -> bool:
        if (private_session_id, None) not in self._timing_contexts:
            return False
        if private_session_id not in self._sessions:
            # The session span has ended: no later tool span can arrive.
            return True
        return all(
            (private_session_id, call_id) in self._timing_contexts
            for call_id in self._timing_call_ids(record, private_call_ids)
        )

    def _emit_timing(self, record, *, private_session_id, private_call_ids=()) -> None:
        # Fan-out can deliver tool events after the timing record. Hold the record
        # (bounded) until its session and tool span contexts are known instead of
        # exporting children as orphan roots.
        pending = (record, private_session_id, tuple(private_call_ids))
        if not self._timing_ready(*pending):
            self._pending_timing.append(pending)
            while len(self._pending_timing) > _MAX_PENDING_TIMING_RECORDS:
                self._write_timing(*self._pending_timing.popleft())
            return
        self._write_timing(*pending)

    def _flush_pending_timing(self, private_session_id: str) -> None:
        retained = deque()
        while self._pending_timing:
            pending = self._pending_timing.popleft()
            if pending[1] == private_session_id and self._timing_ready(*pending):
                self._write_timing(*pending)
            else:
                retained.append(pending)
        self._pending_timing = retained

    def _flush_all_pending_timing(self) -> None:
        """At shutdown, write held records under whatever parent context is known."""
        pending, self._pending_timing = self._pending_timing, deque()
        for item in pending:
            self._write_timing(*item)

    def _write_timing(self, record, private_session_id, private_call_ids) -> None:
        # Ended spans cannot accept new events. Retain only bounded trace contexts
        # so a non-durable timing delivery can create children after publication.
        parent = self._timing_contexts.get((private_session_id, None), self._empty_context)
        round_start = _datetime_ns(record.started_at)
        span = self._tracer.start_span(
            "cayu." + record.kind, context=parent, start_time=round_start
        )
        self._set_timing_attributes(span, record, record.phases, start_time=round_start)
        if isinstance(record, ToolRoundTiming):
            _set_str(span, "cayu.tool_round.id", self._redactor.redact_text(record.tool_round_id))
            # A call whose tool span this sink never saw (for example after a
            # restart) stays under the round instead of becoming a trace root.
            round_context = self._trace.set_span_in_context(span)
            call_ids = self._timing_call_ids(record, private_call_ids)
            for call, private_call in zip(record.calls, call_ids, strict=True):
                call_parent = self._timing_contexts.get(
                    (private_session_id, private_call), round_context
                )
                started = [p.first_started_at for p in call.phases if p.first_started_at]
                completed = [p.last_completed_at for p in call.phases if p.last_completed_at]
                call_start = _datetime_ns(min(started)) if started else round_start
                call_end = (
                    _datetime_ns(max(completed)) if completed else _datetime_ns(record.completed_at)
                )
                child = self._tracer.start_span(
                    "cayu.tool.phases", context=call_parent, start_time=call_start
                )
                self._set_timing_attributes(child, record, call.phases, start_time=call_start)
                _set_str(child, GEN_AI_TOOL_CALL_ID, self._redactor.redact_text(call.tool_call_id))
                _set_str(child, GEN_AI_TOOL_NAME, self._redactor.redact_text(call.tool_name))
                child.end(end_time=max(call_start, call_end))
        span.end(end_time=_datetime_ns(record.completed_at))

    def _set_timing_attributes(self, span, record, phases, *, start_time: int) -> None:
        _set_str(span, CAYU_SESSION_ID, self._redactor.redact_text(record.session_id))
        for field_name in (
            "tool_round_id",
            "model_step_id",
            "model_attempt_id",
            "after_tool_round_id",
        ):
            value = getattr(record, field_name, None)
            if value is not None:
                _set_str(span, "cayu.timing." + field_name, self._redactor.redact_text(value))
        span.set_attribute(CAYU_INCOMPLETE, record.incomplete)
        span.set_attribute("cayu.timing.duration_seconds", record.duration_seconds)
        for phase in phases:
            attributes = {
                "cayu.timing." + key: value
                for key, value in phase.model_dump(
                    exclude={"name", "first_started_at", "last_completed_at"}
                ).items()
            }
            # Stamp each phase at its first observed entry; an unobserved phase
            # carries zero values at the span start.
            span.add_event(
                "cayu.phase." + phase.name,
                attributes=attributes,
                timestamp=(
                    start_time
                    if phase.first_started_at is None
                    else _datetime_ns(phase.first_started_at)
                ),
            )

    async def _emit_correlated(
        self,
        event: Event,
        *,
        identity: tuple[str, str],
        correlation: _OtelCorrelation,
    ) -> None:
        event_type = event.type
        if event_type not in _TRACED_EVENT_TYPES and (
            self._metrics is None or event_type not in _METRIC_EVENT_TYPES
        ):
            return
        # One identity cache serves spans and counters. True: applied to spans.
        # False: counted, but not (yet) applied to spans, so the span side stays
        # retryable while a replay can't count the event again.
        seen = self._recent_event_identities.get(identity)
        if seen:
            self._recent_event_identities.move_to_end(identity)
            return
        if seen is None and self._record_event_metrics(event, correlation=correlation):
            self._remember_identity(identity, applied=False)
        applied = False
        if event_type in _SESSION_START_EVENTS:
            applied = self._start_session_span(event, correlation=correlation)
        elif event_type in _SESSION_END_EVENTS:
            # Only an outright failure marks the span ERROR; an interrupt is a pause
            # (approval wait / user stop), not a failure, so it stays UNSET.
            error = _error_text(event) if event_type == EventType.SESSION_FAILED else None
            applied = self._end_session_span(event, correlation=correlation, error=error)
        elif event_type == EventType.MODEL_STARTED:
            applied = self._start_model_span(event, correlation=correlation)
        elif event_type == EventType.MODEL_COMPLETED:
            applied = self._end_model_span(event, correlation=correlation, error=None)
        elif event_type == EventType.MODEL_ERROR:
            applied = self._end_model_span(event, correlation=correlation, error=_error_text(event))
        elif event_type in {
            EventType.MODEL_AUXILIARY_ATTEMPT_STARTED,
            EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
        }:
            applied = self._auxiliary_span(event, correlation=correlation)
        elif event_type == EventType.TOOL_CALL_STARTED:
            applied = self._start_tool_span(event, correlation=correlation)
        elif event_type == EventType.TOOL_CALL_COMPLETED:
            applied = self._end_tool_span(event, correlation=correlation, error=None)
        elif event_type in _TOOL_CALL_ERROR_EVENTS:
            error = None if tool_call_held(event.payload) else _tool_error_text(event)
            applied = self._end_tool_span(event, correlation=correlation, error=error)
        if applied:
            self._remember_identity(identity, applied=True)

    def _remember_identity(self, identity: tuple[str, str], *, applied: bool) -> None:
        self._recent_event_identities[identity] = applied
        self._recent_event_identities.move_to_end(identity)
        if len(self._recent_event_identities) > _MAX_RECENT_EVENT_IDENTITIES:
            self._recent_event_identities.popitem(last=False)

    def _record_event_metrics(self, event: Event, *, correlation: _OtelCorrelation) -> bool:
        """Count one tool, approval or limit event. Returns whether it counted."""

        metrics = self._metrics
        event_type = event.type
        if metrics is None or event_type not in _METRIC_EVENT_TYPES:
            return False
        payload = event.payload
        attributes: dict[str, str] = {}
        _set_label(attributes, GEN_AI_AGENT_NAME, event.agent_name)
        if event_type == EventType.SESSION_LIMIT_REACHED:
            limit = payload.get("limit")
            attributes[CAYU_LIMIT_NAME] = (
                limit if type(limit) is str and limit in _STOP_LIMITS else ERROR_TYPE_OTHER
            )
            metrics.limit_refusals.add(1, attributes)
            return True
        _set_label(attributes, GEN_AI_TOOL_NAME, event.tool_name)
        if event_type == EventType.TOOL_CALL_APPROVAL_REQUESTED:
            for tool_name in _approval_requested_tools(payload, event.tool_name):
                labels = {**attributes, CAYU_APPROVAL_OUTCOME: "requested"}
                _set_label(labels, GEN_AI_TOOL_NAME, tool_name)
                metrics.approvals.add(1, labels)
        elif event_type == EventType.TOOL_CALL_APPROVED:
            metrics.approvals.add(1, {**attributes, CAYU_APPROVAL_OUTCOME: "approved"})
        elif (
            event_type == EventType.TOOL_CALL_APPROVAL_DENIED
            and payload.get("approval_required") is True
        ):
            approval = "expired" if payload.get("expired") is True else "denied"
            metrics.approvals.add(1, {**attributes, CAYU_APPROVAL_OUTCOME: approval})
        outcome = _TOOL_CALL_OUTCOMES.get(event_type)
        if outcome is None:
            return True
        state = self._sessions.get(correlation.private_session_id)
        effect = None
        if state is not None:
            effect = state.tool_effects.pop(correlation.private_tool_call_id or "", None)
        if tool_call_held(payload):
            outcome = "held"
        elif event_type == EventType.TOOL_CALL_BLOCKED:
            denied_by = payload.get("denied_by")
            if type(denied_by) is str and denied_by:
                metadata = payload.get("metadata")
                policy = (
                    policy_name_from_metadata(metadata) if type(metadata) is dict else None
                ) or denied_by
                metrics.policy_blocks.add(1, {**attributes, CAYU_POLICY_NAME: policy})
        _set_label(attributes, CAYU_TOOL_EFFECT, effect)
        metrics.tool_calls.add(1, {**attributes, CAYU_TOOL_OUTCOME: outcome})
        return True

    def _record_model_metrics(
        self,
        started: tuple[int, dict[str, str]] | None,
        event: Event,
        *,
        error_type: str | None,
    ) -> None:
        if self._metrics is None or started is None:
            return
        start_ns, attributes = started
        attributes = dict(attributes)
        payload = event.payload
        usage = payload.get("usage_metrics")
        usage = usage if type(usage) is dict else {}
        _set_label(attributes, GEN_AI_RESPONSE_MODEL, usage.get("model") or payload.get("model"))
        if error_type is not None:
            attributes[ERROR_TYPE] = error_type if error_type.isidentifier() else ERROR_TYPE_OTHER
        self._metrics.operation_duration.record(
            max(0, _event_time_ns(event) - start_ns) / 1_000_000_000, attributes
        )
        for token_type, key in (("input", "input_tokens"), ("output", "output_tokens")):
            tokens = usage.get(key)
            if type(tokens) is int and tokens >= 0:
                self._metrics.token_usage.record(
                    tokens, {**attributes, GEN_AI_TOKEN_TYPE: token_type}
                )

    def traceparent_for(self, session_id: str) -> str | None:
        """Return the W3C ``traceparent`` for an active session's root span.

        Inject this into a child ``DispatchRequest.metadata['traceparent']`` so
        dispatched work continues the same trace. Returns ``None`` if the session
        has no open span.
        """
        state = self._sessions.get(session_id)
        if state is None:
            return None
        carrier: dict[str, str] = {}
        context = self._trace.set_span_in_context(state.root)
        self._propagator().inject(carrier, context=context)
        return carrier.get("traceparent")

    def _start_session_span(self, event: Event, *, correlation: _OtelCorrelation) -> bool:
        session_id = correlation.private_session_id
        if session_id in self._sessions:
            # Idempotent: a RESUMED after STARTED, or a duplicate, keeps the first span.
            return True
        event_ns = _event_time_ns(event)
        if len(self._sessions) >= _MAX_OPEN_SESSIONS:
            # Safety net: a session whose terminal event never arrived would otherwise
            # grow _sessions unboundedly. Evict by *staleness* (least-recently-active),
            # not insertion order — a long-lived but still-progressing trace is the
            # oldest inserted yet must not be truncated mid-run. Close the orphan's
            # spans at its last known activity so their duration reflects real work,
            # and count it: a non-zero evicted_sessions points at a runtime event leak.
            stale_id = min(self._sessions, key=lambda sid: self._sessions[sid].last_activity_ns)
            stale = self._sessions.pop(stale_id)
            self._evicted_sessions += 1
            self._close_session_state(
                stale, error=None, root_incomplete=True, end_time=stale.last_activity_ns
            )
        name = _span_name("cayu.session", event.agent_name)
        span = self._tracer.start_span(
            name,
            context=self._resolve_parent_context(event, correlation=correlation),
            start_time=event_ns,
        )
        span.set_attribute(CAYU_SESSION_ID, correlation.public_session_id)
        _set_str(span, CAYU_AGENT_NAME, event.agent_name)
        _set_str(span, CAYU_ENVIRONMENT_NAME, event.environment_name)
        self._sessions[session_id] = _SessionSpans(span, event_ns)
        self._remember_timing_context(session_id, None, span)
        return True

    def _end_session_span(
        self,
        event: Event,
        *,
        correlation: _OtelCorrelation,
        error: str | None,
    ) -> bool:
        state = self._sessions.pop(correlation.private_session_id, None)
        if state is None:
            return False
        self._close_session_state(state, error=error, end_time=_event_time_ns(event))
        if self._pending_timing:
            self._flush_pending_timing(correlation.private_session_id)
        return True

    def _close_session_state(
        self,
        state: _SessionSpans,
        *,
        error: str | None,
        root_incomplete: bool = False,
        end_time: int | None = None,
    ) -> None:
        # End any still-open child spans (a missing model/tool completion event, e.g.
        # an interrupt mid-step). They are left UNSET, not ERROR: we never received a
        # completion for them, so we don't know they failed — only the session root
        # carries the failure status. Mark them incomplete so they are not read as a
        # clean success. Close them at the same instant as the root (the terminal event
        # time, or the orphan's last activity) so a slow/buffered sink can't skew them.
        if state.model is not None:
            self._finish(state.model, error=None, incomplete=True, end_time=end_time)
        if state.auxiliary is not None:
            self._finish(state.auxiliary[1], error=None, incomplete=True, end_time=end_time)
        for tool_span in state.tools.values():
            self._finish(tool_span, error=None, incomplete=True, end_time=end_time)
        self._finish(state.root, error=error, incomplete=root_incomplete, end_time=end_time)

    def _start_model_span(self, event: Event, *, correlation: _OtelCorrelation) -> bool:
        state = self._sessions.get(correlation.private_session_id)
        if state is None:
            return False
        event_ns = _event_time_ns(event)
        state.last_activity_ns = event_ns
        if state.model is not None:
            # No completion arrived for the previous step (out-of-order/duplicate
            # MODEL_STARTED); close it rather than leak it.
            self._finish(state.model, error=None, incomplete=True, end_time=event_ns)
        payload = event.payload
        model = payload.get("model")
        name = _span_name(_OPERATION_CHAT, model)
        # Inference is an outbound call to the model provider — GenAI semconv marks it
        # a CLIENT span (session/tool spans stay INTERNAL).
        span = self._tracer.start_span(
            name,
            context=self._trace.set_span_in_context(state.root),
            kind=self._trace.SpanKind.CLIENT,
            start_time=event_ns,
        )
        span.set_attribute(GEN_AI_OPERATION_NAME, _OPERATION_CHAT)
        provider = payload.get("provider")
        _set_str(span, GEN_AI_SYSTEM, provider)
        _set_str(span, GEN_AI_PROVIDER_NAME, provider)  # gen_ai.system is deprecated
        _set_str(span, GEN_AI_REQUEST_MODEL, model)
        _set_int(span, CAYU_MODEL_STEP, payload.get("step"))
        state.model = span
        state.model_metrics = self._model_metric_start(
            event_ns, event, provider=provider, model=model
        )
        return True

    def _model_metric_start(
        self, start_ns: int, event: Event, *, provider: Any, model: Any
    ) -> tuple[int, dict[str, str]] | None:
        if self._metrics is None:
            return None
        attributes = {GEN_AI_OPERATION_NAME: _OPERATION_CHAT}
        _set_label(attributes, GEN_AI_PROVIDER_NAME, provider)
        _set_label(attributes, GEN_AI_REQUEST_MODEL, model)
        _set_label(attributes, GEN_AI_AGENT_NAME, event.agent_name)
        return start_ns, attributes

    def _end_model_span(
        self,
        event: Event,
        *,
        correlation: _OtelCorrelation,
        error: str | None,
    ) -> bool:
        state = self._sessions.get(correlation.private_session_id)
        if state is None or state.model is None:
            return False
        event_ns = _event_time_ns(event)
        state.last_activity_ns = event_ns
        span = state.model
        state.model = None
        self._set_model_result_attributes(span, event)
        self._finish(span, error=error, end_time=event_ns)
        started, state.model_metrics = state.model_metrics, None
        error_type = event.payload.get("error_type")
        self._record_model_metrics(
            started,
            event,
            error_type=None
            if error is None
            else (error_type if type(error_type) is str else ERROR_TYPE_OTHER),
        )
        return True

    def _auxiliary_span(self, event: Event, *, correlation: _OtelCorrelation) -> bool:
        state = self._sessions.get(correlation.private_session_id)
        attempt_id = correlation.private_model_attempt_id
        if state is None or attempt_id is None:
            return False
        event_ns = _event_time_ns(event)
        if event.type == EventType.MODEL_AUXILIARY_ATTEMPT_STARTED:
            if state.auxiliary is not None:
                if state.auxiliary[0] == attempt_id:
                    return True
                self._finish(state.auxiliary[1], error=None, incomplete=True, end_time=event_ns)
            parent = state.tools.get(correlation.private_auxiliary_tool_call_id or "", state.root)
            span = self._tracer.start_span(
                _span_name(_OPERATION_CHAT, event.payload.get("requested_model")),
                context=self._trace.set_span_in_context(parent),
                kind=self._trace.SpanKind.CLIENT,
                start_time=event_ns,
            )
            span.set_attribute(GEN_AI_OPERATION_NAME, _OPERATION_CHAT)
            span.set_attribute("cayu.model.operation", "auxiliary_inference")
            _set_str(span, GEN_AI_PROVIDER_NAME, event.payload.get("provider_name"))
            _set_str(span, GEN_AI_REQUEST_MODEL, event.payload.get("requested_model"))
            _set_str(span, "cayu.model.attempt_id", event.payload.get("model_attempt_id"))
            _set_str(span, "cayu.event.id", event.id)
            _set_int(span, "cayu.model.attempt", event.payload.get("attempt"))
            attribution = event.payload.get("auxiliary_inference")
            if type(attribution) is dict:
                for key in ("operation_id", "purpose", "tool_call_id"):
                    _set_str(span, f"cayu.auxiliary.{key}", attribution.get(key))
            state.auxiliary = (attempt_id, span)
            state.auxiliary_metrics = self._model_metric_start(
                event_ns,
                event,
                provider=event.payload.get("provider_name"),
                model=event.payload.get("requested_model"),
            )
        else:
            if state.auxiliary is None or state.auxiliary[0] != attempt_id:
                # Recovery-only or delayed evidence cannot close a different call
                # or manufacture the latency of work this sink never observed.
                return False
            span = state.auxiliary[1]
            state.auxiliary = None
            outcome = event.payload.get("auxiliary_outcome")
            _set_str(span, "cayu.auxiliary.outcome", outcome)
            _set_str(span, "cayu.auxiliary.usage_status", event.payload.get("usage_status"))
            self._set_model_result_attributes(span, event)
            self._finish(
                span,
                error=None if outcome == "completed" else "Auxiliary inference did not complete",
                end_time=event_ns,
            )
            started, state.auxiliary_metrics = state.auxiliary_metrics, None
            self._record_model_metrics(
                started,
                event,
                error_type=None
                if outcome == "completed"
                else (outcome if type(outcome) is str else ERROR_TYPE_OTHER),
            )
        state.last_activity_ns = event_ns
        return True

    def _set_model_result_attributes(self, span: Any, event: Event) -> None:
        payload = event.payload
        # The normalized finish reason lives under "completion"; a top-level
        # "finish_reason" exists only for providers that happen to emit one.
        completion = payload.get("completion")
        if type(completion) is dict:
            finish_reason = completion.get("finish_reason")
            if type(finish_reason) is str and finish_reason:
                span.set_attribute(GEN_AI_RESPONSE_FINISH_REASONS, (finish_reason,))
        usage = payload.get("usage_metrics")
        if type(usage) is dict:
            _set_str(span, GEN_AI_RESPONSE_MODEL, usage.get("model") or payload.get("model"))
            _set_int(span, GEN_AI_USAGE_INPUT_TOKENS, usage.get("input_tokens"))
            _set_int(span, GEN_AI_USAGE_OUTPUT_TOKENS, usage.get("output_tokens"))
            _set_int(
                span, GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, usage.get("reasoning_output_tokens")
            )
            cache = usage.get("cache")
            if type(cache) is dict:
                _set_int(span, GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cache.get("read_tokens"))
                _set_int(span, GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS, cache.get("write_tokens"))
        else:
            _set_str(span, GEN_AI_RESPONSE_MODEL, payload.get("model"))

    def _start_tool_span(self, event: Event, *, correlation: _OtelCorrelation) -> bool:
        state = self._sessions.get(correlation.private_session_id)
        if state is None:
            return False
        event_ns = _event_time_ns(event)
        state.last_activity_ns = event_ns
        tool_call_id = correlation.private_tool_call_id or ""
        if tool_call_id in state.tools:
            self._finish(
                state.tools.pop(tool_call_id), error=None, incomplete=True, end_time=event_ns
            )
        state.tools[tool_call_id] = self._new_tool_span(
            state=state,
            event=event,
            start_time=event_ns,
        )
        effect = event.payload.get("effect")
        if self._metrics is not None and type(effect) is str and effect in _TOOL_EFFECTS:
            state.tool_effects[tool_call_id] = effect
        self._remember_timing_context(
            correlation.private_session_id, tool_call_id, state.tools[tool_call_id]
        )
        return True

    def _new_tool_span(
        self,
        *,
        state: _SessionSpans,
        event: Event,
        start_time: int,
    ) -> Any:
        tool_name = event.tool_name
        name = _span_name(_OPERATION_EXECUTE_TOOL, tool_name)
        span = self._tracer.start_span(
            name, context=self._trace.set_span_in_context(state.root), start_time=start_time
        )
        span.set_attribute(GEN_AI_OPERATION_NAME, _OPERATION_EXECUTE_TOOL)
        _set_str(span, GEN_AI_TOOL_NAME, tool_name)
        _set_str(
            span,
            GEN_AI_TOOL_CALL_ID,
            _public_tool_call_id(event),
        )
        return span

    def _end_tool_span(
        self,
        event: Event,
        *,
        correlation: _OtelCorrelation,
        error: str | None,
    ) -> bool:
        state = self._sessions.get(correlation.private_session_id)
        if state is None:
            return False
        event_ns = _event_time_ns(event)
        state.last_activity_ns = event_ns
        tool_call_id = correlation.private_tool_call_id or ""
        span = state.tools.pop(tool_call_id, None)
        denied_by = event.payload.get("denied_by")
        if (
            span is None
            and event.type == EventType.TOOL_CALL_BLOCKED
            and tool_call_id
            and type(denied_by) is str
            and denied_by
        ):
            # Approval planning can persist a DENY beside a REQUIRE_APPROVAL call.
            # On resume the denied sibling emits only its canonical terminal event;
            # represent that authority decision as an instantaneous child span without
            # inventing a runtime TOOL_CALL_STARTED event that would affect accounting.
            span = self._new_tool_span(state=state, event=event, start_time=event_ns)
            self._remember_timing_context(correlation.private_session_id, tool_call_id, span)
        if span is None:
            return False
        if event.type == EventType.TOOL_CALL_BLOCKED:
            _set_str(span, CAYU_TOOL_DENIED_BY, denied_by)
            decision = "hold" if tool_call_held(event.payload) else event.payload.get("decision")
            _set_str(span, CAYU_TOOL_POLICY_DECISION, decision)
        _set_tool_result_projection_attributes(
            span,
            event.payload,
            redactor=self._redactor,
        )
        effect_ns = None
        for field in (
            "tool_effect_completed_at",
            "tool_terminal_staged_at",
            "tool_terminal_publication_started_at",
        ):
            value = event.payload.get(field)
            if type(value) is str:
                try:
                    timestamp = _datetime_ns(datetime.fromisoformat(value))
                except ValueError:
                    continue
                span.add_event("cayu." + field, timestamp=timestamp)
                if field == "tool_effect_completed_at":
                    effect_ns = timestamp
        self._finish(span, error=error, end_time=effect_ns or event_ns)
        return True

    def _resolve_parent_context(self, event: Event, *, correlation: _OtelCorrelation) -> Any:
        payload = event.payload
        parent_session_id = correlation.private_parent_session_id
        if parent_session_id is not None:
            parent_state = self._sessions.get(parent_session_id)
            if parent_state is not None:
                return self._trace.set_span_in_context(parent_state.root)
        traceparent = payload.get("traceparent")
        if type(traceparent) is str and traceparent:
            carrier = {"traceparent": traceparent}
            tracestate = payload.get("tracestate")
            if type(tracestate) is str and tracestate:
                carrier["tracestate"] = tracestate
            # Extract onto an empty base so a malformed traceparent yields a fresh
            # root rather than inheriting any ambient span.
            return self._propagator().extract(carrier, context=self._empty_context)
        # No explicit parent: start a fresh trace root rather than inherit whatever
        # span happens to be active on the current OTel context.
        return self._empty_context

    def _finish(
        self, span: Any, *, error: str | None, incomplete: bool = False, end_time: int | None = None
    ) -> None:
        if error:
            span.set_status(self._status(self._status_error, error))
        if incomplete:
            span.set_attribute(CAYU_INCOMPLETE, True)
        # Pass the event's own timestamp (epoch ns) so a buffered/slow sink processing
        # the event late does not stretch the span past when the work actually ended.
        if end_time is None:
            span.end()
        else:
            span.end(end_time=end_time)

    def _propagator(self) -> Any:
        if self._propagator_instance is None:
            module = _import_otel("opentelemetry.trace.propagation.tracecontext")
            self._propagator_instance = module.TraceContextTextMapPropagator()
        return self._propagator_instance


async def _emit_opentelemetry_delivery(
    sink: OpenTelemetryEventSink,
    delivery: _EventSinkDelivery,
) -> None:
    """Use private correlation only for the exact built-in telemetry sink."""

    if type(sink) is not OpenTelemetryEventSink or type(delivery) is not _EventSinkDelivery:
        raise TypeError("OpenTelemetry private delivery requires exact built-in types.")
    # RuntimeEventWriter already supplies the canonical public projection. Only
    # apply the sink's optional stricter content redactor; never project aliases
    # or marker-bearing authority a second time.
    public_event = _redact_event_for_otel(delivery.event, redactor=sink._redactor)
    correlation = _OtelCorrelation(
        private_session_id=delivery.private_session_id,
        public_session_id=public_event.session_id,
        private_tool_call_id=delivery.private_tool_call_id,
        private_parent_session_id=delivery.private_parent_session_id,
        private_model_attempt_id=delivery.private_model_attempt_id,
        private_auxiliary_tool_call_id=delivery.private_auxiliary_tool_call_id,
    )
    await sink._emit_correlated(
        public_event,
        identity=(delivery.private_session_id, delivery.private_event_id),
        correlation=correlation,
    )


async def _emit_opentelemetry_timing(sink: OpenTelemetryEventSink, delivery: Any) -> None:
    from cayu.runtime._phase_timing import _TimingDelivery

    if type(sink) is not OpenTelemetryEventSink or type(delivery) is not _TimingDelivery:
        raise TypeError("OpenTelemetry private timing requires exact built-in types.")
    sink._emit_timing(
        delivery.record,
        private_session_id=delivery.private_session_id,
        private_call_ids=delivery.private_call_ids,
    )


def _datetime_ns(value: datetime) -> int:
    return int(value.timestamp() * 1_000_000_000)


def _event_time_ns(event: Event) -> int:
    """Convert an event's timestamp to epoch nanoseconds for OTel span timing.

    OTel ``start_span(start_time=...)`` and ``span.end(end_time=...)`` take epoch
    nanoseconds. Using the event's timestamp (set when the work happened) rather than
    ``time.time_ns()`` at sink-processing time keeps latency traces accurate even when
    the event bus buffers or a downstream sink is slow.
    """
    return int(event.timestamp.timestamp() * 1_000_000_000)


def _redact_event_for_otel(event: Event, *, redactor: SecretRedactor) -> Event:
    """Redact exported span inputs without changing public authority semantics."""

    if type(event) is not Event:
        raise TypeError("OpenTelemetry redaction requires an Event.")
    if not isinstance(redactor, SecretRedactor):
        raise TypeError("redactor must be a SecretRedactor.")
    copied = copy_event(event)
    return copied.model_copy(
        update={
            "id": redactor.redact_text(copied.id),
            "session_id": redactor.redact_text(copied.session_id),
            "interaction_id": (
                None
                if copied.interaction_id is None
                else redactor.redact_text(copied.interaction_id)
            ),
            "agent_name": (
                None if copied.agent_name is None else redactor.redact_text(copied.agent_name)
            ),
            "environment_name": (
                None
                if copied.environment_name is None
                else redactor.redact_text(copied.environment_name)
            ),
            "workflow_name": (
                None if copied.workflow_name is None else redactor.redact_text(copied.workflow_name)
            ),
            "tool_name": (
                None if copied.tool_name is None else redactor.redact_text(copied.tool_name)
            ),
            "payload": redactor.redact_json(copied.payload),
        },
        deep=True,
    )


def _span_name(base: str, suffix: Any) -> str:
    return f"{base} {suffix}" if suffix else base


def _payload_string(event: Event, key: str) -> str | None:
    value = event.payload.get(key)
    return value if type(value) is str and value else None


def _auxiliary_tool_call_id(event: Event) -> str | None:
    attribution = event.payload.get("auxiliary_inference")
    if type(attribution) is not dict:
        return None
    value = attribution.get("tool_call_id")
    return value if type(value) is str and value else None


def _public_tool_call_id(event: Event) -> str:
    tool_call_id = event.payload.get("tool_call_id")
    return tool_call_id if type(tool_call_id) is str else ""


def _set_str(span: Any, key: str, value: Any) -> None:
    if type(value) is str and value:
        span.set_attribute(key, value)


def _approval_requested_tools(payload: dict[str, Any], tool_name: str | None) -> list[Any]:
    """The tools of a paused round's calls that require approval, one per call."""

    approval = payload.get("approval")
    calls = approval.get("tool_calls") if type(approval) is dict else None
    required = [
        call.get("tool_name")
        for call in (calls if type(calls) is list else ())
        if type(call) is dict and call.get("policy_decision") == "require_approval"
    ]
    # An ambiguous policy result pauses on its one gating call.
    return required or [tool_name]


def _set_label(attributes: dict[str, str], key: str, value: Any) -> None:
    if type(value) is str and value:
        attributes[key] = value


def _set_int(span: Any, key: str, value: Any) -> None:
    if type(value) is int:
        span.set_attribute(key, value)


def _set_tool_result_projection_attributes(
    span: Any,
    payload: dict[str, Any],
    *,
    redactor: SecretRedactor,
) -> None:
    projection = payload.get("tool_result_projection")
    if type(projection) is not dict:
        return
    for key, attribute in (
        ("status", CAYU_TOOL_RESULT_PROJECTION_STATUS),
        ("policy_id", CAYU_TOOL_RESULT_PROJECTION_POLICY_ID),
        ("token_estimation_method", CAYU_TOOL_RESULT_TOKEN_ESTIMATION_METHOD),
        ("artifact_id", CAYU_TOOL_RESULT_ARTIFACT_ID),
        ("artifact_sha256", CAYU_TOOL_RESULT_ARTIFACT_SHA256),
        ("failure_type", CAYU_TOOL_RESULT_PROJECTION_FAILURE_TYPE),
    ):
        value = projection.get(key)
        if type(value) is str and value:
            span.set_attribute(attribute, redactor.redact_text(value))
    for key, attribute in (
        ("original_bytes", CAYU_TOOL_RESULT_ORIGINAL_BYTES),
        ("projected_bytes", CAYU_TOOL_RESULT_PROJECTED_BYTES),
        ("original_token_estimate", CAYU_TOOL_RESULT_ORIGINAL_TOKEN_ESTIMATE),
        ("projected_token_estimate", CAYU_TOOL_RESULT_PROJECTED_TOKEN_ESTIMATE),
    ):
        _set_int(span, attribute, projection.get(key))
    settlement = projection.get("artifact_write_settlement")
    if type(settlement) is not dict:
        return
    for key, attribute in (
        ("status", CAYU_ARTIFACT_WRITE_SETTLEMENT_STATUS),
        ("operation_id", CAYU_ARTIFACT_WRITE_SETTLEMENT_OPERATION_ID),
        ("artifact_id", CAYU_ARTIFACT_WRITE_SETTLEMENT_ARTIFACT_ID),
        ("store_identity_sha256", CAYU_ARTIFACT_WRITE_SETTLEMENT_STORE_IDENTITY),
        ("phase", CAYU_ARTIFACT_WRITE_SETTLEMENT_PHASE),
        ("observation", CAYU_ARTIFACT_WRITE_SETTLEMENT_OBSERVATION),
    ):
        value = settlement.get(key)
        if type(value) is str and value:
            span.set_attribute(attribute, redactor.redact_text(value))
    _set_int(
        span,
        CAYU_ARTIFACT_WRITE_SETTLEMENT_ELAPSED_MS,
        settlement.get("elapsed_ms"),
    )


def _error_text(event: Event) -> str:
    payload = event.payload
    error = payload.get("error")
    error_type = payload.get("error_type")
    error = error if type(error) is str else ""
    error_type = error_type if type(error_type) is str else ""
    if error and error_type:
        return f"{error_type}: {error}"
    return error or error_type or str(event.type)


def _tool_error_text(event: Event) -> str:
    # Tool-call terminal events carry their message differently from model/session
    # errors: TOOL_CALL_FAILED in result.content, BLOCKED/APPROVAL_DENIED in "reason".
    payload = event.payload
    if event.type == EventType.TOOL_CALL_FAILED:
        projection = payload.get("tool_result_projection")
        if tool_result_projection_suppresses_result_content(projection):
            failure_type = projection.get("failure_type")
            if type(failure_type) is str and failure_type:
                return failure_type
            return str(event.type)
        result = payload.get("result")
        if type(result) is dict:
            content = result.get("content")
            if type(content) is str and content:
                return content
    reason = payload.get("reason")
    if type(reason) is str and reason:
        return reason
    return str(event.type)
