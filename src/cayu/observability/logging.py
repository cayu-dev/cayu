from __future__ import annotations

import logging
from typing import Any

from cayu.events import Event, EventType
from cayu.observability.events import EventSink
from cayu.observability.timing import RuntimeTimingRecord
from cayu.tools.outcomes import tool_call_held
from cayu.tools.result_projection import (
    tool_result_projection_suppresses_result_content,
)
from cayu.vaults import SecretRedactor

DEFAULT_CAYU_LOGGER_NAME = "cayu"
DEFAULT_ERROR_SUMMARY_LIMIT = 200

# A level below DEBUG (10) for very high-frequency streaming events (one per token
# chunk) so DEBUG stays readable. Apps opt in with `logger.setLevel(TRACE_LEVEL)`.
TRACE_LEVEL = 5


def _register_trace_level() -> None:
    # Logging level names AND numbers are process-global. Register "TRACE" only when
    # both the number and the name are free, so importing cayu never overwrites another
    # library's registration (e.g. a "TRACE" name already bound to a different level).
    mapping = logging.getLevelNamesMapping()
    if "TRACE" not in mapping and TRACE_LEVEL not in mapping.values():
        logging.addLevelName(TRACE_LEVEL, "TRACE")


_register_trace_level()

_TRACE_EVENTS = {
    EventType.MODEL_TEXT_DELTA,
    EventType.MODEL_THINKING_DELTA,
}
_DEBUG_EVENTS = {
    EventType.HOOK_STARTED,
    EventType.HOOK_COMPLETED,
    # The process already logs one warning for the lag each of these records.
    EventType.RUNTIME_EVENT_LOOP_LAGGED,
}
_WARNING_EVENTS = {
    EventType.SESSION_INTERRUPTED,
    EventType.SESSION_LIMIT_REACHED,
    EventType.MODEL_ERROR,
    EventType.MODEL_RETRY,
    EventType.TOOL_CALL_BLOCKED,
    EventType.TOOL_CALL_APPROVAL_DENIED,
    EventType.TOOL_CALL_APPROVAL_EXPIRED,
    EventType.RUNTIME_INTERACTION_TRANSITION_ACKNOWLEDGEMENT_FAILED,
    EventType.RUNTIME_SINK_FAILED,
}
_ERROR_EVENTS = {
    EventType.SESSION_FAILED,
    EventType.TOOL_CALL_FAILED,
    EventType.TASK_FAILED,
    EventType.HOOK_FAILED,
    EventType.CONTEXT_COMPACTION_FAILED,
}


class LoggingEventSink(EventSink):
    """Emit concise runtime event summaries through Python logging.

    High-frequency streaming events (``model.text.delta``) log at ``TRACE_LEVEL``
    (5) so ``DEBUG`` stays readable; set the logger to ``TRACE_LEVEL`` to see them.

    The sink does not configure global handlers, process logging levels, or
    formatter state — the one exception being the non-clobbering, idempotent
    registration of the ``"TRACE"`` level name at import (skipped if the name or the
    level number is already taken). Applications stay responsible for logging
    configuration.
    """

    def __init__(
        self,
        *,
        logger: logging.Logger | None = None,
        logger_name: str = DEFAULT_CAYU_LOGGER_NAME,
        error_summary_limit: int = DEFAULT_ERROR_SUMMARY_LIMIT,
        redactor: SecretRedactor | None = None,
        log_runtime_timing: bool = False,
    ) -> None:
        if logger is not None and not isinstance(logger, logging.Logger):
            raise TypeError("LoggingEventSink logger must be a logging.Logger.")
        if type(logger_name) is not str or not logger_name.strip():
            raise ValueError("LoggingEventSink logger_name must be a non-empty string.")
        if type(error_summary_limit) is not int:
            raise TypeError("LoggingEventSink error_summary_limit must be an integer.")
        if error_summary_limit <= 0:
            raise ValueError("LoggingEventSink error_summary_limit must be greater than zero.")
        if redactor is not None and not isinstance(redactor, SecretRedactor):
            raise TypeError("LoggingEventSink redactor must be a SecretRedactor.")
        self.logger = logger if logger is not None else logging.getLogger(logger_name)
        self.error_summary_limit = error_summary_limit
        self.redactor = redactor if redactor is not None else SecretRedactor()
        if type(log_runtime_timing) is not bool:
            raise TypeError("LoggingEventSink log_runtime_timing must be a bool.")
        self.log_runtime_timing = log_runtime_timing

    def _accepts_runtime_timing(self) -> bool:
        # The default application logger must not queue timing records or start
        # a delivery worker unless the application asks for timing logs.
        return self.log_runtime_timing

    async def emit_timing(self, record: RuntimeTimingRecord) -> None:
        if self.log_runtime_timing and self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(
                "runtime.timing | %s", self.redactor.redact_text(record.model_dump_json())
            )

    async def emit(self, event: Event) -> None:
        if type(event) is not Event:
            raise TypeError("LoggingEventSink requires Event instances.")
        level = _level_for(event.type)
        if event.type == EventType.TOOL_CALL_BLOCKED and tool_call_held(event.payload):
            level = logging.INFO
        if event.type == EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED:
            # Settlement is accounting evidence, not necessarily successful inference.
            level = (
                logging.INFO
                if event.payload.get("auxiliary_outcome") == "completed"
                else logging.WARNING
            )
        if not self.logger.isEnabledFor(level):
            return
        self.logger.log(
            level,
            "%-30s | %s",
            _clean(str(event.type), redactor=self.redactor),
            _summarize_event(
                event,
                error_summary_limit=self.error_summary_limit,
                redactor=self.redactor,
            ),
        )


def _level_for(event_type: EventType | str) -> int:
    if event_type in _TRACE_EVENTS:
        return TRACE_LEVEL
    if event_type in _DEBUG_EVENTS:
        return logging.DEBUG
    if event_type in _ERROR_EVENTS:
        return logging.ERROR
    if event_type in _WARNING_EVENTS:
        return logging.WARNING
    return logging.INFO


def _summarize_event(
    event: Event,
    *,
    error_summary_limit: int,
    redactor: SecretRedactor,
) -> str:
    parts = [_identity(event, redactor=redactor)]
    payload = event.payload
    event_type = event.type
    if event_type == EventType.SESSION_STARTED or event_type == EventType.SESSION_RESUMED:
        _append(parts, "agent", event.agent_name, redactor=redactor)
        _append(parts, "environment", event.environment_name, redactor=redactor)
    elif event_type == EventType.MODEL_STARTED:
        _append(parts, "provider", payload.get("provider"), redactor=redactor)
        _append(parts, "model", payload.get("model"), redactor=redactor)
        _append(parts, "step", payload.get("step"), redactor=redactor)
    elif event_type == EventType.MODEL_COMPLETED:
        _append_usage(
            parts,
            payload.get("usage_metrics") or payload.get("usage"),
            redactor=redactor,
        )
    elif event_type in {
        EventType.MODEL_AUXILIARY_ATTEMPT_STARTED,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
    }:
        for key in (
            "provider_name",
            "requested_model",
            "model_attempt_id",
            "attempt",
            "auxiliary_outcome",
            "usage_status",
        ):
            _append(parts, key, payload.get(key), redactor=redactor)
        attribution = payload.get("auxiliary_inference")
        if type(attribution) is dict:
            for key in ("operation_id", "purpose", "tool_call_id"):
                _append(parts, key, attribution.get(key), redactor=redactor)
        # Never fall back to arbitrary raw provider data or tool result metadata.
        _append_usage(parts, payload.get("usage_metrics"), redactor=redactor)
        provider_error = payload.get("provider_error")
        if type(provider_error) is dict:
            _append_error(parts, provider_error, limit=error_summary_limit, redactor=redactor)
    elif event_type == EventType.MODEL_RETRY:
        _append(parts, "provider", payload.get("provider"), redactor=redactor)
        _append(parts, "model", payload.get("model"), redactor=redactor)
        _append(parts, "step", payload.get("step"), redactor=redactor)
        _append(parts, "next_attempt", payload.get("next_attempt"), redactor=redactor)
        _append(parts, "reason", payload.get("reason"), redactor=redactor)
        _append(parts, "delay_seconds", payload.get("delay_seconds"), redactor=redactor)
        _append_error(parts, payload, limit=error_summary_limit, redactor=redactor)
        _append_retry_diagnostics(parts, payload, redactor=redactor)
    elif event_type == EventType.SESSION_LIMIT_REACHED:
        _append(parts, "limit", payload.get("limit"), redactor=redactor)
        _append(parts, "actual", payload.get("actual"), redactor=redactor)
        _append(parts, "maximum", payload.get("maximum"), redactor=redactor)
        _append(parts, "message", payload.get("message"), redactor=redactor)
        _append_cost_diagnostics(parts, payload.get("cost_summary"), redactor=redactor)
    elif event_type in {
        EventType.TOOL_CALL_STARTED,
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_FAILED,
        EventType.TOOL_CALL_BLOCKED,
        EventType.TOOL_CALL_APPROVAL_REQUESTED,
        EventType.TOOL_CALL_APPROVED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
        EventType.TOOL_CALL_APPROVAL_EXPIRED,
    }:
        _append(parts, "tool", event.tool_name, redactor=redactor)
        _append(parts, "call", payload.get("tool_call_id"), redactor=redactor)
        _append_error(parts, payload, limit=error_summary_limit, redactor=redactor)
        _append_tool_result_projection(parts, payload, redactor=redactor)
        if event_type == EventType.TOOL_CALL_FAILED:
            projection = payload.get("tool_result_projection")
            if not tool_result_projection_suppresses_result_content(projection):
                _append_tool_result_reason(
                    parts,
                    payload,
                    limit=error_summary_limit,
                    redactor=redactor,
                )
        elif event_type == EventType.TOOL_CALL_BLOCKED:
            _append_policy_denial(
                parts,
                payload,
                limit=error_summary_limit,
                redactor=redactor,
            )
    elif event_type in {
        EventType.SESSION_FAILED,
        EventType.MODEL_ERROR,
        EventType.TASK_FAILED,
        EventType.HOOK_FAILED,
        EventType.RUNTIME_INTERACTION_TRANSITION_ACKNOWLEDGEMENT_FAILED,
        EventType.RUNTIME_SINK_FAILED,
        EventType.CONTEXT_COMPACTION_FAILED,
    }:
        _append_error(parts, payload, limit=error_summary_limit, redactor=redactor)
        if event_type == EventType.MODEL_ERROR:
            _append_retry_diagnostics(parts, payload, redactor=redactor)
    elif event_type in {
        EventType.TASK_CREATED,
        EventType.TASK_STARTED,
        EventType.TASK_COMPLETED,
        EventType.TASK_CANCELLED,
    }:
        _append(parts, "task", payload.get("task_id"), redactor=redactor)
    elif event_type == EventType.CONTEXT_COMPACTION_COMPLETED:
        _append(parts, "messages_before", payload.get("messages_before"), redactor=redactor)
        _append(parts, "messages_after", payload.get("messages_after"), redactor=redactor)
        _append(parts, "summary_chars", payload.get("summary_chars"), redactor=redactor)
    elif event_type == EventType.SESSION_CHECKPOINTED:
        _append(parts, "checkpoint", payload.get("checkpoint"), redactor=redactor)
    return " | ".join(parts)


def _identity(event: Event, *, redactor: SecretRedactor) -> str:
    parts = [_clean(event.session_id, redactor=redactor)]
    if event.agent_name:
        parts.append(f"agent={_clean(event.agent_name, redactor=redactor)}")
    if event.environment_name:
        parts.append(f"env={_clean(event.environment_name, redactor=redactor)}")
    return " ".join(parts)


def _append_retry_diagnostics(
    parts: list[str], payload: dict[str, Any], *, redactor: SecretRedactor
) -> None:
    for key in (
        "retry_disposition",
        "retry_suppression",
        "provider_retryable",
        "matched_error_code",
        "attempt",
        "max_attempts",
        "effective_max_attempts",
    ):
        _append(parts, key, payload.get(key), redactor=redactor)


def _append(
    parts: list[str],
    key: str,
    value: Any,
    *,
    redactor: SecretRedactor,
) -> None:
    if value is None:
        return
    if type(value) in {str, int, float, bool}:
        parts.append(f"{key}={_clean(str(value), redactor=redactor)}")


def _append_usage(parts: list[str], usage: Any, *, redactor: SecretRedactor) -> None:
    if type(usage) is not dict:
        return
    _append(parts, "input_tokens", usage.get("input_tokens"), redactor=redactor)
    _append(parts, "output_tokens", usage.get("output_tokens"), redactor=redactor)
    _append(parts, "total_tokens", usage.get("total_tokens"), redactor=redactor)
    _append(
        parts,
        "reasoning_output_tokens",
        usage.get("reasoning_output_tokens"),
        redactor=redactor,
    )
    cache = usage.get("cache")
    if type(cache) is dict:
        _append(parts, "cache_read_tokens", cache.get("read_tokens"), redactor=redactor)
        _append(parts, "cache_write_tokens", cache.get("write_tokens"), redactor=redactor)
        _append(
            parts,
            "cached_input_tokens",
            cache.get("cached_input_tokens"),
            redactor=redactor,
        )
        return
    input_details = usage.get("input_tokens_details")
    if type(input_details) is dict:
        _append(parts, "cached_tokens", input_details.get("cached_tokens"), redactor=redactor)


def _append_cost_diagnostics(
    parts: list[str],
    cost_summary: Any,
    *,
    redactor: SecretRedactor,
) -> None:
    if type(cost_summary) is not dict:
        return
    _append(
        parts,
        "unpriced_model_steps",
        cost_summary.get("unpriced_model_steps"),
        redactor=redactor,
    )
    line_items = cost_summary.get("line_items")
    if type(line_items) is not list:
        return
    unpriced_models: list[str] = []
    for item in line_items:
        if type(item) is not dict or item.get("priced") is not False:
            continue
        provider = item.get("provider_name")
        model = item.get("model")
        if type(provider) is not str or type(model) is not str:
            continue
        model_label = f"{provider}/{model}"
        requested_model = item.get("requested_model")
        if type(requested_model) is str and requested_model != model:
            model_label = f"{model_label} requested={requested_model}"
        unpriced_models.append(model_label)
        if len(unpriced_models) >= 3:
            break
    if unpriced_models:
        parts.append("unpriced_models=" + _clean(",".join(unpriced_models), redactor=redactor))


def _append_tool_result_reason(
    parts: list[str],
    payload: dict[str, Any],
    *,
    limit: int,
    redactor: SecretRedactor,
) -> None:
    # A tool failure's message lives in the ToolResult content (payload["result"]),
    # not a top-level "error" key, so the default ERROR line would otherwise carry
    # no reason. Surface it (bounded and redacted).
    result = payload.get("result")
    if type(result) is dict:
        content = result.get("content")
        if type(content) is str and content:
            parts.append(f"reason={_truncate(_clean(content, redactor=redactor), limit)}")


def _append_tool_result_projection(
    parts: list[str],
    payload: dict[str, Any],
    *,
    redactor: SecretRedactor,
) -> None:
    projection = payload.get("tool_result_projection")
    if type(projection) is not dict:
        return
    for key in (
        "status",
        "policy_id",
        "original_bytes",
        "projected_bytes",
        "original_token_estimate",
        "projected_token_estimate",
        "token_estimation_method",
        "artifact_id",
        "artifact_sha256",
        "failure_type",
    ):
        _append(
            parts,
            f"projection_{key}",
            projection.get(key),
            redactor=redactor,
        )
    settlement = projection.get("artifact_write_settlement")
    if type(settlement) is not dict:
        return
    for key in (
        "status",
        "operation_id",
        "artifact_id",
        "store_identity_sha256",
        "phase",
        "observation",
        "elapsed_ms",
    ):
        _append(
            parts,
            f"artifact_write_settlement_{key}",
            settlement.get(key),
            redactor=redactor,
        )


def _append_policy_denial(
    parts: list[str],
    payload: dict[str, Any],
    *,
    limit: int,
    redactor: SecretRedactor,
) -> None:
    denied_by = payload.get("denied_by")
    decision = "hold" if tool_call_held(payload) else payload.get("decision")
    reason = payload.get("reason")
    _append(parts, "denied_by", denied_by, redactor=redactor)
    _append(parts, "decision", decision, redactor=redactor)
    if type(reason) is str and reason:
        parts.append(f"reason={_truncate(_clean(reason, redactor=redactor), limit)}")


def _append_error(
    parts: list[str],
    payload: dict[str, Any],
    *,
    limit: int,
    redactor: SecretRedactor,
) -> None:
    error_type = payload.get("error_type")
    error = payload.get("error")
    if type(error_type) is str and error_type:
        parts.append(f"error_type={_clean(error_type, redactor=redactor)}")
    if type(error) is str and error:
        parts.append(f"error={_truncate(_clean(error, redactor=redactor), limit)}")


def _clean(value: str, *, redactor: SecretRedactor) -> str:
    return redactor.redact_text(value).encode("unicode_escape").decode("ascii")


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return f"{value[:limit]}..."
