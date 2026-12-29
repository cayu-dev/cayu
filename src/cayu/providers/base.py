from __future__ import annotations

import asyncio
import json
import math
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializeAsAny,
    ValidationInfo,
    field_validator,
    model_validator,
)

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    copy_durable_json_value,
    copy_json_value,
    require_clean_nonblank,
    require_durable_clean_nonblank,
    require_durable_text,
    require_nonblank,
)
from cayu.artifacts.attachments import file_attachment_from_payload
from cayu.budgets.billing import BillingIdentity
from cayu.budgets.request_charges import PendingRequestCharge, RequestCharge
from cayu.connections.models import MODEL_SLOT_PATTERN
from cayu.context.thinking import ThinkingConfig
from cayu.deadlines import current_execution_deadline
from cayu.messages import (
    CitationPart,
    FilePart,
    HostedToolCallPart,
    Message,
    MessageRole,
    PeerContentPart,
    ProviderStatePart,
    StructuredOutputPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    _without_structured_output_parts,
)
from cayu.providers._api_error_diagnostics import transport_fields
from cayu.providers._limit_refusals import limit_fields
from cayu.providers._policy_refusals import refusal_fields
from cayu.providers._rejection_diagnostics import rejection_fields
from cayu.providers._thinking import copy_preflight_thinking
from cayu.providers.cache import CachePolicy, RequestCacheProjection
from cayu.providers.deadlines import (
    ProviderDeadlineKind,
    ProviderProgressKind,
    ProviderStreamDeadlineController,
    ProviderStreamDeadlineEvidence,
    ProviderStreamDeadlineExceeded,
    ProviderStreamDeadlines,
    bind_provider_deadline_controller,
    reset_provider_deadline_controller,
)
from cayu.providers.hosted import (
    HostedTool,
    HostedToolCapabilityError,
    copy_hosted_tools,
)
from cayu.providers.operations import (
    ProviderOperationAdapter,
    ProviderOperationMode,
    ProviderOperationRecoveryMetadata,
    ProviderOperationStatus,
)
from cayu.providers.request_controls import ModelRequestControls
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity

if TYPE_CHECKING:
    from cayu.budgets.pricing import ModelCatalog

_REQUEST_FOOTPRINT_SAFE_PROVIDER_OPTION_KEYS = frozenset(
    {
        "frequency_penalty",
        "logprobs",
        "max_completion_tokens",
        "max_output_tokens",
        "max_tokens",
        "n",
        "output_config",
        "parallel_tool_calls",
        "presence_penalty",
        "reasoning",
        "reasoning_effort",
        "seed",
        "service_tier",
        "stop",
        "stop_sequences",
        "stream",
        "temperature",
        "thinking",
        "tool_choice",
        "top_k",
        "top_logprobs",
        "top_p",
    }
)

# Provider options that only say where a provider may find a cached prompt
# prefix. They change neither what the model is asked nor what it may do, so an
# execution profile leaves them out, as it does timeouts.
CACHE_HINT_PROVIDER_OPTION_KEYS = frozenset({"prompt_cache_key"})

_DEFAULT_FINGERPRINT_RUNTIME_OPTION_KEYS = frozenset(
    {
        "agent_metadata",
        "cache_policy",
        "cayu_file_attachments",
        "environment_metadata",
        "step",
        "structured_output",
        "targeted_tool_native_cache_anchor",
        "call_tool_core_callable",
        "callable_tool_names",
        "thinking",
    }
)

OPENAI_ADDITIONAL_TOOLS_PROTOCOL = "openai.additional_tools.v1"
OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL = "openai.tool_search.client.v1"
OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL = "openai.tool_search.hosted.v1"
# Matches TOOL_CATALOGUE_MAX_TOOLS. The per-schema and total byte bounds below
# limit a request's size; a catalogue that exceeds them resolves to portable
# search_tools (or is rejected before dispatch when hosted search is required).
TOOL_DISCOVERY_PROJECTION_MAX_TOOLS = 10_000
TOOL_DISCOVERY_PROJECTION_MAX_SCHEMA_BYTES = 64 * 1024
TOOL_DISCOVERY_PROJECTION_MAX_TOTAL_BYTES = 1024 * 1024
TARGETED_TOOL_PROJECTION_MARKER_TYPE = "cayu.targeted-tool-projection-marker"
TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION = "targeted_tool_native_cache_anchor"
CALL_TOOL_CORE_CALLABLE_OPTION = "call_tool_core_callable"
CALLABLE_TOOL_NAMES_OPTION = "callable_tool_names"


def call_tool_core_callable(options: Mapping[str, Any]) -> bool:
    """Return whether the stable call_tool definition is executable in this request."""

    value = options.get(CALL_TOOL_CORE_CALLABLE_OPTION, False)
    if type(value) is not bool:
        raise ValueError("The call_tool core callability marker must be a bool.")
    return value


def callable_tool_names(options: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Return the request tools callable in this step, or ``None`` when all are.

    When present, ``ModelRequest.tools`` is a stable catalogue and this names
    the subset the model may call. Adapters with a native allow-list send it
    (OpenAI Responses uses an ``allowed_tools`` tool choice); others send the
    catalogue unchanged and the runtime refuses calls outside the subset.
    """

    value = options.get(CALLABLE_TOOL_NAMES_OPTION)
    if value is None:
        return None
    if type(value) is not list or any(type(name) is not str for name in value):
        raise ValueError("callable_tool_names must be a list of tool names.")
    names = tuple(
        require_durable_clean_nonblank(name, CALLABLE_TOOL_NAMES_OPTION) for name in value
    )
    if len(names) != len(set(names)):
        raise ValueError("callable_tool_names cannot repeat a tool name.")
    return names


def targeted_tool_native_cache_anchor_name(options: Mapping[str, Any]) -> str | None:
    """Return the runtime-owned stable tool name anchoring a native cache namespace."""

    value = options.get(TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION)
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError("The targeted-tool native cache anchor must be a string.")
    return require_durable_clean_nonblank(value, TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION)


def privacy_safe_provider_option_projection(value: object) -> dict[str, Any]:
    """Copy allow-listed provider tuning options without arbitrary metadata."""

    if type(value) is not dict:
        return {}
    return {
        key: copy_json_value(option, f"request footprint provider option {key}")
        for key, option in value.items()
        if type(key) is str
        and key in _REQUEST_FOOTPRINT_SAFE_PROVIDER_OPTION_KEYS
        and option is not None
        and (key != "stream" or type(option) is bool)
    }


def _preflight_provider_portable_messages(
    *,
    model: str,
    messages: list[Message],
    tools: list[dict[str, Any]],
    supports_system_messages: bool,
    supports_tool_history: bool,
    supports_tool_definitions: bool,
    supports_file_attachments: bool,
    supports_peer_content: bool = False,
    tool_name_validator: Callable[[str], None] | None = None,
    tool_definition_validator: Callable[[Mapping[str, Any]], object] | None = None,
) -> None:
    """Validate the portable request material explicitly supported by one adapter."""

    require_clean_nonblank(model, "model")
    if type(messages) is not list or any(type(message) is not Message for message in messages):
        raise TypeError("Portable messages must be a list of exact Message instances.")
    if type(tools) is not list or any(type(tool) is not dict for tool in tools):
        raise TypeError("Portable tools must be a list of exact dictionaries.")
    if type(supports_system_messages) is not bool:
        raise TypeError("supports_system_messages must be a bool.")
    if type(supports_tool_history) is not bool:
        raise TypeError("supports_tool_history must be a bool.")
    if type(supports_tool_definitions) is not bool:
        raise TypeError("supports_tool_definitions must be a bool.")
    if type(supports_file_attachments) is not bool:
        raise TypeError("supports_file_attachments must be a bool.")
    if type(supports_peer_content) is not bool:
        raise TypeError("supports_peer_content must be a bool.")
    if tool_name_validator is not None and not callable(tool_name_validator):
        raise TypeError("tool_name_validator must be callable or None.")
    if tool_definition_validator is not None and not callable(tool_definition_validator):
        raise TypeError("tool_definition_validator must be callable or None.")

    for message in messages:
        if message.role is MessageRole.SYSTEM and not supports_system_messages:
            raise ValueError("Target provider does not declare system-message support.")
        for part in message.content:
            if type(part) is TextPart:
                continue
            if type(part) is ToolCallPart:
                if not supports_tool_history:
                    raise ValueError(
                        "Target provider does not declare portable tool-history support."
                    )
                if tool_name_validator is not None:
                    tool_name_validator(part.tool_name)
                continue
            if type(part) is ToolResultPart:
                if not supports_tool_history:
                    raise ValueError(
                        "Target provider does not declare portable tool-history support."
                    )
                if tool_name_validator is not None:
                    tool_name_validator(part.tool_name)
                for artifact in part.artifacts:
                    try:
                        attachment = file_attachment_from_payload(artifact)
                    except (TypeError, ValueError):
                        raise ValueError(
                            "Portable tool-result artifact claims an invalid file attachment."
                        ) from None
                    if attachment is not None and not supports_file_attachments:
                        raise ValueError(
                            "Target provider does not declare portable file-attachment support."
                        )
                continue
            if type(part) is FilePart:
                if supports_file_attachments:
                    continue
                raise ValueError(
                    "Target provider does not declare portable file-attachment support."
                )
            if type(part) in {ProviderStatePart, ThinkingPart}:
                raise ValueError(
                    "Portable target messages cannot contain provider state or thinking parts."
                )
            if type(part) in {HostedToolCallPart, CitationPart, StructuredOutputPart}:
                # Provider-neutral terminal evidence is not executable input.
                # The assistant text remains the portable conversation surface.
                continue
            if type(part) is PeerContentPart:
                # Peer content is historical, attributed external data.  A
                # provider may accept it only through its explicit adapter;
                # the generic preflight never treats it as user authority.
                if message.role is not MessageRole.ASSISTANT:
                    raise ValueError("Peer content is valid only in assistant history.")
                if not supports_peer_content:
                    raise ValueError("Target provider does not declare peer-content support.")
                continue
            raise TypeError("Portable target messages contain an unsupported message part.")

    if tools and not supports_tool_definitions:
        raise ValueError("Target provider does not declare portable tool-definition support.")
    for tool in tools:
        copied_tool = copy_durable_json_value(tool, "portable tools")
        if type(copied_tool) is not dict:
            raise AssertionError("Portable tool copying changed its object shape.")
        name = copied_tool.get("name")
        if type(name) is not str:
            raise ValueError("Portable tool definitions require a string name.")
        require_clean_nonblank(name, "tool name")
        description = copied_tool.get("description", "")
        if type(description) is not str:
            raise ValueError("Portable tool definitions require a string description.")
        input_schema = copied_tool.get("input_schema", {})
        if type(input_schema) is not dict:
            raise ValueError("Portable tool definitions require an object input_schema.")
        if tool_definition_validator is not None:
            tool_definition_validator(copied_tool)


class ModelStreamEventType(StrEnum):
    TEXT_DELTA = "text_delta"
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    HOSTED_TOOL_CALL = "hosted_tool_call"
    CITATION = "citation"
    COMPLETED = "completed"
    ERROR = "error"


class ModelFinishReason(StrEnum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    UNKNOWN = "unknown"


class InputTokenCountMethod(StrEnum):
    """How a provider counted one model request before submission."""

    OFFICIAL = "official"
    LOCAL_TOKENIZER = "local_tokenizer"
    HEURISTIC = "heuristic"
    UNAVAILABLE = "unavailable"


class InputTokenCountConfidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNAVAILABLE = "unavailable"


class UsageDialect(StrEnum):
    """How a provider's raw usage payload encodes token counters.

    The runtime's usage normalizer folds cache tokens differently per dialect
    (Anthropic reports cache read/write tokens in separate fields excluded from
    ``input_tokens``; Gemini may exclude hidden thinking tokens from
    ``completion_tokens`` while including them in ``total_tokens``; OpenAI nests
    cached input in ``*_tokens_details``). A
    provider whose registered ``name`` is not one of the built-in aliases —
    Claude reached through Bedrock, a gateway, or a renamed adapter — must
    declare its dialect here so the normalizer folds cache tokens correctly
    instead of silently undercounting (and under-billing) them. ``AUTO`` (the
    default) lets the normalizer infer the dialect from the payload shape.
    """

    AUTO = "auto"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OPENAI = "openai"
    GENERIC = "generic"


def copy_usage_dialect(value: object, field_name: str = "usage_dialect") -> UsageDialect:
    """Validate and detach a provider's declared usage-accounting dialect.

    Provider attributes are extension-owned and remain mutable after registration.
    Accept exact built-in strings for compatibility, but never invoke methods on a
    provider-owned ``str`` subclass while establishing accounting authority.
    """

    if type(value) is UsageDialect:
        return value
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a UsageDialect or string.")
    try:
        return UsageDialect(value)
    except ValueError:
        raise ValueError(
            f"{field_name} must be one of: auto, anthropic, gemini, openai, generic."
        ) from None


class ModelProviderError(RuntimeError):
    """Provider-neutral structured model provider failure.

    Provider adapters should raise subclasses of this (or wrap SDK/HTTP failures
    into it) instead of flattening failures to bare message strings. The typed
    fields let runtime code classify retries (`status_code`, `retryable`,
    `retry_after_s`) and let observability keep the provider's own error
    identity (`error_type`, `error_code`, `request_id`) without re-parsing
    message text. `retryable` is tri-state: ``None`` means the provider did not
    classify the failure, leaving the decision to runtime retry policy.
    `limit_refusal` holds the checked ``provider_limit_*`` fields a provider gave
    for a limit that refused the request (its scope, when it resets, its name and
    who can change it); it is empty when the provider named none, and it never
    decides a retry.
    `provider_refusal` holds the checked ``provider_refusal`` (``"policy"``) and
    ``provider_refusal_code`` fields when the provider declined the request on
    policy or safety grounds; such a failure is final on its model, and an explicit
    ordinary-model failover may move past it.
    """

    # Only a transport that observed the request can supply this diagnostic.
    _api_request_mode: str | None = None
    _api_transport_origin: str | None = None
    # True when the code that read the answer has proof that the provider refused the
    # model request before running it. Without it, a retry policy cannot override
    # ``retryable``.
    _request_refused: bool | None = None
    # How a request got no answer, set only by the transport that sent it. A provider
    # can write any error type, so the type alone doesn't say this.
    _transport_failure_kind: Literal["connection", "timeout"] | None = None

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        error_type: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        retryable: bool | None = None,
        retry_after_s: float | None = None,
        response_body: str | None = None,
        rejection_diagnostic: dict[str, str] | None = None,
        limit_refusal: dict[str, str] | None = None,
        provider_refusal: dict[str, str] | None = None,
    ) -> None:
        super().__init__(require_nonblank(message, "message"))
        self.provider = require_clean_nonblank(provider, "provider")
        if status_code is not None and (
            type(status_code) is not int or status_code < 100 or status_code > 599
        ):
            raise ValueError("status_code must be a valid HTTP status code.")
        self.status_code = status_code
        self.error_type = _optional_clean_error_field(error_type, "error_type")
        self.error_code = _optional_clean_error_field(error_code, "error_code")
        self.request_id = _optional_clean_error_field(request_id, "request_id")
        if retryable is not None and type(retryable) is not bool:
            raise ValueError("retryable must be a boolean.")
        self.retryable = retryable
        if retry_after_s is not None:
            if type(retry_after_s) not in {int, float}:
                raise ValueError("retry_after_s must be a finite non-negative number.")
            try:
                retry_after_s = float(retry_after_s)
            except OverflowError:
                raise ValueError("retry_after_s must be a finite non-negative number.") from None
            if not math.isfinite(retry_after_s) or retry_after_s < 0:
                raise ValueError("retry_after_s must be a finite non-negative number.")
        self.retry_after_s = retry_after_s
        self.response_body = response_body
        self.rejection_diagnostic = rejection_fields(rejection_diagnostic)
        self.limit_refusal = limit_fields(limit_refusal)
        self.provider_refusal = refusal_fields(provider_refusal)
        if self.provider_refusal:
            # A policy refusal is final on the model that gave it.
            self.retryable = False

    def _with_transport_fields(self, payload: Mapping[str, object]) -> Self:
        labels = transport_fields(
            payload.get("provider_api_classification_origin"),
            payload.get("provider_api_request_mode"),
        )
        self._api_transport_origin = labels.get("provider_api_classification_origin")
        self._api_request_mode = labels.get("provider_api_request_mode")
        return self

    def error_payload_fields(self) -> dict[str, Any]:
        """JSON-safe structured fields for model stream error payloads.

        Key naming mirrors runtime context-overflow event payloads: the
        provider's own error identity uses the ``provider_error_*`` prefix so
        it cannot collide with the Python-exception ``error_type`` key.
        """
        payload: dict[str, Any] = {"provider": self.provider}
        payload.update(transport_fields(self._api_transport_origin, self._api_request_mode))
        payload.update(rejection_fields(self.rejection_diagnostic))
        payload.update(limit_fields(self.limit_refusal))
        payload.update(refusal_fields(self.provider_refusal))
        if self.status_code is not None:
            payload["status_code"] = self.status_code
        if self.error_type is not None:
            payload["provider_error_type"] = self.error_type
        if self.error_code is not None:
            payload["provider_error_code"] = self.error_code
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        if self.retryable is not None:
            payload["retryable"] = self.retryable
        if self.retry_after_s is not None:
            payload["retry_after_s"] = self.retry_after_s
        return payload


MANUAL_MODEL_STREAM_RECOVERY_DISPOSITION = "manual_settlement_required"
EXACT_MODEL_STREAM_RECOVERY_DISPOSITION = "reattach_exact_operation"
ModelStreamRecoveryDisposition = Literal["manual_settlement_required", "reattach_exact_operation"]


class AuxiliaryInferenceUnsupportedError(ModelProviderError):
    """The registered adapter cannot safely prepare managed auxiliary inference."""

    def __init__(self, *, provider: str) -> None:
        super().__init__(
            "Provider does not support this managed auxiliary inference request.",
            provider=provider,
            error_type="auxiliary_inference_unsupported",
            retryable=False,
        )


class ProviderNotConfigured(RuntimeError):
    """No usable model provider is set up; the message says what to set.

    Raise it from ``ModelProvider.preflight_model_target`` in a placeholder that
    stands in for a provider the configuration hasn't selected or can't build
    (a missing ``CAYU_PROVIDER`` or API key). Cayu's run routes answer 503 with the
    message, so an app can show it as it is. It is a ``RuntimeError``, so code that
    caught the placeholder's plain ``RuntimeError`` keeps working.
    """


class ModelStreamDeadlineError(ModelProviderError):
    """Typed content-free expiry of one dispatched model stream."""

    def __init__(
        self,
        *,
        provider: str,
        evidence: ProviderStreamDeadlineEvidence,
        stream_cleanup_failed: bool = False,
        recovery_disposition: ModelStreamRecoveryDisposition = (
            MANUAL_MODEL_STREAM_RECOVERY_DISPOSITION
        ),
    ) -> None:
        if type(evidence) is not ProviderStreamDeadlineEvidence:
            raise TypeError("evidence must be ProviderStreamDeadlineEvidence.")
        if type(stream_cleanup_failed) is not bool:
            raise TypeError("stream_cleanup_failed must be a bool.")
        if recovery_disposition not in {
            MANUAL_MODEL_STREAM_RECOVERY_DISPOSITION,
            EXACT_MODEL_STREAM_RECOVERY_DISPOSITION,
        }:
            raise ValueError("recovery_disposition is unsupported.")
        self.deadline_evidence = evidence
        self.stream_cleanup_failed = stream_cleanup_failed
        self.recovery_disposition = recovery_disposition
        super().__init__(
            f"Model provider stream exceeded its {evidence.deadline_kind.value} deadline.",
            provider=provider,
            error_type="ModelStreamDeadlineError",
            error_code=f"provider_stream_{evidence.deadline_kind.value}_timeout",
            retryable=False,
        )

    def error_payload_fields(self) -> dict[str, Any]:
        payload = {
            **super().error_payload_fields(),
            **self.deadline_evidence.payload(),
            "provider_effect_outcome": "unknown",
            "provider_recovery_disposition": self.recovery_disposition,
        }
        if self.stream_cleanup_failed:
            payload["stream_cleanup_failed"] = True
        return payload


class ModelContextOverflowError(ModelProviderError):
    """Provider-neutral signal that a model request was too large for context.

    Provider adapters should raise this only for clear context-window or request-size
    overflow responses. Runtime recovery can then shrink model-facing context and
    retry without depending on provider-specific exception classes. Overflow is
    never retryable as-is (`retryable=False`); recovery must shrink context first.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        error_type: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        response_body: str | None = None,
    ) -> None:
        ModelProviderError.__init__(
            self,
            message,
            provider=provider,
            status_code=status_code,
            error_type=error_type,
            error_code=error_code,
            request_id=request_id,
            retryable=False,
            response_body=response_body,
        )


def _optional_clean_error_field(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return require_clean_nonblank(value, field_name)


class NativeStructuredOutputSchemaInvalid(ValueError):
    """A ``strategy=NATIVE`` structured-output JSON Schema uses constructs the
    resolved provider's native mode would reject at request time.

    Raised by ``ModelProvider.preflight_native_structured_output_schema``
    before any session is created or transitioned, so the caller can fix the
    schema (the message names the offending JSON path, e.g.
    ``$/properties/address``) or retry with ``strategy="tool"`` (same JSON
    contract, provider-neutral transport). Subclasses ``ValueError`` so
    existing handlers (including the server's 4xx mapping) keep working.
    """


class InputTokenCountResult(BaseModel):
    """Provider-neutral input token count for a model request.

    Official provider counters should use `method="official"` and
    `confidence="high"`. Official remote counters can add latency and consume
    provider rate limits. Their billing behavior is provider-specific and
    should be documented in `metadata` when known. Local tokenizers and
    heuristics are useful for observability, but callers should not treat them
    as hard provider-limit guarantees.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    input_tokens: int | None = Field(default=None, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    method: InputTokenCountMethod
    confidence: InputTokenCountConfidence
    components: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("method", mode="before")
    @classmethod
    def validate_method(cls, value: object) -> InputTokenCountMethod:
        if isinstance(value, InputTokenCountMethod):
            return value
        if not isinstance(value, str):
            raise ValueError("`method` must be a string.")
        return InputTokenCountMethod(require_durable_clean_nonblank(value, "method"))

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_confidence(cls, value: object) -> InputTokenCountConfidence:
        if isinstance(value, InputTokenCountConfidence):
            return value
        if not isinstance(value, str):
            raise ValueError("`confidence` must be a string.")
        return InputTokenCountConfidence(require_durable_clean_nonblank(value, "confidence"))

    @field_validator("components", mode="before")
    @classmethod
    def copy_components(cls, value: dict[str, Any]) -> dict[str, int]:
        copied = copy_durable_json_value(value, "components")
        if type(copied) is not dict:
            raise ValueError("`components` must be a dictionary.")
        result: dict[str, int] = {}
        for key, component_value in copied.items():
            if type(key) is not str:
                raise ValueError("Input token count component keys must be strings.")
            clean_key = require_durable_clean_nonblank(key, "component key")
            if type(component_value) is not int:
                raise ValueError("Input token count component values must be integers.")
            if component_value < 0:
                raise ValueError("Input token count component values must be non-negative.")
            result[clean_key] = component_value
        return result

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        copied = copy_durable_json_value(value, "metadata")
        if type(copied) is not dict:
            raise ValueError("`metadata` must be a dictionary.")
        return copied


class ModelContextPressureProfile(BaseModel):
    """Provider-supplied local context-pressure estimation hints."""

    model_config = ConfigDict(extra="forbid")

    image_min_tokens: int = Field(default=32, ge=0)
    document_min_tokens: int = Field(default=0, ge=0)
    document_bytes_per_token: int = Field(default=3, ge=1)
    tool_schema_chars_per_token: int = Field(default=4, ge=1)


def copy_model_context_pressure_profile(
    profile: ModelContextPressureProfile | None,
) -> ModelContextPressureProfile:
    if profile is None:
        return ModelContextPressureProfile()
    if type(profile) is not ModelContextPressureProfile:
        raise TypeError("Context pressure profile must be a ModelContextPressureProfile.")
    return ModelContextPressureProfile(**profile.model_dump())


class ModelCompletion(BaseModel):
    """Provider-neutral completion metadata for a model step."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    finish_reason: ModelFinishReason
    raw_finish_reason: str | None = None
    status: str | None = None
    end_turn: bool | None = None

    @field_validator("finish_reason", mode="before")
    @classmethod
    def validate_finish_reason(cls, value: object) -> ModelFinishReason:
        if isinstance(value, ModelFinishReason):
            return value
        if not isinstance(value, str):
            raise ValueError("`finish_reason` must be a string.")
        return ModelFinishReason(require_durable_clean_nonblank(value, "finish_reason"))

    @field_validator("raw_finish_reason", "status")
    @classmethod
    def validate_optional_clean_string(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("end_turn", mode="before")
    @classmethod
    def validate_end_turn(cls, value: object) -> bool | None:
        if value is None or type(value) is bool:
            return value
        raise ValueError("`end_turn` must be a boolean or null.")


class TargetedToolProjectionRequest(BaseModel):
    """Ephemeral provider projection anchored by one durable transcript marker."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    protocol: Literal["openai.additional_tools.v1"] = OPENAI_ADDITIONAL_TOOLS_PROTOCOL
    marker_id: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    tools: tuple[dict[str, Any], ...] = Field(min_length=1, max_length=32)

    @field_validator("tools", mode="before")
    @classmethod
    def copy_tools(cls, value: object) -> tuple[dict[str, Any], ...]:
        if not isinstance(value, (list, tuple)):
            raise TypeError("Targeted projection tools must be a sequence.")
        copied = copy_durable_json_value(list(value), "targeted projection tools")
        if type(copied) is not list or any(type(tool) is not dict for tool in copied):
            raise TypeError("Targeted projection tools must contain objects.")
        return tuple(copied)

    @model_validator(mode="after")
    def validate_tools(self) -> TargetedToolProjectionRequest:
        if not self.tools:
            raise ValueError("A targeted tool projection must contain at least one tool.")
        names: list[str] = []
        for tool in self.tools:
            if set(tool) != {"name", "description", "input_schema"}:
                raise ValueError("Targeted projection tools must use the canonical tool shape.")
            name = tool.get("name")
            description = tool.get("description")
            input_schema = tool.get("input_schema")
            if type(name) is not str or type(description) is not str:
                raise ValueError("Targeted projection tool text fields must be strings.")
            require_clean_nonblank(name, "targeted projection tool name")
            if type(input_schema) is not dict:
                raise ValueError("Targeted projection tool input_schema must be an object.")
            names.append(name)
        if len(names) != len(set(names)) or names != sorted(names):
            raise ValueError("Targeted projection tools must have unique canonical names.")
        return self


def _tool_discovery_projection_bytes(value: Mapping[str, Any]) -> int:
    """Return the size a discovery projection bound measures for one JSON object."""

    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


class ToolDiscoveryProjectionRequest(BaseModel):
    """Provider-native projection of Cayu's durable discovery protocol."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    protocol: Literal[
        "openai.tool_search.client.v1",
        "openai.tool_search.hosted.v1",
    ] = OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL
    loaded_tools: tuple[dict[str, Any], ...] = Field(
        default=(),
        max_length=TOOL_DISCOVERY_PROJECTION_MAX_TOOLS,
    )
    candidate_tools: tuple[dict[str, Any], ...] = Field(
        default=(),
        max_length=TOOL_DISCOVERY_PROJECTION_MAX_TOOLS,
    )
    generation_id: str | None = Field(default=None, min_length=71, max_length=71)

    @field_validator("generation_id")
    @classmethod
    def validate_generation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.startswith("sha256:") or any(
            character not in "0123456789abcdef" for character in value[7:]
        ):
            raise ValueError("generation_id must be a lowercase SHA-256 identity.")
        return value

    @field_validator("loaded_tools", "candidate_tools", mode="before")
    @classmethod
    def copy_tools(cls, value: object, info) -> tuple[dict[str, Any], ...]:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{info.field_name} must be a sequence.")
        copied = copy_durable_json_value(list(value), info.field_name)
        if type(copied) is not list or any(type(tool) is not dict for tool in copied):
            raise TypeError(f"{info.field_name} must contain objects.")
        return tuple(copied)

    @model_validator(mode="after")
    def validate_tools(self) -> ToolDiscoveryProjectionRequest:
        if self.protocol == OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL and self.candidate_tools:
            raise ValueError("Client Tool Search cannot carry hosted candidate tools.")
        if self.protocol == OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL and self.generation_id is not None:
            raise ValueError("Client Tool Search cannot carry a hosted generation identity.")
        if self.protocol == OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL and self.generation_id is None:
            raise ValueError("Hosted Tool Search requires a branch-local generation identity.")
        for field_name, tools in (
            ("loaded_tools", self.loaded_tools),
            ("candidate_tools", self.candidate_tools),
        ):
            names: list[str] = []
            total_bytes = 0
            for tool in tools:
                if set(tool) != {"name", "description", "input_schema"}:
                    raise ValueError(f"{field_name} must use the canonical discovery-tool shape.")
                name = tool.get("name")
                description = tool.get("description")
                input_schema = tool.get("input_schema")
                if type(name) is not str or type(description) is not str:
                    raise ValueError(f"{field_name} text fields must be strings.")
                names.append(require_clean_nonblank(name, f"{field_name} tool name"))
                if type(input_schema) is not dict:
                    raise ValueError(f"{field_name} input_schema must be an object.")
                if (
                    _tool_discovery_projection_bytes(input_schema)
                    > TOOL_DISCOVERY_PROJECTION_MAX_SCHEMA_BYTES
                ):
                    raise ValueError(
                        f"{field_name} contains a schema larger than "
                        f"{TOOL_DISCOVERY_PROJECTION_MAX_SCHEMA_BYTES} bytes."
                    )
                total_bytes += _tool_discovery_projection_bytes(tool)
            if names != sorted(names) or len(names) != len(set(names)):
                raise ValueError(f"{field_name} must have unique canonical names.")
            if total_bytes > TOOL_DISCOVERY_PROJECTION_MAX_TOTAL_BYTES:
                raise ValueError(
                    f"{field_name} cannot exceed "
                    f"{TOOL_DISCOVERY_PROJECTION_MAX_TOTAL_BYTES} aggregate bytes."
                )
        if self.protocol == OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL:
            candidates_by_name = {cast("str", tool["name"]): tool for tool in self.candidate_tools}
            if any(
                candidates_by_name.get(cast("str", tool["name"])) != tool
                for tool in self.loaded_tools
            ):
                raise ValueError(
                    "Hosted replay-loaded tools must be an exact subset of candidates."
                )
        return self

    @property
    def loaded_tool_names(self) -> tuple[str, ...]:
        """Return the canonical names without duplicating projection authority."""

        return tuple(cast("str", tool["name"]) for tool in self.loaded_tools)

    @property
    def candidate_tool_names(self) -> tuple[str, ...]:
        """Return hosted candidate names without duplicating projection authority."""

        return tuple(cast("str", tool["name"]) for tool in self.candidate_tools)


class ToolDiscoveryProjectionResult(BaseModel):
    """Normalized provider evidence for one hosted discovery selection."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    protocol: Literal["openai.tool_search.hosted.v1"] = OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL
    loaded_tools: tuple[dict[str, Any], ...] = Field(
        default=(),
        max_length=TOOL_DISCOVERY_PROJECTION_MAX_TOOLS,
    )

    @field_validator("loaded_tools", mode="before")
    @classmethod
    def copy_loaded_tools(cls, value: object) -> tuple[dict[str, Any], ...]:
        if not isinstance(value, (list, tuple)):
            raise TypeError("Loaded discovery tools must be a sequence.")
        copied = copy_durable_json_value(list(value), "loaded discovery tools")
        if type(copied) is not list or any(type(tool) is not dict for tool in copied):
            raise TypeError("Loaded discovery tools must contain objects.")
        copied_tools = cast("list[dict[str, Any]]", copied)
        copied_tools = sorted(copied_tools, key=lambda tool: str(tool.get("name", "")))
        validated = ToolDiscoveryProjectionRequest(
            protocol=OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL,
            loaded_tools=tuple(copied_tools),
        )
        return validated.loaded_tools

    @property
    def loaded_tool_names(self) -> tuple[str, ...]:
        return tuple(cast("str", tool["name"]) for tool in self.loaded_tools)


def has_peer_content(request: ModelRequest) -> bool:
    return any(
        type(part) is PeerContentPart for message in request.messages for part in message.content
    )


def reject_peer_token_counting(request: ModelRequest) -> None:
    """Remote counting has no authenticated peer-disclosure handoff."""
    if has_peer_content(request):
        from cayu.collaboration.peer_content import PeerContentUnavailable

        raise PeerContentUnavailable("Remote token counting cannot disclose peer content.")


async def record_peer_serialization(request: ModelRequest) -> None:
    """Notify the runtime owner after approved peer data is serialized.

    This is serialization evidence, not proof of transport acceptance. An opaque
    provider that does not report this boundary leaves its exposure unresolved.
    The observer is runtime-only and cannot be supplied in request JSON.
    """
    if request._peer_serialization_observer is not None:
        await request._peer_serialization_observer(request)
    elif any(
        type(part) is PeerContentPart for message in request.messages for part in message.content
    ):
        from cayu.collaboration.peer_content import PeerContentUnavailable

        raise PeerContentUnavailable("Peer serialization requires current runtime authority.")


MAX_CACHE_AFFINITY_KEY_CHARS = 64
_CACHE_AFFINITY_KEY_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
)


class ModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    _peer_serialization_observer: Callable[[ModelRequest], Awaitable[None]] | None = PrivateAttr(
        default=None
    )

    model: str
    messages: list[Message]
    tools: list[dict[str, Any]] = Field(default_factory=list)
    # Serialized as the provider's own type, so a request keeps every setting.
    hosted_tools: tuple[SerializeAsAny[HostedTool], ...] = ()
    targeted_tool_projection: TargetedToolProjectionRequest | None = None
    tool_discovery_projection: ToolDiscoveryProjectionRequest | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    cache_affinity_key: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Non-secret prompt-cache routing token for one conversation lineage.

    The runtime sets it to a digest of the session's fork-lineage root; direct
    callers may supply their own. Adapters whose API accepts a cache routing key
    send it (OpenAI Responses maps it to ``prompt_cache_key`` unless the caller
    set that option, and Chat Completions does the same when its
    ``prompt_cache_key`` setting is on); other adapters ignore it.
    """
    session_key: str | None = Field(default=None, exclude=True)
    """Non-secret token for the one session this request serves.

    The runtime sets it to a digest of the session's id. Unlike ``cache_affinity_key``,
    a fork gets its own. It is never serialized, so it is not part of a request's
    fingerprint or of anything sent to a model; a provider that keeps per-session state
    in memory, such as ``DemoModelProvider``'s script position, may key it on this.
    """
    step_key: str | None = Field(default=None, exclude=True)
    """Non-secret token for the one model step this request serves.

    The runtime sets it to the step's id, which a retry of that step keeps and the
    session's next step doesn't, so a provider can tell a repeated request from a new
    step even when the messages are identical. Never serialized, like ``session_key``.
    """
    model_slot: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """The agent's model slot this request serves, for attribution only.

    The runtime sets it for an agent registered with ``model_slot``. ``GatewayProvider``
    sends it in the request's ``cayu`` extension; other adapters ignore it. It never chooses
    or admits a model.
    ``GatewayProvider(api="responses")`` doesn't send it.
    """

    @field_validator("model_slot")
    @classmethod
    def validate_model_slot(cls, value: str | None) -> str | None:
        if value is not None and (
            type(value) is not str or not MODEL_SLOT_PATTERN.fullmatch(value)
        ):
            raise ValueError(
                "model_slot must be 1-63 lowercase letters, digits or interior hyphens."
            )
        return value

    @field_validator("cache_affinity_key", "session_key", "step_key")
    @classmethod
    def validate_routing_key(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        if (
            type(value) is not str
            or not 1 <= len(value) <= MAX_CACHE_AFFINITY_KEY_CHARS
            or any(character not in _CACHE_AFFINITY_KEY_CHARACTERS for character in value)
        ):
            raise ValueError(f"{info.field_name} must be 1-64 ASCII letters, digits, '-' or '_'.")
        return value

    @field_validator("targeted_tool_projection", mode="before")
    @classmethod
    def copy_targeted_tool_projection(
        cls,
        value: object,
    ) -> TargetedToolProjectionRequest | None:
        if value is None:
            return None
        if isinstance(value, TargetedToolProjectionRequest):
            value = value.model_dump(mode="python")
        return TargetedToolProjectionRequest.model_validate(value)

    @field_validator("tool_discovery_projection", mode="before")
    @classmethod
    def copy_tool_discovery_projection(
        cls,
        value: object,
    ) -> ToolDiscoveryProjectionRequest | None:
        if value is None:
            return None
        if isinstance(value, ToolDiscoveryProjectionRequest):
            value = value.model_dump(mode="python")
        return ToolDiscoveryProjectionRequest.model_validate(value)

    @field_validator("messages", mode="wrap")
    @classmethod
    def copy_messages(cls, value, handler):
        # Detaching validates each message in full, which is the one check of a
        # message per request. Existing instances skip the field's own pass: it
        # would only rerun Message's after-validator on the caller's instance,
        # whose walk that content already records as done.
        if type(value) is not list or any(type(message) is not Message for message in value):
            value = handler(value)
        return [
            projected
            for message in value
            if (projected := _without_structured_output_parts(message)) is not None
        ]

    @field_validator("tools", "options", mode="before")
    @classmethod
    def copy_json_request_data(cls, value, info):
        return copy_durable_json_value(value, info.field_name)

    @field_validator("hosted_tools", mode="before")
    @classmethod
    def validate_hosted_tools(cls, value: object) -> tuple[HostedTool, ...]:
        return copy_hosted_tools(value)

    @field_validator("model")
    @classmethod
    def validate_nonblank_model(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)


def _copy_provider_operation_recovery_metadata(
    value: ProviderOperationRecoveryMetadata | dict[str, Any] | None,
) -> ProviderOperationRecoveryMetadata | None:
    if value is None:
        return None
    if type(value) is ProviderOperationRecoveryMetadata:
        value = value.model_dump(mode="python")
    return ProviderOperationRecoveryMetadata.model_validate(value)


class ModelStreamEvent(BaseModel):
    """Provider-native stream event.

    Provider adapters may expose this lower-level shape while normalizing SDK
    responses. Runtime code must convert these events into Cayu `Event`
    records before persisting, dashboarding, or forwarding them.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    type: ModelStreamEventType
    delta: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    completion: ModelCompletion | None = None
    tool_discovery_result: ToolDiscoveryProjectionResult | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    recovery_metadata: ProviderOperationRecoveryMetadata | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    provider_operation_status: ProviderOperationStatus | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    @field_validator("payload", mode="before")
    @classmethod
    def copy_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        # Provider stream events are ephemeral, untrusted observations. They
        # must remain representable long enough to retain terminal usage even
        # when unrelated provider metadata is non-portable. Runtime consumers
        # validate strictly before any transcript, event, or checkpoint write.
        return copy_json_value(value, "payload")

    @field_validator("completion")
    @classmethod
    def copy_completion(
        cls,
        value: ModelCompletion | None,
    ) -> ModelCompletion | None:
        return copy_model_completion(value)

    @field_validator("tool_discovery_result", mode="before")
    @classmethod
    def copy_tool_discovery_result(
        cls,
        value: object,
    ) -> ToolDiscoveryProjectionResult | None:
        if value is None:
            return None
        if type(value) is ToolDiscoveryProjectionResult:
            value = value.model_dump(mode="python")
        return ToolDiscoveryProjectionResult.model_validate(value)

    @field_validator("type", mode="before")
    @classmethod
    def validate_type(cls, value: object) -> ModelStreamEventType:
        if isinstance(value, ModelStreamEventType):
            return value
        if not isinstance(value, str):
            raise ValueError("`type` must be a string.")
        return ModelStreamEventType(require_durable_clean_nonblank(value, "type"))

    @model_validator(mode="after")
    def validate_completion(self) -> ModelStreamEvent:
        if self.type == ModelStreamEventType.COMPLETED:
            if self.completion is None:
                self.completion = normalize_model_completion(self.payload)
            if self.provider_operation_status not in {
                None,
                ProviderOperationStatus.COMPLETED,
            }:
                raise ValueError("Completed stream events require completed operation status.")
            return self
        if self.tool_discovery_result is not None:
            raise ValueError("Only completed model stream events can carry discovery evidence.")
        if self.completion is not None:
            raise ValueError("Only completed model stream events can include completion metadata.")
        if self.provider_operation_status is not None:
            if self.type is not ModelStreamEventType.ERROR:
                raise ValueError("Only error events can carry operation status.")
            if self.provider_operation_status is ProviderOperationStatus.COMPLETED:
                raise ValueError("Completed operation status requires a completed stream event.")
        return self

    @classmethod
    def text_delta(
        cls,
        delta: str,
        *,
        recovery_metadata: ProviderOperationRecoveryMetadata | dict[str, Any] | None = None,
    ) -> ModelStreamEvent:
        return cls(
            type=ModelStreamEventType.TEXT_DELTA,
            delta=delta,
            recovery_metadata=_copy_provider_operation_recovery_metadata(recovery_metadata),
        )

    @classmethod
    def thinking(
        cls,
        delta: str = "",
        *,
        provider_state: dict[str, Any] | None = None,
        recovery_metadata: ProviderOperationRecoveryMetadata | dict[str, Any] | None = None,
    ) -> ModelStreamEvent:
        """A reasoning/thinking event.

        `delta` is the (possibly empty) reasoning text. `provider_state` carries the
        opaque round-trip payload of a *complete* block — the Anthropic ``signature``
        or ``redacted_thinking`` data. When present, the runtime materializes a
        standalone `ThinkingPart`; events without it accumulate as streamed text.
        """
        if type(delta) is not str:
            raise ValueError("`delta` must be a string.")
        payload: dict[str, Any] = {}
        if provider_state is not None:
            if not isinstance(provider_state, dict):
                raise ValueError("`provider_state` must be a dictionary.")
            payload["provider_state"] = copy_json_value(provider_state, "provider_state")
        return cls(
            type=ModelStreamEventType.THINKING,
            delta=delta,
            payload=payload,
            recovery_metadata=_copy_provider_operation_recovery_metadata(recovery_metadata),
        )

    @classmethod
    def tool_call(
        cls,
        *,
        name: str,
        arguments: dict[str, Any],
        id: str | None = None,
        arguments_state: Literal["finalized", "unavailable"] = "finalized",
        recovery_metadata: ProviderOperationRecoveryMetadata | dict[str, Any] | None = None,
    ) -> ModelStreamEvent:
        if not isinstance(arguments, dict):
            raise ValueError("`arguments` must be a dictionary.")
        if arguments_state not in {"finalized", "unavailable"}:
            raise ValueError("`arguments_state` must be 'finalized' or 'unavailable'.")
        if arguments_state == "unavailable" and arguments:
            raise ValueError("Unavailable tool-call arguments must be empty.")
        payload: dict[str, Any] = {
            "name": require_clean_nonblank(name, "name"),
            "arguments": copy_json_value(arguments, "arguments"),
        }
        if id is not None:
            payload["id"] = require_clean_nonblank(id, "id")
        if arguments_state == "unavailable":
            payload["arguments_state"] = "unavailable"
        return cls(
            type=ModelStreamEventType.TOOL_CALL,
            payload=payload,
            recovery_metadata=_copy_provider_operation_recovery_metadata(recovery_metadata),
        )

    @classmethod
    def hosted_tool_call(
        cls,
        payload: dict[str, Any],
        *,
        recovery_metadata: ProviderOperationRecoveryMetadata | dict[str, Any] | None = None,
    ) -> ModelStreamEvent:
        return cls(
            type=ModelStreamEventType.HOSTED_TOOL_CALL,
            payload=copy_json_value(payload, "hosted_tool_call"),
            recovery_metadata=_copy_provider_operation_recovery_metadata(recovery_metadata),
        )

    @classmethod
    def citation(
        cls,
        payload: dict[str, Any],
        *,
        recovery_metadata: ProviderOperationRecoveryMetadata | dict[str, Any] | None = None,
    ) -> ModelStreamEvent:
        return cls(
            type=ModelStreamEventType.CITATION,
            payload=copy_json_value(payload, "citation"),
            recovery_metadata=_copy_provider_operation_recovery_metadata(recovery_metadata),
        )

    @classmethod
    def completed(
        cls,
        payload: dict[str, Any] | None = None,
        *,
        recovery_metadata: ProviderOperationRecoveryMetadata | dict[str, Any] | None = None,
    ) -> ModelStreamEvent:
        payload = {} if payload is None else payload
        return cls(
            type=ModelStreamEventType.COMPLETED,
            payload=payload,
            recovery_metadata=_copy_provider_operation_recovery_metadata(recovery_metadata),
        )

    @classmethod
    def error(
        cls,
        message: str,
        *,
        cause: Exception | None = None,
        recovery_metadata: ProviderOperationRecoveryMetadata | dict[str, Any] | None = None,
        provider_operation_status: ProviderOperationStatus | None = None,
    ) -> ModelStreamEvent:
        """An error event; `cause` preserves typed classification in the payload.

        When `cause` is a `ModelProviderError`, its structured fields (provider,
        status_code, provider_error_type/provider_error_code, request_id,
        retryable, retry_after_s) join the payload so retry classification and
        observability survive the event boundary instead of collapsing to text.
        A `ModelContextOverflowError` cause additionally sets
        ``context_overflow: True`` so runtime overflow recovery keeps its typed
        signal even when a provider flattens the overflow into an error event
        instead of raising it as `stream()` requires.
        """
        payload: dict[str, Any] = {"error": require_nonblank(message, "message")}
        if cause is not None:
            if not isinstance(cause, Exception):
                raise ValueError("`cause` must be an Exception.")
            payload["error_type"] = type(cause).__name__
            if isinstance(cause, ModelProviderError):
                payload.update(cause.error_payload_fields())
                if cause._request_refused is True:
                    # For the runtime's retry decision only; it is not published.
                    payload["request_refused"] = True
            if isinstance(cause, ModelContextOverflowError):
                payload["context_overflow"] = True
        return cls(
            type=ModelStreamEventType.ERROR,
            payload=payload,
            recovery_metadata=_copy_provider_operation_recovery_metadata(recovery_metadata),
            provider_operation_status=provider_operation_status,
        )


def copy_model_stream_event(event: ModelStreamEvent) -> ModelStreamEvent:
    if type(event) is not ModelStreamEvent:
        raise TypeError("Model providers must yield ModelStreamEvent instances.")
    event_type = event.type
    if type(event_type) is not ModelStreamEventType:
        raise ValueError("Model provider stream event type must be a ModelStreamEventType.")
    if type(event.delta) is not str:
        raise ValueError("Model provider stream event delta must be a string.")
    if type(event.payload) is not dict:
        raise ValueError("Model provider stream event payload must be an object.")
    return ModelStreamEvent(
        type=event_type,
        delta=require_durable_text(event.delta, "delta"),
        payload=copy_durable_json_value(event.payload, "payload"),
        completion=copy_model_completion(event.completion),
        tool_discovery_result=(
            None
            if event.tool_discovery_result is None
            else ToolDiscoveryProjectionResult.model_validate(
                event.tool_discovery_result.model_dump(mode="python")
            )
        ),
        recovery_metadata=(
            None
            if event.recovery_metadata is None
            else ProviderOperationRecoveryMetadata.model_validate(
                event.recovery_metadata.model_dump(mode="python")
            )
        ),
        provider_operation_status=event.provider_operation_status,
    )


def _decode_json_object_arguments(
    raw_arguments: str,
    *,
    field_name: str = "arguments",
) -> dict[str, Any] | None:
    """Decode a JSON object argument string, or return None when undecodable or non-object."""
    try:
        decoded = json.loads(raw_arguments)
        if type(decoded) is dict:
            return copy_json_value(decoded, field_name)
    except (ValueError, RecursionError):
        return None
    return None


def copy_model_completion(completion: ModelCompletion | None) -> ModelCompletion | None:
    if completion is None:
        return None
    if type(completion) is not ModelCompletion:
        raise TypeError("Model completion must be a ModelCompletion instance.")
    return ModelCompletion(
        finish_reason=completion.finish_reason,
        raw_finish_reason=completion.raw_finish_reason,
        status=completion.status,
        end_turn=completion.end_turn,
    )


def copy_input_token_count_result(
    result: InputTokenCountResult | None,
) -> InputTokenCountResult | None:
    if result is None:
        return None
    if type(result) is not InputTokenCountResult:
        raise TypeError("Input token count result must be an InputTokenCountResult instance.")
    return InputTokenCountResult(
        input_tokens=result.input_tokens,
        method=result.method,
        confidence=result.confidence,
        components=copy_durable_json_value(result.components, "components"),
        metadata=copy_durable_json_value(result.metadata, "metadata"),
    )


def normalize_model_completion(payload: dict[str, Any]) -> ModelCompletion:
    """Normalize known provider completion payloads without discarding raw fields."""

    if type(payload) is not dict:
        raise ValueError("Model completed payload must be a dictionary.")
    status = _optional_payload_string(payload, "status")
    raw_finish_reason = _raw_finish_reason(payload)
    finish_reason = _normalized_finish_reason(
        raw_finish_reason=raw_finish_reason,
        status=status,
        incomplete_details=payload.get("incomplete_details"),
    )
    return ModelCompletion(
        finish_reason=finish_reason,
        raw_finish_reason=raw_finish_reason,
        status=status,
        end_turn=_optional_payload_boolean(payload, "end_turn"),
    )


def _raw_finish_reason(payload: dict[str, Any]) -> str | None:
    for key in ("finish_reason", "stop_reason", "reason"):
        value = _optional_payload_string(payload, key)
        if value is not None:
            return value
    incomplete_details = payload.get("incomplete_details")
    if isinstance(incomplete_details, dict):
        return _optional_payload_string(incomplete_details, "reason")
    return None


def _normalized_finish_reason(
    *,
    raw_finish_reason: str | None,
    status: str | None,
    incomplete_details: object,
) -> ModelFinishReason:
    if status == "failed":
        return ModelFinishReason.ERROR
    if status == "incomplete":
        reason = raw_finish_reason
        if reason in {"max_output_tokens", "max_tokens", "length"}:
            return ModelFinishReason.LENGTH
        if reason in {"content_filter", "safety", "refusal"}:
            return ModelFinishReason.CONTENT_FILTER
        return ModelFinishReason.UNKNOWN
    if raw_finish_reason is None:
        return ModelFinishReason.UNKNOWN
    if raw_finish_reason in {"stop", "end_turn", "stop_sequence"}:
        return ModelFinishReason.STOP
    if raw_finish_reason in {"function_call", "tool_calls", "tool_use"}:
        return ModelFinishReason.TOOL_CALLS
    if raw_finish_reason in {
        "length",
        "max_tokens",
        "max_output_tokens",
        "model_context_window_exceeded",
    }:
        return ModelFinishReason.LENGTH
    if raw_finish_reason in {
        "content_filter",
        "content_filtered",
        "guardrail_intervened",
        "safety",
        "refusal",
    }:
        return ModelFinishReason.CONTENT_FILTER
    if raw_finish_reason in {
        "error",
        "failed",
        "malformed_model_output",
        "malformed_tool_use",
    }:
        return ModelFinishReason.ERROR
    if isinstance(incomplete_details, dict):
        reason = _optional_payload_string(cast("dict[str, Any]", incomplete_details), "reason")
        if reason is not None:
            return _normalized_finish_reason(
                raw_finish_reason=reason,
                status="incomplete",
                incomplete_details=None,
            )
    return ModelFinishReason.UNKNOWN


def _optional_payload_string(payload: dict[str, Any], key: str) -> str | None:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if type(value) is not str:
        raise ValueError(f"Model completed payload `{key}` must be a string.")
    return require_durable_clean_nonblank(value, key)


def _optional_payload_boolean(payload: dict[str, Any], key: str) -> bool | None:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if type(value) is not bool:
        raise ValueError(f"Model completed payload `{key}` must be a boolean.")
    return value


def _copy_auxiliary_request(request: ModelRequest) -> ModelRequest:
    """Reject tool authority before any nested projection serializer can run."""

    if type(request) is not ModelRequest:
        raise TypeError("Auxiliary inference requires a ModelRequest.")
    if (
        type(request.tools) is not list
        or len(request.tools) != 0
        or type(request.hosted_tools) is not tuple
        or len(request.hosted_tools) != 0
        or request.targeted_tool_projection is not None
        or request.tool_discovery_projection is not None
    ):
        raise ValueError("Auxiliary requests cannot supply tools or projections.")
    return ModelRequest(**{name: getattr(request, name) for name in ModelRequest.model_fields})


class ModelProvider(ABC):
    """Normalizes provider-specific model streams."""

    name: str
    billing_provider_name: str | None = None
    """Canonical commercial provider key, when billing differs from ``name``."""
    usage_dialect: UsageDialect = UsageDialect.AUTO
    """Usage payload dialect for cache-token normalization; see ``UsageDialect``.

    Defaults to ``AUTO`` (infer from payload shape). Adapters that emit a fixed
    dialect regardless of their registered ``name`` should override this so
    renamed or gateway-routed deployments still fold cache tokens correctly.
    """
    supports_native_structured_output: bool = False
    """Whether the adapter honors ``options.structured_output`` with
    ``strategy: "native"`` by constraining decoding provider-side (e.g. OpenAI
    ``json_schema`` response format). The runtime rejects ``NATIVE`` specs
    before running when the resolved provider does not set this.
    """
    streams_requests: bool | None = None
    """Whether the adapter sends every model request as a stream (``True``), never
    does (``False``), or does not say (``None``). Automatic compaction treats an
    error status that the HTTP response itself carries as a refusal before any
    model work only for an adapter that declares ``True``.
    """
    may_repeat_requests: bool = False
    """Whether one ``stream()`` call may send its model request more than once.

    Set it to ``True`` in an adapter whose client repeats a request by itself: a vendor
    SDK that retries by default, an HTTP client with transport retries, or a connection
    that sends the request again when it breaks. A budget then can't tell how many
    requests one call is billed for, so a limit with a reservation refuses a model whose
    price has a fee per request. Leave it ``False`` when every repeat is a new
    ``stream()`` call, as the runtime's own retries are.
    """
    reports_request_charge: bool = False
    """Whether this instance's answers say what each request was charged.

    The completed event then carries ``RequestCharge(...).payload()`` under
    ``request_charge``. A budget limit that settles at the reported charge
    (``BudgetReservation(settle="reported")``) refuses a provider without it. Set it on
    the configured instance, since the same service may report for one key and not for
    another. Each call whose answer has no charge is charged its whole reservation. Where
    the service settles a request after its answer, the event carries
    ``PendingRequestCharge(...).payload()`` instead, and ``read_request_charge`` reads it.
    """
    serves_model_limits: bool = False
    """Whether ``served_model_catalog()`` can give model limits. A context policy that
    finds no bundled limits for this provider's model waits for that read, on the
    model's first request, rather than refusing the model when it is built.
    """

    async def read_request_charge(
        self, request_id: str
    ) -> RequestCharge | PendingRequestCharge | None:
        """Read what the service charged for a request whose charge was still pending.

        A budget calls it when a new call would be refused for lack of room.
        ``PendingRequestCharge`` means not yet, and ``None`` never: the call then keeps
        counting at its whole reservation. Raise when there is no answer, as for a
        timeout or a refused key: nothing is settled then, and a later call asks again.
        """

        raise NotImplementedError(f"{type(self).__name__} doesn't read request charges.")

    def output_token_option_path(self) -> tuple[str, ...] | None:
        """Where this adapter reads a request's output-token cap in ``options``.

        A fork controller's per-fork cap clamps the value at this path on every
        model request it admits, and a model step under budget reservations is
        held to the reservations' output tokens here. ``None``, the default,
        means the adapter cannot cap output, so a capped fork cannot run on it
        and reserved output is not enforced. Transparent wrappers delegate this
        hook.
        """

        return None

    def prepare_auxiliary_request(
        self, request: ModelRequest, *, max_output_tokens: int
    ) -> ModelRequest:
        """Prepare one bounded request without dispatch, credentials, or I/O.

        Supporting adapters return a detached request with their native output
        token cap. They must preserve model/messages, reject tools and raw
        options, and must not hide additional provider dispatches. Transparent
        wrappers delegate this hook. Default unsupported keeps ordinary custom
        providers usable without granting them managed inference capability.
        """

        raise AuxiliaryInferenceUnsupportedError(provider=self.name)

    def _prepare_auxiliary_request(
        self,
        request: ModelRequest,
        *,
        max_output_tokens: int,
        output_option_path: tuple[str, ...],
    ) -> ModelRequest:
        """Shared preparation for bundled synchronous, one-dispatch adapters."""

        if self.provider_operation_mode is not ProviderOperationMode.SYNCHRONOUS:
            raise AuxiliaryInferenceUnsupportedError(provider=self.name)
        if (
            type(max_output_tokens) is not int
            or not 0 < max_output_tokens <= MAX_DURABLE_JSON_INTEGER
        ):
            raise ValueError("Auxiliary output token limit must be a positive durable integer.")
        copied = _copy_auxiliary_request(request)
        if copied.options:
            raise ValueError("Auxiliary requests cannot supply tools, projections, or raw options.")
        options: dict[str, Any] = {}
        target = options
        for key in output_option_path[:-1]:
            nested: dict[str, Any] = {}
            target[key] = nested
            target = nested
        target[output_option_path[-1]] = max_output_tokens
        return ModelRequest(model=copied.model, messages=copied.messages, options=options)

    @property
    def stream_deadlines(self) -> ProviderStreamDeadlines:
        """Return immutable dispatch deadlines for this provider."""

        return ProviderStreamDeadlines()

    def runtime_stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        """Open the governed model-attempt stream.

        Runtime, application, example, and conformance callers must use this
        entrance so normalized semantic and absolute deadlines also guard
        opaque custom providers. Transparent provider wrappers must override
        this entrance and delegate to the wrapped provider's ``runtime_stream``;
        forwarding only the raw ``stream`` hook would add an opaque outer guard
        that cannot trust terminal evidence accepted by the wrapped adapter.
        """

        current_execution_deadline().require_admission("model")
        return _runtime_provider_stream(self, request)

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Optional application-versioned identity for opaque adapter behavior."""

        return None

    @property
    def provider_operation_mode(self) -> ProviderOperationMode:
        """Explicit dispatch mode; capability support alone never enables it."""

        return ProviderOperationMode.SYNCHRONOUS

    @property
    def provider_operations(self) -> ProviderOperationAdapter | None:
        """Optional reconnectable-operation adapter.

        Returning ``None`` preserves the ordinary synchronous ``stream`` path.
        Providers opt in explicitly by returning a composed adapter.
        """

        return None

    @property
    def context_pressure_profile(self) -> ModelContextPressureProfile:
        return ModelContextPressureProfile()

    def request_cache_policy(self, request: ModelRequest) -> CachePolicy | None:
        """Describe the effective provider-visible cache breakpoints, when known.

        Implementations must be deterministic, side-effect free, and perform no I/O.
        """

        return None

    def request_cache_projection(self, request: ModelRequest) -> RequestCacheProjection | None:
        """Project the effective cache policy and provider-selected prefix.

        Providers whose message preparation can filter or normalize content should
        override this hook and return the exact ephemeral prefix through the marker
        they applied. The default preserves compatibility with policy-only provider
        extensions and lets the runtime derive a provider-neutral prefix.
        Implementations must be deterministic, side-effect free, and perform no I/O.
        """

        policy = self.request_cache_policy(request)
        if policy is None:
            return None
        if type(policy) is not CachePolicy:
            raise TypeError("ModelProvider.request_cache_policy() must return CachePolicy or None.")
        return RequestCacheProjection(policy=policy)

    def request_footprint_options(self, request: ModelRequest) -> dict[str, Any]:
        """Project privacy-safe provider-visible options for local measurement.

        Implementations must return copied JSON, omit arbitrary metadata and
        secret-bearing extension fields, and perform no I/O.
        """

        return {}

    def request_fingerprint_options(self, request: ModelRequest) -> dict[str, Any]:
        """Project complete effective provider-visible options for local analysis.

        The runtime keeps this copied value ephemeral: it supplies keyed HMAC input
        when configured and identifies which non-allowlisted option categories are
        active, but the value and its field names are never persisted. Built-in
        adapters override this hook so ignored namespaces, defaults, and normalized
        controls follow their payload-building semantics. The default conservatively
        treats every non-runtime request option as provider-visible.
        Implementations must be deterministic, side-effect free, and perform no I/O.
        """

        return {
            key: copy_json_value(value, f"request fingerprint option {key}")
            for key, value in request.options.items()
            if key not in _DEFAULT_FINGERPRINT_RUNTIME_OPTION_KEYS and value is not None
        }

    def request_controls(self, request: ModelRequest) -> ModelRequestControls | None:
        """Report the generation controls this adapter will send for ``request``.

        Return the effective reasoning effort, thinking budget, temperature,
        top_p, top_k and output-token cap after the adapter's own mapping of
        ``ThinkingConfig`` and raw options and its defaults, as they will appear
        on the wire. A field left ``None`` is not sent, so the provider's default
        applies. The runtime records the result on ``model.started``; it never
        changes what is sent. ``None``, the default, means the adapter does not
        report its controls, so custom providers stay source-compatible.
        Transparent wrappers delegate this hook. Implementations must be
        deterministic, side-effect free, and perform no I/O.
        """

        del request
        return None

    async def served_model_catalog(self) -> ModelCatalog | None:
        """The context window and output limit this provider's service gives each model.

        A context policy whose compactor runs on this provider awaits it on the first
        request for a model the bundled catalog doesn't list, never when it is built.
        It must not block the event loop. ``None``, the default, means the service
        publishes none, or they could not be read.
        """

        return None

    def preflight_model_target(self, *, model: str) -> None:
        """Reject an unavailable provider/model target before runtime mutation.

        This side-effect-free hook is called during initial-run admission before
        the session is created and again immediately before provider dispatch.
        Ordinary providers need no override. Applications may use it for
        credential-free inspection placeholders whose live execution must fail
        with a concrete setup diagnostic.
        """

        del model

    def preflight_thinking(self, *, model: str, thinking: ThinkingConfig | None) -> None:
        """Reject thinking controls whose semantics this adapter has not established.

        Routed runs call this side-effect-free hook for every configured target
        and again for the actual selected request before dispatch. Adapters must
        preserve native effort values and their documented best-effort controls;
        passing preflight does not guarantee an unknown backend model accepts them.
        Transparent wrappers delegate the hook. The default accepts only None.
        """

        require_clean_nonblank(model, "model")
        if copy_preflight_thinking(thinking) is not None:
            raise ValueError("Target provider does not declare thinking-control support.")

    def preflight_portable_messages(
        self,
        *,
        model: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> None:
        """Reject portable messages or active tools this adapter cannot render.

        The runtime calls this side-effect-free hook before durably adopting a
        different provider/model target and during native peer queue admission.
        Peer admission may invoke it on a storage worker thread while holding
        the receiving transaction: it must complete synchronously, return None,
        perform no I/O, and never reenter storage.
        Adapters must explicitly override this
        method to admit system messages, tool history, active tool definitions, or
        file attachments. The conservative default accepts only user/assistant text
        with no active tools, so an existing custom provider cannot silently claim
        support for request material its renderer may reject.
        """

        _preflight_provider_portable_messages(
            model=model,
            messages=messages,
            tools=tools,
            supports_system_messages=False,
            supports_tool_history=False,
            supports_tool_definitions=False,
            supports_file_attachments=False,
        )

    def preflight_hosted_tools(
        self,
        *,
        model: str,
        hosted_tools: tuple[HostedTool, ...],
        options: dict[str, Any],
    ) -> None:
        """Reject provider-hosted authority this adapter cannot honor.

        This hook is side-effect free and is called before a new session is
        created. The conservative default rejects every hosted tool so custom
        providers cannot silently omit registered execution authority.
        """

        require_clean_nonblank(model, "model")
        if type(hosted_tools) is not tuple or any(
            not isinstance(tool, HostedTool) for tool in hosted_tools
        ):
            raise TypeError("hosted_tools must contain HostedTool instances.")
        if type(options) is not dict:
            raise TypeError("Hosted-tool provider options must be a dictionary.")
        if hosted_tools:
            raise HostedToolCapabilityError(
                f"Provider-hosted tool {hosted_tools[0].type!r} is not supported by provider "
                f"{self.name!r}."
            )

    def supports_targeted_tool_projection(self, *, model: str, protocol: str) -> bool:
        """Report an explicitly established provider/model projection capability.

        The conservative default is unsupported. Implementations must not infer
        support from a model-name pattern because provider aliases and compatible
        endpoints can expose different wire contracts under the same model name.
        """

        require_clean_nonblank(model, "model")
        require_clean_nonblank(protocol, "protocol")
        return False

    def preflight_targeted_tool_projection(self, *, model: str, protocol: str) -> None:
        """Reject targeted-tool authority that this provider cannot project."""

        if not self.supports_targeted_tool_projection(model=model, protocol=protocol):
            raise ValueError(
                f"Targeted-tool projection {protocol!r} is not established for "
                f"provider {self.name!r} and model {model!r}."
            )

    def supports_tool_discovery_projection(self, *, model: str, protocol: str) -> bool:
        """Report an explicitly established provider/model discovery capability."""

        require_clean_nonblank(model, "model")
        require_clean_nonblank(protocol, "protocol")
        return False

    def preflight_tool_discovery_projection(self, *, model: str, protocol: str) -> None:
        """Reject discovery authority that this provider cannot project."""

        if not self.supports_tool_discovery_projection(model=model, protocol=protocol):
            raise ValueError(
                f"Tool-discovery projection {protocol!r} is not established for "
                f"provider {self.name!r} and model {model!r}."
            )

    async def billing_identity_for_request(
        self,
        request: ModelRequest,
    ) -> BillingIdentity | None:
        """Resolve optional request context needed for commercial accounting."""

        return None

    def billing_identity_for_completion(
        self,
        identity: BillingIdentity | None,
        payload: dict[str, Any],
    ) -> BillingIdentity | None:
        """Merge provider-reported completion facts into a request identity."""

        return identity

    def preflight_native_structured_output_schema(self, json_schema: dict[str, Any]) -> None:
        """Optionally reject a NATIVE structured-output schema this adapter's
        provider API would refuse, before any model request is made.

        The runtime calls this at every entrance (after the
        ``supports_native_structured_output`` check, before any session is
        created or transitioned) with a caller-owned copy of the schema;
        implementations must not mutate it. Adapters should raise
        ``NativeStructuredOutputSchemaInvalid`` with a path-specific message.
        The default accepts everything: adapters without provider-specific
        schema rules stay source-compatible.
        """

        return None

    async def count_input_tokens(
        self,
        request: ModelRequest,
    ) -> InputTokenCountResult | None:
        """Optionally count the input tokens for one request before submission.

        Providers that need to call a remote counting endpoint should do so here.
        Remote counters are opt-in observability/calibration hooks, not default
        context-overflow enforcement. The default implementation is intentionally
        unavailable so existing providers remain source-compatible.
        """

        return None

    @abstractmethod
    def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        """Implement the provider's raw, ungoverned adapter stream hook.

        Direct calls bypass the provider-neutral normalized deadline guard.
        Governed model attempts must call :meth:`runtime_stream` instead.

        Error contract: `ModelContextOverflowError` must propagate as an
        exception (never be flattened into an error event) so runtime
        context-overflow recovery can shrink context and retry. Other failures
        should surface as `ModelStreamEvent.error(message, cause=exc)` events
        so typed classification fields survive into the runtime payload.
        """


_TERMINAL_PRESERVING_PROVIDER_STREAM = "__cayu_terminal_preserving_provider_stream__"
# Longer than _http._HTTP_CLOSE_GRACE_S, the inner cleanup that it waits for.
_STREAM_CLOSE_GRACE_S = 0.1


def _terminal_preserving_provider_stream(
    method: Callable[..., AsyncIterator[ModelStreamEvent]],
) -> Callable[..., AsyncIterator[ModelStreamEvent]]:
    """Mark a bundled stream that preserves accepted terminal cancellation.

    The marker is attached to the concrete method rather than its provider
    class so an extension that overrides ``stream()`` falls back to the opaque
    provider guard unless it deliberately establishes the same contract.
    """

    setattr(method, _TERMINAL_PRESERVING_PROVIDER_STREAM, True)
    return method


def _normalized_provider_progress_kind(
    event: ModelStreamEvent,
) -> ProviderProgressKind | None:
    if event.type is ModelStreamEventType.TEXT_DELTA:
        return ProviderProgressKind.CONTENT if event.delta and not event.delta.isspace() else None
    if event.type is ModelStreamEventType.THINKING:
        return (
            ProviderProgressKind.REASONING
            if event.delta or bool(event.payload.get("provider_state"))
            else None
        )
    if event.type is ModelStreamEventType.TOOL_CALL:
        return ProviderProgressKind.TOOL_CALL
    if event.type is ModelStreamEventType.HOSTED_TOOL_CALL:
        return ProviderProgressKind.HOSTED_TOOL
    if event.type is ModelStreamEventType.CITATION:
        return ProviderProgressKind.CITATION
    if event.type is ModelStreamEventType.COMPLETED:
        return ProviderProgressKind.TERMINAL
    return None


def _accepted_terminal_stream_event(event: object) -> bool:
    """Recognize the sole bundled result trusted after read cancellation."""

    return type(event) is ModelStreamEvent and event.type is ModelStreamEventType.COMPLETED


async def _guard_normalized_provider_stream(
    events: AsyncIterator[ModelStreamEvent],
    *,
    provider: str,
    deadlines: ProviderStreamDeadlines,
    controller: ProviderStreamDeadlineController | None = None,
    preserves_terminal_on_cancellation: bool = False,
) -> AsyncIterator[ModelStreamEvent]:
    # Import lazily because the credential boundary depends on the public base
    # types defined in this module.
    from cayu.providers._credential_boundary import aclosing_provider_stream

    owns_controller = controller is None
    if controller is None:
        controller = ProviderStreamDeadlineController(deadlines)
    elif controller.deadlines != deadlines:
        raise ValueError("Provider stream deadline policy changed after dispatch admission.")
    try:
        iterator = events.__aiter__()
        interrupted_read: asyncio.Future[ModelStreamEvent] | None = None

        def retain_interrupted_read(operation: asyncio.Future[ModelStreamEvent]) -> None:
            nonlocal interrupted_read
            interrupted_read = operation

        async with aclosing_provider_stream(
            iterator,
            pending_read=lambda: interrupted_read,
            retain_cleanup=controller.retain_dispatched_operation,
            # Bundled transports join interrupted reads before closing sockets.
            # Allow that bounded inner cleanup to report its actual outcome.
            cancellation_grace_s=(
                _STREAM_CLOSE_GRACE_S if preserves_terminal_on_cancellation else 0.0
            ),
        ) as raw_guarded:
            guarded = cast("AsyncIterator[ModelStreamEvent]", raw_guarded)
            try:
                while True:
                    token = bind_provider_deadline_controller(controller)
                    try:
                        event = await controller.wait_for(
                            guarded.__anext__(),
                            on_interrupted=retain_interrupted_read,
                            semantic_cleanup_grace_s=(
                                0.1 if preserves_terminal_on_cancellation else 0.0
                            ),
                            kinds=(
                                ProviderDeadlineKind.SEMANTIC_IDLE,
                                ProviderDeadlineKind.ABSOLUTE,
                            ),
                            accept_cancelled_result=(
                                _accepted_terminal_stream_event
                                if preserves_terminal_on_cancellation
                                else None
                            ),
                        )
                    except StopAsyncIteration:
                        return
                    finally:
                        reset_provider_deadline_controller(token)
                    # The deadline guard sees opaque adapter values before the
                    # runtime's accounting-aware payload projection. Validate
                    # the envelope before reading any provider-controlled hook.
                    if type(event) is not ModelStreamEvent:
                        raise TypeError("Model providers must yield ModelStreamEvent instances.")
                    if type(event.type) is not ModelStreamEventType:
                        raise ValueError(
                            "Model provider stream event type must be a ModelStreamEventType."
                        )
                    if type(event.delta) is not str:
                        raise ValueError("Model provider stream event delta must be a string.")
                    if type(event.payload) is not dict:
                        raise ValueError("Model provider stream event payload must be an object.")
                    if event.type is ModelStreamEventType.TEXT_DELTA:
                        controller.observe_text(event.delta)
                    progress = _normalized_provider_progress_kind(event)
                    if progress is not None:
                        controller.observe_semantic(progress)
                    pause_started = controller.idle_pause_started()
                    yield event
                    controller.exclude_idle_pause(
                        pause_started,
                        kinds=(ProviderDeadlineKind.SEMANTIC_IDLE,),
                    )
            except ProviderStreamDeadlineExceeded as exc:
                raise ModelStreamDeadlineError(
                    provider=provider,
                    evidence=exc.evidence,
                    stream_cleanup_failed=exc.stream_cleanup_failed,
                ) from None
    finally:
        if owns_controller:
            controller.close()


async def _runtime_provider_stream(
    provider: ModelProvider,
    request: ModelRequest,
) -> AsyncIterator[ModelStreamEvent]:
    """Reserve deadline-read ownership before entering provider code."""

    # Import lazily because the credential boundary depends on this module.
    from cayu.providers._credential_boundary import aclosing_provider_stream

    current_execution_deadline().require_admission("model")
    deadlines = provider.stream_deadlines
    controller = ProviderStreamDeadlineController(deadlines)
    try:
        events = provider.stream(request)
        preserves_terminal_on_cancellation = (
            getattr(provider.stream, _TERMINAL_PRESERVING_PROVIDER_STREAM, False) is True
        )
        guarded = _guard_normalized_provider_stream(
            events,
            provider=provider.name,
            deadlines=deadlines,
            controller=controller,
            preserves_terminal_on_cancellation=preserves_terminal_on_cancellation,
        )
        async with aclosing_provider_stream(guarded):
            async for event in guarded:
                yield event
    finally:
        controller.close()


def _detach_model_request(request: ModelRequest) -> ModelRequest:
    if type(request) is not ModelRequest:
        raise TypeError("request must be a ModelRequest.")
    return ModelRequest(
        model=request.model,
        messages=request.messages,
        tools=request.tools,
        hosted_tools=request.hosted_tools,
        targeted_tool_projection=request.targeted_tool_projection,
        tool_discovery_projection=request.tool_discovery_projection,
        options=request.options,
        cache_affinity_key=request.cache_affinity_key,
        session_key=request.session_key,
        step_key=request.step_key,
        model_slot=request.model_slot,
    )
