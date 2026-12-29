from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import hashlib
import importlib
import json
import logging
import math
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_json_object,
    copy_json_value,
    require_clean_nonblank,
)
from cayu.artifacts import (
    FileAttachmentKind,
    file_attachment_from_payload,
    resolved_file_attachments_from_options,
)
from cayu.budgets.billing import BillingIdentity, PricingContext
from cayu.context.thinking import ThinkingConfig
from cayu.messages import (
    FilePart,
    Message,
    MessageRole,
    PeerContentPart,
    ProviderStatePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
)
from cayu.providers._api_error_diagnostics import transport_fields
from cayu.providers._config import positive_finite_seconds
from cayu.providers._credential_boundary import (
    ProviderStreamCleanupError,
    aclosing_provider_stream,
    detach_provider_call_traceback,
    detach_provider_stream_traceback,
    is_cleanup_only_provider_stream_error,
    preserve_cleanup_only_provider_stream_error,
)
from cayu.providers._http import (
    credential_safe_post_completion_failure,
    sanitize_provider_cancellation,
)
from cayu.providers._output_caps import (
    bundled_model_catalog,
    catalog_max_output_tokens,
    older_claude_max_output_tokens,
)
from cayu.providers._reasoning_state import (
    BEDROCK_REASONING_PROTOCOL,
    BEDROCK_REASONING_PROTOCOL_VERSION,
    ReasoningStateProvenance,
    reasoning_state,
    reasoning_state_matches,
)
from cayu.providers._stream_lifecycle import (
    StreamLifecycle,
    StreamPhase,
    StreamPolicy,
    StreamTerminal,
    StreamTransition,
    StreamTransitionKind,
    StreamViolation,
)
from cayu.providers._system_messages import (
    late_system_note_text,
    leading_system_count,
    placed_conversation_messages,
)
from cayu.providers._thinking import preflight_thinking_effort, validate_thinking_effort
from cayu.providers.base import (
    InputTokenCountConfidence,
    InputTokenCountMethod,
    InputTokenCountResult,
    ModelContextOverflowError,
    ModelProvider,
    ModelProviderError,
    ModelRequest,
    ModelStreamDeadlineError,
    ModelStreamEvent,
    ModelStreamEventType,
    UsageDialect,
    _normalized_provider_progress_kind,
    _preflight_provider_portable_messages,
    _terminal_preserving_provider_stream,
)
from cayu.providers.cache import (
    CacheBreakpoint,
    CachePolicy,
    RequestCacheProjection,
    resolve_cache_policy,
)
from cayu.providers.deadlines import (
    ProviderDeadlineKind,
    ProviderProgressKind,
    ProviderStreamDeadlineController,
    ProviderStreamDeadlineExceeded,
    ProviderStreamDeadlines,
    _resolve_provider_stream_deadlines,
    current_provider_deadline_controller,
    observe_provider_semantic_progress,
)
from cayu.providers.request_controls import ModelRequestControls, request_controls_from_values

logger = logging.getLogger(__name__)

# Caps sent when neither the request nor the provider names one and the bundled catalog
# does not know the model: Claude models take the larger one; other families on
# Bedrock each have their own, often lower, ceiling and keep the conservative one.
DEFAULT_BEDROCK_MAX_TOKENS = 4096
DEFAULT_BEDROCK_CLAUDE_MAX_TOKENS = 32_000
DEFAULT_BEDROCK_STREAM_CLOSE_TIMEOUT_SECONDS = 5.0
_BEDROCK_STREAM_POLICY = StreamPolicy(
    max_terminal_repeats=1,
    max_metadata_tails=1,
    max_total_tails=1,
    max_metadata_events=1,
)
# Stop reasons with which Bedrock ends a turn whose model-generated tool input is
# malformed or cut off: the turn still completes and bills its usage. On
# malformed_tool_use the whole call set failed, so none of its calls is emitted;
# a truncation keeps the complete calls before the cut.
_BEDROCK_MALFORMED_TOOL_USE = "malformed_tool_use"
_BEDROCK_MALFORMED_TOOL_STOP_REASONS = frozenset(
    {_BEDROCK_MALFORMED_TOOL_USE, "max_tokens", "model_context_window_exceeded"}
)
BedrockResourceType = Literal[
    "foundation_model",
    "inference_profile",
    "application_inference_profile",
    "provisioned_model",
    "custom_model",
    "marketplace_endpoint",
    "prompt",
    "unknown",
]
BedrockProfileScope = Literal["global", "geographic"]
_BEDROCK_RESOURCE_TYPES = frozenset(get_args(BedrockResourceType))
# ARNs whose resource ID names no model, so nothing says whether it caches.
_BEDROCK_OPAQUE_RESOURCE_TYPES = frozenset(
    {"application_inference_profile", "provisioned_model", "custom_model", "unknown"}
)
_BEDROCK_PROFILE_SCOPES = frozenset(get_args(BedrockProfileScope))
_BEDROCK_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_BEDROCK_REASONING_PROVENANCE = ReasoningStateProvenance(
    provider="bedrock",
    protocol=BEDROCK_REASONING_PROTOCOL,
    protocol_version=BEDROCK_REASONING_PROTOCOL_VERSION,
)
_SAFE_BEDROCK_STRUCTURED_FIELDS = frozenset(
    {
        "AccessDeniedException",
        "ClientError",
        "InternalServerException",
        "ModelErrorException",
        "ModelNotReadyException",
        "ModelTimeoutException",
        "ResourceNotFoundException",
        "ServiceQuotaExceededException",
        "ServiceUnavailableException",
        "ThrottlingException",
        "ValidationException",
        # The AWS SDK's own errors for a request that got no answer.
        "ConnectTimeoutError",
        "ConnectionClosedError",
        "EndpointConnectionError",
        "ProviderStreamCleanupError",
        "ProxyConnectionError",
        "ReadTimeoutError",
        "ResponseStreamingError",
        "SSLError",
        "context_length_exceeded",
        "internalServerException",
        "invalid_request_error",
        "modelStreamErrorException",
        "rate_limit_error",
        "rate_limit_exceeded",
        "serviceUnavailableException",
        "throttlingException",
        "validationException",
    }
)


def bedrock_billing_identity(
    *,
    invoked_model: str,
    source_region: str | None,
    resource_type: BedrockResourceType,
    profile_scope: BedrockProfileScope | None = None,
    requested_service_tier: str = "default",
    effective_service_tier: str | None = None,
) -> BillingIdentity:
    """Build Bedrock evidence inside the provider-specific adapter boundary."""

    invoked_model = require_clean_nonblank(invoked_model, "invoked_model")
    if source_region is not None:
        source_region = require_clean_nonblank(source_region, "source_region")
    requested_service_tier = require_clean_nonblank(
        requested_service_tier,
        "requested_service_tier",
    )
    if effective_service_tier is not None:
        effective_service_tier = require_clean_nonblank(
            effective_service_tier,
            "effective_service_tier",
        )
    if resource_type not in _BEDROCK_RESOURCE_TYPES:
        raise ValueError(f"Unsupported Bedrock resource_type: {resource_type!r}.")
    if profile_scope is not None and profile_scope not in _BEDROCK_PROFILE_SCOPES:
        raise ValueError(f"Unsupported Bedrock profile_scope: {profile_scope!r}.")
    if profile_scope is not None and resource_type != "inference_profile":
        raise ValueError("profile_scope is only valid for system inference profiles.")
    request_evidence: dict[str, Any] = {
        "resource_type": resource_type,
        "requested_service_tier": requested_service_tier,
    }
    if source_region is not None:
        request_evidence["source_region"] = source_region
    if profile_scope is not None:
        request_evidence["profile_scope"] = profile_scope
    completion_evidence = (
        {} if effective_service_tier is None else {"effective_service_tier": effective_service_tier}
    )
    service_tiers = (
        (effective_service_tier,)
        if effective_service_tier is not None
        else ("reserved", "default")
        if requested_service_tier == "reserved"
        else (requested_service_tier,)
    )
    pricing_contexts = (
        ()
        if source_region is None
        else tuple(
            PricingContext(
                dimensions={
                    "source_region": source_region,
                    "service_tier": service_tier,
                }
            )
            for service_tier in service_tiers
        )
    )
    return BillingIdentity(
        provider_name="bedrock",
        resource_id=invoked_model,
        request_evidence=request_evidence,
        completion_evidence=completion_evidence,
        pricing_contexts=pricing_contexts,
    )


def completed_bedrock_billing_identity(
    requested: BillingIdentity,
    *,
    effective_service_tier: str,
) -> BillingIdentity:
    """Attach Bedrock completion evidence inside the provider adapter boundary."""

    if requested.provider_name != "bedrock":
        raise ValueError("Bedrock completion requires a Bedrock billing identity.")
    effective_service_tier = require_clean_nonblank(
        effective_service_tier,
        "effective_service_tier",
    )
    source_region = requested.request_evidence.get("source_region")
    if source_region is not None and type(source_region) is not str:
        raise ValueError("Bedrock request billing evidence is invalid.")
    pricing_contexts = (
        ()
        if source_region is None
        else (
            PricingContext(
                dimensions={
                    "source_region": source_region,
                    "service_tier": effective_service_tier,
                }
            ),
        )
    )
    return BillingIdentity(
        provider_name=requested.provider_name,
        resource_id=requested.resource_id,
        request_evidence=requested.request_evidence,
        completion_evidence={"effective_service_tier": effective_service_tier},
        pricing_contexts=pricing_contexts,
    )


BEDROCK_STREAM_QUEUE_SIZE = 32

_RESERVED_BEDROCK_OPTIONS = frozenset({"modelId", "messages", "system", "toolConfig"})
_BEDROCK_CROSS_REGION_PREFIXES = frozenset(
    {"us", "us-gov", "eu", "apac", "jp", "au", "ca", "global"}
)
# Claude families Bedrock documents with prompt caching, for a model the bundled
# catalog does not know (Bedrock's prompt caching guide, "Supported models").
_BEDROCK_PROMPT_CACHE_MODEL_PREFIXES = (
    "anthropic.claude-3-5-haiku",
    "anthropic.claude-3-7-sonnet",
    "anthropic.claude-sonnet-4",
    "anthropic.claude-opus-4",
    "anthropic.claude-haiku-4",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-opus-5",
    "anthropic.claude-haiku-5",
    "anthropic.claude-fable-",
    "anthropic.claude-mythos-",
)
# A Bedrock model ID's version suffix (``-v1:0``, ``-v1``) and release date.
_BEDROCK_MODEL_VERSION_SUFFIX = re.compile(r"(?:-\d{8})?(?:-v\d+(?::\d+)?)?$")
# What ``RetryPolicy`` may repeat: Bedrock's own passing failures, and what the AWS SDK repeats
# by itself (its "legacy" list), since Cayu's own client sends each request once.
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 509})
_RETRYABLE_ERROR_CODES = frozenset(
    {
        "InternalServerException",
        "ModelErrorException",
        "ModelNotReadyException",
        "ProvisionedThroughputExceededException",
        "RequestThrottledException",
        "ServiceUnavailableException",
        "ThrottledException",
        "Throttling",
        "ThrottlingException",
    }
)
# The request arrived and may have been processed, so ``RetryPolicy.retry_on_timeout`` decides.
_TIMEOUT_ERROR_CODES = frozenset(
    {"ModelTimeoutException", "RequestTimeout", "RequestTimeoutException"}
)
# The kind of a failure is all that is kept of its text: ``RetryPolicy`` reads it from these.
_SAFE_FAILURE_MESSAGES = {
    "connection": "Bedrock connection error",
    "timeout": "Bedrock request timed out",
}
_STREAM_ERROR_STATUS = {
    "internalServerException": 500,
    "modelStreamErrorException": 424,
    "serviceUnavailableException": 503,
    "throttlingException": 429,
    "validationException": 400,
}


class BedrockError(RuntimeError):
    """Base error for Amazon Bedrock provider failures."""


class BedrockAPIError(BedrockError, ModelProviderError):
    """Amazon Bedrock request or stream failure with provider-neutral fields."""

    _kind: Literal["connection", "timeout"] | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        retryable: bool | None = None,
        retry_after_s: float | None = None,
        response_body: str | None = None,
    ) -> None:
        ModelProviderError.__init__(
            self,
            message,
            provider="bedrock",
            status_code=status_code,
            error_type=error_type,
            error_code=error_code,
            request_id=request_id,
            retryable=retryable,
            retry_after_s=retry_after_s,
            response_body=response_body,
        )


class BedrockContextOverflowError(BedrockAPIError, ModelContextOverflowError):
    """Bedrock rejected a request because it exceeded the model context."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        response_body: str | None = None,
    ) -> None:
        ModelContextOverflowError.__init__(
            self,
            message,
            provider="bedrock",
            status_code=status_code,
            error_type=error_type,
            error_code=error_code,
            request_id=request_id,
            response_body=response_body,
        )


class BedrockProtocolError(BedrockError):
    """Bedrock returned a stream that violates the Converse contract."""


@dataclass
class _ConverseAttempt:
    """The SDK call and its iterator can raise errors with identical metadata."""

    sdk_failure: Literal["open", "read"] | None = None

    def labels(self, exc: Exception, safe: Exception) -> dict[str, str]:
        if self.sdk_failure is None:
            # A recognized union member was decoded by the stream parser.
            if isinstance(exc, BedrockAPIError) and exc._api_transport_origin == "stream":
                return transport_fields("stream", "streaming")
            return {}
        return transport_fields(self._sdk_origin(exc, safe), "streaming")

    def _sdk_origin(self, exc: Exception, safe: Exception) -> str | None:
        if not isinstance(safe, ModelProviderError):
            return None
        try:
            sdk = importlib.import_module("botocore.exceptions")
        except ImportError:
            # Injected clients can run without the optional SDK.
            return None
        if (
            not isinstance(exc, sdk.ClientError)
            or getattr(exc, "operation_name", None) != "ConverseStream"
        ):
            return None
        # EventStreamError subclasses ClientError. A status on a stream event
        # cannot establish an initial HTTP refusal.
        if isinstance(exc, sdk.EventStreamError):
            return "stream" if self.sdk_failure == "read" else None
        if (
            self.sdk_failure == "open"
            and type(safe.status_code) is int
            and 400 <= safe.status_code <= 599
            # The answer to a retry inside the SDK says nothing about the earlier sends.
            and not exc.response.get("ResponseMetadata", {}).get("RetryAttempts")
        ):
            return "http"
        return None


@dataclass
class _PendingToolUse:
    id: str
    name: str
    input_json: str = ""


@dataclass
class _PendingReasoning:
    text_parts: list[str] = field(default_factory=list)
    signature_parts: list[str] = field(default_factory=list)
    redacted_parts: list[bytes] = field(default_factory=list)


class BedrockProvider(ModelProvider):
    """Amazon Bedrock Converse adapter for Cayu's provider-neutral runtime."""

    name = "bedrock"
    billing_provider_name = "bedrock"
    usage_dialect = UsageDialect.ANTHROPIC
    # The AWS SDK retries inside one call, as its client is configured.
    may_repeat_requests = True

    def output_token_option_path(self) -> tuple[str, ...]:
        return ("bedrock", "inferenceConfig", "maxTokens")

    def prepare_auxiliary_request(
        self, request: ModelRequest, *, max_output_tokens: int
    ) -> ModelRequest:
        return self._prepare_auxiliary_request(
            request,
            max_output_tokens=max_output_tokens,
            output_option_path=self.output_token_option_path(),
        )

    @property
    def stream_deadlines(self) -> ProviderStreamDeadlines:
        return self._stream_deadlines

    def preflight_thinking(self, *, model: str, thinking: ThinkingConfig | None) -> None:
        preflight_thinking_effort(thinking, protocol="bedrock", model=model)

    def preflight_portable_messages(
        self,
        *,
        model: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> None:
        _preflight_provider_portable_messages(
            model=model,
            messages=messages,
            tools=tools,
            supports_system_messages=True,
            supports_tool_history=True,
            supports_tool_definitions=True,
            supports_file_attachments=True,
            supports_peer_content=True,
            tool_name_validator=_validate_bedrock_tool_name,
            tool_definition_validator=_bedrock_tool,
        )

    def request_footprint_options(self, request: ModelRequest) -> dict[str, Any]:
        inference, _ = _bedrock_request_options(
            request.options,
            default_max_tokens=self.request_max_tokens(request.model),
        )
        return {
            "bedrock": {
                "inferenceConfig": {
                    key: copy_json_value(value, f"request footprint bedrock option {key}")
                    for key, value in inference.items()
                    if key in {"maxTokens", "stopSequences", "temperature", "topP"}
                    and value is not None
                }
            }
        }

    def request_fingerprint_options(self, request: ModelRequest) -> dict[str, Any]:
        inference, options = _bedrock_request_options(
            request.options,
            default_max_tokens=self.request_max_tokens(request.model),
        )
        return {"bedrock": {"inferenceConfig": inference, **options}}

    def request_controls(self, request: ModelRequest) -> ModelRequestControls:
        return bedrock_request_controls(
            request, default_max_tokens=self.request_max_tokens(request.model)
        )

    def _resolved_cache_policy(
        self,
        model: str,
        options: Mapping[str, Any],
    ) -> CachePolicy | None:
        default = self.cache_policy
        if default is None:
            if bedrock_model_supports_default_prompt_caching(model):
                default = CachePolicy()
            elif (
                options.get("cache_policy") is None
                and model not in self._uncached_opaque_models
                and _bedrock_resource_identity(model)[0] in _BEDROCK_OPAQUE_RESOURCE_TYPES
            ):
                self._uncached_opaque_models.add(model)
                logger.info(
                    "Bedrock model %s names no model, so its requests are not prompt-cached; "
                    "pass BedrockProvider(cache_policy=CachePolicy()) if it is a model "
                    "with prompt caching.",
                    model,
                )
        return resolve_cache_policy(default, options)

    def request_cache_policy(self, request: ModelRequest) -> CachePolicy | None:
        projection = self._request_cache_projection(request, include_conversation_prefix=False)
        return None if projection is None else projection.policy.model_copy(deep=True)

    def request_cache_projection(self, request: ModelRequest) -> RequestCacheProjection | None:
        return self._request_cache_projection(request, include_conversation_prefix=True)

    def _request_cache_projection(
        self,
        request: ModelRequest,
        *,
        include_conversation_prefix: bool,
    ) -> RequestCacheProjection | None:
        """Project the cache points and cached conversation prefix Converse receives.

        Converse merges a later system note into the adjacent user turn, so the
        cached prefix must come from the wire messages rather than from the
        provider-neutral message list.
        """

        policy = self._resolved_cache_policy(request.model, request.options)
        if policy is None:
            return None
        payload = build_bedrock_converse_payload(
            request,
            default_max_tokens=self.request_max_tokens(request.model),
            cache_policy=policy,
        )
        applied: list[CacheBreakpoint] = []
        if any("cachePoint" in block for block in payload.get("system", ())):
            applied.append(CacheBreakpoint.SYSTEM_PROMPT)
        if any("cachePoint" in tool for tool in payload.get("toolConfig", {}).get("tools", ())):
            applied.append(CacheBreakpoint.TOOL_DEFINITIONS)
        conversation_prefix = _bedrock_cached_conversation_prefix(payload["messages"])
        if conversation_prefix is not None:
            applied.append(CacheBreakpoint.CONVERSATION_PREFIX)
        return RequestCacheProjection(
            policy=policy.model_copy(update={"breakpoints": tuple(applied)}, deep=True),
            conversation_prefix=(
                tuple(conversation_prefix)
                if include_conversation_prefix and conversation_prefix is not None
                else None
            ),
        )

    def __init__(
        self,
        *,
        region_name: str | None = None,
        profile_name: str | None = None,
        endpoint_url: str | None = None,
        client: Any | None = None,
        name: str = "bedrock",
        max_tokens: int | None = None,
        stream_deadlines: ProviderStreamDeadlines | None = None,
        stream_close_timeout_s: float = DEFAULT_BEDROCK_STREAM_CLOSE_TIMEOUT_SECONDS,
        cache_policy: CachePolicy | None = None,
    ) -> None:
        self.name = require_clean_nonblank(name, "name")
        if cache_policy is not None and type(cache_policy) is not CachePolicy:
            raise TypeError("cache_policy must be a CachePolicy.")
        if cache_policy is not None:
            cache_policy = CachePolicy.model_validate(cache_policy.model_dump(mode="python"))
            _bedrock_cache_point(cache_policy)
        # None applies the default policy to models in the documented cacheable
        # families; an explicit policy (CachePolicy(breakpoints=()) opts out)
        # applies to every model.
        self.cache_policy = cache_policy
        # The opaque model ARNs already logged as uncached, so each is logged once.
        self._uncached_opaque_models: set[str] = set()
        self.region_name = _optional_clean_string(region_name, "region_name")
        self.profile_name = _optional_clean_string(profile_name, "profile_name")
        self.endpoint_url = _optional_clean_string(endpoint_url, "endpoint_url")
        if client is not None and (self.profile_name is not None or self.endpoint_url is not None):
            raise ValueError(
                "An injected client cannot be combined with profile_name or endpoint_url."
            )
        if max_tokens is not None and type(max_tokens) is not int:
            raise TypeError("max_tokens must be an integer or None.")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")
        # None sends each model's own output ceiling (see request_max_tokens).
        self.max_tokens = max_tokens
        self._stream_deadlines = _resolve_provider_stream_deadlines(
            stream_deadlines=stream_deadlines,
        )
        self.stream_close_timeout_s = _positive_float(
            stream_close_timeout_s, "stream_close_timeout_s"
        )
        self._owns_client = client is None
        self._client = client
        self._client_lock = threading.Lock()

    def request_max_tokens(self, model: str) -> int:
        """The ``maxTokens`` sent for ``model`` when the request names none."""

        if self.max_tokens is not None:
            return self.max_tokens
        return bedrock_default_max_tokens(model)

    async def aclose(self) -> None:
        if not self._owns_client:
            return
        await asyncio.to_thread(self._close_owned_client)

    @detach_provider_call_traceback
    async def billing_identity_for_request(
        self,
        request: ModelRequest,
    ) -> BillingIdentity:
        options = request.options.get("bedrock", {})
        if options is None:
            options = {}
        if type(options) is not dict:
            raise ValueError("ModelRequest.options['bedrock'] must be an object.")
        requested_tier = _requested_service_tier(options)
        source_region: str | None = None
        client: Any = None
        meta: Any = None
        cancellation: asyncio.CancelledError | None = None
        failure: BedrockError | ModelProviderError | None = None
        try:
            client = self._client
            if client is not None:
                meta = getattr(client, "meta", None)
                source_region = _optional_clean_string(
                    getattr(meta, "region_name", None),
                    "client.meta.region_name",
                )
            if source_region is None:
                source_region = self.region_name
            if source_region is None:
                client = await self._get_client()
                meta = getattr(client, "meta", None)
                source_region = _optional_clean_string(
                    getattr(meta, "region_name", None),
                    "client.meta.region_name",
                )
        except asyncio.CancelledError as exc:
            cancellation = sanitize_provider_cancellation(
                exc,
                provider_label="Bedrock",
                credential_values=(),
            )
        except Exception as exc:
            failure = _credential_safe_bedrock_error(_bedrock_error_from_exception(exc))
        client = None
        meta = None
        if cancellation is not None:
            source_region = None
            raise cancellation from None
        if failure is not None:
            source_region = None
            raise failure from None
        resource_type, profile_scope = _bedrock_resource_identity(request.model)
        return bedrock_billing_identity(
            invoked_model=request.model,
            source_region=source_region,
            resource_type=resource_type,
            profile_scope=profile_scope,
            requested_service_tier=requested_tier,
        )

    def billing_identity_for_completion(
        self,
        identity: BillingIdentity | None,
        payload: dict[str, Any],
    ) -> BillingIdentity | None:
        if identity is None:
            return None
        effective_tier = payload.get("bedrock_service_tier")
        if effective_tier is None:
            return identity
        if type(effective_tier) is not str:
            raise BedrockProtocolError("Bedrock effective service tier must be a string.")
        effective_tier = require_clean_nonblank(effective_tier, "bedrock_service_tier")
        return completed_bedrock_billing_identity(
            identity,
            effective_service_tier=effective_tier,
        )

    @_terminal_preserving_provider_stream
    @detach_provider_stream_traceback
    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        validate_thinking_effort(request.options, protocol="bedrock", model=request.model)
        attempt = _ConverseAttempt()
        client: Any = None
        cancellation: asyncio.CancelledError | None = None
        overflow_failure: BedrockContextOverflowError | None = None
        post_completion_failure: ModelProviderError | None = None
        error_event: ModelStreamEvent | None = None
        completion_emitted = False
        deadline_controller: ProviderStreamDeadlineController | None = None
        owns_deadline_controller = False
        try:
            payload = build_bedrock_converse_payload(
                request,
                default_max_tokens=self.request_max_tokens(request.model),
                cache_policy=self._resolved_cache_policy(request.model, request.options),
            )
            from cayu.providers.base import record_peer_serialization

            await record_peer_serialization(request)
            client = await self._get_client()
            deadline_controller = current_provider_deadline_controller()
            owns_deadline_controller = deadline_controller is None
            if deadline_controller is None:
                deadline_controller = ProviderStreamDeadlineController(self.stream_deadlines)
            elif deadline_controller.deadlines != self.stream_deadlines:
                raise ValueError("Bedrock stream deadline policy changed after dispatch admission.")
            raw_events = _boto3_stream_events(
                client,
                payload,
                attempt=attempt,
                deadline_controller=deadline_controller,
                close_timeout_s=self.stream_close_timeout_s,
            )
            events = bedrock_converse_stream_events(raw_events)
            async with aclosing_provider_stream(raw_events), aclosing_provider_stream(events):
                async for event in events:
                    if event.type is ModelStreamEventType.COMPLETED:
                        completion_emitted = True
                    yield event
        except asyncio.CancelledError as exc:
            cancellation = sanitize_provider_cancellation(
                exc,
                provider_label="Bedrock",
                credential_values=(),
            )
        except ProviderStreamDeadlineExceeded as exc:
            deadline_error = ModelStreamDeadlineError(
                provider=self.name,
                evidence=exc.evidence,
                stream_cleanup_failed=exc.stream_cleanup_failed,
            )
            if completion_emitted:
                post_completion_failure = credential_safe_post_completion_failure(
                    deadline_error,
                    provider_label="Bedrock",
                    provider_name=self.name,
                    credential_values=(),
                )
            else:
                error_event = ModelStreamEvent.error(str(deadline_error), cause=deadline_error)
        except Exception as exc:
            failure = _bedrock_error_from_exception(exc)
            if attempt.sdk_failure == "open" and (kind := _sdk_failure_kind(exc)) is not None:
                # Typed, so that every reader of the event finds the kind in it.
                failure = BedrockAPIError(str(exc), error_type=type(exc).__name__)
                failure._kind = kind
            safe = _credential_safe_bedrock_error(failure)
            labels = attempt.labels(exc, safe)
            if completion_emitted:
                post_completion_failure = credential_safe_post_completion_failure(
                    safe,
                    provider_label="Bedrock",
                    provider_name=self.name,
                    credential_values=(),
                )
            elif isinstance(safe, BedrockContextOverflowError):
                overflow_failure = safe._with_transport_fields(labels)
            else:
                error_event = ModelStreamEvent.error(str(safe), cause=safe)
                error_event.payload.update(labels)
        finally:
            if owns_deadline_controller and deadline_controller is not None:
                deadline_controller.close()
        client = None
        if cancellation is not None:
            raise cancellation from None
        if overflow_failure is not None:
            raise overflow_failure from None
        if post_completion_failure is not None:
            raise post_completion_failure from None
        if error_event is not None:
            yield error_event

    @detach_provider_call_traceback
    async def count_input_tokens(self, request: ModelRequest) -> InputTokenCountResult | None:
        from cayu.providers.base import reject_peer_token_counting

        reject_peer_token_counting(request)
        payload = build_bedrock_converse_payload(
            request, default_max_tokens=self.request_max_tokens(request.model)
        )
        model_id = payload.pop("modelId")
        count_input = {
            key: payload[key]
            for key in ("messages", "system", "toolConfig", "additionalModelRequestFields")
            if key in payload
        }
        response: Mapping[str, Any] | None = None
        client: Any = None
        cancellation: asyncio.CancelledError | None = None
        failure: BedrockError | ModelProviderError | None = None
        try:
            client = await self._get_client()
            response = await asyncio.to_thread(
                client.count_tokens,
                modelId=model_id,
                input={"converse": count_input},
            )
        except asyncio.CancelledError as exc:
            cancellation = sanitize_provider_cancellation(
                exc,
                provider_label="Bedrock",
                credential_values=(),
            )
        except Exception as exc:
            if _is_count_tokens_unsupported(exc):
                return None
            failure = _credential_safe_bedrock_error(_bedrock_error_from_exception(exc))
        client = None
        if cancellation is not None:
            raise cancellation from None
        if failure is not None:
            raise failure from None
        input_tokens = response.get("inputTokens") if isinstance(response, Mapping) else None
        if type(input_tokens) is not int or input_tokens < 0:
            raise BedrockProtocolError("Bedrock CountTokens returned invalid inputTokens.")
        return InputTokenCountResult(
            input_tokens=input_tokens,
            method=InputTokenCountMethod.OFFICIAL,
            confidence=InputTokenCountConfidence.HIGH,
            metadata={
                "endpoint": "CountTokens",
                "provider_billing_status": "not_documented",
            },
        )

    async def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        return await asyncio.to_thread(self._get_or_create_client)

    def _get_or_create_client(self) -> Any:
        with self._client_lock:
            if self._client is not None:
                return self._client
            self._client = self._create_client()
            return self._client

    def _create_client(self) -> Any:
        boto3 = _boto3_module()
        session_options: dict[str, Any] = {}
        if self.profile_name is not None:
            session_options["profile_name"] = self.profile_name
        session = boto3.Session(**session_options)
        client_options: dict[str, Any] = {}
        if self.region_name is not None:
            client_options["region_name"] = self.region_name
        if self.endpoint_url is not None:
            client_options["endpoint_url"] = self.endpoint_url
        # One request for each attempt, so that ``RetryPolicy`` alone decides about a repeat and
        # every one of them is reserved and recorded. The SDK's own default is several. A value
        # set here wins over ``AWS_MAX_ATTEMPTS``, ``AWS_RETRY_MODE`` and the AWS config file.
        # The mode is named because ``adaptive`` also holds requests back before it sends them.
        client_options["config"] = _botocore_config_module().Config(
            retries={"total_max_attempts": 1, "mode": "standard"}
        )
        return session.client("bedrock-runtime", **client_options)

    def _close_owned_client(self) -> None:
        with self._client_lock:
            client = self._client
            if client is None:
                return
            close = getattr(client, "close", None)
            if callable(close):
                close()
            self._client = None


def _credential_safe_bedrock_error(
    error: Exception,
) -> BedrockError | ModelProviderError:
    """Clone a Bedrock failure without retaining ambient AWS credential text.

    Bedrock credentials are resolved by botocore and may refresh while a request
    is active, so the adapter cannot maintain a complete value list to redact.
    Preserve only numeric/boolean provider metadata and the concrete Cayu error
    classification.  All provider-controlled strings are deliberately dropped.
    """

    source = error if isinstance(error, ModelProviderError) else None
    common: dict[str, Any] = {
        "status_code": source.status_code if source is not None else None,
        "error_type": _safe_bedrock_structured_field(source.error_type)
        if source is not None
        else None,
        "error_code": _safe_bedrock_structured_field(source.error_code)
        if source is not None
        else None,
        "request_id": None,
        "response_body": None,
    }
    if isinstance(error, ProviderStreamCleanupError):
        safe = ProviderStreamCleanupError(
            "Provider stream cleanup failed."
            if is_cleanup_only_provider_stream_error(error)
            else "Provider stream cleanup failed after a provider operation failure.",
            provider="bedrock",
            **common,
            retryable=False,
            retry_after_s=source.retry_after_s if source is not None else None,
        )
        return preserve_cleanup_only_provider_stream_error(error, safe)
    if isinstance(error, ModelContextOverflowError):
        return BedrockContextOverflowError(
            "Bedrock model context window exceeded",
            **common,
        )
    if isinstance(error, BedrockProtocolError):
        return BedrockProtocolError("Bedrock provider protocol failure")
    if isinstance(error, BedrockAPIError):
        assert source is not None
        return BedrockAPIError(
            _SAFE_FAILURE_MESSAGES.get(error._kind or "", "Bedrock provider failed"),
            **common,
            retryable=source.retryable,
            retry_after_s=source.retry_after_s,
        )
    if isinstance(error, BedrockError):
        return BedrockError("Bedrock provider failed")
    return BedrockAPIError(
        f"{type(error).__name__}: Bedrock provider failed",
        **common,
        retryable=source.retryable if source is not None else None,
        retry_after_s=source.retry_after_s if source is not None else None,
    )


def _safe_bedrock_structured_field(value: str | None) -> str | None:
    """Retain only explicitly recognized provider classification fields."""

    return value if type(value) is str and value in _SAFE_BEDROCK_STRUCTURED_FIELDS else None


def build_bedrock_converse_payload(
    request: ModelRequest,
    *,
    default_max_tokens: int | None = None,
    cache_policy: CachePolicy | None = None,
) -> dict[str, Any]:
    if type(request) is not ModelRequest:
        raise TypeError("request must be a ModelRequest.")
    if default_max_tokens is None:
        default_max_tokens = bedrock_default_max_tokens(request.model)
    inference_config, copied_options = _bedrock_request_options(
        request.options,
        default_max_tokens=default_max_tokens,
    )

    resolved_attachments = resolved_file_attachments_from_options(request.options)
    system: list[dict[str, Any]] = []
    for message in request.messages[: leading_system_count(request.messages)]:
        system.extend(_bedrock_system_content(message.content))
    # Converse has no mid-conversation system role and requires alternating
    # turns, so a later system message is appended in place to the user side as
    # a delimited text block (after any tool results), and a user turn that
    # directly follows such a note joins the note's turn.
    messages: list[dict[str, Any]] = []
    note_turn: dict[str, Any] | None = None
    note_turn_indexes: set[int] = set()
    for _index, message, late_system in placed_conversation_messages(request.messages):
        if late_system:
            note = {"text": late_system_note_text(message)}
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"].append(note)
            else:
                messages.append({"role": "user", "content": [note]})
            note_turn = messages[-1]
            note_turn_indexes.add(len(messages) - 1)
            continue
        content = _bedrock_message_content(
            message.content,
            resolved_attachments,
            role=message.role,
        )
        if content:
            role = "user" if message.role == MessageRole.TOOL else str(message.role)
            if role == "user" and messages and messages[-1] is note_turn:
                note_turn["content"].extend(content)
            else:
                messages.append({"role": role, "content": content})
            note_turn = None
    if not messages:
        raise ValueError("Bedrock requests require at least one non-system message.")

    payload: dict[str, Any] = {
        "modelId": request.model,
        "messages": messages,
        "inferenceConfig": inference_config,
    }
    if system:
        payload["system"] = system
    if request.tools:
        payload["toolConfig"] = {"tools": [_bedrock_tool(tool) for tool in request.tools]}
    payload.update(copied_options)
    if cache_policy is not None:
        _apply_bedrock_cache_points(payload, cache_policy, note_turn_indexes=note_turn_indexes)
    # Boto3 accepts attachment bodies as bytes. Every non-byte value above was
    # already copied through Cayu's JSON-safe request/options contracts, and
    # decoded attachment bytes are newly allocated for this payload.
    return payload


def _bedrock_cache_point(policy: CachePolicy) -> dict[str, Any]:
    if policy.uses_extended_ttl:
        raise ValueError("BedrockProvider does not map an extended cache TTL; use the default TTL.")
    return {"cachePoint": {"type": "default"}}


def _apply_bedrock_cache_points(
    payload: dict[str, Any],
    policy: CachePolicy,
    *,
    note_turn_indexes: set[int],
) -> None:
    """Place Converse cachePoint blocks at the ends of the stable prefixes."""

    breakpoints = set(policy.breakpoints)
    if not breakpoints:
        return
    cache_point = _bedrock_cache_point(policy)
    system = payload.get("system")
    if CacheBreakpoint.SYSTEM_PROMPT in breakpoints and system:
        system.append(dict(cache_point))
    tool_config = payload.get("toolConfig")
    if CacheBreakpoint.TOOL_DEFINITIONS in breakpoints and tool_config and tool_config["tools"]:
        tool_config["tools"].append(dict(cache_point))
    if (
        CacheBreakpoint.CONVERSATION_PREFIX not in breakpoints
        or policy.conversation_prefix_strategy == "none"
    ):
        return
    messages = payload["messages"]
    skip = (
        policy.conversation_prefix_n
        if policy.conversation_prefix_strategy == "all_but_last_n"
        else 1
    )
    boundary = len(messages) - 1 - skip
    # Never end the cached prefix on a turn that carries a later system note.
    while boundary >= 0 and boundary in note_turn_indexes:
        boundary -= 1
    if boundary < 0:
        return
    content = messages[boundary]["content"]
    if content and "reasoningContent" in content[-1]:
        return  # mirror Anthropic: a think-only boundary turn cannot be marked
    content.append(dict(cache_point))


def _bedrock_cached_conversation_prefix(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Copy the wire messages through the conversation cachePoint, without markers.

    Attachment and redacted-reasoning bytes become content digests so the
    ephemeral projection stays JSON while still identifying the cached content.
    """

    for index, message in enumerate(messages):
        content = message["content"]
        position = next(
            (offset for offset, block in enumerate(content) if "cachePoint" in block), None
        )
        if position is None:
            continue
        prefix = [
            {
                "role": earlier["role"],
                "content": [
                    _json_safe_bedrock_value(block)
                    for block in earlier["content"]
                    if "cachePoint" not in block
                ],
            }
            for earlier in messages[:index]
        ]
        prefix.append(
            {
                "role": message["role"],
                "content": [_json_safe_bedrock_value(block) for block in content[:position]],
            }
        )
        return prefix
    return None


def _json_safe_bedrock_value(value: Any) -> Any:
    if isinstance(value, bytes | bytearray):
        return {"bytes_sha256": hashlib.sha256(bytes(value)).hexdigest(), "bytes": len(value)}
    if isinstance(value, Mapping):
        return {key: _json_safe_bedrock_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe_bedrock_value(item) for item in value]
    return value


def bedrock_default_max_tokens(model: str) -> int:
    """The ``maxTokens`` for a Bedrock model ID when neither request nor provider sets one.

    The bundled catalog's ceiling wins (looked up by the full ID, then by an ARN's
    resource ID). An uncatalogued Claude model gets its generation's ceiling when it is
    an older one, else ``DEFAULT_BEDROCK_CLAUDE_MAX_TOKENS``;
    any other model, including an opaque application inference profile ARN, gets
    ``DEFAULT_BEDROCK_MAX_TOKENS``.
    """

    base = model.rsplit("/", 1)[-1]
    for candidate in dict.fromkeys((model, base)):
        catalogued = catalog_max_output_tokens(provider_name="bedrock", model=candidate)
        if catalogued is not None:
            return catalogued
    head, separator, rest = base.partition(".")
    if separator and head in _BEDROCK_CROSS_REGION_PREFIXES:
        base = rest
    if base.startswith("anthropic.claude"):
        older = older_claude_max_output_tokens(base.removeprefix("anthropic."))
        return DEFAULT_BEDROCK_CLAUDE_MAX_TOKENS if older is None else older
    return DEFAULT_BEDROCK_MAX_TOKENS


def bedrock_model_supports_default_prompt_caching(model: str) -> bool:
    """Whether the default cache policy applies to this Bedrock model ID.

    Converse rejects ``cachePoint`` blocks for models without prompt caching, so the
    default is limited to models known to cache: the bundled catalog's
    ``prompt_caching`` for the Bedrock model, else for the Claude model it names
    (Claude's prompt caching is the same on Bedrock), else the Claude families
    Bedrock documents as cacheable. An ARN that names no model, such as an
    application inference profile's, gets no default. Any explicit
    ``cache_policy`` applies to every model.
    """

    base = model.rsplit("/", 1)[-1]
    catalog = bundled_model_catalog()
    for candidate in dict.fromkeys((model, base)):
        info = catalog.resolve(provider_name="bedrock", model=candidate)
        if info is not None:
            return info.prompt_caching
    head, separator, rest = base.partition(".")
    if separator and head in _BEDROCK_CROSS_REGION_PREFIXES:
        base = rest
    if base.startswith("anthropic.claude"):
        name = _BEDROCK_MODEL_VERSION_SUFFIX.sub("", base.removeprefix("anthropic."))
        info = catalog.resolve(provider_name="anthropic", model=name)
        if info is not None:
            return info.prompt_caching
    return base.startswith(_BEDROCK_PROMPT_CACHE_MODEL_PREFIXES)


def bedrock_request_controls(
    request: ModelRequest,
    *,
    default_max_tokens: int,
) -> ModelRequestControls:
    """The generation controls a Bedrock Converse payload for ``request`` carries.

    ``inferenceConfig`` carries the cap, temperature and top_p. Model-specific
    ``additionalModelRequestFields`` may carry ``top_k`` and Anthropic-style
    ``thinking.budget_tokens`` and ``output_config.effort``; other model-specific
    fields are not interpreted.
    """

    if type(request) is not ModelRequest:
        raise TypeError("request must be a ModelRequest.")
    inference, options = _bedrock_request_options(
        request.options,
        default_max_tokens=default_max_tokens,
    )
    additional = options.get("additionalModelRequestFields")
    if not isinstance(additional, Mapping):
        additional = {}
    thinking = additional.get("thinking")
    output_config = additional.get("output_config")
    return request_controls_from_values(
        reasoning_effort=(
            output_config.get("effort") if isinstance(output_config, Mapping) else None
        ),
        thinking_budget_tokens=(
            thinking.get("budget_tokens")
            if isinstance(thinking, Mapping) and thinking.get("type") == "enabled"
            else None
        ),
        temperature=inference.get("temperature"),
        top_p=inference.get("topP"),
        top_k=additional.get("top_k"),
        max_output_tokens=inference.get("maxTokens"),
    )


def _bedrock_request_options(
    options: Mapping[str, Any],
    *,
    default_max_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_thinking_effort(options, protocol="bedrock")
    if type(default_max_tokens) is not int or default_max_tokens <= 0:
        raise ValueError("default_max_tokens must be a positive integer.")
    raw = options.get("bedrock", {})
    if raw is None:
        raw = {}
    if type(raw) is not dict:
        raise ValueError("ModelRequest.options['bedrock'] must be an object.")
    copied_options = copy_json_value(raw, "bedrock options")
    for key in _RESERVED_BEDROCK_OPTIONS:
        if key in copied_options:
            raise ValueError(f"Bedrock option {key!r} is owned by BedrockProvider.")
    inference_config = copied_options.pop("inferenceConfig", {})
    if type(inference_config) is not dict:
        raise ValueError("Bedrock inferenceConfig must be an object.")
    inference_config.setdefault("maxTokens", default_max_tokens)
    return inference_config, copied_options


def _bedrock_completion_metadata_payload(
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    raw_usage = metadata.get("usage")
    if raw_usage is not None:
        usage = _mapping(raw_usage, "metadata.usage")
        payload["usage"] = _canonical_bedrock_usage(usage)
        payload["bedrock_usage"] = copy_json_value(dict(usage), "bedrock_usage")
    metrics = metadata.get("metrics")
    if metrics is not None:
        payload["metrics"] = copy_json_value(metrics, "bedrock metrics")
    service_tier = metadata.get("serviceTier")
    if service_tier is not None:
        service_tier_payload = _mapping(service_tier, "metadata.serviceTier")
        payload["bedrock_service_tier"] = _required_string(service_tier_payload, "type")
    return payload


async def bedrock_converse_stream_events(
    raw_events: AsyncIterator[Mapping[str, Any]],
) -> AsyncIterator[ModelStreamEvent]:
    tool_blocks: dict[int, _PendingToolUse] = {}
    reasoning_blocks: dict[int, _PendingReasoning] = {}
    started_block_indexes: set[int] = set()
    # From the turn's first tool call, output is held until messageStop so that a
    # malformed_tool_use stop can withhold every call while keeping event order.
    held_events: list[ModelStreamEvent] = []
    stop_reason: str | None = None
    completion_metadata_payload: dict[str, Any] = {}
    post_terminal_failure: BaseException | None = None

    def lifecycle_error(violation: StreamViolation) -> Exception:
        message = {
            StreamViolation.MISSING_TERMINAL: "stream ended before messageStop",
            StreamViolation.METADATA_LIMIT: "stream emitted repeated metadata",
            StreamViolation.TAIL_LIMIT: "stream emitted repeated metadata",
            StreamViolation.REPEATED_START: "stream emitted repeated messageStart",
        }.get(violation, "stream emitted an event after messageStop")
        return BedrockProtocolError(f"Bedrock {message}.")

    lifecycle = StreamLifecycle(_BEDROCK_STREAM_POLICY, error_factory=lifecycle_error)

    def hold(event: ModelStreamEvent) -> None:
        held_events.append(event)
        # The deadline guard sees held output only at messageStop, so record the
        # progress it would have observed had the event been yielded now.
        if event.type is ModelStreamEventType.TEXT_DELTA:
            controller = current_provider_deadline_controller()
            if controller is not None:
                controller.observe_text(event.delta)
        progress = _normalized_provider_progress_kind(event)
        if progress is not None:
            observe_provider_semantic_progress(progress)

    def held(event: ModelStreamEvent) -> bool:
        if not held_events:
            return False
        hold(event)
        return True

    def validate_terminal_assembly() -> None:
        if tool_blocks:
            raise BedrockProtocolError("Bedrock stream ended with unfinished tool blocks.")
        if reasoning_blocks:
            raise BedrockProtocolError("Bedrock stream ended with unfinished reasoning blocks.")

    def completed_event() -> ModelStreamEvent:
        validate_terminal_assembly()
        lifecycle.claim_completion()
        return ModelStreamEvent.completed(
            {
                "stop_reason": stop_reason,
                **completion_metadata_payload,
            }
        )

    iterator = raw_events.__aiter__()
    while True:
        try:
            raw = await iterator.__anext__()
        except StopAsyncIteration:
            break
        except asyncio.CancelledError as exc:
            if lifecycle.phase is not StreamPhase.TERMINAL:
                raise
            post_terminal_failure = exc
            break
        except Exception as exc:
            if lifecycle.phase is not StreamPhase.TERMINAL:
                raise
            post_terminal_failure = exc
            break
        if not isinstance(raw, Mapping):
            raise BedrockProtocolError("Bedrock stream events must be objects.")
        if len(raw) != 1:
            raise BedrockProtocolError("Bedrock stream events require exactly one union member.")
        if "messageStart" in raw:
            _mapping(raw["messageStart"], "messageStart")
            lifecycle.accept(StreamTransition(StreamTransitionKind.START))
            continue
        if "messageStop" not in raw and "metadata" not in raw:
            lifecycle.accept(
                StreamTransition(
                    StreamTransitionKind.FAILURE
                    if any(key in raw for key in _STREAM_ERROR_STATUS)
                    else StreamTransitionKind.SEMANTIC
                )
            )
        _raise_stream_error(raw)
        if "contentBlockStart" in raw:
            start_event = _mapping(raw["contentBlockStart"], "contentBlockStart")
            index = _nonnegative_int(start_event.get("contentBlockIndex"), "contentBlockIndex")
            if index in started_block_indexes:
                raise BedrockProtocolError(
                    "Bedrock stream emitted duplicate contentBlockStart index."
                )
            started_block_indexes.add(index)
            start = _mapping(start_event.get("start"), "contentBlockStart.start")
            tool_use = start.get("toolUse")
            if tool_use is not None:
                tool = _mapping(tool_use, "toolUse")
                tool_blocks[index] = _PendingToolUse(
                    id=_required_string(tool, "toolUseId"),
                    name=_required_string(tool, "name"),
                )
                observe_provider_semantic_progress(ProviderProgressKind.TOOL_CALL)
            continue
        if "contentBlockDelta" in raw:
            delta_event = _mapping(raw["contentBlockDelta"], "contentBlockDelta")
            index = _nonnegative_int(delta_event.get("contentBlockIndex"), "contentBlockIndex")
            delta = _mapping(delta_event.get("delta"), "contentBlockDelta.delta")
            text = delta.get("text")
            if text is not None:
                if type(text) is not str:
                    raise BedrockProtocolError("Bedrock text delta must be a string.")
                if text:
                    text_event = ModelStreamEvent.text_delta(text)
                    if not held(text_event):
                        yield text_event
            tool_delta = delta.get("toolUse")
            if tool_delta is not None:
                tool = tool_blocks.get(index)
                if tool is None:
                    raise BedrockProtocolError("Bedrock tool delta arrived before tool start.")
                tool_input = _mapping(tool_delta, "toolUse delta").get("input", "")
                if type(tool_input) is not str:
                    raise BedrockProtocolError("Bedrock tool input delta must be a string.")
                tool.input_json += tool_input
                if tool_input:
                    observe_provider_semantic_progress(ProviderProgressKind.TOOL_CALL)
            reasoning_delta = delta.get("reasoningContent")
            if reasoning_delta is not None:
                reasoning = _mapping(reasoning_delta, "reasoningContent delta")
                pending = reasoning_blocks.setdefault(index, _PendingReasoning())
                members = 0
                if "text" in reasoning:
                    members += 1
                    reasoning_text = reasoning["text"]
                    if type(reasoning_text) is not str:
                        raise BedrockProtocolError("Bedrock reasoning text delta must be a string.")
                    pending.text_parts.append(reasoning_text)
                    if reasoning_text:
                        observe_provider_semantic_progress(ProviderProgressKind.REASONING)
                if "signature" in reasoning:
                    members += 1
                    signature = reasoning["signature"]
                    if type(signature) is not str:
                        raise BedrockProtocolError(
                            "Bedrock reasoning signature delta must be a string."
                        )
                    pending.signature_parts.append(signature)
                    if signature:
                        observe_provider_semantic_progress(ProviderProgressKind.REASONING)
                if "redactedContent" in reasoning:
                    members += 1
                    redacted = reasoning["redactedContent"]
                    if not isinstance(redacted, (bytes, bytearray, memoryview)):
                        raise BedrockProtocolError(
                            "Bedrock redacted reasoning delta must contain bytes."
                        )
                    pending.redacted_parts.append(bytes(redacted))
                    if redacted:
                        observe_provider_semantic_progress(ProviderProgressKind.REASONING)
                if members != 1:
                    raise BedrockProtocolError(
                        "Bedrock reasoning delta must contain exactly one union member."
                    )
            continue
        if "contentBlockStop" in raw:
            stop_event = _mapping(raw["contentBlockStop"], "contentBlockStop")
            index = _nonnegative_int(stop_event.get("contentBlockIndex"), "contentBlockIndex")
            tool = tool_blocks.pop(index, None)
            reasoning = reasoning_blocks.pop(index, None)
            if tool is not None and reasoning is not None:
                raise BedrockProtocolError(
                    "Bedrock content block mixed tool use and reasoning content."
                )
            if tool is not None:
                arguments = _model_tool_arguments(tool.input_json)
                if arguments is None:
                    # Bedrock still ends the turn with its stop reason and usage;
                    # messageStop drops it on truncation or malformed_tool_use, and
                    # yields it marked unavailable otherwise so the model can repair it.
                    hold(
                        ModelStreamEvent.tool_call(
                            id=tool.id,
                            name=tool.name,
                            arguments={},
                            arguments_state="unavailable",
                        )
                    )
                else:
                    hold(
                        ModelStreamEvent.tool_call(id=tool.id, name=tool.name, arguments=arguments)
                    )
            elif reasoning is not None:
                if reasoning.redacted_parts:
                    if reasoning.text_parts or reasoning.signature_parts:
                        raise BedrockProtocolError(
                            "Bedrock reasoning block mixed redacted and plaintext content."
                        )
                    thinking_event = ModelStreamEvent.thinking(
                        provider_state={
                            **reasoning_state(
                                "redacted_content",
                                provenance=_BEDROCK_REASONING_PROVENANCE,
                            ),
                            "data_base64": base64.b64encode(
                                b"".join(reasoning.redacted_parts)
                            ).decode("ascii"),
                        }
                    )
                else:
                    provider_state = reasoning_state(
                        "reasoning_text",
                        provenance=_BEDROCK_REASONING_PROVENANCE,
                    )
                    signature = "".join(reasoning.signature_parts)
                    if signature:
                        provider_state["signature"] = signature
                    thinking_event = ModelStreamEvent.thinking(
                        "".join(reasoning.text_parts),
                        provider_state=provider_state,
                    )
                if not held(thinking_event):
                    yield thinking_event
            continue
        if "messageStop" in raw:
            message_stop = _mapping(raw["messageStop"], "messageStop")
            candidate_stop_reason = _required_string(message_stop, "stopReason")
            if candidate_stop_reason in _BEDROCK_MALFORMED_TOOL_STOP_REASONS:
                # A tool block still open at this stop holds cut-off input.
                tool_blocks.clear()
            validate_terminal_assembly()
            accepted = lifecycle.accept(
                StreamTransition(
                    StreamTransitionKind.TERMINAL,
                    terminal=StreamTerminal(
                        candidate_stop_reason,
                        canonical_durable_json_bytes(dict(message_stop), "messageStop"),
                    ),
                )
            )
            if accepted.repeated:
                continue
            for held_event in held_events:
                if (
                    held_event.type is ModelStreamEventType.TOOL_CALL
                    and candidate_stop_reason in _BEDROCK_MALFORMED_TOOL_STOP_REASONS
                    and (
                        candidate_stop_reason == _BEDROCK_MALFORMED_TOOL_USE
                        or held_event.payload.get("arguments_state") == "unavailable"
                    )
                ):
                    continue
                yield held_event
            stop_reason = candidate_stop_reason
            observe_provider_semantic_progress(ProviderProgressKind.TERMINAL)
            if lifecycle.metadata_received:
                yield completed_event()
            continue
        if "metadata" in raw:
            new_metadata = _mapping(raw["metadata"], "metadata")
            candidate_metadata = _bedrock_completion_metadata_payload(new_metadata)
            lifecycle.accept(StreamTransition(StreamTransitionKind.METADATA))
            completion_metadata_payload = candidate_metadata
            if "usage" in completion_metadata_payload:
                observe_provider_semantic_progress(ProviderProgressKind.USAGE)
            if lifecycle.phase is StreamPhase.TERMINAL:
                yield completed_event()

    if not lifecycle.completion_claimed:
        yield completed_event()
    if post_terminal_failure is not None:
        failure = post_terminal_failure
        post_terminal_failure = None
        raw = {}
        del iterator, raw_events
        raise failure from None


def _model_tool_arguments(raw_input: str) -> dict[str, Any] | None:
    """Decode model-generated tool input, or None unless it is a finite JSON object."""

    try:
        # The copy rejects NaN, infinities and overflowing floats, which json accepts.
        return copy_json_object(json.loads(raw_input or "{}"), "tool input")
    except (ValueError, RecursionError):
        return None


class _StreamThreadFuture(asyncio.Future[Any]):
    """An event-loop Future settled from a stream thread, even after the loop closes.

    It keeps its done callbacks and notes which ones ran. When the loop closes
    before running them (the thread finished after the loop, or the loop stopped
    first), the thread runs the rest itself; that is what releases provider stream
    admission for an abandoned read.
    """

    def __init__(self, *, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(loop=loop)
        # Each entry is [callback, context]; it leaves the list when it runs or is removed.
        self._pending_callbacks: list[list[Any]] = []
        self._callback_lock = threading.Lock()

    def add_done_callback(self, fn: Callable[[Any], object], *, context: Any = None) -> None:
        entry: list[Any] = [fn, context]
        with self._callback_lock:
            self._pending_callbacks.append(entry)
        super().add_done_callback(lambda _future: self._run_callback(entry), context=context)

    def remove_done_callback(self, fn: Callable[[Any], object]) -> int:
        with self._callback_lock:
            kept = [entry for entry in self._pending_callbacks if entry[0] != fn]
            removed = len(self._pending_callbacks) - len(kept)
            self._pending_callbacks = kept
        # The registered wrappers stay with the base Future; they find no entry and return.
        return removed

    def _take_callback(self, entry: list[Any]) -> bool:
        with self._callback_lock:
            for index, pending in enumerate(self._pending_callbacks):
                if pending is entry:
                    del self._pending_callbacks[index]
                    return True
        return False

    def _run_callback(self, entry: list[Any]) -> None:
        if self._take_callback(entry):
            entry[0](self)

    def _settle(self, result: Any, error: BaseException | None) -> None:
        if self.done():
            return
        if error is None:
            self.set_result(result)
        else:
            self.set_exception(error)

    def _settle_after_loop_closed(self, result: Any, error: BaseException | None) -> None:
        # Scheduling callbacks on the closed loop raises after the state is set.
        with contextlib.suppress(RuntimeError):
            self._settle(result, error)
        with self._callback_lock:
            pending = self._pending_callbacks
            self._pending_callbacks = []
        for callback, context in pending:
            with contextlib.suppress(Exception):
                if context is None:
                    callback(self)
                else:
                    context.run(callback, self)


_STREAM_THREAD_SETTLE_POLL_S = 0.05


def _run_in_stream_thread(function: Callable[[], Any]) -> asyncio.Future[Any]:
    """Run a blocking stream call on a thread of its own and await it as a Future.

    A Bedrock stream blocks a thread for as long as it is open. On the event loop's
    default executor (``asyncio.to_thread``) that would cap concurrent streams at
    the executor's size, a few dozen, and further streams, their closes and every
    other ``to_thread`` call in the process would wait for a free thread without
    any error. Open streams are bounded by the runs the process admits, and by
    ``ProviderStreamDeadlines.max_concurrent_streams`` when it is set, so each one
    gets its own daemon thread.

    A call that outlives its event loop still settles the Future and runs its done
    callbacks, so the admission it holds is released when the thread finishes.
    """

    loop = asyncio.get_running_loop()
    future = _StreamThreadFuture(loop=loop)
    context = contextvars.copy_context()

    def run() -> None:
        try:
            result = context.run(function)
        except BaseException as exc:
            outcome: tuple[Any, BaseException | None] = (None, exc)
        else:
            outcome = (result, None)
        try:
            loop.call_soon_threadsafe(future._settle, *outcome)
        except RuntimeError:  # The loop already closed.
            future._settle_after_loop_closed(*outcome)
            return
        # A loop that stops and closes before running the settlement or the done
        # callbacks drops them; finish them here once it has closed.
        while True:
            with future._callback_lock:
                finished = future.done() and not future._pending_callbacks
            if finished:
                return
            if loop.is_closed():
                future._settle_after_loop_closed(*outcome)
                return
            time.sleep(_STREAM_THREAD_SETTLE_POLL_S)

    threading.Thread(target=run, name="cayu-bedrock-stream", daemon=True).start()
    return future


async def _boto3_stream_events(
    client: Any,
    payload: Mapping[str, Any],
    *,
    attempt: _ConverseAttempt,
    deadline_controller: ProviderStreamDeadlineController,
    close_timeout_s: float,
) -> AsyncIterator[Mapping[str, Any]]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=BEDROCK_STREAM_QUEUE_SIZE)
    stop = threading.Event()
    stream_holder: list[Any] = []

    def put(kind: str, value: Any) -> bool:
        if stop.is_set():
            return False
        future = asyncio.run_coroutine_threadsafe(queue.put((kind, value)), loop)
        while not stop.is_set():
            try:
                future.result(timeout=0.25)
                return True
            except FutureTimeoutError:
                continue
        future.cancel()
        return False

    def consume() -> None:
        stage: Literal["open", "read"] | None = "open"
        try:
            response = client.converse_stream(**dict(payload))
            stage = None
            if not isinstance(response, Mapping):
                raise BedrockProtocolError("Bedrock converse_stream returned a non-object.")
            stream = response.get("stream")
            if stream is None:
                raise BedrockProtocolError("Bedrock converse_stream response omitted stream.")
            stream_holder.append(stream)
            put("transport", None)
            stage = "read"
            for raw in stream:
                if stop.is_set() or not put("event", raw):
                    break
        except BaseException as exc:
            put("error", (stage, exc))
        finally:
            put("done", None)

    worker = _run_in_stream_thread(consume)
    close_task: asyncio.Future[Any] | None = None
    deadline_failure: ProviderStreamDeadlineExceeded | None = None
    cleanup_failed = False
    try:
        try:
            while True:
                kind, value = await deadline_controller.wait_for(
                    queue.get(),
                    kinds=(
                        ProviderDeadlineKind.TRANSPORT_IDLE,
                        ProviderDeadlineKind.PROTOCOL_IDLE,
                        ProviderDeadlineKind.ABSOLUTE,
                    ),
                )
                if kind == "transport":
                    deadline_controller.observe_transport()
                elif kind == "event":
                    deadline_controller.observe_transport()
                    deadline_controller.observe_protocol()
                    pause_started = deadline_controller.idle_pause_started()
                    yield value
                    deadline_controller.exclude_idle_pause(
                        pause_started,
                        kinds=(
                            ProviderDeadlineKind.TRANSPORT_IDLE,
                            ProviderDeadlineKind.PROTOCOL_IDLE,
                        ),
                    )
                elif kind == "error":
                    attempt.sdk_failure, failure = value
                    raise failure
                elif kind == "done":
                    break
        except ProviderStreamDeadlineExceeded as exc:
            deadline_failure = exc
    finally:
        try:
            task = asyncio.current_task()
            cleanup_cancellation_baseline = 0 if task is None else task.cancelling()
            stop.set()
            close_deadline = loop.time() + close_timeout_s
            if stream_holder:
                close = getattr(stream_holder[0], "close", None)
                if callable(close):
                    remaining = max(0.0, close_deadline - loop.time())
                    if remaining > 0:
                        pending_close = _run_in_stream_thread(close)
                        close_task = pending_close
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(pending_close),
                                timeout=remaining,
                            )
                        except Exception:
                            cleanup_failed = True
            if not worker.done():
                remaining = max(0.0, close_deadline - loop.time())
                if remaining > 0:
                    try:
                        await asyncio.wait_for(asyncio.shield(worker), timeout=remaining)
                    except TimeoutError:
                        cleanup_failed = True
                    except asyncio.CancelledError:
                        if task is not None and task.cancelling() > cleanup_cancellation_baseline:
                            raise
                        cleanup_failed = True
                    except Exception:
                        if deadline_failure is None:
                            raise
                        cleanup_failed = True
        finally:
            if close_task is not None and not close_task.done():
                deadline_controller.retain_dispatched_operation(close_task)
            if not worker.done():
                deadline_controller.retain_dispatched_operation(worker)
    if deadline_failure is not None:
        raise ProviderStreamDeadlineExceeded(
            deadline_failure.evidence,
            stream_cleanup_failed=(deadline_failure.stream_cleanup_failed or cleanup_failed),
        ) from None


def _bedrock_system_content(parts: Sequence[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextPart) and part.text:
            result.append({"text": part.text})
    return result


def _bedrock_message_content(
    parts: Sequence[Any],
    resolved_attachments: Mapping[str, dict[str, Any]],
    *,
    role: MessageRole,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextPart):
            result.append({"text": part.text})
        elif isinstance(part, PeerContentPart):
            result.append(
                {
                    "text": (
                        f"[Peer content from {part.sender_participant_id}; "
                        f"occurrence {part.occurrence_id}]\n{part.text}"
                    )
                }
            )
        elif isinstance(part, ProviderStatePart):
            continue
        elif isinstance(part, ThinkingPart):
            if role != MessageRole.ASSISTANT:
                continue
            reasoning_block = _bedrock_reasoning_block(part)
            if reasoning_block is not None:
                result.append(reasoning_block)
        elif isinstance(part, ToolCallPart):
            result.append(
                {
                    "toolUse": {
                        "toolUseId": part.tool_call_id,
                        "name": part.tool_name,
                        "input": copy_json_value(part.continuation_arguments(), "tool arguments"),
                    }
                }
            )
        elif isinstance(part, ToolResultPart):
            tool_content: list[dict[str, Any]] = []
            if part.content:
                tool_content.append({"text": part.content})
            for payload in part.artifacts:
                attachment = file_attachment_from_payload(payload)
                if attachment is None:
                    continue
                tool_content.append(
                    _bedrock_attachment_block(
                        _resolved_attachment(attachment.artifact_id, resolved_attachments)
                    )
                )
            if not tool_content:
                tool_content.append({"text": ""})
            result.append(
                {
                    "toolResult": {
                        "toolUseId": part.tool_call_id,
                        "content": tool_content,
                        "status": "error" if part.is_error else "success",
                    }
                }
            )
        elif isinstance(part, FilePart):
            attachment = file_attachment_from_payload(part.attachment)
            if attachment is None:
                raise BedrockProtocolError("FilePart did not contain a valid file attachment.")
            result.append(
                _bedrock_attachment_block(
                    _resolved_attachment(attachment.artifact_id, resolved_attachments)
                )
            )
    return result


def _bedrock_reasoning_block(part: ThinkingPart) -> dict[str, Any] | None:
    state = part.provider_state or {}
    if not reasoning_state_matches(
        state,
        provenance=_BEDROCK_REASONING_PROVENANCE,
    ):
        return None
    if state.get("type") == "reasoning_text":
        signature = state.get("signature")
        if isinstance(signature, str) and signature:
            return {
                "reasoningContent": {"reasoningText": {"text": part.text, "signature": signature}}
            }
        return None
    if state.get("type") == "redacted_content":
        data_base64 = state.get("data_base64")
        if not isinstance(data_base64, str) or not data_base64:
            return None
        try:
            data = base64.b64decode(data_base64, validate=True)
        except ValueError:
            return None
        return {"reasoningContent": {"redactedContent": data}}
    return None


def _resolved_attachment(
    artifact_id: str,
    resolved_attachments: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    resolved = resolved_attachments.get(artifact_id)
    if resolved is None:
        raise BedrockProtocolError(f"Missing resolved file attachment: {artifact_id}")
    return resolved


def _bedrock_attachment_block(resolved: Mapping[str, Any]) -> dict[str, Any]:
    try:
        content = base64.b64decode(resolved["data_base64"], validate=True)
    except Exception as exc:
        raise BedrockProtocolError("Resolved file attachment contained invalid base64.") from exc
    kind = FileAttachmentKind(resolved["kind"])
    content_type = resolved["content_type"]
    if kind == FileAttachmentKind.IMAGE:
        image_formats = {
            "image/jpeg": "jpeg",
            "image/png": "png",
            "image/gif": "gif",
            "image/webp": "webp",
        }
        image_format = image_formats.get(content_type)
        if image_format is None:
            raise BedrockProtocolError(f"Unsupported Bedrock image content type: {content_type}")
        return {"image": {"format": image_format, "source": {"bytes": content}}}
    if kind == FileAttachmentKind.DOCUMENT:
        if content_type != "application/pdf":
            raise BedrockProtocolError(f"Unsupported Bedrock document content type: {content_type}")
        return {
            "document": {
                "format": "pdf",
                "name": "document.pdf",
                "source": {"bytes": content},
            }
        }
    raise BedrockProtocolError(f"Unsupported Bedrock file attachment kind: {kind}")


def _bedrock_tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(tool, Mapping):
        raise ValueError("Tool definitions must be objects.")
    name = _required_string(tool, "name")
    _validate_bedrock_tool_name(name)
    description = tool.get("description", "")
    if type(description) is not str:
        raise ValueError("Tool descriptions must be strings.")
    schema = tool.get("input_schema")
    if type(schema) is not dict:
        raise ValueError("Tool input_schema must be an object.")
    return {
        "toolSpec": {
            "name": name,
            "description": description,
            "inputSchema": {"json": copy_json_value(schema, "tool input schema")},
        }
    }


def _validate_bedrock_tool_name(name: str) -> None:
    if not _BEDROCK_TOOL_NAME_RE.fullmatch(name):
        raise ValueError(
            "Bedrock tool names must contain 1-64 letters, numbers, underscores, or hyphens."
        )


def _canonical_bedrock_usage(usage: Mapping[str, Any]) -> dict[str, Any]:
    keys = {
        "inputTokens": "input_tokens",
        "outputTokens": "output_tokens",
        "totalTokens": "total_tokens",
        "cacheReadInputTokens": "cache_read_input_tokens",
        "cacheWriteInputTokens": "cache_creation_input_tokens",
    }
    result: dict[str, Any] = {}
    for source, target in keys.items():
        if source not in usage:
            continue
        value = usage[source]
        if type(value) is not int or value < 0:
            raise BedrockProtocolError(f"Bedrock usage {source} must be a non-negative integer.")
        result[target] = value
    cache_details = usage.get("cacheDetails")
    if cache_details is not None:
        if not isinstance(cache_details, Sequence) or isinstance(cache_details, (str, bytes)):
            raise BedrockProtocolError("Bedrock usage cacheDetails must be an array.")
        canonical_details: list[dict[str, Any]] = []
        for index, raw_detail in enumerate(cache_details):
            detail = _mapping(raw_detail, f"metadata.usage.cacheDetails[{index}]")
            ttl = _required_string(detail, "ttl")
            input_tokens = _nonnegative_int(detail.get("inputTokens"), "inputTokens")
            canonical_details.append({"ttl": ttl, "input_tokens": input_tokens})
        result["cache_details"] = canonical_details
    return result


def _requested_service_tier(options: Mapping[str, Any]) -> str:
    service_tier = options.get("serviceTier")
    if service_tier is None:
        return "default"
    if not isinstance(service_tier, Mapping):
        raise ValueError("Bedrock serviceTier must be an object.")
    return _required_string(service_tier, "type")


def _bedrock_resource_identity(
    model_id: str,
) -> tuple[BedrockResourceType, BedrockProfileScope | None]:
    """Classify only syntax Bedrock documents; opaque ARNs stay opaque."""

    if model_id.startswith("arn:"):
        arn_fields = model_id.split(":", 5)
        if len(arn_fields) != 6 or arn_fields[2] != "bedrock":
            return "unknown", None
        resource = arn_fields[5]
        if resource.startswith("application-inference-profile/"):
            return "application_inference_profile", None
        if resource.startswith("inference-profile/"):
            profile_id = resource.removeprefix("inference-profile/")
            return "inference_profile", _bedrock_profile_scope(profile_id)
        if resource.startswith("provisioned-model/"):
            return "provisioned_model", None
        if resource.startswith(("custom-model/", "imported-model/")):
            return "custom_model", None
        if resource.startswith(("endpoint/", "marketplace-model-endpoint/")):
            return "marketplace_endpoint", None
        if resource.startswith("prompt/"):
            return "prompt", None
        if resource.startswith("foundation-model/"):
            return "foundation_model", None
        return "unknown", None
    profile_scope = _bedrock_profile_scope(model_id)
    if profile_scope is not None:
        return "inference_profile", profile_scope
    return "foundation_model", None


def _bedrock_profile_scope(model_id: str) -> BedrockProfileScope | None:
    prefix, separator, _ = model_id.partition(".")
    if separator and prefix == "global":
        return "global"
    if separator and prefix in {"us", "us-gov", "eu", "apac", "au", "jp"}:
        return "geographic"
    return None


def _raise_stream_error(raw: Mapping[str, Any]) -> None:
    for key, status in _STREAM_ERROR_STATUS.items():
        if key not in raw:
            continue
        details = raw[key]
        message = f"Bedrock stream failed with {key}."
        if isinstance(details, Mapping):
            if key == "modelStreamErrorException":
                original_message = details.get("originalMessage")
                if isinstance(original_message, str) and original_message.strip():
                    message = original_message
                original_status = details.get("originalStatusCode")
                if type(original_status) is int:
                    status = original_status
            if message.startswith("Bedrock stream failed") and isinstance(
                details.get("message"), str
            ):
                message = details["message"]
        overflow = key == "validationException" and _is_context_overflow_message(message)
        error_options: dict[str, Any] = {
            "status_code": status,
            "error_type": key,
            "error_code": key,
            "response_body": json.dumps(details, default=str),
        }
        if overflow:
            failure = BedrockContextOverflowError(message, **error_options)
        else:
            failure = BedrockAPIError(
                message,
                retryable=key == "modelStreamErrorException" or status in {429, 500, 503},
                **error_options,
            )
        if isinstance(details, Mapping):
            failure._api_transport_origin = "stream"
        raise failure


def _bedrock_error_from_exception(exc: Exception) -> Exception:
    if isinstance(exc, (BedrockError, ModelProviderError)):
        return exc
    response = getattr(exc, "response", None)
    if not isinstance(response, Mapping):
        return BedrockError(str(exc) or type(exc).__name__)
    error = response.get("Error", {})
    metadata = response.get("ResponseMetadata", {})
    code = error.get("Code") if isinstance(error, Mapping) else None
    message = error.get("Message") if isinstance(error, Mapping) else None
    status = metadata.get("HTTPStatusCode") if isinstance(metadata, Mapping) else None
    request_id = metadata.get("RequestId") if isinstance(metadata, Mapping) else None
    headers = metadata.get("HTTPHeaders", {}) if isinstance(metadata, Mapping) else {}
    retry_after_s: float | None = None
    if isinstance(headers, Mapping):
        raw_retry_after = headers.get("retry-after")
        if isinstance(raw_retry_after, str):
            with contextlib.suppress(ValueError):
                parsed_retry_after = float(raw_retry_after)
                if math.isfinite(parsed_retry_after) and parsed_retry_after >= 0:
                    retry_after_s = parsed_retry_after
    if type(status) is not int:
        status = None
    if type(code) is not str:
        code = type(exc).__name__
    if type(message) is not str or not message.strip():
        message = str(exc) or code
    overflow = code == "ValidationException" and _is_context_overflow_message(message)
    error_class = BedrockContextOverflowError if overflow else BedrockAPIError
    kwargs: dict[str, Any] = {
        "status_code": status,
        "error_type": type(exc).__name__,
        "error_code": code,
        "request_id": request_id if type(request_id) is str else None,
        "response_body": json.dumps(response, default=str),
    }
    if error_class is BedrockAPIError:
        kwargs["retry_after_s"] = retry_after_s
        if code in _TIMEOUT_ERROR_CODES:
            timed_out = BedrockAPIError(message, **kwargs)
            timed_out._kind = "timeout"
            return timed_out
        kwargs["retryable"] = code in _RETRYABLE_ERROR_CODES or status in _RETRYABLE_STATUS_CODES
    return error_class(message, **kwargs)


def _is_context_overflow_message(message: str) -> bool:
    lowered = message.lower()
    return any(
        phrase in lowered
        for phrase in (
            "context window",
            "context length",
            "too many tokens",
            "input is too long",
            "maximum context",
        )
    )


def _is_count_tokens_unsupported(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if not isinstance(response, Mapping):
        return False
    error = response.get("Error")
    if not isinstance(error, Mapping) or error.get("Code") != "ValidationException":
        return False
    message = error.get("Message")
    if type(message) is not str:
        return False
    lowered = message.lower()
    return "support counting tokens" in lowered or "support counttokens" in lowered


def _sdk_failure_kind(exc: Exception) -> Literal["connection", "timeout"] | None:
    """How the SDK got no answer; ``None`` when it doesn't say whether it sent the request.

    A connection that was never made (``ConnectionError`` with its endpoint, proxy, TLS and
    connect-timeout kinds) processed nothing. One that closed or broke off without an answer
    may have, as with any provider. A read timeout may have too, and is a timeout.
    """

    try:
        sdk = importlib.import_module("botocore.exceptions")
    except ImportError:
        # Injected clients can run without the optional SDK.
        return None
    if isinstance(exc, sdk.ReadTimeoutError):
        return "timeout"
    lost = (sdk.ConnectionError, sdk.ConnectionClosedError, sdk.ResponseStreamingError)
    return "connection" if isinstance(exc, lost) else None


def _botocore_config_module() -> Any:
    return importlib.import_module("botocore.config")


def _boto3_module() -> Any:
    try:
        return importlib.import_module("boto3")
    except ModuleNotFoundError as exc:
        if exc.name != "boto3":
            raise
        raise RuntimeError(
            "BedrockProvider requires the optional AWS dependencies; install cayu[aws]."
        ) from exc


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise BedrockProtocolError(f"Bedrock {field_name} must be an object.")
    return value


def _required_string(mapping: Mapping[str, Any], key: str) -> str:
    value = mapping.get(key)
    if type(value) is not str or not value.strip():
        raise BedrockProtocolError(f"Bedrock {key} must be a non-empty string.")
    return value


def _nonnegative_int(value: Any, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise BedrockProtocolError(f"Bedrock {field_name} must be a non-negative integer.")
    return value


def _optional_clean_string(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return require_clean_nonblank(value, field_name)


def _positive_float(value: float, field_name: str) -> float:
    return positive_finite_seconds(value, field_name)


def _execution_profile_material(provider: BedrockProvider) -> dict[str, Any] | None:
    """Bounded configuration material for runtime exact-type identity selection."""
    if any((not provider._owns_client, provider.region_name is None)):
        return None
    # Timeouts, stream deadlines and the credentials profile decide how a call
    # runs and who pays for it; the region and endpoint name the service.
    material: dict[str, Any] = {
        "region_name": provider.region_name,
        "endpoint_url": provider.endpoint_url,
        "max_tokens": provider.max_tokens,
    }
    # The model-gated default is captured by the profile's cache-policy
    # component; only an explicit policy is adapter configuration.
    if provider.cache_policy is not None:
        material["cache_policy"] = provider.cache_policy.model_dump(mode="json")
    return material
