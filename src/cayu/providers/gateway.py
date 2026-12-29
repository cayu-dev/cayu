"""Cayu Gateway as a normal model provider, on Chat Completions or the Responses API.

Gateway owns financial admission and settlement. Runtime consumes response
observations and retains its ordinary local execution limits and recovery rules.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar
from urllib.parse import urlencode, urlsplit

import httpx

from cayu._validation import copy_json_value, require_clean_nonblank
from cayu.budgets.billing import BillingIdentity, PricingContext
from cayu.budgets.pricing import ModelCatalog, PriceBook, default_price_book
from cayu.budgets.request_charges import (
    PendingRequestCharge,
    RequestCharge,
    gateway_request_charge,
    with_request_charge,
)
from cayu.providers._credential_boundary import (
    aclosing_provider_stream,
    detach_provider_call_traceback,
    detach_provider_stream_traceback,
)
from cayu.providers._http import (
    _PUBLIC_PROVIDER_REQUEST_ID,
    MAX_PROVIDER_ERROR_BODY_BYTES,
    _is_retryable_transport_error,
    _trusted_sse_retry_after_s,
    optional_error_string,
    provider_request_timeout,
    response_json_object,
    retain_provider_error_metadata,
    retry_after_seconds,
    sanitize_provider_cancellation,
    validate_url,
)
from cayu.providers._limit_refusals import server_retry_verdict, should_retry_header
from cayu.providers._policy_refusals import apply_refusal, policy_refusal
from cayu.providers._system_messages import leading_system_text
from cayu.providers.base import (
    ModelContextOverflowError,
    ModelContextPressureProfile,
    ModelProviderError,
    ModelRequest,
    ModelRequestControls,
    ModelStreamEvent,
    ModelStreamEventType,
)
from cayu.providers.chat_completions import (
    DEFAULT_CHAT_COMPLETIONS_TIMEOUT_SECONDS,
    ChatCompletionsAPIError,
    ChatCompletionsProvider,
    ChatCompletionsTransport,
    HttpxChatCompletionsTransport,
    _chat_delta_is_inert,
    _optional_string,
    _stream_error_chunk_exception,
)
from cayu.providers.deadlines import ProviderStreamDeadlines
from cayu.providers.retry_policy import RetryPolicy

if TYPE_CHECKING:
    from cayu.context.thinking import ThinkingConfig
    from cayu.messages import Message
    from cayu.providers._gateway_responses import GatewayResponsesAdapter

logger = logging.getLogger(__name__)

_MAX_LOOKUP_BYTES = 1_048_576
# The Gateway's request-body extension (``cayu``): cost restrictions and the model slot.
_EXTENSION = "cayu"
_EXTENSION_SCHEMA_VERSION = 1
# The logical target Gateway continuation state is bound to, in place of its URL.
_GATEWAY_STATE_TARGET = "cayu-gateway"
_IDEMPOTENCY_KEY_DOMAIN = b"cayu.gateway-idempotency-key.v1\x00"
_IDEMPOTENCY_KEY_PREFIX = "cayu-"
# Gateway error codes that prove the request was not admitted or ran nothing, so a
# retry is safe even without an Idempotency-Key. ``upstream_overloaded`` is excluded:
# the supplier may have declined on its stream before output (left unpriced), so it is
# retried only on keyed requests when the Gateway's verdict says to.
_RETRYABLE_GATEWAY_CODES = frozenset({"rate_limited", "gateway_unavailable", "capacity_exhausted"})
# The codes the Gateway documents as nothing having run or been sent, among those it calls
# retryable. ``upstream_overloaded`` is not one: the supplier may have declined on its stream,
# which is left unpriced. ``rate_limited`` is documented only as a request rate limit.
_NOTHING_RAN_GATEWAY_CODES = frozenset(
    {"admission_stale", "capacity_exhausted", "gateway_unavailable"}
)
# The key will never read a cost for the request, or the ID can't be one of the Gateway's.
# The public address has no such route: it answers a 404 with another code.
_NO_SUCH_REQUEST = frozenset({(404, "request_not_found"), (400, "unsupported_request")})
# The catalog lookup (prices and served limits) has no run, so it retries under the policy
# a model step gets when its run sets none: the same attempts, backoff and time budget
# (`max_retry_elapsed_s`).
_LOOKUP_RETRY_POLICY = RetryPolicy()
# The ``service_tier`` values that ask the Gateway for a tier it prices apart, with the
# tier each asks for: "fast" is its other name for priority. "auto" and "default" ask
# for the default tier, and the Gateway refuses any other value.
_PRICED_SERVICE_TIERS = {"flex": "flex", "priority": "priority", "fast": "priority"}
# Runs again, as a new request, one whose outcome the Gateway doesn't know. It takes the lost
# request's id, with the same Idempotency-Key and body.
_REDISPATCH_HEADER = "Cayu-Redispatch-Of"
_Read = TypeVar("_Read")
_RESPONSE_UNAVAILABLE_MESSAGE = (
    "Gateway already ran this request under the same Idempotency-Key and cannot return "
    "its response (response_unavailable). It is not sent again; read its outcome with "
    "get_generation(request_id) where a request id is available."
)
_LOST_ANSWER_MESSAGE = (
    "Gateway lost this request's answer (outcome_unknown). The model may have run it, and "
    "only a redispatch can run it again."
)


def _gateway_idempotency_key(step_key: str, payload: Mapping[str, Any]) -> str:
    """Return the Idempotency-Key for one model step's exact request body.

    Every attempt of one step that sends the same body carries the same key, so the
    Gateway treats a retry as a replay of the first request rather than a new
    charge. A changed body (a shrunk context, another model) gets another key.
    """
    body = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    digest = sha256(
        _IDEMPOTENCY_KEY_DOMAIN + step_key.encode("utf-8") + b"\x00" + sha256(body).digest()
    ).hexdigest()
    return _IDEMPOTENCY_KEY_PREFIX + digest


def _choices(event: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    choices = event.get("choices")
    if not isinstance(choices, list):
        return []
    return [choice for choice in choices if isinstance(choice, Mapping)]


def _gateway_code(error: Any) -> str | None:
    """The Gateway's own code in a raw error object, which the failure reports.

    ``code`` holds one of the Gateway's fixed codes, the same for every supplier; it names a
    supplier's code in a field of its own. A ``code`` of another type says nothing.
    """
    code = error.get("code") if isinstance(error, Mapping) else None
    return code if type(code) is str and code.strip() else None


def _apply_gateway_verdict(failure: ModelProviderError, error: Any, should_retry: str) -> None:
    """Set a failure's ``retryable`` to the Gateway's own verdict.

    A Gateway error is ``{"error": {"code", ..., "retryable"}}``. For one with the
    Gateway's own code the verdict replaces what the generic tables guessed, and None
    leaves that code to decide. An error that names only a supplier's code is final. One
    with neither keeps its ordinary verdict unless ``x-should-retry`` gives one.
    ``error_code`` is the Gateway's own code, never one that the generic parser took from
    another field.
    """
    failure.error_code = optional_error_string(_gateway_code(error))
    if _gateway_code(error) is not None:
        failure.retryable = server_retry_verdict(should_retry, error.get("retryable"))
    elif isinstance(error, Mapping) and error.get(_SUPPLIER_CODE_FIELD) is not None:
        failure.retryable = False
    elif (verdict := server_retry_verdict(should_retry, None)) is not None:
        failure.retryable = verdict


# Gateway codes for a request its model supplier refused before running it, so nothing
# ran: the supplier's code, when it is a policy refusal's, says why.
_SUPPLIER_REFUSAL_CODES = frozenset({"upstream_unavailable", "unsupported_request"})
# Where the error object names the supplier's own code beside the Gateway's.
_SUPPLIER_CODE_FIELD = "upstream_code"
# The Gateway's message is its code's fixed text, then the supplier's reason as
# ``Upstream error: <code>`` or ``Upstream error: <code>: <words>``.
_SUPPLIER_REASON = " Upstream error: "
_MAX_REFUSAL_MESSAGE_CHARS = 512


def _gateway_policy_refusal(error: Any) -> dict[str, str]:
    """The supplier's policy refusal a Gateway refusal names, else none.

    Only a refusal that ran nothing counts. The supplier's code is read from its own
    field, or from the message's ``Upstream error: <code>`` reason; it must be one of the
    fixed policy-refusal codes, and the supplier's words after it are never read.
    """
    if (
        not isinstance(error, Mapping)
        or type(error.get("code")) is not str
        or error["code"] not in _SUPPLIER_REFUSAL_CODES
    ):
        return {}
    if type(named := error.get(_SUPPLIER_CODE_FIELD)) is str:
        return policy_refusal(named)
    message = error.get("message")
    if (
        error.get("code") != "upstream_unavailable"
        or type(message) is not str
        or len(message) > _MAX_REFUSAL_MESSAGE_CHARS
    ):
        return {}
    _, marker, reason = message.partition(_SUPPLIER_REASON)
    return policy_refusal(reason.split(":", 1)[0]) if marker else {}


def _apply_gateway_refusal(failure: ModelProviderError, error: Any) -> None:
    """Classify a Gateway error's policy refusal from the Gateway's own code only.

    A supplier code on any other Gateway error (an unknown outcome among them) is not a
    refusal: the request may have run.
    """
    failure.provider_refusal = {}
    apply_refusal(failure, _gateway_policy_refusal(error))


def _apply_gateway_answer(failure: ModelProviderError, response: httpx.Response) -> None:
    """Apply the Gateway's verdict and refusal rule to a failure built from its HTTP answer."""
    decoded = response_json_object(response)
    error = decoded.get("error") if decoded is not None else None
    _apply_gateway_verdict(failure, error, should_retry_header(response))
    _apply_gateway_refusal(failure, error)
    # The Gateway's own id, over the one a proxy may add to the response.
    failure.request_id = (
        optional_error_string(error.get("request_id") if isinstance(error, Mapping) else None)
        or optional_error_string(response.headers.get("x-cayu-request-id"))
        or failure.request_id
    )
    # Only the Gateway's own code says whether the request may have run.
    failure._request_refused = _gateway_code(error) in _NOTHING_RAN_GATEWAY_CODES


class GatewayTransport(ChatCompletionsTransport, Protocol):
    async def read_json(
        self, *, url: str, headers: Mapping[str, str], timeout_s: float
    ) -> Mapping[str, Any]:
        """Perform one bounded authenticated GET without redirects or retries."""
        ...


class HttpxGatewayTransport(HttpxChatCompletionsTransport):
    """The Gateway over HTTP. It classifies a failed HTTP answer, which only it sees;
    ``GatewayStream`` classifies the events of a stream, whatever transport read them."""

    def _api_error_from_response(
        self, response: httpx.Response, message: str, retry_after_s: float | None
    ) -> ChatCompletionsAPIError:
        failure = super()._api_error_from_response(response, message, retry_after_s)
        _apply_gateway_answer(failure, response)
        return failure

    def stream_response_events(self, **request: Any) -> AsyncIterator[Mapping[str, Any]]:
        """POST one streaming Responses request, as ``OpenAITransport`` describes it."""
        from cayu.providers._gateway_responses import GatewayResponsesTransport

        return GatewayResponsesTransport(
            self._client, allow_http=self.allow_http
        ).stream_response_events(**request)

    async def read_json(
        self, *, url: str, headers: Mapping[str, str], timeout_s: float
    ) -> Mapping[str, Any]:
        url = validate_url(url, "url", provider_label="Gateway", allow_http=self.allow_http)
        failure = None
        try:
            async with asyncio.timeout(timeout_s):
                async with self._client.get().stream(
                    "GET",
                    url,
                    headers={**headers, "Accept-Encoding": "identity"},
                    timeout=provider_request_timeout(timeout_s, read=timeout_s),
                    follow_redirects=False,
                ) as response:
                    if response.status_code != 200:
                        failure = ModelProviderError(
                            "Gateway lookup failed.",
                            provider="cayu_gateway",
                            status_code=response.status_code,
                            retry_after_s=retry_after_seconds(response),
                        )
                        await _classify_lookup_failure(failure, response)
                        raise failure
                    if response.headers.get("content-encoding", "identity") != "identity":
                        raise ValueError("Encoded lookup responses are unsupported.")
                    body = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(body) + len(chunk) > _MAX_LOOKUP_BYTES:
                            raise ValueError("Gateway lookup response exceeds its bound.")
                        body.extend(chunk)
        except TimeoutError:
            # The status already arrived: an error body that stalls past the deadline
            # leaves it to decide, rather than turning it into a retryable timeout.
            if failure is None:
                raise
            raise failure from None
        result = json.loads(body)
        if not isinstance(result, dict):
            raise ValueError("Gateway lookup response must be an object.")
        return result


class GatewayStream:
    """One model stream's raw events, read by the Gateway's rules whatever transport sent them.

    It stands in for the provider's transport for one stream, so a custom transport that
    only yields decoded events gets the same rules as ``HttpxGatewayTransport``.

    ``started`` says whether the answer began, which is decided here because the parser
    yields nothing for many events (a tool call's arguments, encrypted reasoning). Any
    event counts, whatever its type, and a comment or keep-alive line isn't one: a
    transport never yields it, and the Gateway sends them before anything has answered.
    An error event isn't an answer. One with a Gateway code that follows only events that
    open a response, which carry no output, still says what happened to the request, as
    the Gateway means it to.

    ``code`` is the code of the error that ended the stream, which decides whether the
    request may be sent again.

    ``lost`` is the provider's record of requests to redispatch: the lost request's id by
    Idempotency-Key, so by step and exact body. While a key has one, every attempt names it.
    The Gateway runs a request again at most once by its id and answers a repeat with that
    run, so a step's attempts together redispatch once, however many of them there are.
    """

    def __init__(self, transport: Any, lost: dict[str, str]) -> None:
        self._transport = transport
        self._lost = lost
        self._key: str | None = None
        self._redispatch_of: str | None = None
        self._request_id: str | None = None
        self.started = False
        self.code: str | None = None

    def stream_chat_completions(self, **request: Any) -> AsyncIterator[Mapping[str, Any]]:
        return self._read(self._transport.stream_chat_completions(**self._addressed(request)))

    def _addressed(self, request: dict[str, Any]) -> dict[str, Any]:
        """The transport's arguments, naming the lost request when this is its redispatch."""
        self._key = request["headers"].get("Idempotency-Key")
        self._redispatch_of = None if self._key is None else self._lost.get(self._key)
        if self._redispatch_of is None:
            return request
        return request | {
            "headers": {**request["headers"], _REDISPATCH_HEADER: self._redispatch_of}
        }

    def redispatch_next(self) -> bool:
        """Whether the step's next attempt redispatches this request, whose outcome is unknown.

        Not without the key and id the Gateway asks for, and not when this was a redispatch.
        """
        if (
            self.code != "outcome_unknown"
            or self._key is None
            or self._redispatch_of is not None
            or self._request_id is None
            or _PUBLIC_PROVIDER_REQUEST_ID.fullmatch(self._request_id) is None
        ):
            return False
        self._lost[self._key] = self._request_id
        return True

    def forget_lost(self) -> None:
        if self._key is not None:
            self._lost.pop(self._key, None)

    async def _read(
        self, events: AsyncIterator[Mapping[str, Any]]
    ) -> AsyncIterator[Mapping[str, Any]]:
        classified = self._classified(events)
        try:
            async with aclosing_provider_stream(classified):
                async for event in classified:
                    yield event
        except ModelProviderError as failure:
            self.code = failure.error_code
            self._request_id = failure.request_id
            raise

    async def _classified(
        self, events: AsyncIterator[Mapping[str, Any]]
    ) -> AsyncIterator[Mapping[str, Any]]:
        finished = output = False
        async with aclosing_provider_stream(events):
            async for event in events:
                if finished or not isinstance(event, Mapping) or not self._fails(event):
                    # Everything but an error event before the finish goes to the parser,
                    # whose stream checks reject an error after the finish.
                    self.started = True
                    if isinstance(event, Mapping):
                        finished = finished or self._finishes(event)
                        output = output or not self._opens(event)
                    yield event
                    continue
                # Built as the parser builds it, with the Gateway's verdict and refusal rule
                # in place of the generic ones.
                failure, error = self._failure(event)
                if isinstance(failure, ModelProviderError):
                    if _gateway_code(error) is not None:
                        self.started = output
                    if not isinstance(failure, ModelContextOverflowError):
                        _apply_gateway_verdict(failure, error, "")
                        _apply_gateway_refusal(failure, error)
                # Keep the raw envelope out of traceback frame locals.
                error = None
                event = {}
                raise failure from None
        # Accepted and ended without an error: over, even if it held no event.
        self.started = True

    def _fails(self, event: Mapping[str, Any]) -> bool:
        return event.get("error") is not None

    def _finishes(self, event: Mapping[str, Any]) -> bool:
        return any(choice.get("finish_reason") is not None for choice in _choices(event))

    def _opens(self, event: Mapping[str, Any]) -> bool:
        """Whether an event only opens the response: here, a chunk with at most a role."""
        return event.get("usage") is None and all(
            _chat_delta_is_inert(choice.get("delta")) for choice in _choices(event)
        )

    def _failure(self, event: Mapping[str, Any]) -> tuple[Exception, Any]:
        """The failure an error event makes, and the error object it came from."""
        error = event["error"]
        failure = _stream_error_chunk_exception(
            error,
            request_id=_optional_string(event, "request_id"),
            retry_after_s=_trusted_sse_retry_after_s(event),
        )
        retain_provider_error_metadata(failure, event)
        return failure, error


class GatewayProvider(ChatCompletionsProvider):
    """Model inference plus read-only model discovery and generation lookup.

    ``api`` picks the Gateway API every model request uses: ``"chat_completions"``, the
    default, or ``"responses"`` for OpenAI's Responses API. The Gateway refuses a model it
    doesn't serve on that API before running anything. With ``"responses"`` the options
    are read from ``options["openai"]``, as on ``OpenAIProvider``, and a request's model
    slot isn't sent. A stored session keeps the API it started with.

    ``base_url`` is explicit and includes ``/v1``. Model and usage fields are
    normal provider observations; a reported cost is not a local price estimate.
    A request that carries a ``step_key`` is sent with an ``Idempotency-Key``
    derived from the step and the exact body, so a retry replays it instead of making a
    new financial request. Until the response starts, a keyed request's
    failure follows the Gateway's own verdict (``x-should-retry`` or the error's
    ``retryable``), else its code; an unkeyed one is retryable only for a code that
    says nothing was admitted, unless the Gateway says not to retry. No failure is
    retryable once the response has started: its first stream event starts it, whatever
    the event's type (``GatewayStream``).

    The exception is ``outcome_unknown`` before any output was passed on: it is retryable
    once, and the step's next attempt redispatches the lost request instead of replaying it.
    The resend is an attempt of its own, not a second request inside this one, because the
    lost request may be billed too: each then has its own budget reservation and events.

    ``reports_request_charge=True`` declares that this Gateway says what each request
    cost, so a budget limit with ``BudgetReservation(settle="reported")`` takes it. A key
    with a spending limit of its own has the cost in each answer. Another key's answers say
    it is pending: the call counts at its whole reservation until ``read_request_charge``
    reads the cost, which only the Gateway's internal address answers.
    """

    supports_native_structured_output = True
    serves_model_limits = True

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_CHAT_COMPLETIONS_TIMEOUT_SECONDS,
        stream_deadlines: ProviderStreamDeadlines | None = None,
        transport: GatewayTransport | None = None,
        prompt_cache_key: bool = True,
        api: Literal["chat_completions", "responses"] = "chat_completions",
        reports_request_charge: bool = False,
    ) -> None:
        if api not in ("chat_completions", "responses"):
            raise ValueError("api must be 'chat_completions' or 'responses'.")
        if type(reports_request_charge) is not bool:
            raise TypeError("reports_request_charge must be a bool.")
        self.api = api
        self.gateway_transport = transport if transport is not None else HttpxGatewayTransport()
        super().__init__(
            name="cayu_gateway",
            base_url=base_url,
            api_key=api_key,
            api_key_env="CAYU_GATEWAY_API_KEY",
            timeout_s=timeout_s,
            stream_deadlines=stream_deadlines,
            transport=self.gateway_transport,
            # On by default: the Cayu Gateway accepts the field, and on a Claude route
            # the key adds the conversation to the cached prefix (``_prefix_cache_key``).
            # Off also asks the Gateway for no prompt cache at all.
            prompt_cache_key=prompt_cache_key,
        )
        # Set here, not through the parent, whose reader the Responses API never reaches.
        self.reports_request_charge = reports_request_charge
        parts = urlsplit(self.base_url)
        if (
            parts.query
            or parts.fragment
            or parts.username is not None
            or parts.password is not None
        ):
            raise ValueError(
                "Gateway base_url must not contain credentials, a query, or a fragment."
            )
        self._responses: GatewayResponsesAdapter | None = None
        if api == "responses":
            from cayu.providers._gateway_responses import GatewayResponsesAdapter

            self._responses = GatewayResponsesAdapter(
                name=self.name,
                base_url=self.base_url,
                api_key=self.api_key,
                timeout_s=self.timeout_s,
                stream_deadlines=self.stream_deadlines,
                transport=self.gateway_transport,
                send_prompt_cache_key=self.send_prompt_cache_key,
            )
        # The catalog lookup in flight for each Gateway URL and credential, shared by the
        # price book and the served model limits.
        self._catalog_lookups: dict[tuple[str, str, bool], asyncio.Future[Any]] = {}
        # The recorded-usage book being built for each Gateway URL and credential, shared
        # the same way, so concurrent reports read ``/v1/retired-models`` once.
        self._usage_lookups: dict[tuple[str, str, bool], asyncio.Future[Any]] = {}
        # The served model limits, kept once a lookup has read them (None if it found none).
        self._served_limits: ModelCatalog | None = None
        self._served_limits_read = False
        self._served_limits_failure_logged = False
        # Lost requests that a step's next attempt redispatches (``GatewayStream``). An entry
        # goes when an answer begins or a failure is final; a step abandoned between the two
        # leaves its entry, two short strings.
        self._lost_requests: dict[str, str] = {}

    def preflight_native_structured_output_schema(self, json_schema: dict[str, Any]) -> None:
        from cayu.providers.openai import preflight_openai_native_structured_output_schema

        # OpenAI's models refuse a pattern with a lookaround. The Gateway also serves other
        # vendors' models, and the model isn't known here.
        preflight_openai_native_structured_output_schema(json_schema, allow_pattern_lookaround=True)

    @property
    def streams_requests(self) -> bool | None:
        return None if self._responses is None else self._responses.streams_requests

    def _model_adapter(self) -> Any:
        """What builds and describes a model request on this provider's API."""
        return super() if self._responses is None else self._responses

    @property
    def context_pressure_profile(self) -> ModelContextPressureProfile:
        return self._model_adapter().context_pressure_profile

    def output_token_option_path(self) -> tuple[str, ...]:
        return self._model_adapter().output_token_option_path()

    def preflight_thinking(self, *, model: str, thinking: ThinkingConfig | None) -> None:
        self._model_adapter().preflight_thinking(model=model, thinking=thinking)

    def preflight_portable_messages(
        self, *, model: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> None:
        self._model_adapter().preflight_portable_messages(
            model=model, messages=messages, tools=tools
        )

    def request_footprint_options(self, request: ModelRequest) -> dict[str, Any]:
        return self._model_adapter().request_footprint_options(request)

    def request_fingerprint_options(self, request: ModelRequest) -> dict[str, Any]:
        return self._model_adapter().request_fingerprint_options(request)

    def request_controls(self, request: ModelRequest) -> ModelRequestControls:
        return self._model_adapter().request_controls(request)

    def _request_options(self, request: ModelRequest) -> dict[str, Any]:
        """The request's options with the slot and native structured output in the
        Gateway's own section, on a copy: the request stays the one the runtime built."""

        from cayu.providers.openai import _openai_structured_output_format

        output = _openai_structured_output_format(request.options)
        if output is None and request.model_slot is None:
            return request.options
        options = copy_json_value(request.options, "options")
        gateway = dict(options.get(self.name, {}))
        if output is not None:
            if "response_format" in gateway:
                raise ValueError("Native structured output conflicts with response_format.")
            gateway["response_format"] = {
                "type": "json_schema",
                "json_schema": {k: v for k, v in output.items() if k != "type"},
            }
        if request.model_slot is not None:
            # The Gateway records the slot for attribution; an unset slot is left out, since
            # the Gateway refuses explicit nulls in its extension.
            extension = gateway.get(_EXTENSION, {})
            if type(extension) is not dict:
                raise ValueError(f"The Gateway's {_EXTENSION} extension must be an object.")
            gateway[_EXTENSION] = {
                "schema_version": _EXTENSION_SCHEMA_VERSION,
                **extension,
                "model_slot": request.model_slot,
            }
        options[self.name] = gateway
        return options

    def _prompt_cache_key(self, request: ModelRequest) -> str | None:
        return _prefix_cache_key(request)

    def _apply_prompt_cache(self, request: ModelRequest, payload: dict[str, Any]) -> None:
        super()._apply_prompt_cache(request, payload)
        if self.send_prompt_cache_key or "prompt_cache_key" in payload:
            return
        # The Gateway caches a Claude route's stable prefix even without a key, so
        # turning the setting off also says so in its extension, unless the
        # caller's options already chose.
        extension = payload.get(_EXTENSION, {})
        if type(extension) is not dict:
            raise ValueError(f"The Gateway's {_EXTENSION} extension must be an object.")
        if "prompt_cache" not in extension:
            payload[_EXTENSION] = {
                "schema_version": _EXTENSION_SCHEMA_VERSION,
                **extension,
                "prompt_cache": False,
            }

    async def billing_identity_for_request(self, request: ModelRequest) -> BillingIdentity | None:
        """The service tier ``request`` asks for, when the Gateway prices it apart.

        A request whose ``service_tier`` option asks for ``flex`` or ``priority`` (also
        named ``fast``) is charged at that tier's rates, so it is priced by the book's
        price for its model in the ``service_tier`` pricing context of that tier, which
        ``price_book()`` reads from the catalog. Any other request is priced at the
        default tier's rates, as one without an identity.
        """
        options = request.options.get(self.name if self._responses is None else "openai")
        asked = options.get("service_tier") if type(options) is dict else None
        tier = _PRICED_SERVICE_TIERS.get(asked) if type(asked) is str else None
        if tier is None:
            return None
        return BillingIdentity(
            provider_name=self.name,
            resource_id=request.model,
            pricing_contexts=(PricingContext(dimensions={"service_tier": tier}),),
        )

    def _request_headers(self, request: ModelRequest, payload: Mapping[str, Any]) -> dict[str, str]:
        headers = super()._request_headers(request, payload)
        if request.step_key is not None:
            headers["Idempotency-Key"] = _gateway_idempotency_key(request.step_key, payload)
        return headers

    def _state_target_endpoint(self, endpoint: str) -> str:
        # The Gateway is one service reached at a deployment-specific URL, so
        # continuation state follows the provider and model, not the URL; this
        # matches its execution-profile identity, which leaves the URL out.
        del endpoint
        return _GATEWAY_STATE_TARGET

    @detach_provider_stream_traceback
    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        keyed = request.step_key is not None
        # A copy that reads through this stream's own ``GatewayStream``: a provider runs many
        # streams at once, and each has its own ``started``.
        if self._responses is None:
            answer = GatewayStream(self.transport, self._lost_requests)
            adapter = copy.copy(self)
            adapter.transport = answer
            events = super(GatewayProvider, adapter).stream(request)
        else:
            events, answer = self._responses.stream_answer(request, self._lost_requests)
        passed_on = False
        async with aclosing_provider_stream(events):
            async for event in events:
                again = False
                if event.type is ModelStreamEventType.ERROR:
                    event = _gateway_error_event(
                        event,
                        keyed=keyed,
                        started=answer.started,
                        code=answer.code,
                        redispatch=not passed_on and answer.redispatch_next(),
                    )
                    # A redispatch the supplier was too busy for is over: the Gateway only takes
                    # the key without the header after it. Without a verdict the runtime decides.
                    again = event.payload.get("retryable") is not False and (
                        answer.code != "upstream_overloaded"
                    )
                elif event.type is ModelStreamEventType.COMPLETED and self.reports_request_charge:
                    event = event.model_copy(
                        update={
                            "payload": with_request_charge(event.payload, gateway_request_charge)
                        }
                    )
                if not passed_on and not again:
                    answer.forget_lost()
                passed_on = True
                yield event

    @property
    def _wire_api(self) -> str:
        """The catalog's name for the API this provider uses."""
        return self.api if self._responses is None else "openai_responses"

    @detach_provider_call_traceback
    async def _read(self, path: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        failure_status = failure_code = retry_after_s = None
        retryable = False
        cancellation = None
        try:
            result = await self.gateway_transport.read_json(
                url=f"{self.base_url.rstrip('/')}/{path}",
                headers=self._headers(),
                timeout_s=self.timeout_s if timeout_s is None else timeout_s,
            )
            return copy_json_value(dict(result), "gateway_lookup")
        except asyncio.CancelledError as exc:
            cancellation = sanitize_provider_cancellation(
                exc, provider_label="Gateway", credential_values=(self.api_key,)
            )
        except ModelProviderError as exc:
            failure_status, failure_code, retryable, retry_after_s = (
                exc.status_code,
                exc.error_code,
                exc.retryable,
                exc.retry_after_s,
            )
        except TimeoutError:
            retryable = True
        except httpx.RequestError as exc:
            retryable = _is_retryable_transport_error(exc)
        except Exception:
            pass
        if cancellation is not None:
            raise cancellation from None
        # Never retain upstream bodies, transport diagnostics or credentials.
        raise ModelProviderError(
            "Gateway lookup failed.",
            provider=self.name,
            status_code=failure_status,
            error_code=failure_code,
            retryable=retryable,
            retry_after_s=retry_after_s,
        ) from None

    @detach_provider_call_traceback
    async def get_generation(self, request_id: str) -> dict[str, Any]:
        """Observe service-owned status and cost; never replay or settle a request."""
        request_id = require_clean_nonblank(request_id, "request_id")
        if len(request_id) > 128:
            raise ValueError("request_id exceeds 128 characters.")
        result = await self._read("generation?" + urlencode({"id": request_id}))
        data = result.get("data")
        if not isinstance(data, dict) or data.get("id") != request_id:
            raise ModelProviderError(
                "Gateway generation identity mismatch.", provider=self.name, retryable=False
            )
        return data

    async def read_request_charge(
        self, request_id: str
    ) -> RequestCharge | PendingRequestCharge | None:
        """What the Gateway charged for one of this key's requests."""

        try:
            generation = await self.get_generation(request_id)
        except ModelProviderError as exc:
            if (exc.status_code, exc.error_code) in _NO_SUCH_REQUEST:
                return None
            raise
        return gateway_request_charge(generation)

    @detach_provider_call_traceback
    async def get_models(self) -> list[dict[str, Any]]:
        """Return the models currently visible to this inference key."""
        return await self._get_models(self.timeout_s)

    async def _get_models(self, timeout_s: float) -> list[dict[str, Any]]:
        result = await self._read("models", timeout_s=timeout_s)
        data = result.get("data")
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise ModelProviderError(
                "Gateway model list is invalid.", provider=self.name, retryable=False
            )
        return data

    @detach_provider_call_traceback
    async def price_book(self) -> PriceBook:
        """Fetch an optional local-budget snapshot, not financial authority.

        Unsupported prices are omitted. An empty usable catalog raises ValueError.
        Calls made while a lookup for the same URL and key is in flight share it, and
        one caller's cancellation leaves it running for the others. A finished lookup
        is never reused, because the Gateway serves its catalog with
        ``Cache-Control: no-store``; a failure reaches every current caller and the
        next call looks up again. Existing policies are never mutated.

        The lookup retries the failures a Gateway model call retries, under the
        default ``RetryPolicy``: its attempts and backoff, ``Retry-After`` when the
        Gateway sends one, and its ``max_retry_elapsed_s`` as the bound on the whole
        lookup, attempts and waits included. A shared lookup retries once for all
        of its callers.
        """
        return await self._price_book(retry=True)

    @detach_provider_call_traceback
    async def _price_book(self, *, retry: bool) -> PriceBook:
        """``price_book()``, or one attempt of it for a caller that can't wait."""
        from cayu.providers._gateway_pricing import catalog_price_book

        models = await self._catalog_models(retry=retry)
        return catalog_price_book(
            models, url=f"{self.base_url.rstrip('/')}/models", wire_api=self._wire_api
        )

    @detach_provider_call_traceback
    async def read_catalog(self) -> GatewayCatalog:
        """Fetch one fresh Gateway catalog snapshot with both prices and served model limits.

        Uses the same shared, retried lookup as ``price_book()``, for this provider's
        ``api``, and parses both ``prices`` and ``limits`` from the same ``/v1/models``
        response. Raises on lookup failure, or ``ValueError`` when the catalog has no
        usable price, and never falls back to limits read earlier. Models without a
        usable price or without both limits are absent from that part, and ``limits``
        is ``None`` when no row carries both.

        ``served_model_catalog()`` keeps its own lifetime limits: limits kept for
        context policies stay unchanged. The snapshot is not a quote; the Gateway can
        change its catalog before a call runs.
        """
        from cayu.providers._gateway_pricing import catalog_model_limits, catalog_price_book

        models = await self._catalog_models(retry=True)
        prices = catalog_price_book(
            models, url=f"{self.base_url.rstrip('/')}/models", wire_api=self._wire_api
        )
        limits = catalog_model_limits(models, wire_api=self._wire_api)
        return GatewayCatalog(prices=prices, limits=limits)

    @detach_provider_call_traceback
    async def usage_price_book(self) -> PriceBook:
        """``price_book()`` with the ids the Gateway retired, for pricing recorded usage.

        Besides the catalog it reads ``/v1/retired-models``, the ids the Gateway no longer
        serves: a renamed id at the price of the id it is served under now, a removed
        model at its last price. This book prices them too, so a cost report keeps the
        cost of the calls made under them. It is for what already ran: a budget given it
        would admit a new step for a retired id and reserve for it, and the Gateway
        refuses the request, so budgets take ``price_book()``. A Gateway without the
        route (404) gives the same prices as ``price_book()``. Both reads are retried
        like ``price_book()``'s lookup, and a failure of either raises. Concurrent calls
        share one build, as ``price_book()`` calls share one lookup.
        """
        return await self._shared(self._usage_lookups, self._build_usage_price_book, retry=True)

    async def _build_usage_price_book(self) -> PriceBook:
        from cayu.providers._gateway_pricing import catalog_price_book

        models = await self._catalog_models()
        retired = await self._retrying(self._retired_models, retry=True)
        base_url = self.base_url.rstrip("/")
        return catalog_price_book(
            models,
            url=f"{base_url}/models",
            retired=retired,
            retired_url=f"{base_url}/retired-models",
            wire_api=self._wire_api,
        )

    @detach_provider_call_traceback
    async def served_model_catalog(self) -> ModelCatalog | None:
        """The input and output limits the Gateway serves each model with.

        Read on first call, through the same catalog lookup as ``price_book()`` (shared
        with a lookup already in flight, retried and bounded the same way), and kept for
        the provider's lifetime once read. Any earlier successful lookup, a price-book
        read included, has already kept them, so this reads nothing new. Constructing the provider reads nothing. Each
        served model's window is its ``max_input_tokens`` and its output limit its
        ``max_output_tokens``; a model without both is left out, and a catalog with none
        gives None. A failed lookup returns None and is not kept, so the next call looks
        up again; the first failure is logged.
        """
        if self._served_limits_read:
            return self._served_limits
        from cayu.providers._gateway_pricing import catalog_model_limits

        try:
            models = await self._catalog_models()
            # The lookup kept them unless its rows have none usable or are invalid.
            if not self._served_limits_read:
                self._keep_served_limits(catalog_model_limits(models, wire_api=self._wire_api))
        except (ModelProviderError, ValueError) as exc:
            if not self._served_limits_failure_logged:
                self._served_limits_failure_logged = True
                # Never credentials, response bodies or URLs.
                logger.warning(
                    "The Gateway's model limits could not be read (%s); context policies "
                    "treat its models as unlisted until a later read succeeds.",
                    type(exc).__name__,
                )
            return None
        return self._served_limits

    def _keep_served_limits(self, served: ModelCatalog | None) -> None:
        if not self._served_limits_read:
            self._served_limits, self._served_limits_read = served, True

    async def _catalog_models(self, *, retry: bool = True) -> list[dict[str, Any]]:
        """The Gateway's ``/v1/models`` rows, from a lookup shared with concurrent callers.

        One caller's cancellation leaves the lookup running for the others. A finished
        lookup is never reused, because the Gateway serves its catalog with
        ``Cache-Control: no-store``; a failure reaches every current caller. Without
        ``retry`` it is one attempt, shared only with others like it.
        """
        return await self._shared(
            self._catalog_lookups, lambda: self._lookup_catalog(retry=retry), retry=retry
        )

    async def _shared(
        self,
        lookups: dict[tuple[str, str, bool], asyncio.Future[Any]],
        start: Callable[[], Awaitable[_Read]],
        *,
        retry: bool,
    ) -> _Read:
        """``start()``'s result, joined by concurrent callers for this URL and key.

        One caller's cancellation leaves it running for the others, a failure reaches
        every current caller, and a finished one is never reused.
        """
        key = (self.base_url, self.api_key, retry)
        lookup = lookups.get(key)
        # A done lookup awaits its removal callback; it is finished, so it is not joined.
        if lookup is None or lookup.done() or lookup.get_loop() is not asyncio.get_running_loop():
            lookup = asyncio.ensure_future(start())
            lookups[key] = lookup
            lookup.add_done_callback(partial(_end_lookup, lookups, key))
        return await asyncio.shield(lookup)

    async def _lookup_catalog(self, *, retry: bool) -> list[dict[str, Any]]:
        from cayu.providers._gateway_pricing import catalog_model_limits

        models = await self._retrying(self._get_models, retry=retry)
        # Every successful lookup keeps the served limits, so a price-book read
        # also serves the first context policy that needs them.
        with suppress(ValueError):
            self._keep_served_limits(catalog_model_limits(models, wire_api=self._wire_api))
        return models

    async def _retrying(self, read: Callable[[float], Awaitable[_Read]], *, retry: bool) -> _Read:
        """``read`` with the timeout each attempt has, retried like a model call's lookup."""
        from cayu.runtime.retry_policy import retry_decision

        policy = _LOOKUP_RETRY_POLICY
        loop = asyncio.get_running_loop()
        started = loop.time()
        budget_s = policy.max_retry_elapsed_s
        attempt = 1
        while True:
            timeout_s = self.timeout_s
            if budget_s is not None:
                timeout_s = min(timeout_s, budget_s - (loop.time() - started))
            try:
                return await read(timeout_s)
            except ModelProviderError as failure:
                elapsed_s = loop.time() - started
                decision = retry_decision(
                    policy=policy,
                    attempt=attempt,
                    error=str(failure),
                    status_code=failure.status_code,
                    retryable=failure.retryable,
                    retry_after_s=failure.retry_after_s,
                    elapsed_s=elapsed_s,
                )
                # Another attempt needs time left after the wait.
                if (
                    not retry
                    or not decision.retry
                    or (budget_s is not None and elapsed_s + decision.delay_seconds >= budget_s)
                ):
                    raise
            await asyncio.sleep(decision.delay_seconds)
            attempt += 1

    async def _retired_models(self, timeout_s: float) -> object:
        """``/v1/retired-models``'s ``data``: ids the Gateway no longer serves, with the
        price their past calls are settled at. A Gateway without the route answers 404,
        read as none."""
        try:
            result = await self._read("retired-models", timeout_s=timeout_s)
        except ModelProviderError as failure:
            if failure.status_code == 404:
                return None
            raise
        return result.get("data")


def _end_lookup(
    lookups: dict[tuple[str, str, bool], asyncio.Future[Any]],
    key: tuple[str, str, bool],
    lookup: asyncio.Future[Any],
) -> None:
    if lookups.get(key) is lookup:
        del lookups[key]
    if not lookup.cancelled():
        # Retrieved here so a failure every caller abandoned is not logged as unhandled.
        lookup.exception()


@dataclass(frozen=True, slots=True)
class GatewayCatalog:
    """One Gateway catalog read's prices and served model limits.

    ``prices`` is the ``PriceBook`` that ``GatewayProvider.price_book()`` returns.
    ``limits`` is the ``ModelCatalog`` of served ``max_input_tokens`` and
    ``max_output_tokens`` limits from the same response, or ``None`` when no row
    carries both. Neither is a price quote: the Gateway can change its catalog
    before a call runs.
    """

    prices: PriceBook
    limits: ModelCatalog | None


class GatewayPricesUnavailable(RuntimeError):
    """The Gateway's prices could not be read, so its models have no local price."""


class GatewayPrices:
    """The Gateway's catalog prices for local budgets, cached for a bounded time.

    The first call to ``price_book()`` reads the catalog through
    ``GatewayProvider.price_book()``; later calls reuse that book until it is
    ``refresh_after_s`` old, and the next call after that reads the catalog again.
    A book is never served past that age: when the catalog can't be read or holds
    no usable price, the call raises ``GatewayPricesUnavailable`` with the reason,
    so a budget is never built without the Gateway's prices and never silently
    priced from an older catalog. The provider is used as is and stays usable on
    its own.
    """

    def __init__(
        self,
        provider: GatewayProvider,
        *,
        refresh_after_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(provider, GatewayProvider):
            raise TypeError("GatewayPrices needs a GatewayProvider.")
        if (
            isinstance(refresh_after_s, bool)
            or not isinstance(refresh_after_s, int | float)
            or not math.isfinite(refresh_after_s)
            or refresh_after_s <= 0
        ):
            raise ValueError("refresh_after_s must be a positive, finite number of seconds.")
        self.provider = provider
        self.refresh_after_s = float(refresh_after_s)
        self._clock = clock
        self._cached: tuple[float, PriceBook] | None = None
        self._cached_usage: tuple[float, PriceBook] | None = None

    async def price_book(self) -> PriceBook:
        """The Gateway's prices, read at most once per ``refresh_after_s``."""
        return await self._price_book(retry=True)

    async def _price_book(self, *, retry: bool) -> PriceBook:
        cached = self._cached
        if cached is not None and self._clock() - cached[0] < self.refresh_after_s:
            return cached[1]
        book = await self._read(
            self.provider.price_book() if retry else self.provider._price_book(retry=False)
        )
        self._cached = (self._clock(), book)
        return book

    async def _read(self, lookup: Awaitable[PriceBook]) -> PriceBook:
        url = f"{self.provider.base_url.rstrip('/')}/models"
        try:
            return await lookup
        except ModelProviderError as exc:
            # The provider's lookup errors carry fixed messages and never an upstream body.
            detail = str(exc).rstrip(".")
            if exc.status_code is not None:
                detail += f", HTTP {exc.status_code}"
            raise GatewayPricesUnavailable(
                f"Gateway prices are unavailable: {url} could not be read ({detail}). "
                "Models served through the Gateway have no price, so estimated-cost "
                "budgets refuse them."
            ) from None
        except ValueError as exc:
            raise GatewayPricesUnavailable(
                f"Gateway prices are unavailable: {url} returned no usable prices ({exc}). "
                "Models served through the Gateway have no price, so estimated-cost "
                "budgets refuse them."
            ) from None

    async def priced(self, base: PriceBook | None = None) -> PriceBook:
        """``base`` with the Gateway's prices added for the models it does not price.

        ``base`` defaults to Cayu's bundled ``default_price_book()``. Its entries
        win wherever both price a model (see ``PriceBook.with_fallback``), so an
        application's own Gateway prices stay in force. A model the Gateway does not
        list stays unpriced.
        """
        gateway = await self.price_book()
        return (default_price_book() if base is None else base).with_fallback(gateway)

    async def usage_price_book(self) -> PriceBook:
        """``GatewayProvider.usage_price_book()``, read at most once per ``refresh_after_s``.

        For cost reports of what already ran, never for a budget: it prices the ids the
        Gateway retired. It fails like ``price_book()``, with ``GatewayPricesUnavailable``.
        """
        cached = self._cached_usage
        if cached is not None and self._clock() - cached[0] < self.refresh_after_s:
            return cached[1]
        book = await self._read(self.provider.usage_price_book())
        self._cached_usage = (self._clock(), book)
        return book

    async def usage_priced(self, base: PriceBook | None = None) -> PriceBook:
        """``priced()`` from ``usage_price_book()``: for cost reports, never a budget."""
        gateway = await self.usage_price_book()
        return (default_price_book() if base is None else base).with_fallback(gateway)


async def _classify_lookup_failure(failure: ModelProviderError, response: httpx.Response) -> None:
    """Classify a failed lookup as a keyed model call's is.

    The Gateway's own verdict (``x-should-retry`` or the error's ``retryable``)
    decides, else its error code. A GET is never a charge, so with neither the
    status decides. Only a bounded prefix of the body is read and none of it is kept.
    """
    body = bytearray()
    # The status stands if the body cannot be read; a dropped read must not make a
    # final status look like a retryable connection failure.
    with suppress(httpx.RequestError, httpx.StreamError):
        async for chunk in response.aiter_raw():
            body.extend(chunk[: MAX_PROVIDER_ERROR_BODY_BYTES - len(body)])
            if len(body) >= MAX_PROVIDER_ERROR_BODY_BYTES:
                break
    code = retryable = None
    try:
        decoded = json.loads(body)
    except (ValueError, RecursionError):
        decoded = None
    if isinstance(decoded, dict) and isinstance(decoded.get("error"), Mapping):
        code = _gateway_code(decoded["error"])
        if code is not None:
            retryable = decoded["error"].get("retryable")
            failure.error_code = code
    verdict = server_retry_verdict(should_retry_header(response), retryable)
    if verdict is not None:
        failure.retryable = verdict
    elif code is not None:
        failure.retryable = code in _RETRYABLE_GATEWAY_CODES


def _gateway_error_event(
    event: ModelStreamEvent,
    *,
    keyed: bool,
    started: bool,
    code: str | None,
    redispatch: bool,
) -> ModelStreamEvent:
    """Keep ``retryable`` only where another POST cannot become a second charge.

    A Gateway error's ``retryable`` is the Gateway's own verdict when it gave one
    (from ``x-should-retry`` for an error response, or the error's ``retryable``), and
    is absent when a Gateway code came without one.

    ``code`` is the Gateway's own code, and never a supplier's.

    With ``redispatch`` another POST can be a second charge. It is sent because the answer
    comes no other way, once: the Gateway redispatches a request it gave up on at most once.
    A lost answer is a connection failure to a ``RetryPolicy``, so ``retry_on_connection_error``
    alone allows it: the event has no status, in a field or its text, for another rule to match.
    """
    payload = dict(event.payload)
    verdict = payload.get("retryable")
    ran_nothing = code in _RETRYABLE_GATEWAY_CODES
    if redispatch:
        payload["error"] = _LOST_ANSWER_MESSAGE
        payload.pop("status_code", None)
        retryable = True
    elif started:
        # The answer began, so the Gateway admitted and ran the request.
        retryable = False
    elif keyed:
        if code == "response_unavailable":
            payload["error"] = _RESPONSE_UNAVAILABLE_MESSAGE
        if type(verdict) is bool:
            # A retry with the same key replays or continues the request, never runs
            # it twice, so the Gateway's verdict stands (admission_stale asks for one).
            retryable = verdict
        elif code is not None:
            retryable = ran_nothing
        else:
            # No Gateway answer (a dropped connection, a proxy error): a replay with the
            # same key cannot run the request twice, so the ordinary verdict stands.
            return event
    else:
        # Without a key only a code that proves nothing ran may be sent again, and
        # never when the Gateway says not to.
        retryable = ran_nothing and verdict is not False
    payload["retryable"] = retryable
    return event.model_copy(update={"payload": payload})


_PREFIX_CACHE_KEY_DOMAIN = b"cayu.gateway-prompt-cache-prefix.v1\x00"


def _prefix_cache_key(request: ModelRequest) -> str:
    """The ``prompt_cache_key`` a Gateway request is sent with: one per stable prefix.

    A prompt cache matches a request's prefix from its first token, and the prefix
    starts with the model's tools and leading system prompt. Requests that share
    those share one key, whether they are the turns of one session or many one-call
    sessions of one agent; requests that differ there get different keys even when
    they share a shorter prefix, and can share one through the option. On a Claude
    route the key adds the conversation to the cached prefix; on an OpenAI route
    it groups the requests that can reuse each other's prefix. A
    ``prompt_cache_key`` in the request's options still wins.
    """

    material = json.dumps(
        [request.model, leading_system_text(request.messages), request.tools],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = sha256(_PREFIX_CACHE_KEY_DOMAIN + material.encode("utf-8")).hexdigest()
    return f"cayu-{digest[:32]}"


def _execution_profile_material(provider: GatewayProvider) -> dict[str, Any] | None:
    """Bounded configuration material for runtime exact-type identity selection.

    The Chat Completions configuration plus what this subclass adds: request
    shaping for native structured output and the model slot. The Responses API has
    material of its own, so a session never moves between the two. The API key itself is
    never part of the material, and neither is the Gateway's URL: it says where this
    deployment reaches the Gateway, while the model target says what answers.
    ``stream_errors_retryable`` is a frozen label of this
    material's first version: which errors stay retryable is code, not configuration,
    and changing the material would stop stored Gateway sessions from resuming.
    """
    from cayu.providers.chat_completions import _configuration_material

    transport = provider.gateway_transport
    if type(transport) is not HttpxGatewayTransport or provider.transport is not transport:
        return None
    material = _configuration_material(provider)
    if material is None:
        return None
    if provider._responses is not None:
        return {
            "api": provider.api,
            "transport_allow_http": transport.allow_http,
            "reasoning_state": provider._responses.reasoning_state,
            "structured_output": "text_format_json_schema",
        }
    return {
        "chat_completions": material,
        "transport_allow_http": transport.allow_http,
        "structured_output": "response_format_json_schema",
        "extension": {"name": _EXTENSION, "schema_version": _EXTENSION_SCHEMA_VERSION},
        "stream_errors_retryable": False,
    }
