"""Cayu Gateway as a normal Chat Completions provider.

Gateway owns financial admission and settlement. Runtime consumes response
observations and retains its ordinary local execution limits and recovery rules.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import suppress
from functools import partial
from hashlib import sha256
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

import httpx

from cayu._validation import copy_json_value, require_clean_nonblank
from cayu.budgets.pricing import PriceBook, default_price_book
from cayu.providers._credential_boundary import (
    aclosing_provider_stream,
    detach_provider_call_traceback,
    detach_provider_stream_traceback,
)
from cayu.providers._http import (
    MAX_PROVIDER_ERROR_BODY_BYTES,
    _is_retryable_transport_error,
    provider_request_timeout,
    retry_after_seconds,
    sanitize_provider_cancellation,
    validate_url,
)
from cayu.providers.base import (
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
    ModelStreamEventType,
)
from cayu.providers.chat_completions import (
    DEFAULT_CHAT_COMPLETIONS_TIMEOUT_SECONDS,
    ChatCompletionsProvider,
    ChatCompletionsTransport,
    HttpxChatCompletionsTransport,
    _chat_error_identity,
)
from cayu.providers.deadlines import ProviderStreamDeadlines
from cayu.providers.retry_policy import RetryPolicy

_MAX_LOOKUP_BYTES = 1_048_576
# The Gateway's request-body extension (``cayu``): cost restrictions and the model slot.
_EXTENSION = "cayu"
_EXTENSION_SCHEMA_VERSION = 1
# The logical target Gateway continuation state is bound to, in place of its URL.
_GATEWAY_STATE_TARGET = "cayu-gateway"
_IDEMPOTENCY_KEY_DOMAIN = b"cayu.gateway-idempotency-key.v1\x00"
_IDEMPOTENCY_KEY_PREFIX = "cayu-"
# Gateway error codes that prove the request was not admitted or ran nothing, so a
# retry is safe even without an Idempotency-Key. Every other Gateway code is final.
_RETRYABLE_GATEWAY_CODES = frozenset({"rate_limited", "gateway_unavailable", "upstream_overloaded"})
# The price-book lookup has no run, so it retries under the policy a model step gets when
# its run sets none: the same attempts, backoff and time budget (`max_retry_elapsed_s`).
_LOOKUP_RETRY_POLICY = RetryPolicy()
_RESPONSE_UNAVAILABLE_MESSAGE = (
    "Gateway already ran this request under the same Idempotency-Key and cannot return "
    "its response (response_unavailable). It is not sent again; read its outcome with "
    "get_generation(request_id) where a request id is available."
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


class GatewayTransport(ChatCompletionsTransport, Protocol):
    async def read_json(
        self, *, url: str, headers: Mapping[str, str], timeout_s: float
    ) -> Mapping[str, Any]:
        """Perform one bounded authenticated GET without redirects or retries."""
        ...


class HttpxGatewayTransport(HttpxChatCompletionsTransport):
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


class GatewayProvider(ChatCompletionsProvider):
    """Chat inference plus read-only model discovery and generation lookup.

    ``base_url`` is explicit and includes ``/v1``. Model and usage fields are
    normal provider observations; a reported cost is not a local price estimate.
    A request that carries a ``step_key`` is sent with an ``Idempotency-Key``
    derived from the step and the exact body, so a retry replays it instead of making a
    new financial request. A failure stays retryable only when the Gateway's code
    says nothing was admitted, or when the request was keyed and no response
    content had arrived; it is never retryable once the response has started.
    """

    supports_native_structured_output = True

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_CHAT_COMPLETIONS_TIMEOUT_SECONDS,
        stream_deadlines: ProviderStreamDeadlines | None = None,
        transport: GatewayTransport | None = None,
        prompt_cache_key: bool = False,
    ) -> None:
        self.gateway_transport = transport if transport is not None else HttpxGatewayTransport()
        super().__init__(
            name="cayu_gateway",
            base_url=base_url,
            api_key=api_key,
            api_key_env="CAYU_GATEWAY_API_KEY",
            timeout_s=timeout_s,
            stream_deadlines=stream_deadlines,
            transport=self.gateway_transport,
            # Off by default: a Gateway that refuses unknown Chat Completions
            # fields would refuse every request that carried it.
            prompt_cache_key=prompt_cache_key,
        )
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
        # The price-book lookup in flight for each Gateway URL and credential.
        self._price_lookups: dict[tuple[str, str], asyncio.Future[PriceBook]] = {}

    def preflight_native_structured_output_schema(self, json_schema: dict[str, Any]) -> None:
        from cayu.providers.openai import preflight_openai_native_structured_output_schema

        preflight_openai_native_structured_output_schema(json_schema)

    def _gateway_request(self, request: ModelRequest) -> ModelRequest:
        from cayu.providers.openai import _openai_structured_output_format

        output = _openai_structured_output_format(request.options)
        if output is None and request.model_slot is None:
            return request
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
        # model_copy retains the runtime's private peer serialization observer.
        return request.model_copy(update={"options": options})

    def request_footprint_options(self, request: ModelRequest) -> dict[str, Any]:
        return super().request_footprint_options(self._gateway_request(request))

    def _request_headers(self, request: ModelRequest, payload: Mapping[str, Any]) -> dict[str, str]:
        headers = super()._request_headers(request, payload)
        if request.step_key is not None:
            headers["Idempotency-Key"] = _gateway_idempotency_key(request.step_key, payload)
        return headers

    def request_fingerprint_options(self, request: ModelRequest) -> dict[str, Any]:
        return super().request_fingerprint_options(self._gateway_request(request))

    def _state_target_endpoint(self, endpoint: str) -> str:
        # The Gateway is one service reached at a deployment-specific URL, so
        # continuation state follows the provider and model, not the URL; this
        # matches its execution-profile identity, which leaves the URL out.
        del endpoint
        return _GATEWAY_STATE_TARGET

    @detach_provider_stream_traceback
    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        keyed = request.step_key is not None
        started = False
        events = super().stream(self._gateway_request(request))
        async with aclosing_provider_stream(events):
            async for event in events:
                if event.type is ModelStreamEventType.ERROR:
                    event = _gateway_error_event(event, keyed=keyed, started=started)
                else:
                    started = True
                yield event

    @detach_provider_call_traceback
    async def _read(self, path: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        failure_status = retry_after_s = None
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
            failure_status, retryable, retry_after_s = (
                exc.status_code,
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
        key = (self.base_url, self.api_key)
        lookup = self._price_lookups.get(key)
        # A done lookup awaits its removal callback; it is finished, so it is not joined.
        if lookup is None or lookup.done() or lookup.get_loop() is not asyncio.get_running_loop():
            lookup = asyncio.ensure_future(self._lookup_price_book())
            self._price_lookups[key] = lookup
            lookup.add_done_callback(partial(self._end_price_lookup, key))
        return await asyncio.shield(lookup)

    async def _lookup_price_book(self) -> PriceBook:
        from cayu.providers._gateway_pricing import catalog_price_book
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
                models = await self._get_models(timeout_s)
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
                if not decision.retry or (
                    budget_s is not None and elapsed_s + decision.delay_seconds >= budget_s
                ):
                    raise
            else:
                return catalog_price_book(models, url=f"{self.base_url.rstrip('/')}/models")
            await asyncio.sleep(decision.delay_seconds)
            attempt += 1

    def _end_price_lookup(self, key: tuple[str, str], lookup: asyncio.Future[PriceBook]) -> None:
        if self._price_lookups.get(key) is lookup:
            del self._price_lookups[key]
        if not lookup.cancelled():
            # Retrieved here so a failure every caller abandoned is not logged as unhandled.
            lookup.exception()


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

    async def price_book(self) -> PriceBook:
        """The Gateway's prices, read at most once per ``refresh_after_s``."""
        cached = self._cached
        if cached is not None and self._clock() - cached[0] < self.refresh_after_s:
            return cached[1]
        url = f"{self.provider.base_url.rstrip('/')}/models"
        try:
            book = await self.provider.price_book()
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
        self._cached = (self._clock(), book)
        return book

    async def priced(self, base: PriceBook | None = None) -> PriceBook:
        """``base`` with the Gateway's prices added for the models it does not price.

        ``base`` defaults to Cayu's bundled ``default_price_book()``. Its entries
        win wherever both price a model (see ``PriceBook.with_fallback``), so an
        application's own Gateway prices stay in force. A model the Gateway does not
        list stays unpriced.
        """
        gateway = await self.price_book()
        return (default_price_book() if base is None else base).with_fallback(gateway)


async def _classify_lookup_failure(failure: ModelProviderError, response: httpx.Response) -> None:
    """Classify a failed lookup as a model call's is: by the Gateway's error code.

    A GET is never a charge, so with no code the status decides, as for a keyed
    model call. Only a bounded prefix of the body is read and none of it is kept.
    """
    body = bytearray()
    # The status stands if the body cannot be read; a dropped read must not make a
    # final status look like a retryable connection failure.
    with suppress(httpx.RequestError, httpx.StreamError):
        async for chunk in response.aiter_raw():
            body.extend(chunk[: MAX_PROVIDER_ERROR_BODY_BYTES - len(body)])
            if len(body) >= MAX_PROVIDER_ERROR_BODY_BYTES:
                break
    code = None
    try:
        decoded = json.loads(body)
    except (ValueError, RecursionError):
        decoded = None
    if isinstance(decoded, dict) and isinstance(decoded.get("error"), Mapping):
        code = _chat_error_identity(decoded["error"])[1]
    if code is not None:
        failure.retryable = code in _RETRYABLE_GATEWAY_CODES


def _gateway_error_event(
    event: ModelStreamEvent, *, keyed: bool, started: bool
) -> ModelStreamEvent:
    """Keep ``retryable`` only where another POST cannot become a second charge."""
    payload = dict(event.payload)
    code = payload.get("provider_error_code")
    if started:
        # Content arrived, so the Gateway admitted and ran the request.
        retryable = False
    elif type(code) is str:
        retryable = code in _RETRYABLE_GATEWAY_CODES
        if code == "response_unavailable" and keyed:
            payload["error"] = _RESPONSE_UNAVAILABLE_MESSAGE
    elif keyed:
        # No Gateway answer (a dropped connection, a proxy error): a replay with the
        # same key cannot run the request twice, so the ordinary verdict stands.
        return event
    else:
        retryable = False
    payload["retryable"] = retryable
    return event.model_copy(update={"payload": payload})


def _execution_profile_material(provider: GatewayProvider) -> dict[str, Any] | None:
    """Bounded configuration material for runtime exact-type identity selection.

    The Chat Completions configuration plus what this subclass adds: request
    shaping for native structured output and the model slot. The API key itself is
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
    return {
        "chat_completions": material,
        "transport_allow_http": transport.allow_http,
        "structured_output": "response_format_json_schema",
        "extension": {"name": _EXTENSION, "schema_version": _EXTENSION_SCHEMA_VERSION},
        "stream_errors_retryable": False,
    }
