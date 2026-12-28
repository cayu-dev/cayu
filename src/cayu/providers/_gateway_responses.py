"""The Responses API as the Cayu Gateway serves it, built on the OpenAI Responses adapter.

``GatewayProvider(api="responses")`` holds a ``GatewayResponsesAdapter`` and sends its model
requests through it. Everything about the Responses format stays in ``OpenAIProvider``; this
module adds only what the Gateway does differently.
"""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any, cast

from cayu.providers._http import SharedAsyncClient
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.providers.deadlines import ProviderStreamDeadlines
from cayu.providers.gateway import (
    _EXTENSION,
    GatewayStream,
    GatewayTransport,
    _apply_gateway_answer,
    _gateway_idempotency_key,
    _prefix_cache_key,
)
from cayu.providers.openai import (
    HttpxOpenAITransport,
    OpenAIAPIError,
    OpenAIProvider,
    OpenAITransport,
    _openai_request_tools,
    _openai_stream_error_exception,
)

if TYPE_CHECKING:
    import httpx

_OPTIONS = "openai"


class GatewayResponsesTransport(HttpxOpenAITransport):
    """Responses over the Gateway transport's own HTTP client, with its rules for a failed answer."""

    def __init__(self, client: SharedAsyncClient, *, allow_http: bool) -> None:
        super().__init__(allow_http=allow_http)
        self._client = client

    def _api_error_from_response(
        self, response: httpx.Response, message: str, retry_after_s: float | None
    ) -> OpenAIAPIError:
        failure = super()._api_error_from_response(response, message, retry_after_s)
        _apply_gateway_answer(failure, response)
        return failure


class GatewayResponsesStream(GatewayStream):
    """``GatewayStream`` for the events of the Responses API."""

    def stream_response_events(self, **request: Any) -> AsyncIterator[Mapping[str, Any]]:
        return self._read(self._transport.stream_response_events(**self._addressed(request)))

    def _fails(self, event: Mapping[str, Any]) -> bool:
        return event.get("type") in {"error", "response.failed"}

    def _finishes(self, event: Mapping[str, Any]) -> bool:
        return event.get("type") in {"response.completed", "response.incomplete"}

    def _opens(self, event: Mapping[str, Any]) -> bool:
        return event.get("type") in {
            "response.created",
            "response.queued",
            "response.in_progress",
        }

    def _failure(self, event: Mapping[str, Any]) -> tuple[Exception, Any]:
        return _openai_stream_error_exception(event), _event_error(event)


def _event_error(event: Mapping[str, Any]) -> Any:
    """The error a failed stream names: the event itself, or the object nested in it."""
    holder = event.get("response") if event.get("type") == "response.failed" else event
    nested = holder.get("error") if isinstance(holder, Mapping) else None
    return nested if isinstance(nested, Mapping) else holder


class GatewayResponsesAdapter(OpenAIProvider):
    """The Responses adapter one ``GatewayProvider`` sends its model requests through."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        timeout_s: float,
        stream_deadlines: ProviderStreamDeadlines,
        transport: GatewayTransport,
        send_prompt_cache_key: bool,
    ) -> None:
        for method in ("stream_response_events", "read_json"):
            if not callable(getattr(transport, method, None)):
                raise TypeError(
                    f"GatewayProvider(api='responses') needs a transport with {method}(); "
                    "use HttpxGatewayTransport. The Gateway has no WebSocket endpoint."
                )
        super().__init__(
            name=name,
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            stream_deadlines=stream_deadlines,
            transport=cast("OpenAITransport", transport),
            hosted_web_search_supported=False,
        )
        # Used as given, as for the Gateway's other endpoints: it already carries ``/v1``.
        self._gateway_url = base_url.rstrip("/")
        self._send_prompt_cache_key = send_prompt_cache_key

    def _responses_url(self) -> str:
        return f"{self._gateway_url}/responses"

    def _request_headers(self, request: ModelRequest, payload: Mapping[str, Any]) -> dict[str, str]:
        headers = super()._request_headers(request, payload)
        if request.step_key is not None:
            headers["Idempotency-Key"] = _gateway_idempotency_key(request.step_key, payload)
        return headers

    def stream_answer(
        self, request: ModelRequest, lost: dict[str, str]
    ) -> tuple[AsyncIterator[ModelStreamEvent], GatewayStream]:
        """Stream one request, with the ``GatewayStream`` that reads its raw events."""
        answer = GatewayResponsesStream(self.transport, lost)
        adapter = copy.copy(self)
        adapter.transport = cast("OpenAITransport", answer)
        return adapter.stream(request), answer

    def _request_payload(self, request: ModelRequest, *, chain: bool = True) -> dict[str, Any]:
        payload = super()._request_payload(request, chain=chain)
        if _responses_section(request).get("prompt_cache_key") is None:
            payload.pop("prompt_cache_key", None)
            if self._send_prompt_cache_key:
                payload["prompt_cache_key"] = _prefix_cache_key(request)
        return payload

    def _effective_options(self, request: ModelRequest) -> dict[str, Any]:
        self._check_options(request)
        options = super()._effective_options(request)
        choice = options.get("tool_choice")
        if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
            allowed = {tool.get("name") for tool in choice["tools"]}
            if allowed == {tool.get("name") for tool in _openai_request_tools(request)}:
                # Naming every tool restricts nothing, and not every model the Gateway
                # serves takes ``allowed_tools``.
                options["tool_choice"] = choice["mode"]
        return options

    def _check_options(self, request: ModelRequest) -> None:
        """Refuse options written for the Gateway's other API instead of ignoring them.

        The runtime projects a run's options before it creates the session, so a refusal
        here comes before any request.
        """
        if request.options.get(self.name):
            raise ValueError(
                f"GatewayProvider(api='responses') does not read options[{self.name!r}]; put "
                f"Responses API options under options[{_OPTIONS!r}] (max_output_tokens there "
                "is max_completion_tokens here)."
            )
        if _EXTENSION in _responses_section(request):
            raise ValueError(
                f"The Gateway's {_EXTENSION!r} extension can't be sent with api='responses'. "
                "Use GatewayProvider(prompt_cache_key=False) to send no cache key and a "
                "BudgetPolicy to bound cost, or api='chat_completions' to send the extension."
            )


def _responses_section(request: ModelRequest) -> Mapping[str, Any]:
    section = request.options.get(_OPTIONS)
    return section if isinstance(section, Mapping) else {}
