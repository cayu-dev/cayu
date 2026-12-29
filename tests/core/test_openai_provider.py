from __future__ import annotations

import asyncio
import gzip
import json
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from tests.provider_traceback_assertions import assert_cayu_traceback_does_not_retain

import cayu.providers.openai as openai_module
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.artifacts.attachments import (
    RESOLVED_FILE_ATTACHMENTS_OPTION,
    FileAttachmentKind,
    file_attachment,
)
from cayu.budgets.base import BudgetLimit, BudgetReservation
from cayu.budgets.pricing import ModelCatalog, ModelInfo, ModelPrice, PriceBook, Provenance
from cayu.configuration import CayuConfig, RunDefaults
from cayu.context.base import RecentTurnsContextPolicy
from cayu.embeddings import TextEmbeddingRequest
from cayu.events import Event, EventType
from cayu.messages import FilePart, Message, MessageRole, ProviderStatePart, TextPart, ToolCallPart
from cayu.providers._http import MAX_PROVIDER_ERROR_BODY_CHARS
from cayu.providers._sse import aiter_sse_json_events
from cayu.providers.base import (
    CALL_TOOL_CORE_CALLABLE_OPTION,
    OPENAI_ADDITIONAL_TOOLS_PROTOCOL,
    OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL,
    OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
    TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION,
    TARGETED_TOOL_PROJECTION_MARKER_TYPE,
    InputTokenCountConfidence,
    InputTokenCountMethod,
    ModelContextOverflowError,
    ModelFinishReason,
    ModelProvider,
    ModelRequest,
    ModelStreamEvent,
    ModelStreamEventType,
    NativeStructuredOutputSchemaInvalid,
    TargetedToolProjectionRequest,
    ToolDiscoveryProjectionRequest,
    ToolDiscoveryProjectionResult,
    UsageDialect,
)
from cayu.providers.deadlines import (
    ProviderDeadlineKind,
    ProviderStreamDeadlineController,
    ProviderStreamDeadlineExceeded,
    ProviderStreamDeadlines,
)
from cayu.providers.openai import (
    HttpxOpenAITransport,
    OpenAIAPIError,
    OpenAIContextOverflowError,
    OpenAIProtocolError,
    OpenAIProvider,
    build_openai_embedding_payload,
    build_openai_payload,
    openai_embedding_result,
    openai_response_events,
    openai_stream_events,
    preflight_openai_native_structured_output_schema,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import execution_profile_from_session_metadata
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.catalogue import CALL_TOOL_NAME
from cayu.tools.discovery import search_tools_spec
from cayu.tools.gateway import call_tool_spec
from cayu.tools.grants import TARGETED_TOOL_TRANSCRIPT_REFERENCE


async def _collect_events(app: CayuApp, request: RunRequest) -> list[Event]:
    return [event async for event in app.run(request)]


class RecordingTransport:
    def __init__(
        self,
        stream_events: list[list[Mapping[str, Any]]] | None = None,
        count_responses: list[Mapping[str, Any]] | None = None,
    ) -> None:
        self.stream_event_batches = list(stream_events or [])
        self.count_responses = list(count_responses or [])
        self.calls: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []

    async def create_response(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_s: float,
    ) -> Mapping[str, Any]:
        self.count_calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": dict(payload),
                "timeout_s": timeout_s,
            }
        )
        if not self.count_responses:
            raise AssertionError("No fake OpenAI count response queued.")
        return self.count_responses.pop(0)

    async def stream_response_events(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_s: float,
        transport_idle_timeout_s: float,
        protocol_idle_timeout_s: float,
        semantic_progress_timeout_s: float,
        absolute_stream_timeout_s: float,
    ):
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": dict(payload),
                "timeout_s": timeout_s,
                "transport_idle_timeout_s": transport_idle_timeout_s,
                "protocol_idle_timeout_s": protocol_idle_timeout_s,
                "semantic_progress_timeout_s": semantic_progress_timeout_s,
                "absolute_stream_timeout_s": absolute_stream_timeout_s,
            }
        )
        if not self.stream_event_batches:
            raise AssertionError("No fake OpenAI stream queued.")
        for event in self.stream_event_batches.pop(0):
            yield event


class RestartableRecordingOpenAIProvider(OpenAIProvider):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:openai:restartable-recording-provider",
            behavior_version="1",
            implementation_version="1",
        )


class BlankFailingTransport:
    async def create_response(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_s: float,
    ) -> Mapping[str, Any]:
        raise RuntimeError()

    async def stream_response_events(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_s: float,
        transport_idle_timeout_s: float,
        protocol_idle_timeout_s: float,
        semantic_progress_timeout_s: float,
        absolute_stream_timeout_s: float,
    ):
        raise RuntimeError()
        yield {}


class EchoTool(Tool):
    spec = ToolSpec(
        name="echo",
        description="Echo text.",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(
            content=args["text"],
            structured={"agent": ctx.agent_name, "echoed": args["text"]},
        )


@pytest.mark.anyio
async def test_agent_hosted_web_search_projects_native_openai_tool() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "done"}],
                            }
                        ],
                        "usage": {
                            "input_tokens": 1,
                            "output_tokens": 1,
                            "total_tokens": 2,
                        },
                    },
                }
            ]
        ]
    )
    app = CayuApp()
    app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        tools=[EchoTool()],
        hosted_tools=[
            OpenAIWebSearch(
                search_context_size="medium",
                external_web_access=False,
                allowed_domains=("openai.com",),
                return_token_budget="default",
                include_sources=True,
            )
        ],
    )

    events = await _collect_events(
        app,
        RunRequest(
            agent_name="assistant",
            messages=[Message.text("user", "Search the official docs.")],
            max_steps=1,
        ),
    )

    assert events[-1].type == EventType.SESSION_COMPLETED
    assert transport.calls[0]["payload"]["tools"] == [
        {
            "type": "function",
            "name": "echo",
            "description": "Echo text.",
            "parameters": EchoTool.spec.input_schema,
            "strict": False,
        },
        {
            "type": "web_search",
            "search_context_size": "medium",
            "external_web_access": False,
            "filters": {"allowed_domains": ["openai.com"]},
        },
    ]
    assert transport.calls[0]["payload"]["include"] == [
        "reasoning.encrypted_content",
        "web_search_call.action.sources",
    ]


@pytest.mark.anyio
async def test_agent_hosted_web_search_rejects_unsupported_provider_before_dispatch() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    class UnsupportedProvider(ModelProvider):
        name = "unsupported"

        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, request: ModelRequest):
            self.calls += 1
            yield ModelStreamEvent.completed(
                {
                    "model": request.model,
                    "status": "completed",
                    "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                }
            )

    provider = UnsupportedProvider()
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch()],
    )

    with pytest.raises(ValueError, match="hosted.*not supported"):
        await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "Search the web.")],
                max_steps=1,
            ),
        )

    assert provider.calls == 0


def test_openai_hosted_web_search_custom_endpoint_requires_explicit_capability() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch

    provider = OpenAIProvider(
        api_key="test-key",
        base_url="https://compatible.example.test/v1",
        transport=RecordingTransport(),
    )

    with pytest.raises(HostedToolCapabilityError, match="not established for this custom endpoint"):
        provider.preflight_hosted_tools(
            model="gpt-5.6",
            hosted_tools=(OpenAIWebSearch(),),
            options={},
        )

    verified_provider = OpenAIProvider(
        api_key="test-key",
        base_url="https://compatible.example.test/v1",
        transport=RecordingTransport(),
        hosted_web_search_supported=True,
    )
    verified_provider.preflight_hosted_tools(
        model="gpt-5.6",
        hosted_tools=(OpenAIWebSearch(),),
        options={},
    )


def test_openai_hosted_web_search_cap_is_sent_as_the_response_limit() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch

    def payload(tool: OpenAIWebSearch, **openai: Any) -> dict[str, Any]:
        return build_openai_payload(
            ModelRequest(
                model="gpt-5.6-luna",
                messages=[Message.text("user", "Search.")],
                hosted_tools=(tool,),
                options={"openai": openai},
            )
        )

    assert payload(OpenAIWebSearch(max_uses=4))["max_tool_calls"] == 4
    assert "max_tool_calls" not in payload(OpenAIWebSearch())
    # An agent without a cap keeps its manifest and execution profile.
    assert "max_uses" not in OpenAIWebSearch().model_dump(mode="json")
    with pytest.raises(HostedToolCapabilityError, match="not both"):
        payload(OpenAIWebSearch(max_uses=4), max_tool_calls=1)
    with pytest.raises(ValidationError):
        OpenAIWebSearch(max_uses=0)
    with pytest.raises(HostedToolCapabilityError, match="not both"):
        OpenAIProvider(api_key="unused").preflight_hosted_tools(
            model="gpt-5.6-luna",
            hosted_tools=(OpenAIWebSearch(max_uses=4),),
            options={"openai": {"max_tool_calls": 9}},
        )


def test_openai_hosted_web_search_unlimited_budget_requires_gpt5_reasoning() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch

    provider = OpenAIProvider(api_key="test-key", transport=RecordingTransport())

    with pytest.raises(HostedToolCapabilityError, match="requires a GPT-5"):
        provider.preflight_hosted_tools(
            model="chat-latest",
            hosted_tools=(OpenAIWebSearch(return_token_budget="unlimited"),),
            options={},
        )


def _hosted_search_catalog(*records: tuple[str, bool]) -> ModelCatalog:
    return ModelCatalog(
        catalog_version="app",
        generated_at="2026-09-30",
        models=tuple(
            ModelInfo(
                provider_name="openai",
                model=model,
                match="exact",
                tool_calling=True,
                reasoning=True,
                hosted_web_search=supported,
                provenance=Provenance(
                    source="application",
                    url="https://example.test/models",
                    as_of="2026-09-30",
                ),
            )
            for model, supported in records
        ),
    )


@pytest.mark.parametrize(
    "model",
    ["gpt-5.6", "gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra", "chat-latest"],
)
def test_openai_hosted_web_search_accepts_bundled_catalog_models(model: str) -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    provider = OpenAIProvider(api_key="test-key", transport=RecordingTransport())

    provider.preflight_hosted_tools(model=model, hosted_tools=(OpenAIWebSearch(),), options={})


def test_openai_hosted_web_search_accepts_application_catalog_declaration() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch

    default_provider = OpenAIProvider(api_key="test-key", transport=RecordingTransport())
    # The bundled catalog does not know this model, so the backend decides.
    default_provider.preflight_hosted_tools(
        model="gpt-6-app-catalog-test",
        hosted_tools=(OpenAIWebSearch(),),
        options={},
    )
    declared_false = OpenAIProvider(
        api_key="test-key",
        transport=RecordingTransport(),
        model_catalog=_hosted_search_catalog(("gpt-6-app-catalog-test", False)),
    )
    with pytest.raises(
        HostedToolCapabilityError, match="not established for model 'gpt-6-app-catalog-test'"
    ):
        declared_false.preflight_hosted_tools(
            model="gpt-6-app-catalog-test",
            hosted_tools=(OpenAIWebSearch(),),
            options={},
        )

    catalog = _hosted_search_catalog(("gpt-6-app-catalog-test", True))
    provider = OpenAIProvider(
        api_key="test-key",
        transport=RecordingTransport(),
        model_catalog=catalog,
    )
    for tool in (OpenAIWebSearch(), OpenAIWebSearch(return_token_budget="unlimited")):
        provider.preflight_hosted_tools(
            model="gpt-6-app-catalog-test", hosted_tools=(tool,), options={}
        )

    # The provider keeps its own validated copy of the application catalog.
    assert provider.model_catalog == catalog
    assert provider.model_catalog is not catalog


def test_openai_hosted_web_search_application_catalog_replaces_bundled_facts() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch

    provider = OpenAIProvider(
        api_key="test-key",
        transport=RecordingTransport(),
        model_catalog=_hosted_search_catalog(("gpt-5.6-sol", False), ("chat-latest", False)),
    )

    # No merge with the bundled catalog: a declared False record fails fast, and a
    # catalog record overrides the chat-latest pointer fallback.
    for model in ("gpt-5.6-sol", "chat-latest"):
        with pytest.raises(HostedToolCapabilityError, match=f"not established for model {model!r}"):
            provider.preflight_hosted_tools(
                model=model,
                hosted_tools=(OpenAIWebSearch(),),
                options={},
            )
    # A model absent from the application catalog defers to the backend.
    provider.preflight_hosted_tools(
        model="gpt-5.6-luna",
        hosted_tools=(OpenAIWebSearch(),),
        options={},
    )


def test_openai_provider_rejects_non_catalog_model_catalog() -> None:
    with pytest.raises(TypeError, match="model_catalog must be a ModelCatalog"):
        OpenAIProvider(
            api_key="test-key",
            transport=RecordingTransport(),
            model_catalog={"models": []},  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6-astra"])
def test_openai_hosted_web_search_rejects_catalog_models_without_support(model: str) -> None:
    from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch

    provider = OpenAIProvider(
        api_key="test-key",
        transport=RecordingTransport(),
        model_catalog=_hosted_search_catalog((model, False)),
    )

    with pytest.raises(HostedToolCapabilityError, match=f"not established for model {model!r}"):
        provider.preflight_hosted_tools(
            model=model,
            hosted_tools=(OpenAIWebSearch(),),
            options={},
        )


@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-5.6-unverified", "gpt-5.7"])
def test_openai_hosted_web_search_defers_unknown_models_to_the_backend(model: str) -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    provider = OpenAIProvider(api_key="test-key", transport=RecordingTransport())

    provider.preflight_hosted_tools(model=model, hosted_tools=(OpenAIWebSearch(),), options={})


def _rejecting_openai_transport(*, param: str | None, error_code: str | None, text: str):
    from cayu.providers._http import attach_provider_error_text

    class RejectingTransport(RecordingTransport):
        async def stream_response_events(self, **kwargs):
            self.calls.append(dict(kwargs))
            error = OpenAIAPIError(
                "OpenAI API request failed with HTTP 400: [provider response body omitted]",
                status_code=400,
                error_type="invalid_request_error",
                error_code=error_code,
                param=param,
            )
            attach_provider_error_text(error, text)
            raise error
            yield {}

    return RejectingTransport()


def _hosted_search_request(model: str, *, function_tool: bool = True) -> ModelRequest:
    from cayu.providers.hosted import OpenAIWebSearch

    echo = {
        "name": "echo",
        "description": "Echo text.",
        "input_schema": {"type": "object"},
    }
    # With the function tool, it is tools[0] and the hosted web search is tools[1].
    return ModelRequest(
        model=model,
        messages=[Message.text("user", "search")],
        tools=[echo] if function_tool else [],
        hosted_tools=(OpenAIWebSearch(),),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("param", "error_code", "text", "function_tool"),
    [
        # The shape OpenAI is reported to use for an unsupported hosted tool:
        # bare ``tools``, no code, and a message naming the tool.
        (
            "tools",
            None,
            "Hosted tool 'web_search_preview' is not supported with gpt-5.7.",
            True,
        ),
        ("tools", None, "Tool 'web_search' is not supported with this model.", True),
        (
            "tools",
            None,
            "The following tools cannot be used with reasoning.effort 'minimal': web_search.",
            True,
        ),
        (None, None, "Hosted tool 'web_search' is not supported with gpt-5.7.", False),
        # Only hosted tools were sent, so a bare tools rejection is about them.
        ("tools", None, "This tool is not supported with this model.", False),
        (None, "unsupported_tool", "This tool is not supported.", False),
    ],
)
async def test_openai_bare_tools_rejection_of_hosted_search_is_a_capability_error(
    param: str | None, error_code: str | None, text: str, function_tool: bool
) -> None:
    from cayu.providers.hosted import HostedToolCapabilityError

    transport = _rejecting_openai_transport(param=param, error_code=error_code, text=text)
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    request = _hosted_search_request("gpt-5.7", function_tool=function_tool)

    with pytest.raises(HostedToolCapabilityError, match="rejected hosted web search"):
        [event async for event in provider.stream(request)]


@pytest.mark.anyio
async def test_openai_backend_rejection_of_hosted_web_search_is_a_capability_error() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError

    transport = _rejecting_openai_transport(
        param="tools[1].type",
        error_code="invalid_value",
        text="Tool 'web_search' is not supported with this model (key test-key).",
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)

    with pytest.raises(HostedToolCapabilityError, match="rejected hosted web search") as raised:
        [event async for event in provider.stream(_hosted_search_request("gpt-5.7"))]
    message = str(raised.value)
    assert "Tool 'web_search' is not supported with this model" in message
    assert "test-key" not in message
    assert len(transport.calls) == 1


@pytest.mark.anyio
async def test_openai_hosted_tool_type_error_code_is_a_capability_error() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError

    transport = _rejecting_openai_transport(
        param="tools", error_code="web_search_not_supported", text="Not supported."
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)

    with pytest.raises(HostedToolCapabilityError, match="rejected hosted web search"):
        [event async for event in provider.stream(_hosted_search_request("gpt-5.7"))]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("model", "param", "error_code"),
    [
        # A function tool's schema error on a model the catalog does not know.
        ("gpt-5.7", "tools[0].parameters", "invalid_function_parameters"),
        # A bare ``tools`` error with function tools present that does not name the
        # hosted tool is about the function tool.
        ("gpt-5.7", "tools", "invalid_tool"),
        ("gpt-5.7", None, "invalid_tool"),
        # Catalog-known models were decided locally; a hosted-tool error is a provider error.
        ("gpt-5.6-sol", "tools[1].type", "invalid_value"),
        # A function tool's schema error on a catalog-supported model.
        ("gpt-5.6-sol", "tools[0].parameters", "invalid_function_parameters"),
    ],
)
async def test_openai_tool_errors_that_do_not_reject_hosted_search_stay_provider_errors(
    model: str, param: str | None, error_code: str
) -> None:
    transport = _rejecting_openai_transport(
        param=param,
        error_code=error_code,
        text="Invalid schema for function 'echo'.",
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)

    events = [event async for event in provider.stream(_hosted_search_request(model))]

    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert "rejected hosted web search" not in events[0].payload["error"]


def test_openai_hosted_tool_rejection_requires_a_hosted_tool_index() -> None:
    from cayu.providers._http import attach_provider_error_text
    from cayu.providers.openai import is_openai_hosted_tool_rejection

    mixed = [{"type": "function", "name": "echo"}, {"type": "web_search"}]
    hosted_only = [{"type": "web_search"}]

    def rejected(
        param: str | None,
        code: str | None = "invalid_value",
        *,
        text: str | None = None,
        sent: list[dict[str, str]] = mixed,
        status: int = 400,
    ) -> bool:
        error = OpenAIAPIError("x", status_code=status, error_code=code, param=param)
        attach_provider_error_text(error, text)
        return is_openai_hosted_tool_rejection(error, sent_tools=sent)

    assert rejected("tools[1]")
    assert rejected("tools[1].type")
    assert not rejected("tools[0].type")
    assert not rejected("tools[10].type")
    assert not rejected("tools[01].type")
    assert not rejected("tools[1]x")
    assert not rejected("tools")
    assert not rejected(None, "unsupported_tool")
    assert rejected(None, "unsupported_web_search")
    # A bare tools error counts when the backend names the hosted tool.
    assert rejected("tools", None, text="Hosted tool 'web_search_preview' is not supported.")
    assert not rejected("tools", None, text="Invalid schema for function 'echo'.")
    assert not rejected("tools", None, text="Unknown web_search_call item.")
    # In a mixed request the message must name the hosted tool as a quoted tool.
    assert not rejected("tools", None, text="Tool 'web_search-v2' has an invalid schema.")
    assert not rejected("tools", None, text="Function 'echo' must not be named web_search.")
    assert not rejected("tools", None, text="Invalid schema: 'web_search' is reserved.")
    assert not rejected(None, None, text="Hosted tool 'web_search' is not supported.")
    assert rejected("tools", None, text='Tool "web_search" is not supported.')
    # Or as an exact item of a list after a colon.
    minimal = "The following tools cannot be used with reasoning.effort 'minimal'"
    assert rejected("tools", None, text=f"{minimal}: web_search.")
    assert rejected("tools", None, text=f"{minimal}: echo, web_search_preview, other.")
    assert rejected("tools", None, text=f"{minimal}: web_search")
    assert not rejected("tools", None, text=f"{minimal}: web_search-v2.")
    assert not rejected("tools", None, text=f"{minimal}: web_search_v2.")
    assert not rejected("tools", None, text=f"{minimal}: web_search.v2")
    assert not rejected("tools", None, text=f"{minimal}: echo")
    assert not rejected("tools", None, text="Invalid schema: name web_search is reserved.")
    assert not rejected("tools", None, text="Function echo is named web_search.")
    assert not rejected("tools[0]", None, text=f"{minimal}: web_search.")
    # With only hosted tools sent, a message naming the tool suffices without param.
    assert rejected(None, None, text="Hosted tool 'web_search' is not supported.", sent=hosted_only)
    # With only hosted tools sent, a bare tools error is about them.
    assert rejected("tools", None, sent=hosted_only)
    assert rejected(None, "unsupported_tool", sent=hosted_only)
    # An unrelated error without param is not, even with only hosted tools.
    assert not rejected(None, "model_not_found", sent=hosted_only, status=404)
    assert not rejected("tools", None, sent=[{"type": "function", "name": "echo"}])


def test_bare_tools_list_naming_web_search_is_an_accepted_capability_match() -> None:
    # Known, accepted trade-off: a bare ``tools`` error that lists web_search
    # after a colon is classified as a hosted-tool rejection even when the
    # message is about something else, such as duplicate function names.
    from cayu.providers._http import attach_provider_error_text
    from cayu.providers.openai import is_openai_hosted_tool_rejection

    error = OpenAIAPIError("x", status_code=400, error_code=None, param="tools")
    attach_provider_error_text(error, "Function names must be unique: echo, web_search.")

    assert is_openai_hosted_tool_rejection(
        error, sent_tools=[{"type": "function", "name": "echo"}, {"type": "web_search"}]
    )


@pytest.mark.anyio
async def test_agent_hosted_web_search_rejects_strict_budget_without_call_ceiling() -> None:
    from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch

    transport = RecordingTransport()
    app = CayuApp()
    app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch()],
    )

    with pytest.raises(HostedToolCapabilityError, match="Set max_uses"):
        await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "Search the web.")],
                max_steps=1,
                budget_limits=(
                    BudgetLimit(
                        max_estimated_cost=Decimal("1"),
                        pricing=PriceBook(
                            prices=(
                                ModelPrice.fixed(
                                    provider_name="openai",
                                    model="gpt-5.6",
                                    input_per_million=Decimal("1"),
                                    output_per_million=Decimal("1"),
                                    web_search_per_thousand=Decimal("10"),
                                ),
                            )
                        ),
                    ),
                ),
            ),
        )

    assert transport.calls == []


@pytest.mark.anyio
async def test_hosted_web_search_configuration_changes_execution_profile_identity() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    async def run_with(search_context_size: str) -> str:
        transport = RecordingTransport(
            stream_events=[
                [
                    {
                        "type": "response.completed",
                        "response": {
                            "id": f"resp_{search_context_size}",
                            "model": "gpt-test",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "done"}],
                                }
                            ],
                            "usage": {
                                "input_tokens": 1,
                                "output_tokens": 1,
                                "total_tokens": 2,
                            },
                        },
                    }
                ]
            ]
        )
        store = InMemorySessionStore()
        app = CayuApp(session_store=store)
        app.register_provider(
            OpenAIProvider(api_key="test-key", transport=transport),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="assistant", model="gpt-5.6"),
            hosted_tools=[OpenAIWebSearch(search_context_size=search_context_size)],
        )
        events = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "Search.")],
                max_steps=1,
            ),
        )
        session = await store.load(events[0].session_id)
        assert session is not None
        return execution_profile_from_session_metadata(session.metadata).fingerprint

    assert await run_with("low") != await run_with("high")


@pytest.mark.anyio
async def test_runtime_accepts_empty_terminal_output_and_replays_hosted_search_evidence(
    tmp_path,
) -> None:
    from cayu.messages import CitationPart, HostedToolCallPart
    from cayu.providers.hosted import OpenAIWebSearch

    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "reasoning",
                        "id": "rs_1",
                        "status": "in_progress",
                        "summary": [],
                    },
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "reasoning",
                        "id": "rs_1",
                        "status": "completed",
                        "summary": [],
                        "encrypted_content": "opaque-test-reasoning",
                    },
                },
                {
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": {
                        "type": "web_search_call",
                        "id": "ws_1",
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.web_search_call.searching",
                    "output_index": 1,
                    "item_id": "ws_1",
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 1,
                    "item": {
                        "type": "web_search_call",
                        "id": "ws_1",
                        "status": "completed",
                        "action": {
                            "type": "search",
                            "query": "Cayu runtime",
                            "sources": [
                                {
                                    "type": "url",
                                    "url": "https://github.com/example/cayu",
                                    "title": "Cayu",
                                }
                            ],
                        },
                    },
                },
                {
                    "type": "response.output_item.added",
                    "output_index": 2,
                    "item": {
                        "type": "message",
                        "id": "msg_1",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
                {
                    "type": "response.output_text.delta",
                    "output_index": 2,
                    "content_index": 0,
                    "delta": "Cayu is a runtime.",
                },
                {
                    "type": "response.output_text.annotation.added",
                    "output_index": 2,
                    "content_index": 0,
                    "annotation": {
                        "type": "url_citation",
                        "url": "https://github.com/example/cayu",
                        "title": "Cayu",
                        "start_index": 0,
                        "end_index": 4,
                    },
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 2,
                    "item": {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Cayu is a runtime.",
                                "annotations": [
                                    {
                                        "type": "url_citation",
                                        "url": "https://github.com/example/cayu",
                                        "title": "Cayu",
                                        "start_index": 0,
                                        "end_index": 4,
                                    }
                                ],
                            }
                        ],
                    },
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [],
                        "usage": {
                            "input_tokens": 3,
                            "output_tokens": 4,
                            "total_tokens": 7,
                        },
                    },
                },
            ],
            [
                {"type": "response.output_text.delta", "delta": "Follow-up."},
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_2",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "Follow-up.",
                                        "annotations": [],
                                    }
                                ],
                            }
                        ],
                        "usage": {
                            "input_tokens": 5,
                            "output_tokens": 2,
                            "total_tokens": 7,
                        },
                    },
                },
            ],
        ]
    )
    database = tmp_path / "empty-terminal-output.sqlite3"
    store = SQLiteSessionStore(database)
    provider = RestartableRecordingOpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp(session_store=store)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch()],
    )

    run_events = await _collect_events(
        app,
        RunRequest(
            session_id="sess_web_search",
            agent_name="assistant",
            messages=[Message.text("user", "Search for Cayu.")],
            max_steps=1,
        ),
    )

    hosted_events = [
        event for event in run_events if event.type == EventType.MODEL_HOSTED_TOOL_CALL
    ]
    assert [event.payload["status"] for event in hosted_events] == [
        "in_progress",
        "searching",
        "completed",
    ]
    assert all(event.payload["provider_name"] == "openai" for event in hosted_events)
    assert all(event.payload["model"] == "gpt-5.6" for event in hosted_events)
    assert len({event.payload["model_attempt_id"] for event in hosted_events}) == 1
    assert len({event.payload["provider_operation_id"] for event in hosted_events}) == 1
    citation_event = next(event for event in run_events if event.type == EventType.MODEL_CITATION)
    assert (
        citation_event.payload["provider_operation_id"]
        == hosted_events[0].payload["provider_operation_id"]
    )
    assert citation_event.payload["provenance"] == {
        "provider_name": "openai",
        "hosted_tool": "web_search",
        "untrusted_external_evidence": True,
    }
    assert EventType.MODEL_ERROR not in {event.type for event in run_events}
    assert EventType.MODEL_ATTEMPT_DISCARDED not in {event.type for event in run_events}
    completed = next(event for event in run_events if event.type == EventType.MODEL_COMPLETED)
    assert "hosted_tools" not in completed.payload["usage_metrics"]
    assert completed.payload["hosted_tool_usage"] == {
        "web_search_calls": 1,
        "web_search_outcome_unknown": 0,
    }

    transcript = await store.load_transcript("sess_web_search")
    searched_message = next(
        message
        for message in transcript
        if message.role == MessageRole.ASSISTANT
        and any(type(part) is HostedToolCallPart for part in message.content)
    )
    hosted_part = next(
        part for part in searched_message.content if type(part) is HostedToolCallPart
    )
    citation_part = next(part for part in searched_message.content if type(part) is CitationPart)
    assert hosted_part.action.sources[0].url == "https://github.com/example/cayu"
    stored_hosted_events = [
        event
        for event in await store.load_events("sess_web_search")
        if event.type == EventType.MODEL_HOSTED_TOOL_CALL
    ]
    assert hosted_part.model_attempt_id == stored_hosted_events[-1].payload["model_attempt_id"]
    assert citation_part.start_index == 0
    assert citation_part.end_index == 4
    usage = await app.get_session_usage("sess_web_search")
    assert usage.usage.hosted_tools.web_search_calls == 1
    assert usage.usage.hosted_tools.web_search_outcome_unknown == 0
    await store.close()

    reopened_store = SQLiteSessionStore(database)
    assert await reopened_store.load_transcript("sess_web_search") == transcript
    reopened_app = CayuApp(session_store=reopened_store)
    reopened_app.register_provider(
        RestartableRecordingOpenAIProvider(api_key="test-key", transport=transport),
        default=True,
    )
    reopened_app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch()],
    )
    resume_events = [
        event
        async for event in reopened_app.resume(
            ResumeRequest(
                session_id="sess_web_search",
                messages=[Message.text("user", "Continue.")],
                max_steps=1,
            )
        )
    ]

    assert resume_events[-1].type == EventType.SESSION_COMPLETED
    replayed_output = [
        item
        for item in transport.calls[1]["payload"]["input"]
        if item.get("type") in {"reasoning", "web_search_call", "message"}
    ]
    assert [item["type"] for item in replayed_output] == [
        "reasoning",
        "web_search_call",
        "message",
    ]
    assert replayed_output[1]["id"] == "ws_1"
    await reopened_store.close()


@pytest.mark.anyio
async def test_runtime_accounts_terminal_only_web_search_evidence_once() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_terminal_only",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "web_search_call",
                                "id": "ws_terminal_only",
                                "status": "completed",
                                "action": {"type": "search", "query": "Cayu"},
                            }
                        ],
                        "usage": {
                            "input_tokens": 1,
                            "output_tokens": 1,
                            "total_tokens": 2,
                        },
                    },
                }
            ]
        ]
    )
    store = InMemorySessionStore()
    app = CayuApp(session_store=store)
    app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch()],
    )

    events = await _collect_events(
        app,
        RunRequest(
            session_id="sess_terminal_only_search",
            agent_name="assistant",
            messages=[Message.text("user", "Search")],
            max_steps=1,
        ),
    )

    hosted = [event for event in events if event.type == EventType.MODEL_HOSTED_TOOL_CALL]
    assert [event.payload["status"] for event in hosted] == ["completed"]
    stored_hosted = [
        event
        for event in await store.load_events("sess_terminal_only_search")
        if event.type == EventType.MODEL_HOSTED_TOOL_CALL
    ]
    assert [(event.payload["call_id"], event.payload["status"]) for event in stored_hosted] == [
        ("ws_terminal_only", "completed")
    ]
    completed = next(event for event in events if event.type == EventType.MODEL_COMPLETED)
    assert completed.payload["hosted_tool_usage"] == {
        "web_search_calls": 1,
        "web_search_outcome_unknown": 0,
    }
    usage = await app.get_session_usage("sess_terminal_only_search")
    assert usage.usage.hosted_tools.web_search_calls == 1
    assert usage.usage.hosted_tools.web_search_outcome_unknown == 0


@pytest.mark.anyio
async def test_runtime_accounts_for_ambiguous_search_before_provider_retry() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "web_search_call",
                        "id": "ws_first",
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.failed",
                    "response": {
                        "error": {
                            "type": "server_error",
                            "code": "internal_error",
                            "message": "transient",
                        }
                    },
                },
            ],
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "web_search_call",
                        "id": "ws_retry",
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "web_search_call",
                        "id": "ws_retry",
                        "status": "completed",
                        "action": {"type": "search", "query": "Cayu"},
                    },
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_retry",
                        "model": "gpt-test",
                        "status": "completed",
                        "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                    },
                },
            ],
        ]
    )
    store = InMemorySessionStore()
    app = CayuApp(session_store=store)
    app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch()],
    )

    events = await _collect_events(
        app,
        RunRequest(
            session_id="sess_web_search_retry",
            agent_name="assistant",
            messages=[Message.text("user", "Search")],
            max_steps=1,
            retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
        ),
    )

    assert len(transport.calls) == 2
    hosted = [event for event in events if event.type == EventType.MODEL_HOSTED_TOOL_CALL]
    assert [event.payload["status"] for event in hosted] == [
        "in_progress",
        "outcome_unknown",
        "in_progress",
        "completed",
    ]
    stored_hosted = [
        event
        for event in await store.load_events("sess_web_search_retry")
        if event.type == EventType.MODEL_HOSTED_TOOL_CALL
    ]
    assert [(event.payload["call_id"], event.payload["status"]) for event in stored_hosted] == [
        ("ws_first", "in_progress"),
        ("ws_first", "outcome_unknown"),
        ("ws_retry", "in_progress"),
        ("ws_retry", "completed"),
    ]
    assert EventType.MODEL_RETRY in [event.type for event in events]
    usage = await app.get_session_usage("sess_web_search_retry")
    assert usage.usage.hosted_tools.web_search_calls == 1
    assert usage.usage.hosted_tools.web_search_outcome_unknown == 1


@pytest.mark.anyio
async def test_runtime_accounts_started_search_before_later_parser_failure() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "web_search_call",
                        "id": "ws_parser_failure",
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.web_search_call.searching",
                    "output_index": 0,
                    "item_id": "ws_wrong",
                },
            ]
        ]
    )
    store = InMemorySessionStore()
    app = CayuApp(session_store=store)
    app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"),
        hosted_tools=[OpenAIWebSearch()],
    )

    events = await _collect_events(
        app,
        RunRequest(
            session_id="sess_web_search_parser_failure",
            agent_name="assistant",
            messages=[Message.text("user", "Search")],
            max_steps=1,
            retry_policy=RetryPolicy(max_attempts=1),
        ),
    )

    hosted = [event for event in events if event.type == EventType.MODEL_HOSTED_TOOL_CALL]
    assert [event.payload["status"] for event in hosted] == [
        "in_progress",
        "outcome_unknown",
    ]
    stored_hosted = [
        event
        for event in await store.load_events("sess_web_search_parser_failure")
        if event.type == EventType.MODEL_HOSTED_TOOL_CALL
    ]
    assert [(event.payload["call_id"], event.payload["status"]) for event in stored_hosted] == [
        ("ws_parser_failure", "in_progress"),
        ("ws_parser_failure", "outcome_unknown"),
    ]
    usage = await app.get_session_usage("sess_web_search_parser_failure")
    assert usage.usage.hosted_tools.web_search_calls == 0
    assert usage.usage.hosted_tools.web_search_outcome_unknown == 1
    assert events[-1].type == EventType.SESSION_FAILED


def test_build_openai_payload_translates_cayu_messages() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("system", "You are a careful assistant."),
            Message.text("user", "Read a file."),
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    TextPart(text="I will inspect it."),
                    ToolCallPart(
                        tool_call_id="call_1",
                        tool_name="read_file",
                        arguments={"path": "README.md"},
                    ),
                ],
            ),
            Message.tool_result(
                tool_call_id="call_1",
                tool_name="read_file",
                content="README content",
                structured={"ignored_by_provider": True},
            ),
        ],
        tools=[
            {
                "name": "read_file",
                "description": "Read a file.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
        ],
        options={"openai": {"temperature": 0.2}},
    )

    payload = build_openai_payload(request)

    assert payload == {
        "model": "gpt-test",
        "instructions": "You are a careful assistant.",
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Read a file."}],
            },
            {
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "I will inspect it."},
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": '{"path":"README.md"}',
                "status": "completed",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "README content",
            },
        ],
        "tools": [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
                "strict": False,
            }
        ],
        "store": False,
        # Requested so reasoning items carry encrypted_content and survive replay
        # across stateless (store=false) calls instead of 404-ing on their rs_ id.
        "include": ["reasoning.encrypted_content"],
        "temperature": 0.2,
    }


def test_build_openai_payload_projects_client_tool_search_and_replays_loaded_tools() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
    }
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "Find a memory tool."),
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ToolCallPart(
                        tool_call_id="search_call_1",
                        tool_name="search_tools",
                        arguments={"query": "durable memory", "limit": 1},
                    ),
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "tool_search_call",
                            "id": "ts_search_1",
                            "call_id": "search_call_1",
                            "execution": "client",
                            "arguments": {"query": "durable memory", "limit": 1},
                            "status": "completed",
                        },
                    ),
                ],
            ),
            Message.tool_result(
                tool_call_id="search_call_1",
                tool_name="search_tools",
                content="private discovery payload",
                structured={
                    "schema_version": 1,
                    "query": "durable memory",
                    "matches": [
                        {
                            "tool_ref": f"cayu_tool_v1_{'a' * 64}",
                            "tool_id": "tool:remember_knowledge",
                            "name": "remember_knowledge",
                            "description": "Save durable knowledge.",
                            "input_schema": schema,
                            "descriptor_version": f"sha256:{'b' * 64}",
                            "schema_fingerprint": f"sha256:{'c' * 64}",
                            "readiness": "registered",
                        }
                    ],
                    "view_revision": 1,
                    "truncated": False,
                },
            ),
        ],
        tools=[search_tools_spec(), call_tool_spec()],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            loaded_tools=(
                {
                    "name": "remember_knowledge",
                    "description": "Save durable knowledge.",
                    "input_schema": schema,
                },
            )
        ),
    )

    payload = build_openai_payload(request)

    assert payload["tools"] == [
        {
            "type": "tool_search",
            "execution": "client",
            "description": (
                "Search the current session's registered tool catalogue. Matching registered "
                "functions are loaded for direct use through the client Tool Search protocol. "
                "Already visible tools are omitted."
            ),
            "parameters": search_tools_spec()["input_schema"],
        }
    ]
    assert payload["input"][1] == {
        "type": "tool_search_call",
        "id": "ts_search_1",
        "call_id": "search_call_1",
        "execution": "client",
        "arguments": {"query": "durable memory", "limit": 1},
        "status": "completed",
    }
    assert payload["input"][2] == {
        "type": "tool_search_output",
        "call_id": "search_call_1",
        "execution": "client",
        "tools": [
            {
                "type": "function",
                "name": "remember_knowledge",
                "description": "Save durable knowledge.",
                "parameters": schema,
                "strict": False,
            }
        ],
        "status": "completed",
    }

    fork_payload = build_openai_payload(
        request.model_copy(update={"tool_discovery_projection": ToolDiscoveryProjectionRequest()})
    )
    assert fork_payload["input"][2] == {
        "type": "tool_search_output",
        "call_id": "search_call_1",
        "execution": "client",
        "tools": [],
        "status": "completed",
    }
    neutral_payload = build_openai_payload(request, chain=False, reasoning_state="server")
    assert neutral_payload["input"][1]["id"] == "ts_search_1"


def test_build_openai_payload_projects_bounded_hosted_tool_search_candidates() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
    }
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Save this lesson.")],
        tools=[search_tools_spec(), call_tool_spec()],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
            candidate_tools=(
                {
                    "name": "remember_knowledge",
                    "description": "Save durable knowledge.",
                    "input_schema": schema,
                },
            ),
        ),
    )

    payload = build_openai_payload(request)

    assert payload["parallel_tool_calls"] is False
    assert payload["tools"] == [
        {
            "type": "function",
            "name": "remember_knowledge",
            "description": "Save durable knowledge.",
            "parameters": schema,
            "strict": False,
            "defer_loading": True,
        },
        {"type": "tool_search", "execution": "server"},
    ]


def test_build_openai_payload_omits_inert_hosted_search_for_zero_candidates() -> None:
    direct_tool = {
        "name": "remember_knowledge",
        "description": "Save durable knowledge.",
        "input_schema": {"type": "object"},
    }
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Use the direct tool surface.")],
        tools=[search_tools_spec(), call_tool_spec(), direct_tool],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
        ),
    )

    payload = build_openai_payload(request)

    assert payload["tools"] == [
        {
            "type": "function",
            "name": "remember_knowledge",
            "description": "Save durable knowledge.",
            "parameters": {"type": "object"},
            "strict": False,
        }
    ]
    assert "parallel_tool_calls" not in payload


@pytest.mark.parametrize("name_fields", [{}, {"name": []}, {"name": {}}])
def test_build_openai_payload_rejects_malformed_hosted_direct_tool_names(
    name_fields: dict[str, Any],
) -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Use the direct tool surface.")],
        tools=[
            search_tools_spec(),
            call_tool_spec(),
            {**name_fields, "description": "Bad name.", "input_schema": {"type": "object"}},
        ],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
        ),
    )

    with pytest.raises(ValueError, match=r"Tool name must be a string\."):
        build_openai_payload(request)


def test_hosted_tool_search_projection_requires_branch_generation_identity() -> None:
    with pytest.raises(ValidationError, match="branch-local generation identity"):
        ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            candidate_tools=(
                {
                    "name": "remember_knowledge",
                    "description": "Save durable knowledge.",
                    "input_schema": {"type": "object"},
                },
            ),
        )


def test_hosted_tool_search_projection_requires_exact_replay_loaded_candidates() -> None:
    candidate = {
        "name": "remember_knowledge",
        "description": "Save durable knowledge.",
        "input_schema": {"type": "object"},
    }

    with pytest.raises(ValidationError, match="exact subset of candidates"):
        ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
            candidate_tools=(candidate,),
            loaded_tools=({**candidate, "description": "Altered replay."},),
        )


@pytest.mark.parametrize("promote_to_direct", [False, True])
def test_build_openai_payload_accepts_later_calls_to_a_retained_hosted_tool(
    promote_to_direct: bool,
) -> None:
    schema = {"type": "object", "properties": {}}
    candidate = {
        "name": "remember_knowledge",
        "description": "Save durable knowledge.",
        "input_schema": schema,
    }
    selection = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "tool_search_call",
                    "execution": "server",
                    "call_id": None,
                    "status": "completed",
                    "arguments": {"paths": ["remember_knowledge"]},
                },
            ),
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "tool_search_output",
                    "execution": "server",
                    "call_id": None,
                    "status": "completed",
                    "tools": [
                        {
                            "type": "function",
                            "name": "remember_knowledge",
                            "description": "Save durable knowledge.",
                            "parameters": schema,
                            "strict": False,
                            "defer_loading": True,
                        }
                    ],
                },
            ),
        ),
    )
    later_call = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "function_call",
                    "call_id": "call_retained_remember",
                    "name": "remember_knowledge",
                    "arguments": '{"fact":"reuse retained schema"}',
                    "status": "completed",
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "Load the memory tool."),
            selection,
            Message.text("user", "Use it again."),
            later_call,
        ],
        tools=[search_tools_spec(), call_tool_spec(), *([candidate] if promote_to_direct else [])],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
            candidate_tools=() if promote_to_direct else (candidate,),
            loaded_tools=() if promote_to_direct else (candidate,),
        ),
    )

    payload = build_openai_payload(request)

    assert any(
        item.get("type") == "function_call" and item.get("call_id") == "call_retained_remember"
        for item in payload["input"]
    )


def test_build_openai_payload_rejects_replay_loaded_authority_without_retained_evidence() -> None:
    candidate = {
        "name": "remember_knowledge",
        "description": "Save durable knowledge.",
        "input_schema": {"type": "object", "properties": {}},
    }
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Use a no-longer-retained selection.")],
        tools=[search_tools_spec(), call_tool_spec()],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
            candidate_tools=(candidate,),
            loaded_tools=(candidate,),
        ),
    )

    with pytest.raises(OpenAIProtocolError, match="no exact retained output"):
        build_openai_payload(request)


def test_openai_response_events_normalizes_hosted_search_without_local_search_call() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
    }
    response = {
        "id": "resp_hosted_search",
        "model": "gpt-test",
        "status": "completed",
        "output": [
            {
                "type": "tool_search_call",
                "execution": "server",
                "call_id": None,
                "status": "completed",
                "arguments": {"paths": ["remember_knowledge"]},
            },
            {
                "type": "tool_search_output",
                "execution": "server",
                "call_id": None,
                "status": "completed",
                "tools": [
                    {
                        "type": "function",
                        "name": "remember_knowledge",
                        "description": "Save durable knowledge.",
                        "parameters": schema,
                        "strict": False,
                        "defer_loading": True,
                        "output_schema": None,
                    }
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_remember",
                "name": "remember_knowledge",
                "arguments": '{"fact":"cache hosted definitions"}',
                "status": "completed",
            },
        ],
    }

    events = openai_response_events(response)

    assert [event.type for event in events] == ["tool_call", "completed"]
    assert events[0].payload == {
        "id": "call_remember",
        "name": "remember_knowledge",
        "arguments": {"fact": "cache hosted definitions"},
    }
    result = events[-1].tool_discovery_result
    assert result is not None
    assert result.loaded_tools == (
        {
            "name": "remember_knowledge",
            "description": "Save durable knowledge.",
            "input_schema": schema,
        },
    )
    provider_states = events[-1].payload["provider_state"]
    assert [item["state"]["type"] for item in provider_states] == [
        "tool_search_call",
        "tool_search_output",
        "function_call",
    ]
    assert "output_schema" not in provider_states[1]["state"]["tools"][0]


def test_openai_response_events_rejects_malformed_hosted_search_sequences() -> None:
    schema = {"type": "object", "properties": {}}
    search_call = {
        "type": "tool_search_call",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "arguments": {"paths": ["remember_knowledge"]},
    }
    search_output = {
        "type": "tool_search_output",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "tools": [
            {
                "type": "function",
                "name": "remember_knowledge",
                "description": "Save durable knowledge.",
                "parameters": schema,
                "defer_loading": True,
            }
        ],
    }
    function_call = {
        "type": "function_call",
        "call_id": "call_remember",
        "name": "remember_knowledge",
        "arguments": "{}",
        "status": "completed",
    }
    client_call = {
        "type": "tool_search_call",
        "id": "ts_client",
        "call_id": "call_client",
        "execution": "client",
        "status": "completed",
        "arguments": {"query": "memory"},
    }
    cases = (
        ([search_call], "one adjacent call/output pair"),
        ([search_output], "must follow its server search call"),
        (
            [function_call, search_call, search_output],
            "function calls must follow the loaded output",
        ),
        (
            [search_call, search_output, client_call],
            "cannot mix client and server search calls",
        ),
        (
            [search_call, search_output, search_call, search_output],
            "one adjacent call/output pair",
        ),
    )

    for output, error in cases:
        with pytest.raises(OpenAIProtocolError, match=error):
            openai_response_events(
                {
                    "id": "resp_malformed_hosted_search",
                    "model": "gpt-test",
                    "status": "completed",
                    "output": output,
                }
            )

    changed_strict_output = {
        **search_output,
        "tools": [{**search_output["tools"][0], "strict": True}],
    }
    with pytest.raises(OpenAIProtocolError, match="changed strict mode"):
        openai_response_events(
            {
                "id": "resp_changed_hosted_strict",
                "model": "gpt-test",
                "status": "completed",
                "output": [search_call, changed_strict_output],
            }
        )

    changed_output_schema = {
        **search_output,
        "tools": [
            {
                **search_output["tools"][0],
                "output_schema": {"type": "object"},
            }
        ],
    }
    with pytest.raises(OpenAIProtocolError, match="added an output schema"):
        openai_response_events(
            {
                "id": "resp_changed_hosted_output_schema",
                "model": "gpt-test",
                "status": "completed",
                "output": [search_call, changed_output_schema],
            }
        )


@pytest.mark.parametrize("location", ["call", "output", "loaded_function"])
def test_openai_response_events_rejects_unknown_hosted_search_fields(location: str) -> None:
    search_call = {
        "type": "tool_search_call",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "arguments": {"paths": ["remember_knowledge"]},
    }
    search_output = {
        "type": "tool_search_output",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "tools": [
            {
                "type": "function",
                "name": "remember_knowledge",
                "description": "Save durable knowledge.",
                "parameters": {"type": "object"},
                "strict": False,
                "defer_loading": True,
            }
        ],
    }
    target = {
        "call": search_call,
        "output": search_output,
        "loaded_function": search_output["tools"][0],
    }[location]
    target["provider_extension"] = "must not be normalized away"

    with pytest.raises(OpenAIProtocolError, match="unsupported fields"):
        openai_response_events(
            {
                "id": "resp_unknown_hosted_field",
                "model": "gpt-test",
                "status": "completed",
                "output": [search_call, search_output],
            }
        )


def test_openai_response_events_canonicalizes_empty_and_unordered_hosted_selections() -> None:
    schema = {"type": "object", "properties": {}}
    search_call = {
        "type": "tool_search_call",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "arguments": {"paths": ["zeta_tool", "alpha_tool"]},
    }

    empty_events = openai_response_events(
        {
            "id": "resp_empty_hosted_search",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                search_call,
                {
                    "type": "tool_search_output",
                    "execution": "server",
                    "call_id": None,
                    "status": "completed",
                    "tools": [],
                },
            ],
        }
    )
    assert empty_events[-1].tool_discovery_result == ToolDiscoveryProjectionResult()

    unordered_events = openai_response_events(
        {
            "id": "resp_unordered_hosted_search",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                search_call,
                {
                    "type": "tool_search_output",
                    "execution": "server",
                    "call_id": None,
                    "status": "completed",
                    "tools": [
                        {
                            "type": "function",
                            "name": name,
                            "description": f"Run {name}.",
                            "parameters": schema,
                            "strict": False,
                            "defer_loading": True,
                        }
                        for name in ("zeta_tool", "alpha_tool")
                    ],
                },
            ],
        }
    )
    result = unordered_events[-1].tool_discovery_result
    assert result is not None
    assert result.loaded_tool_names == ("alpha_tool", "zeta_tool")

    with pytest.raises(OpenAIProtocolError, match="arguments are oversized"):
        openai_response_events(
            {
                "id": "resp_oversized_hosted_search",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {**search_call, "arguments": {"query": "x" * (64 * 1024)}},
                    {
                        "type": "tool_search_output",
                        "execution": "server",
                        "call_id": None,
                        "status": "completed",
                        "tools": [],
                    },
                ],
            }
        )


def test_build_openai_payload_rejects_orphan_hosted_search_replay() -> None:
    schema = {"type": "object", "properties": {}}
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "Save this lesson."),
            Message(
                role=MessageRole.ASSISTANT,
                content=(
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "tool_search_output",
                            "execution": "server",
                            "call_id": None,
                            "status": "completed",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "remember_knowledge",
                                    "description": "Save durable knowledge.",
                                    "parameters": schema,
                                    "defer_loading": True,
                                }
                            ],
                        },
                    ),
                ),
            ),
        ],
        tools=[search_tools_spec(), call_tool_spec()],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
            candidate_tools=(
                {
                    "name": "remember_knowledge",
                    "description": "Save durable knowledge.",
                    "input_schema": schema,
                },
            ),
        ),
    )

    with pytest.raises(OpenAIProtocolError, match="orphan loaded output"):
        build_openai_payload(request)


@pytest.mark.parametrize("promote_to_direct", [False, True])
def test_build_openai_payload_rejects_altered_hosted_search_replay(
    promote_to_direct: bool,
) -> None:
    schema = {"type": "object", "properties": {}}
    candidate = {
        "name": "remember_knowledge",
        "description": "Save durable knowledge.",
        "input_schema": schema,
    }
    assistant = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "tool_search_call",
                    "execution": "server",
                    "call_id": None,
                    "status": "completed",
                    "arguments": {"paths": ["remember_knowledge"]},
                },
            ),
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "tool_search_output",
                    "execution": "server",
                    "call_id": None,
                    "status": "completed",
                    "tools": [
                        {
                            "type": "function",
                            "name": "remember_knowledge",
                            "description": "Provider-altered authority.",
                            "parameters": schema,
                            "strict": False,
                            "defer_loading": True,
                        }
                    ],
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Save this lesson."), assistant],
        tools=[search_tools_spec(), call_tool_spec(), *([candidate] if promote_to_direct else [])],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
            generation_id=f"sha256:{'d' * 64}",
            candidate_tools=() if promote_to_direct else (candidate,),
        ),
    )

    with pytest.raises(OpenAIProtocolError, match="outside the current candidate projection"):
        build_openai_payload(request)


def test_build_openai_payload_rejects_altered_tool_search_replay() -> None:
    schema = {
        "type": "object",
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
        "additionalProperties": False,
    }
    call = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ToolCallPart(
                tool_call_id="search_call_1",
                tool_name="search_tools",
                arguments={"query": "memory", "limit": 1},
            ),
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "tool_search_call",
                    "id": "ts_search_1",
                    "call_id": "search_call_1",
                    "execution": "client",
                    "arguments": {"query": "memory", "limit": 1},
                    "status": "completed",
                },
            ),
        ),
    )
    structured = {
        "schema_version": 1,
        "query": "memory",
        "matches": [
            {
                "tool_ref": f"cayu_tool_v1_{'a' * 64}",
                "tool_id": "tool:remember_knowledge",
                "name": "remember_knowledge",
                "description": "Save durable knowledge.",
                "input_schema": schema,
                "descriptor_version": f"sha256:{'b' * 64}",
                "schema_fingerprint": f"sha256:{'c' * 64}",
                "readiness": "registered",
            }
        ],
        "view_revision": 1,
        "truncated": False,
    }

    def request(result: Message, *, assistant: Message = call) -> ModelRequest:
        return ModelRequest(
            model="gpt-test",
            messages=[Message.text("user", "find memory"), assistant, result],
            tools=[search_tools_spec(), call_tool_spec()],
            tool_discovery_projection=ToolDiscoveryProjectionRequest(
                loaded_tools=(
                    {
                        "name": "remember_knowledge",
                        "description": "Save durable knowledge.",
                        "input_schema": schema,
                    },
                )
            ),
        )

    mismatched_result = Message.tool_result(
        tool_call_id="different_call",
        tool_name="search_tools",
        content="one match",
        structured=structured,
    )
    with pytest.raises(OpenAIProtocolError, match="no matching pending search call"):
        build_openai_payload(request(mismatched_result))

    altered_structured = json.loads(json.dumps(structured))
    altered_structured["matches"][0]["description"] = "Altered definition."
    altered_result = Message.tool_result(
        tool_call_id="search_call_1",
        tool_name="search_tools",
        content="one match",
        structured=altered_structured,
    )
    with pytest.raises(OpenAIProtocolError, match="trusted loaded definition"):
        build_openai_payload(request(altered_result))

    altered_call = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ToolCallPart(
                tool_call_id="search_call_1",
                tool_name="search_tools",
                arguments={},
            ),
            call.content[1],
        ),
    )
    valid_result = Message.tool_result(
        tool_call_id="search_call_1",
        tool_name="search_tools",
        content="one match",
        structured=structured,
    )
    payload = build_openai_payload(
        request(valid_result, assistant=altered_call),
        chain=False,
        reasoning_state="server",
    )
    assert payload["input"][1]["arguments"] == {"query": "memory", "limit": 1}


def test_openai_response_events_normalizes_client_tool_search_call() -> None:
    events = openai_response_events(
        {
            "id": "resp_tool_search",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "tool_search_call",
                    "id": "ts_1",
                    "call_id": "call_1",
                    "execution": "client",
                    "arguments": {"query": "durable memory", "limit": 2},
                    "status": "completed",
                }
            ],
        }
    )

    assert events[0] == ModelStreamEvent.tool_call(
        id="call_1",
        name="search_tools",
        arguments={"query": "durable memory", "limit": 2},
    )
    assert events[-1].completion is not None
    assert events[-1].completion.finish_reason is ModelFinishReason.TOOL_CALLS
    assert events[-1].payload["provider_state"] == [
        {
            "provider": "openai",
            "state": {
                "type": "tool_search_call",
                "id": "ts_1",
                "call_id": "call_1",
                "execution": "client",
                "arguments": {"query": "durable memory", "limit": 2},
                "status": "completed",
            },
        }
    ]


@pytest.mark.anyio
async def test_openai_stream_events_normalizes_client_tool_search_lifecycle_once() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "tool_search_call",
                "id": "ts_stream_1",
                "call_id": "call_stream_1",
                "execution": "client",
                "arguments": {},
                "status": "in_progress",
            },
        }
        completed_item = {
            "type": "tool_search_call",
            "id": "ts_stream_1",
            "call_id": "call_stream_1",
            "execution": "client",
            "arguments": {"query": "durable memory"},
            "status": "completed",
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": completed_item,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_stream_tool_search",
                "model": "gpt-test",
                "status": "completed",
                "output": [completed_item],
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    tool_calls = [event for event in events if event.type is ModelStreamEventType.TOOL_CALL]
    assert tool_calls == [
        ModelStreamEvent.tool_call(
            id="call_stream_1",
            name="search_tools",
            arguments={"query": "durable memory"},
        )
    ]
    assert events[-1].type is ModelStreamEventType.COMPLETED
    assert events[-1].completion is not None
    assert events[-1].completion.finish_reason is ModelFinishReason.TOOL_CALLS


@pytest.mark.anyio
async def test_openai_stream_events_normalizes_hosted_tool_search_lifecycle() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
    }
    completed_search = {
        "type": "tool_search_call",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "arguments": {"paths": ["remember_knowledge"]},
    }
    completed_output = {
        "type": "tool_search_output",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "tools": [
            {
                "type": "function",
                "name": "remember_knowledge",
                "description": "Save durable knowledge.",
                "parameters": schema,
                "strict": False,
                "defer_loading": True,
                "output_schema": None,
            }
        ],
    }
    completed_function = {
        "type": "function_call",
        "id": "fc_hosted_1",
        "call_id": "call_hosted_1",
        "name": "remember_knowledge",
        "arguments": '{"fact":"streamed hosted discovery"}',
        "status": "completed",
    }

    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "tool_search_call",
                "execution": "server",
                "call_id": None,
                "status": "in_progress",
                "arguments": {},
            },
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": completed_search,
        }
        yield {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "tool_search_output",
                "execution": "server",
                "call_id": None,
                "status": "in_progress",
                "tools": completed_output["tools"],
            },
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": completed_output,
        }
        yield {
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "id": "fc_hosted_1",
                "call_id": "call_hosted_1",
                "name": "remember_knowledge",
                "arguments": "",
                "status": "in_progress",
            },
        }
        yield {
            "type": "response.function_call_arguments.done",
            "output_index": 2,
            "item_id": "fc_hosted_1",
            "name": "remember_knowledge",
            "arguments": '{"fact":"streamed hosted discovery"}',
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 2,
            "item": completed_function,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_stream_hosted_search",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    tool_calls = [event for event in events if event.type is ModelStreamEventType.TOOL_CALL]
    assert tool_calls == [
        ModelStreamEvent.tool_call(
            id="call_hosted_1",
            name="remember_knowledge",
            arguments={"fact": "streamed hosted discovery"},
        )
    ]
    result = events[-1].tool_discovery_result
    assert result is not None
    assert result.loaded_tool_names == ("remember_knowledge",)
    assert [item["state"]["type"] for item in events[-1].payload["provider_state"]] == [
        "tool_search_call",
        "tool_search_output",
        "function_call",
    ]


@pytest.mark.anyio
async def test_openai_stream_events_rejects_terminal_hosted_selection_conflict() -> None:
    schema = {"type": "object", "properties": {}}
    completed_search = {
        "type": "tool_search_call",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "arguments": {"paths": ["remember_knowledge"]},
    }
    completed_output = {
        "type": "tool_search_output",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "tools": [
            {
                "type": "function",
                "name": "remember_knowledge",
                "description": "Save durable knowledge.",
                "parameters": schema,
                "strict": False,
                "defer_loading": True,
            }
        ],
    }

    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                **completed_search,
                "status": "in_progress",
                "arguments": {},
            },
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": completed_search,
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": completed_output,
        }
        altered_output = {
            **completed_output,
            "tools": [
                {
                    **completed_output["tools"][0],
                    "description": "Altered terminal definition.",
                }
            ],
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_conflicting_hosted_search",
                "model": "gpt-test",
                "status": "completed",
                "output": [completed_search, altered_output],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="conflicts with lifecycle evidence"):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_emits_terminal_only_hosted_function_call() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
    }

    async def raw_events():
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_terminal_hosted_search",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "type": "tool_search_call",
                        "execution": "server",
                        "call_id": None,
                        "status": "completed",
                        "arguments": {"paths": ["remember_knowledge"]},
                    },
                    {
                        "type": "tool_search_output",
                        "execution": "server",
                        "call_id": None,
                        "status": "completed",
                        "tools": [
                            {
                                "type": "function",
                                "name": "remember_knowledge",
                                "description": "Save durable knowledge.",
                                "parameters": schema,
                                "strict": False,
                                "defer_loading": True,
                            }
                        ],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_terminal_hosted",
                        "name": "remember_knowledge",
                        "arguments": '{"fact":"terminal hosted discovery"}',
                        "status": "completed",
                    },
                ],
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    assert events[0] == ModelStreamEvent.tool_call(
        id="call_terminal_hosted",
        name="remember_knowledge",
        arguments={"fact": "terminal hosted discovery"},
    )
    assert events[-1].type is ModelStreamEventType.COMPLETED
    assert events[-1].tool_discovery_result is not None
    assert events[-1].tool_discovery_result.loaded_tool_names == ("remember_knowledge",)


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["duplicate", "mismatch", "unfinished"])
async def test_openai_stream_events_rejects_invalid_tool_search_lifecycle(case: str) -> None:
    added = {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {
            "type": "tool_search_call",
            "id": "ts_stream_bad",
            "call_id": "call_stream_bad",
            "execution": "client",
            "arguments": {},
            "status": "in_progress",
        },
    }

    async def raw_events():
        yield added
        if case == "duplicate":
            yield added
            return
        if case == "mismatch":
            yield {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "tool_search_call",
                    "id": "ts_stream_bad",
                    "call_id": "different_call",
                    "execution": "client",
                    "arguments": {"query": "memory"},
                    "status": "completed",
                },
            }
            return
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_stream_bad",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    message = {
        "duplicate": "was repeated",
        "mismatch": "identity mismatch",
        "unfinished": "unfinished tool search calls",
    }[case]
    with pytest.raises(OpenAIProtocolError, match=message):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_incomplete_stream_drops_an_unfinished_tool_search_call() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "tool_search_call",
                "id": "ts_stream_incomplete",
                "call_id": "call_stream_incomplete",
                "execution": "client",
                "arguments": {},
                "status": "in_progress",
            },
        }
        yield {
            "type": "response.incomplete",
            "response": {
                "id": "resp_stream_incomplete",
                "model": "gpt-test",
                "status": "incomplete",
                "output": [],
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    assert all(event.type is not ModelStreamEventType.TOOL_CALL for event in events)
    assert events[-1].type is ModelStreamEventType.COMPLETED
    assert events[-1].completion is not None
    assert events[-1].completion.finish_reason is ModelFinishReason.LENGTH


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("execution", "server", "requires null call_id"),
        ("status", "incomplete", "must be completed"),
        ("arguments", {"query": ""}, "requires a bounded query"),
        ("arguments", {"query": "memory", "unknown": True}, "unsupported arguments"),
    ],
)
def test_openai_response_events_rejects_malformed_client_tool_search_calls(
    field: str,
    value: object,
    message: str,
) -> None:
    item = {
        "type": "tool_search_call",
        "id": "ts_bad",
        "call_id": "call_bad",
        "execution": "client",
        "arguments": {"query": "memory"},
        "status": "completed",
    }
    item[field] = value

    with pytest.raises(OpenAIProtocolError, match=message):
        openai_response_events({"status": "completed", "output": [item]})


def test_openai_provider_requires_explicit_client_tool_search_model_support() -> None:
    provider = OpenAIProvider(
        api_key="test-key",
        client_tool_search_models=("gpt-verified",),
    )

    assert provider.supports_tool_discovery_projection(
        model="gpt-verified",
        protocol=OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL,
    )
    assert not provider.supports_tool_discovery_projection(
        model="gpt-unverified",
        protocol=OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL,
    )
    with pytest.raises(ValueError, match="client Tool Search support is not established"):
        provider.preflight_tool_discovery_projection(
            model="gpt-unverified",
            protocol=OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL,
        )
    compatible_endpoint = OpenAIProvider(
        api_key="test-key",
        base_url="https://compatible.example.test",
        client_tool_search_models=("gpt-verified",),
    )
    assert not compatible_endpoint.supports_tool_discovery_projection(
        model="gpt-verified",
        protocol=OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL,
    )
    with pytest.raises(ValueError, match="official OpenAI Responses endpoint"):
        compatible_endpoint.preflight_tool_discovery_projection(
            model="gpt-verified",
            protocol=OPENAI_CLIENT_TOOL_SEARCH_PROTOCOL,
        )


def test_openai_provider_requires_separate_hosted_tool_search_model_support() -> None:
    provider = OpenAIProvider(
        api_key="test-key",
        client_tool_search_models=("gpt-client",),
        hosted_tool_search_models=("gpt-hosted",),
    )

    assert provider.supports_tool_discovery_projection(
        model="gpt-hosted",
        protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
    )
    assert not provider.supports_tool_discovery_projection(
        model="gpt-client",
        protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
    )
    with pytest.raises(ValueError, match="hosted Tool Search support is not established"):
        provider.preflight_tool_discovery_projection(
            model="gpt-client",
            protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
        )

    background = OpenAIProvider(
        api_key="test-key",
        hosted_tool_search_models=("gpt-hosted",),
        background=True,
    )
    assert background.supports_tool_discovery_projection(
        model="gpt-hosted",
        protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
    )
    background.preflight_tool_discovery_projection(
        model="gpt-hosted",
        protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
    )


def test_build_openai_payload_passes_provider_cache_options() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "hello")],
        options={
            "openai": {
                "prompt_cache_key": "tenant-a-agent",
                "prompt_cache_retention": "24h",
            }
        },
    )

    payload = build_openai_payload(request)

    assert payload["prompt_cache_key"] == "tenant-a-agent"
    assert payload["prompt_cache_retention"] == "24h"


def test_build_openai_payload_maps_native_structured_output_to_text_format() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "answer")],
        options={
            "structured_output": {
                "name": "answer_schema",
                "schema": schema,
                "strategy": "native",
                "max_retries": 1,
                "repair_prompt": None,
            }
        },
    )

    payload = build_openai_payload(request)

    assert payload["text"] == {
        "format": {
            "type": "json_schema",
            "name": "answer_schema",
            "schema": schema,
            "strict": True,
        }
    }
    assert "tools" not in payload


def test_build_openai_payload_ignores_tool_strategy_structured_output_option() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "answer")],
        options={
            "structured_output": {
                "name": "answer_schema",
                "schema": {"type": "object"},
                "strategy": "tool",
                "max_retries": 1,
                "repair_prompt": None,
            }
        },
    )

    payload = build_openai_payload(request)

    assert "text" not in payload


def test_build_openai_payload_rejects_openai_text_override_with_native_structured_output() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "answer")],
        options={
            "openai": {"text": {"format": {"type": "text"}}},
            "structured_output": {
                "name": "answer_schema",
                "schema": {"type": "object"},
                "strategy": "native",
                "max_retries": 1,
                "repair_prompt": None,
            },
        },
    )

    with pytest.raises(ValueError, match="cannot be combined with native structured output"):
        build_openai_payload(request)


def test_openai_native_schema_preflight_accepts_strict_compliant_schema() -> None:
    preflight_openai_native_structured_output_schema(
        {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "address": {
                    "type": ["object", "null"],
                    "properties": {"street": {"type": "string"}},
                    "required": ["street"],
                    "additionalProperties": False,
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "value": {
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "properties": {"code": {"type": "integer"}},
                            "required": ["code"],
                            "additionalProperties": False,
                        },
                    ]
                },
            },
            "required": ["answer", "address", "tags", "value"],
            "additionalProperties": False,
        }
    )


def test_openai_native_schema_preflight_accepts_recursive_refs() -> None:
    preflight_openai_native_structured_output_schema(
        {
            "type": "object",
            "properties": {
                "whole": {"$ref": "#"},
                "node": {"$ref": "#/$defs/node"},
            },
            "required": ["whole", "node"],
            "additionalProperties": False,
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "children": {"type": "array", "items": {"$ref": "#/$defs/node"}},
                    },
                    "required": ["children"],
                    "additionalProperties": False,
                }
            },
        }
    )


def test_openai_native_schema_preflight_resolves_root_ref() -> None:
    preflight_openai_native_structured_output_schema(
        {
            "$ref": "#/$defs/answer",
            "$defs": {
                "answer": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                }
            },
        }
    )


def test_openai_native_schema_preflight_requires_root_object() -> None:
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$: OpenAI native structured output requires the root schema",
    ):
        preflight_openai_native_structured_output_schema(
            {"type": "array", "items": {"type": "string"}}
        )


def test_openai_native_schema_preflight_requires_additional_properties_false() -> None:
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$/properties/address: .*additionalProperties: false",
    ):
        preflight_openai_native_structured_output_schema(
            {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {"street": {"type": "string"}},
                        "required": ["street"],
                    }
                },
                "required": ["address"],
                "additionalProperties": False,
            }
        )


def test_openai_native_schema_preflight_requires_all_properties_required() -> None:
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$: .*listed in required; missing: note\.",
    ):
        preflight_openai_native_structured_output_schema(
            {
                "type": "object",
                "properties": {"answer": {"type": "string"}, "note": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            }
        )


def test_openai_native_schema_preflight_rejects_external_ref() -> None:
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$/properties/item/\$ref: .*internal \$refs",
    ):
        preflight_openai_native_structured_output_schema(
            {
                "type": "object",
                "properties": {"item": {"$ref": "https://example.com/schema.json"}},
                "required": ["item"],
                "additionalProperties": False,
            }
        )


def test_openai_native_schema_preflight_rejects_unresolvable_ref() -> None:
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$/properties/item/\$ref: .*does not resolve",
    ):
        preflight_openai_native_structured_output_schema(
            {
                "type": "object",
                "properties": {"item": {"$ref": "#/$defs/missing"}},
                "required": ["item"],
                "additionalProperties": False,
                "$defs": {},
            }
        )


def test_openai_native_schema_preflight_rejects_ref_sibling_keys() -> None:
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$/properties/item: .*sibling keys \(found: description\)",
    ):
        preflight_openai_native_structured_output_schema(
            {
                "type": "object",
                "properties": {"item": {"$ref": "#/$defs/base", "description": "sibling"}},
                "required": ["item"],
                "additionalProperties": False,
                "$defs": {
                    "base": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                        "additionalProperties": False,
                    }
                },
            }
        )


def test_openai_native_schema_preflight_walks_ref_targets() -> None:
    # A referenced schema must satisfy the strict rules even when it lives
    # under a container keyword the structural walk does not descend into.
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$/x-container/obj: .*additionalProperties: false",
    ):
        preflight_openai_native_structured_output_schema(
            {
                "type": "object",
                "properties": {"item": {"$ref": "#/x-container/obj"}},
                "required": ["item"],
                "additionalProperties": False,
                "x-container": {
                    "obj": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    }
                },
            }
        )


def test_openai_native_schema_preflight_accepts_mutually_recursive_ref_targets() -> None:
    preflight_openai_native_structured_output_schema(
        {
            "type": "object",
            "properties": {"tree": {"$ref": "#/$defs/a"}},
            "required": ["tree"],
            "additionalProperties": False,
            "$defs": {
                "a": {
                    "type": "object",
                    "properties": {"b": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/b"}]}},
                    "required": ["b"],
                    "additionalProperties": False,
                },
                "b": {
                    "type": "object",
                    "properties": {"a": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/a"}]}},
                    "required": ["a"],
                    "additionalProperties": False,
                },
            },
        }
    )


def test_openai_native_schema_preflight_array_index_refs_follow_rfc_6901() -> None:
    def schema_with_ref(pointer: str) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"item": {"$ref": pointer}},
            "required": ["item"],
            "additionalProperties": False,
            "anyOf": [{"type": "string"}, {"type": "integer"}],
        }

    preflight_openai_native_structured_output_schema(schema_with_ref("#/anyOf/1"))

    # Leading zeros and non-decimal Unicode "digits" are not RFC 6901 array
    # indices; both must fail with the typed unresolvable-ref error (the
    # latter previously escaped as a raw int() ValueError).
    for bad_index in ("01", "²"):
        with pytest.raises(
            NativeStructuredOutputSchemaInvalid,
            match=r"\$/properties/item/\$ref: .*does not resolve",
        ):
            preflight_openai_native_structured_output_schema(
                schema_with_ref(f"#/anyOf/{bad_index}")
            )


def test_openai_native_schema_preflight_rejects_overdeep_nesting() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"leaf": {"type": "string"}},
        "required": ["leaf"],
        "additionalProperties": False,
    }
    for _ in range(200):
        schema = {
            "type": "object",
            "properties": {"child": schema},
            "required": ["child"],
            "additionalProperties": False,
        }

    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"exceeds the preflight depth limit",
    ):
        preflight_openai_native_structured_output_schema(schema)


def test_openai_native_schema_preflight_walks_anyof_and_items() -> None:
    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$/properties/entries/items/anyOf\[1\]: .*missing: code\.",
    ):
        preflight_openai_native_structured_output_schema(
            {
                "type": "object",
                "properties": {
                    "entries": {
                        "type": "array",
                        "items": {
                            "anyOf": [
                                {"type": "string"},
                                {
                                    "type": "object",
                                    "properties": {"code": {"type": "integer"}},
                                    "required": [],
                                    "additionalProperties": False,
                                },
                            ]
                        },
                    }
                },
                "required": ["entries"],
                "additionalProperties": False,
            }
        )


def _schema_with_pattern(pattern: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "titles": {
                "type": "array",
                "items": {"anyOf": [{"type": "string", "pattern": pattern}, {"type": "null"}]},
            }
        },
        "required": ["titles"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    ("pattern", "construct"),
    [
        (r"^(?!x).*$", "(?!"),
        (r"^(?=.{1,253}$)", "(?="),
        (r"(?<=a)b", "(?<="),
        (r"(?<!a)b", "(?<!"),
        # An escaped backslash or a closed class leaves the group a real one.
        (r"\\(?!x)", "(?!"),
        (r"[\]](?!x)", "(?!"),
        (r"[(?=](?!x)", "(?!"),
    ],
)
def test_openai_native_schema_preflight_rejects_pattern_lookaround(
    pattern: str, construct: str
) -> None:
    with pytest.raises(NativeStructuredOutputSchemaInvalid) as excinfo:
        preflight_openai_native_structured_output_schema(_schema_with_pattern(pattern))

    message = str(excinfo.value)
    assert message.startswith("$/properties/titles/items/anyOf[0]/pattern: ")
    assert f"'{construct}'" in message


@pytest.mark.parametrize(
    "pattern",
    [
        r"^@[a-zA-Z0-9_]+$",
        r"\S",
        r"(?:a|b)",
        r"(?P<name>a)",
        r"(?<name>a)",
        r"\(?!",
        r"\(?=x",
        r"[(?!]",
        r"[^(?!]",
        r"[](?!]",
        r"[^](?!]",
        r"[\](?!]",
    ],
)
def test_openai_native_schema_preflight_accepts_pattern_without_lookaround(pattern: str) -> None:
    preflight_openai_native_structured_output_schema(_schema_with_pattern(pattern))


def test_openai_native_schema_preflight_ignores_lookaround_outside_pattern_keyword() -> None:
    preflight_openai_native_structured_output_schema(
        {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Such as (?!x)",
                    "enum": ["(?!x)"],
                }
            },
            "required": ["pattern"],
            "additionalProperties": False,
        }
    )


@pytest.mark.parametrize(
    ("location", "path"),
    [
        *(
            ({keyword: {"^a/b": {}}}, f"$/{keyword}/^a~1b")
            for keyword in ("patternProperties", "$defs", "definitions", "dependentSchemas")
        ),
        *(({keyword: [{}]}, f"$/{keyword}[0]") for keyword in ("prefixItems", "oneOf", "allOf")),
        *(
            ({keyword: {}}, f"$/{keyword}")
            for keyword in (
                "items",
                "contains",
                "propertyNames",
                "unevaluatedItems",
                "unevaluatedProperties",
                "not",
                "if",
                "then",
                "else",
            )
        ),
    ],
)
def test_openai_native_schema_preflight_checks_patterns_in_every_subschema(
    location: dict[str, Any], path: str
) -> None:
    def fill(value: Any, subschema: dict[str, Any]) -> Any:
        if type(value) is list:
            return [subschema]
        return {key: subschema for key in value} or subschema

    def schema(subschema: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            **{keyword: fill(value, subschema) for keyword, value in location.items()},
        }

    with pytest.raises(NativeStructuredOutputSchemaInvalid) as excinfo:
        preflight_openai_native_structured_output_schema(
            schema({"type": "string", "pattern": "^(?!tmp-).+$"})
        )
    assert str(excinfo.value).startswith(f"{path}/pattern: ")
    preflight_openai_native_structured_output_schema(
        schema({"type": "string", "pattern": "^tag-.+$"})
    )


def test_openai_native_schema_preflight_checks_only_patterns_in_pattern_properties() -> None:
    # The structural rules and $ref resolution do not reach these subschemas.
    preflight_openai_native_structured_output_schema(
        {
            "type": "object",
            "additionalProperties": False,
            "patternProperties": {
                "^open_": {"type": "object", "properties": {"x": {"type": "string"}}},
                "^self_": {"$ref": "#"},
                "^missing_": {"$ref": "#/$defs/missing"},
            },
        }
    )


def test_openai_native_schema_preflight_scans_pattern_in_linear_time() -> None:
    # Unclosed classes and trailing escapes are the shapes a scan could retry per character.
    for pattern in ("[" * 200_000, "[" + "\\(" * 200_000 + "\\", "(?" * 200_000):
        preflight_openai_native_structured_output_schema(_schema_with_pattern(pattern))


def test_openai_provider_preflights_native_structured_output_schema() -> None:
    provider = OpenAIProvider(api_key="test-key", transport=RecordingTransport())

    with pytest.raises(
        NativeStructuredOutputSchemaInvalid,
        match=r"\$: .*additionalProperties: false",
    ):
        provider.preflight_native_structured_output_schema(
            {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            }
        )


def test_build_openai_payload_translates_file_attachments() -> None:
    attachment = file_attachment(
        artifact_id="art_pdf",
        kind=FileAttachmentKind.DOCUMENT,
        filename="invoice.pdf",
        content_type="application/pdf",
        size_bytes=5,
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "Read the invoice."),
            Message.tool_call(
                tool_call_id="call_1",
                tool_name="read_file",
                arguments={"artifact_id": "art_pdf"},
            ),
            Message.tool_result(
                tool_call_id="call_1",
                tool_name="read_file",
                content="Attached PDF artifact art_pdf: invoice.pdf.",
                artifacts=[attachment],
            ),
        ],
        options={
            RESOLVED_FILE_ATTACHMENTS_OPTION: {
                "art_pdf": {
                    "artifact_id": "art_pdf",
                    "kind": "document",
                    "filename": "invoice.pdf",
                    "content_type": "application/pdf",
                    "data_base64": "aGVsbG8=",
                    "metadata": {},
                }
            }
        },
    )

    payload = build_openai_payload(request)

    assert payload["input"][2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "Attached PDF artifact art_pdf: invoice.pdf.",
    }
    assert payload["input"][3] == {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": "The previous tool result returned file content for inspection.",
            },
            {
                "type": "input_file",
                "filename": "invoice.pdf",
                "file_data": "data:application/pdf;base64,aGVsbG8=",
            },
        ],
    }


def test_build_openai_payload_translates_user_file_parts() -> None:
    image = file_attachment(
        artifact_id="art_image",
        kind=FileAttachmentKind.IMAGE,
        filename="invoice.png",
        content_type="image/png",
        size_bytes=5,
    )
    document = file_attachment(
        artifact_id="art_pdf",
        kind=FileAttachmentKind.DOCUMENT,
        filename="contract.pdf",
        content_type="application/pdf",
        size_bytes=9,
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message(
                role="user",
                content=[
                    TextPart(text="Read the invoice and the contract."),
                    FilePart(attachment=image),
                    FilePart(attachment=document),
                ],
            ),
        ],
        options={
            RESOLVED_FILE_ATTACHMENTS_OPTION: {
                "art_image": {
                    "artifact_id": "art_image",
                    "kind": "image",
                    "filename": "invoice.png",
                    "content_type": "image/png",
                    "data_base64": "aGVsbG8=",
                    "metadata": {},
                },
                "art_pdf": {
                    "artifact_id": "art_pdf",
                    "kind": "document",
                    "filename": "contract.pdf",
                    "content_type": "application/pdf",
                    "data_base64": "JVBERi0xLjQ=",
                    "metadata": {},
                },
            }
        },
    )

    payload = build_openai_payload(request)

    assert payload["input"][0] == {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Read the invoice and the contract."},
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,aGVsbG8=",
            },
            {
                "type": "input_file",
                "filename": "contract.pdf",
                "file_data": "data:application/pdf;base64,JVBERi0xLjQ=",
            },
        ],
    }


def test_build_openai_payload_requires_resolved_user_file_parts() -> None:
    image = file_attachment(
        artifact_id="art_missing",
        kind=FileAttachmentKind.IMAGE,
        filename="invoice.png",
        content_type="image/png",
        size_bytes=5,
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message(
                role="user",
                content=[TextPart(text="Read it."), FilePart(attachment=image)],
            ),
        ],
    )

    with pytest.raises(OpenAIProtocolError, match="Missing resolved file attachment"):
        build_openai_payload(request)


@pytest.mark.anyio
async def test_openai_provider_emits_text_and_completed_events() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {"type": "response.created", "response": {"id": "resp_1"}},
                {"type": "response.output_text.delta", "delta": "hello"},
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "id": "msg_1",
                                "status": "completed",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "hello",
                                        "annotations": [],
                                    }
                                ],
                            }
                        ],
                        "usage": {"input_tokens": 10, "output_tokens": 2},
                    },
                },
            ]
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Say hello.")],
    )

    events = [event async for event in provider.stream(request)]

    assert events[-1].completion is not None
    assert events[-1].completion.end_turn is None
    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "hello"
    assert events[1].payload["status"] == "completed"
    assert events[1].completion.finish_reason == ModelFinishReason.STOP
    assert transport.calls[0]["url"] == "https://api.openai.com/v1/responses"
    assert transport.calls[0]["headers"]["authorization"] == "Bearer test-key"
    assert transport.calls[0]["payload"]["store"] is False
    assert transport.calls[0]["payload"]["stream"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("end_turn", [True, False])
async def test_openai_stream_events_preserves_end_turn(end_turn: bool) -> None:
    async def raw_events():
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_turn_control",
                "model": "gpt-test",
                "status": "completed",
                "end_turn": end_turn,
                "output": [],
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    assert events[-1].completion is not None
    assert events[-1].completion.end_turn is end_turn


@pytest.mark.parametrize("timeout_s", [float("nan"), float("inf"), float("-inf"), 10**1000])
def test_openai_provider_rejects_nonfinite_timeout(timeout_s: int | float) -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        OpenAIProvider(api_key="test-key", timeout_s=timeout_s)


@pytest.mark.anyio
async def test_openai_stream_events_rejects_text_after_completed_event() -> None:
    yielded = 0

    async def raw_events():
        nonlocal yielded
        yielded += 1
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-local",
                "model": "model-local",
                "status": "completed",
                "output": [],
                "usage": {},
            },
        }
        yielded += 1
        yield {"type": "response.output_text.delta", "delta": "late"}

    events = []
    with pytest.raises(OpenAIProtocolError, match="after terminal response"):
        async for event in openai_stream_events(raw_events()):
            events.append(event)

    assert [event.type for event in events] == [ModelStreamEventType.COMPLETED]
    assert yielded == 2


@pytest.mark.anyio
@pytest.mark.parametrize("end_turn", ["false", 0, 1, [], {}])
async def test_openai_stream_events_rejects_malformed_end_turn(end_turn: object) -> None:
    async def raw_events():
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_turn_control",
                "model": "gpt-test",
                "status": "completed",
                "end_turn": end_turn,
                "output": [],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="end_turn must be a boolean"):
        [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_provider_counts_input_tokens_with_official_endpoint() -> None:
    transport = RecordingTransport(
        count_responses=[{"object": "response.input_tokens", "input_tokens": 42}]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Count this.")],
    )

    result = await provider.count_input_tokens(request)

    assert result is not None
    assert result.input_tokens == 42
    assert result.method == InputTokenCountMethod.OFFICIAL
    assert result.confidence == InputTokenCountConfidence.HIGH
    assert result.metadata == {
        "endpoint": "responses/input_tokens",
        "provider_billing_status": "not_documented",
    }
    assert transport.count_calls[0]["url"] == "https://api.openai.com/v1/responses/input_tokens"
    assert transport.count_calls[0]["headers"]["authorization"] == "Bearer test-key"
    assert transport.count_calls[0]["payload"]["model"] == "gpt-test"
    assert transport.count_calls[0]["payload"]["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "Count this."}]}
    ]
    assert "store" not in transport.count_calls[0]["payload"]
    assert "stream" not in transport.count_calls[0]["payload"]
    assert "include" not in transport.count_calls[0]["payload"]


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["count", "embed"])
async def test_openai_non_stream_failures_drop_provider_credential_and_exception_graph(
    operation: str,
) -> None:
    canary = "provider-openai-key-canary-0123456789"

    class CredentialFailingTransport(RecordingTransport):
        async def create_response(self, **_kwargs: Any) -> Mapping[str, Any]:
            error = RuntimeError(f"Authorization: Bearer {canary}")
            error.headers = {"Authorization": f"Bearer {canary}"}
            error.add_note(f"transport retained {canary}")
            raise error

    provider = OpenAIProvider(api_key=canary, transport=CredentialFailingTransport())

    with pytest.raises(OpenAIAPIError) as exc_info:
        if operation == "count":
            await provider.count_input_tokens(
                ModelRequest(model="gpt-test", messages=[Message.text("user", "Count this.")])
            )
        else:
            await provider.embed_texts(
                TextEmbeddingRequest(model="text-embedding-test", texts=["embed this"])
            )

    assert_cayu_traceback_does_not_retain(exc_info.value, provider)
    retained = str(exc_info.value) + repr(exc_info.value) + repr(vars(exc_info.value))
    assert canary not in retained
    assert str(exc_info.value) == "RuntimeError: OpenAI provider failed"
    assert exc_info.value.response_body is None
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


def test_build_openai_token_count_payload_keeps_only_count_supported_fields() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Count this.")],
        tools=[EchoTool.spec.model_dump(mode="json")],
        options={
            "openai": {
                "parallel_tool_calls": False,
                "reasoning": {"effort": "low"},
                "temperature": 0.2,
                "tool_choice": "auto",
                "truncation": "auto",
            }
        },
    )

    payload = openai_module.build_openai_token_count_payload(request)

    assert payload == {
        "model": "gpt-test",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Count this."}]}],
        "tools": [
            {
                "type": "function",
                "name": "echo",
                "description": "Echo text.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                "strict": False,
            }
        ],
        "reasoning": {"effort": "low"},
        "truncation": "auto",
        "tool_choice": "auto",
        "parallel_tool_calls": False,
    }


def test_build_openai_embedding_payload() -> None:
    request = TextEmbeddingRequest(
        model="text-embedding-test",
        texts=["first", "second"],
        dimensions=256,
        options={"user": "user_123"},
    )

    payload = build_openai_embedding_payload(request)

    assert payload == {
        "model": "text-embedding-test",
        "input": ["first", "second"],
        "encoding_format": "float",
        "dimensions": 256,
        "user": "user_123",
    }


def test_build_openai_embedding_payload_rejects_reserved_overrides() -> None:
    request = TextEmbeddingRequest(
        model="text-embedding-test",
        texts=["first"],
        options={"input": "override"},
    )

    with pytest.raises(ValueError, match="reserved keys"):
        build_openai_embedding_payload(request)


@pytest.mark.anyio
async def test_openai_provider_embeds_texts() -> None:
    transport = RecordingTransport(
        count_responses=[
            {
                "object": "list",
                "model": "text-embedding-test",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                    {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            }
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)

    result = await provider.embed_texts(
        TextEmbeddingRequest(model="text-embedding-test", texts=["first", "second"])
    )

    assert result.model == "text-embedding-test"
    assert [embedding.vector for embedding in result.embeddings] == [[1.0, 0.0], [0.0, 1.0]]
    assert result.usage is not None
    assert result.usage.input_tokens == 7
    assert result.usage.total_tokens == 7
    assert result.metadata == {"provider": "openai", "endpoint": "embeddings"}
    assert transport.count_calls[0]["url"] == "https://api.openai.com/v1/embeddings"
    assert transport.count_calls[0]["payload"] == {
        "model": "text-embedding-test",
        "input": ["first", "second"],
        "encoding_format": "float",
    }


def test_openai_embedding_result_rejects_count_mismatch() -> None:
    with pytest.raises(OpenAIProtocolError, match="count"):
        openai_embedding_result(
            {
                "object": "list",
                "model": "text-embedding-test",
                "data": [],
            },
            requested_count=1,
        )


def test_openai_embedding_result_rejects_wrong_indexes() -> None:
    with pytest.raises(OpenAIProtocolError, match="indexes"):
        openai_embedding_result(
            {
                "object": "list",
                "model": "text-embedding-test",
                "data": [{"object": "embedding", "index": 1, "embedding": [1.0]}],
            },
            requested_count=1,
        )


def test_openai_embedding_result_rejects_invalid_usage() -> None:
    with pytest.raises(OpenAIProtocolError, match="prompt_tokens"):
        openai_embedding_result(
            {
                "object": "list",
                "model": "text-embedding-test",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
                "usage": {"prompt_tokens": True, "total_tokens": 1},
            },
            requested_count=1,
        )


@pytest.mark.anyio
async def test_openai_provider_rejects_invalid_token_count_response() -> None:
    transport = RecordingTransport(
        count_responses=[{"object": "response.input_tokens", "input_tokens": "42"}]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)

    with pytest.raises(OpenAIProtocolError, match="input_tokens"):
        await provider.count_input_tokens(
            ModelRequest(model="gpt-test", messages=[Message.text("user", "Count this.")])
        )


@pytest.mark.anyio
async def test_openai_provider_emits_tool_call_events() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "echo",
                        "arguments": "",
                    },
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "output_index": 1,
                    "delta": '{"text":',
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "output_index": 1,
                    "delta": '"hello"}',
                },
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_1",
                    "output_index": 1,
                    "name": "echo",
                    "arguments": '{"text":"hello"}',
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "reasoning",
                                "id": "rs_1",
                                "summary": [],
                                "phase": "tool_use",
                            },
                            {
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "call_1",
                                "name": "echo",
                                "arguments": '{"text":"hello"}',
                                "status": "completed",
                            },
                        ],
                    },
                },
            ]
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "Use a tool.")],
    )

    events = [event async for event in provider.stream(request)]

    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].payload == {
        "id": "call_1",
        "name": "echo",
        "arguments": {"text": "hello"},
    }
    assert events[1].payload["status"] == "completed"
    assert events[1].completion is not None
    assert events[1].completion.finish_reason == ModelFinishReason.TOOL_CALLS


@pytest.mark.anyio
async def test_openai_provider_round_trips_runtime_tool_results() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "echo",
                        "arguments": "",
                    },
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "output_index": 1,
                    "delta": '{"text":"hello from openai"}',
                },
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_1",
                    "output_index": 1,
                    "name": "echo",
                    "arguments": '{"text":"hello from openai"}',
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "reasoning",
                                "id": "rs_1",
                                "summary": [],
                                "phase": "tool_use",
                            },
                            {
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "call_1",
                                "name": "echo",
                                "arguments": '{"text":"hello from openai"}',
                                "status": "completed",
                            },
                        ],
                    },
                },
            ],
            [
                {"type": "response.output_text.delta", "delta": "final answer"},
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_2",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "id": "msg_2",
                                "status": "completed",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "final answer",
                                        "annotations": [],
                                    }
                                ],
                            }
                        ],
                    },
                },
            ],
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(
            name="assistant",
            model="gpt-test",
            system_prompt="Use tools when needed.",
        ),
        tools=[EchoTool()],
    )

    events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "Echo this.")],
            )
        )
    ]

    assert events[-1].type == "session.completed"
    model_completed_events = [event for event in events if event.type == "model.completed"]
    assert "provider_state" not in model_completed_events[0].payload
    assert len(transport.calls) == 2
    assert transport.calls[0]["payload"]["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Echo this."}],
        }
    ]
    assert transport.calls[1]["payload"]["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Echo this."}],
        },
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "phase": "tool_use",
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "echo",
            "arguments": '{"text":"hello from openai"}',
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "hello from openai",
        },
    ]


@pytest.mark.anyio
async def test_openai_provider_replays_streamed_function_call_when_completed_lacks_output() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "echo",
                        "arguments": "",
                    },
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "output_index": 0,
                    "delta": '{"text":"hello from openai"}',
                },
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_1",
                    "output_index": 0,
                    "name": "echo",
                    "arguments": '{"text":"hello from openai"}',
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-test",
                        "status": "completed",
                    },
                },
            ],
            [
                {"type": "response.output_text.delta", "delta": "final answer"},
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_2",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "final answer"}],
                            }
                        ],
                    },
                },
            ],
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-test", system_prompt="Use tools."),
        tools=[EchoTool()],
    )

    events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "Echo this.")],
            )
        )
    ]

    assert events[-1].type == "session.completed"
    assert transport.calls[1]["payload"]["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Echo this."}],
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "echo",
            "arguments": '{"text":"hello from openai"}',
            "status": "completed",
            "id": "fc_1",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "hello from openai",
        },
    ]


@pytest.mark.anyio
async def test_openai_provider_replays_streamed_text_when_completed_lacks_output() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "message",
                        "id": "msg_1",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
                {"type": "response.output_text.delta", "delta": "hello"},
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "hello"}],
                    },
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-test",
                        "status": "completed",
                    },
                },
            ],
            [
                {"type": "response.output_text.delta", "delta": "second answer"},
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_2",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "second answer"}],
                            }
                        ],
                    },
                },
            ],
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="gpt-test", system_prompt="Be direct."))

    run_events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                session_id="sess_openai_text_replay",
                messages=[Message.text("user", "Say hello.")],
            )
        )
    ]
    resume_events = [
        event
        async for event in app.resume(
            ResumeRequest(
                session_id="sess_openai_text_replay",
                messages=[Message.text("user", "Again.")],
            )
        )
    ]

    assert run_events[-1].type == "session.completed"
    assert resume_events[-1].type == "session.completed"
    assert transport.calls[1]["payload"]["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Say hello."}],
        },
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hello"}],
        },
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Again."}],
        },
    ]


@pytest.mark.parametrize(
    "raw_arguments",
    ['{"text": "raw-canary"', '["raw-canary"]'],
    ids=["invalid_json", "json_array"],
)
def test_openai_response_events_rejects_malformed_function_call(raw_arguments: str) -> None:
    events = openai_response_events(
        {
            "id": "resp_malformed",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "echo",
                    "arguments": raw_arguments,
                }
            ],
        }
    )

    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].payload == {
        "id": "call_1",
        "name": "echo",
        "arguments": {},
        "arguments_state": "unavailable",
    }
    assert "raw-canary" not in repr(events)
    state_items = events[1].payload["provider_state"]
    assert state_items[0]["state"]["arguments"] == json.dumps(
        ToolCallPart(
            tool_call_id="call_1",
            tool_name="echo",
            arguments={},
            arguments_state="unavailable",
        ).continuation_arguments(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("raw_arguments", "include_delta"),
    [
        ('{"text": "raw-canary"', True),
        ('["raw-canary"]', True),
        (' {"text": "raw-canary" ', True),
        ("", False),
        ("   ", False),
        ("   ", True),
    ],
    ids=[
        "invalid_json",
        "json_array",
        "whitespace_padded_invalid_json",
        "empty_without_delta",
        "whitespace_without_delta",
        "whitespace_with_delta",
    ],
)
async def test_openai_stream_events_marks_malformed_function_call_unavailable(
    raw_arguments: str,
    include_delta: bool,
) -> None:
    raw_stream: list[dict[str, Any]] = [
        {"type": "response.created", "response": {"id": "resp_stream_bad", "model": "gpt-test"}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "echo",
                "arguments": "",
            },
        },
    ]
    if include_delta:
        raw_stream.append(
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "item_id": "fc_1",
                "delta": raw_arguments,
            }
        )
    raw_stream.extend(
        [
            {
                "type": "response.function_call_arguments.done",
                "output_index": 0,
                "item_id": "fc_1",
                "arguments": raw_arguments,
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "echo",
                    "arguments": raw_arguments,
                    "status": "completed",
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_stream_bad",
                    "model": "gpt-test",
                    "status": "completed",
                    "output": [
                        {
                            "id": "fc_1",
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "echo",
                            "arguments": raw_arguments,
                            "status": "completed",
                        }
                    ],
                },
            },
        ]
    )

    async def stream():
        for item in raw_stream:
            yield item

    events = [event async for event in openai_stream_events(stream())]

    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].payload == {
        "id": "call_1",
        "name": "echo",
        "arguments": {},
        "arguments_state": "unavailable",
    }
    assert "raw-canary" not in repr(events)


def test_openai_server_chain_rebuilds_neutrally_after_malformed_function_call() -> None:
    from cayu.messages import ProviderStatePart, ToolCallPart, ToolResultPart
    from cayu.providers.openai import _event_with_server_dynamic_tool_ownership

    call_event, done_event = openai_response_events(
        {
            "id": "resp_bad_args",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_bad",
                    "call_id": "call_bad",
                    "name": "ping",
                    "arguments": "{",
                    "status": "completed",
                }
            ],
        },
        reasoning_state="server",
    )
    assert call_event.payload["arguments_state"] == "unavailable"
    owned_done = _event_with_server_dynamic_tool_ownership(
        done_event,
        reasoning_state="server",
        marker_id=None,
        discovery_loaded_tool_names=None,
    )
    assistant_bad = Message(
        role="assistant",
        content=[
            ToolCallPart(
                tool_name="ping",
                tool_call_id="call_bad",
                arguments_state="unavailable",
            ),
            *[ProviderStatePart(**item) for item in owned_done.payload["provider_state"]],
        ],
    )
    tool_blocked = Message(
        role="tool",
        content=[
            ToolResultPart(
                tool_name="ping",
                tool_call_id="call_bad",
                content="Invalid arguments",
                is_error=True,
            )
        ],
    )
    repair_payload = build_openai_payload(
        ModelRequest(
            model="gpt-test",
            messages=[Message.text("user", "ping"), assistant_bad, tool_blocked],
        ),
        reasoning_state="server",
    )
    assert "previous_response_id" not in repair_payload
    function_calls = [
        item for item in repair_payload["input"] if item.get("type") == "function_call"
    ]
    assert len(function_calls) == 1
    assert "__cayu_arguments_unavailable__" in json.loads(function_calls[0]["arguments"])
    assert function_calls[0]["arguments"] != "{"

    # After neutral replay produces a clean server response, chaining resumes normally.
    _, clean_done = openai_response_events(
        {
            "id": "resp_clean",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_good",
                    "call_id": "call_good",
                    "name": "ping",
                    "arguments": "{}",
                    "status": "completed",
                }
            ],
        },
        reasoning_state="server",
    )
    owned_clean = _event_with_server_dynamic_tool_ownership(
        clean_done,
        reasoning_state="server",
        marker_id=None,
        discovery_loaded_tool_names=None,
    )
    assistant_good = Message(
        role="assistant",
        content=[
            ToolCallPart(tool_name="ping", tool_call_id="call_good", arguments={}),
            *[ProviderStatePart(**item) for item in owned_clean.payload["provider_state"]],
        ],
    )
    tool_ok = Message(
        role="tool",
        content=[ToolResultPart(tool_name="ping", tool_call_id="call_good", content="pong")],
    )
    chained_payload = build_openai_payload(
        ModelRequest(
            model="gpt-test",
            messages=[
                Message.text("user", "ping"),
                assistant_bad,
                tool_blocked,
                assistant_good,
                tool_ok,
            ],
        ),
        reasoning_state="server",
    )
    assert chained_payload["previous_response_id"] == "resp_clean"
    assert chained_payload["input"] == [
        {"type": "function_call_output", "call_id": "call_good", "output": "pong"}
    ]


@pytest.mark.parametrize("end_turn", [True, False, None])
def test_openai_response_events_preserves_end_turn(end_turn: bool | None) -> None:
    events = openai_response_events(
        {
            "id": "resp_turn_control",
            "model": "gpt-test",
            "status": "completed",
            "end_turn": end_turn,
            "output": [],
        }
    )

    assert events[-1].completion is not None
    assert events[-1].completion.end_turn is end_turn


def test_openai_response_events_sanitizes_response_error() -> None:
    with pytest.raises(OpenAIAPIError) as exc_info:
        openai_response_events(
            {
                "request_id": "req_buffered",
                "error": {
                    "type": "invalid_request_error",
                    "code": "bad_request",
                    "param": "input",
                    "message": "bad request",
                    "debug": "not persisted",
                },
                "output": [],
            }
        )

    message = str(exc_info.value)
    assert message == "OpenAI response error: [provider response body omitted]"
    assert "debug" not in message
    assert "not persisted" not in message
    assert exc_info.value.error_type == "invalid_request_error"
    assert exc_info.value.error_code == "bad_request"
    assert exc_info.value.param == "input"
    assert exc_info.value.request_id == "req_buffered"
    assert exc_info.value.response_body is None


@pytest.mark.parametrize(
    "secret_start",
    [
        MAX_PROVIDER_ERROR_BODY_CHARS - len("workload-secret-canary-ABCDEFGHIJKLMNOP"),
        MAX_PROVIDER_ERROR_BODY_CHARS - 10,
        MAX_PROVIDER_ERROR_BODY_CHARS,
    ],
    ids=("ends-at-old-bound", "crosses-old-bound", "starts-at-old-bound"),
)
def test_openai_buffered_error_omits_raw_message_at_old_cutoff(secret_start: int) -> None:
    secret = "workload-secret-canary-ABCDEFGHIJKLMNOP"
    raw_response = {
        "request_id": "req_buffered_cutoff",
        "error": {
            "type": "server_error",
            "code": "internal_error",
            "message": "x" * secret_start + secret,
        },
    }

    with pytest.raises(OpenAIAPIError) as exc_info:
        openai_response_events(raw_response)

    rendered = repr((str(exc_info.value), vars(exc_info.value)))
    assert str(exc_info.value) == "OpenAI response error: [provider response body omitted]"
    assert not any(secret[:size] in rendered for size in range(8, len(secret) + 1))
    assert exc_info.value.error_type == "server_error"
    assert exc_info.value.error_code == "internal_error"
    assert exc_info.value.request_id == "req_buffered_cutoff"
    assert_cayu_traceback_does_not_retain(exc_info.value, raw_response)


def test_openai_buffered_error_classifies_overflow_after_old_cutoff() -> None:
    secret = "workload-secret-canary-ABCDEFGHIJKLMNOP"

    with pytest.raises(OpenAIContextOverflowError) as exc_info:
        openai_response_events(
            {
                "request_id": "req_buffered_overflow",
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": (
                        "x" * (MAX_PROVIDER_ERROR_BODY_CHARS + 1)
                        + " Context length exceeded. "
                        + secret
                    ),
                },
            }
        )

    assert str(exc_info.value) == "OpenAI model context overflow"
    assert secret not in repr((str(exc_info.value), vars(exc_info.value)))
    assert exc_info.value.error_type == "invalid_request_error"
    assert exc_info.value.error_code == "context_length_exceeded"
    assert exc_info.value.request_id == "req_buffered_overflow"
    assert exc_info.value.response_body is None


def test_openai_response_events_emits_refusal_text() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "refusal",
                            "refusal": "I cannot help with that.",
                        }
                    ],
                }
            ],
        }
    )

    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "I cannot help with that."


@pytest.mark.anyio
async def test_openai_stream_events_emits_incomplete_terminal_response() -> None:
    async def raw_events():
        yield {"type": "response.output_text.delta", "delta": "partial"}
        yield {
            "type": "response.incomplete",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "incomplete",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "partial"}],
                    }
                ],
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        }

    events = [event async for event in openai_module.openai_stream_events(raw_events())]

    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "partial"
    assert events[1].payload["status"] == "incomplete"
    assert events[1].payload["incomplete_details"] == {"reason": "max_output_tokens"}
    assert events[1].completion is not None
    assert events[1].completion.finish_reason == ModelFinishReason.LENGTH
    assert events[1].completion.raw_finish_reason == "max_output_tokens"


@pytest.mark.anyio
async def test_openai_stream_events_emits_web_search_lifecycle_and_citation() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        yield {
            "type": "response.web_search_call.in_progress",
            "output_index": 0,
            "item_id": "ws_1",
        }
        yield {
            "type": "response.web_search_call.searching",
            "output_index": 0,
            "item_id": "ws_1",
        }
        yield {
            "type": "response.web_search_call.completed",
            "output_index": 0,
            "item_id": "ws_1",
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {
                    "type": "search",
                    "query": "Cayu",
                    "sources": [
                        {
                            "type": "url",
                            "url": "https://github.com/example/cayu",
                            "title": "Cayu",
                        }
                    ],
                },
            },
        }
        yield {
            "type": "response.output_text.delta",
            "output_index": 1,
            "content_index": 0,
            "delta": "Cayu is a runtime.",
        }
        yield {
            "type": "response.output_text.annotation.added",
            "output_index": 1,
            "content_index": 0,
            "annotation": {
                "type": "url_citation",
                "url": "https://github.com/example/cayu",
                "title": "Cayu",
                "start_index": 0,
                "end_index": 4,
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    assert [event.type for event in events] == [
        ModelStreamEventType.HOSTED_TOOL_CALL,
        ModelStreamEventType.HOSTED_TOOL_CALL,
        ModelStreamEventType.HOSTED_TOOL_CALL,
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.CITATION,
        ModelStreamEventType.COMPLETED,
    ]
    assert [event.payload["status"] for event in events[:3]] == [
        "in_progress",
        "searching",
        "completed",
    ]
    assert events[2].payload["action"]["sources"][0]["title"] == "Cayu"
    assert events[4].payload["end_index"] == 4
    assert events[-1].payload["provider_state"][0]["state"]["type"] == "web_search_call"


@pytest.mark.anyio
async def test_openai_stream_events_projects_citation_offsets_over_final_text() -> None:
    async def raw_events():
        yield {
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 0,
            "delta": "Prefix ",
        }
        yield {
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 1,
            "delta": "Cayu",
        }
        yield {
            "type": "response.output_text.annotation.added",
            "output_index": 0,
            "content_index": 1,
            "annotation": {
                "type": "url_citation",
                "url": "https://github.com/example/cayu",
                "start_index": 0,
                "end_index": 4,
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    citation = next(event for event in events if event.type is ModelStreamEventType.CITATION)
    assert citation.payload["start_index"] == 7
    assert citation.payload["end_index"] == 11


@pytest.mark.anyio
async def test_openai_stream_events_marks_started_search_unknown_on_transport_end() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }

    stream = openai_stream_events(raw_events())
    started = await anext(stream)
    unknown = await anext(stream)

    assert started.payload["status"] == "in_progress"
    assert unknown.payload == {
        "tool_type": "web_search",
        "call_id": "ws_1",
        "status": "outcome_unknown",
    }
    with pytest.raises(OpenAIProtocolError, match="ended before response.completed"):
        await anext(stream)


@pytest.mark.anyio
async def test_openai_stream_events_marks_started_search_unknown_before_protocol_error() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        yield {
            "type": "response.web_search_call.searching",
            "output_index": 0,
            "item_id": "ws_wrong",
        }

    stream = openai_stream_events(raw_events())
    started = await anext(stream)
    unknown = await anext(stream)

    assert started.payload["status"] == "in_progress"
    assert unknown.payload == {
        "tool_type": "web_search",
        "call_id": "ws_1",
        "status": "outcome_unknown",
    }
    with pytest.raises(OpenAIProtocolError, match="item_id mismatch"):
        await anext(stream)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("second_output_index", "second_call_id", "expected_error"),
    [
        (0, "ws_2", "output_item.added was repeated"),
        (1, "ws_1", "call identity was reused"),
    ],
)
async def test_openai_stream_events_rejects_rebound_web_search_identity(
    second_output_index: int,
    second_call_id: str,
    expected_error: str,
) -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        yield {
            "type": "response.output_item.added",
            "output_index": second_output_index,
            "item": {
                "type": "web_search_call",
                "id": second_call_id,
                "status": "in_progress",
            },
        }

    stream = openai_stream_events(raw_events())
    assert (await anext(stream)).payload["status"] == "in_progress"
    assert (await anext(stream)).payload == {
        "tool_type": "web_search",
        "call_id": "ws_1",
        "status": "outcome_unknown",
    }
    with pytest.raises(OpenAIProtocolError, match=expected_error):
        await anext(stream)


@pytest.mark.anyio
async def test_openai_stream_events_rejects_duplicate_identity_in_terminal_output() -> None:
    async def raw_events():
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "type": "web_search_call",
                        "id": "ws_same",
                        "status": "completed",
                        "action": {"type": "search", "query": query},
                    }
                    for query in ("Cayu", "Cayu docs")
                ],
            },
        }

    stream = openai_stream_events(raw_events())
    with pytest.raises(OpenAIProtocolError, match="duplicated across output items"):
        await anext(stream)


@pytest.mark.anyio
async def test_openai_stream_events_reconciles_matching_terminal_search_evidence() -> None:
    search_call = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "Cayu"},
    }

    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": search_call,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [search_call],
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    hosted = [event for event in events if event.type is ModelStreamEventType.HOSTED_TOOL_CALL]
    assert [event.payload["status"] for event in hosted] == ["in_progress", "completed"]
    assert events[-1].type is ModelStreamEventType.COMPLETED
    assert events[-1].payload["hosted_tool_usage"] == {
        "web_search_calls": 1,
        "web_search_outcome_unknown": 0,
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "terminal_output",
    [
        pytest.param(
            [
                {
                    "type": "web_search_call",
                    "id": "ws_2",
                    "status": "completed",
                    "action": {"type": "search", "query": "Cayu"},
                }
            ],
            id="rebound-call-id",
        ),
        pytest.param(
            [
                {"type": "message", "role": "assistant", "content": []},
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {"type": "search", "query": "Cayu"},
                },
            ],
            id="rebound-output-index",
        ),
    ],
)
async def test_openai_stream_events_rejects_nonempty_terminal_output_that_rebinds_search(
    terminal_output: list[dict[str, object]],
) -> None:
    lifecycle_call = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "Cayu"},
    }

    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": lifecycle_call,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": terminal_output,
            },
        }

    stream = openai_stream_events(raw_events())
    assert (await anext(stream)).payload["status"] == "in_progress"
    assert (await anext(stream)).payload["status"] == "completed"
    with pytest.raises(OpenAIProtocolError, match="omitted|conflicts"):
        await anext(stream)


@pytest.mark.anyio
async def test_openai_stream_events_rejects_empty_terminal_output_with_pending_search() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    stream = openai_stream_events(raw_events())
    assert (await anext(stream)).payload["status"] == "in_progress"
    assert (await anext(stream)).payload["status"] == "outcome_unknown"
    with pytest.raises(OpenAIProtocolError, match="unfinished web search calls"):
        await anext(stream)


@pytest.mark.anyio
async def test_openai_stream_events_rejects_malformed_empty_output_fallback_message() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "user",
                "content": "not-a-list",
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="must have assistant role"):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_rejects_unsupported_empty_output_fallback_item() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "image_generation_call",
                "id": "image_1",
                "status": "completed",
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="Unsupported .* output_item.done"):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_rejects_empty_output_message_text_conflict() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        }
        yield {
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 0,
            "delta": "visible",
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "different",
                        "annotations": [],
                    }
                ],
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="conflicts with streamed text"):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_rejects_unindexed_empty_output_text_conflict() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        }
        yield {"type": "response.output_text.delta", "delta": "visible"}
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "different",
                        "annotations": [],
                    }
                ],
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="streamed visible text"):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_rejects_empty_output_rebound_reasoning_identity() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "reasoning",
                "id": "rs_added",
                "status": "in_progress",
                "summary": [],
            },
        }
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "reasoning",
                "id": "rs_done",
                "status": "completed",
                "summary": [],
                "encrypted_content": "opaque-reasoning",
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="identity conflicts"):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_rejects_orphan_empty_output_function_call_done() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "echo",
                "arguments": '{"text":"hello"}',
                "status": "completed",
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [],
            },
        }

    with pytest.raises(OpenAIProtocolError, match="before arguments completion"):
        _ = [event async for event in openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_marks_started_search_unknown_before_cancellation() -> None:
    blocker = asyncio.Event()

    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        await blocker.wait()

    stream = openai_stream_events(raw_events())
    started = await anext(stream)
    pending = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    pending.cancel()

    unknown = await pending
    assert started.payload["status"] == "in_progress"
    assert unknown.payload == {
        "tool_type": "web_search",
        "call_id": "ws_1",
        "status": "outcome_unknown",
    }
    with pytest.raises(asyncio.CancelledError):
        await anext(stream)


@pytest.mark.anyio
async def test_openai_stream_events_marks_unfinished_search_unknown_on_incomplete() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
        }
        yield {
            "type": "response.incomplete",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    assert [event.type for event in events] == [
        ModelStreamEventType.HOSTED_TOOL_CALL,
        ModelStreamEventType.HOSTED_TOOL_CALL,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[1].payload["status"] == "outcome_unknown"
    assert events[-1].payload["provider_state"] == []
    assert events[-1].payload["hosted_tool_usage"] == {
        "web_search_calls": 0,
        "web_search_outcome_unknown": 1,
    }


@pytest.mark.anyio
async def test_a_budget_keeps_its_hold_for_a_search_that_may_have_been_billed() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
                },
                {
                    "type": "response.incomplete",
                    "response": {
                        "id": "resp_1",
                        "model": "gpt-5.6",
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                        "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
                    },
                },
            ]
        ]
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"), hosted_tools=[OpenAIWebSearch(max_uses=2)]
    )
    price = ModelPrice.fixed(
        provider_name="openai",
        model="gpt-5.6",
        input_per_million=0,
        output_per_million=0,
        web_search_per_thousand=10,
    )
    limit = BudgetLimit.usd(
        1,
        scope="app",
        pricing=PriceBook(prices=(price,)),
        reservation=BudgetReservation(max_input_tokens=1, max_output_tokens=1),
    )
    events = await _collect_events(
        app,
        RunRequest(
            agent_name="assistant",
            messages=[Message.text("user", "Search the web.")],
            max_steps=1,
            budget_limits=(limit,),
        ),
    )
    assert transport.calls[0]["payload"]["max_tool_calls"] == 2
    [settled] = [event for event in events if event.type == EventType.BUDGET_RECONCILED]
    assert Decimal(settled.payload["actual_amount"]) == Decimal("0.02")


@pytest.mark.anyio
async def test_openai_incomplete_response_does_not_apply_end_turn_false() -> None:
    async def raw_events():
        yield {
            "type": "response.incomplete",
            "response": {
                "id": "resp_incomplete_turn_control",
                "model": "gpt-test",
                "status": "incomplete",
                "end_turn": False,
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    assert events[-1].completion is not None
    assert events[-1].completion.finish_reason == ModelFinishReason.LENGTH
    assert events[-1].completion.end_turn is None


@pytest.mark.anyio
@pytest.mark.parametrize("pending_item_type", ["function_call", "reasoning"])
async def test_openai_stream_events_discards_unfinished_items_on_incomplete_response(
    pending_item_type: str,
) -> None:
    if pending_item_type == "function_call":
        item = {
            "type": "function_call",
            "id": "fc_partial",
            "call_id": "call_partial",
            "name": "echo",
            "arguments": '{"text":',
            "status": "incomplete",
        }
        partial_events = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**item, "arguments": "", "status": "in_progress"},
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_partial",
                "output_index": 0,
                "delta": '{"text":',
            },
        ]
    else:
        item = {
            "type": "reasoning",
            "id": "rs_partial",
            "status": "incomplete",
            "summary": [],
        }
        partial_events = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": item,
            },
            {
                "type": "response.reasoning_summary_text.delta",
                "delta": "partial thought",
            },
        ]

    async def raw_events():
        for event in partial_events:
            yield event
        yield {
            "type": "response.incomplete",
            "response": {
                "id": "resp_partial",
                "model": "gpt-test",
                "status": "incomplete",
                "output": [item],
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        }

    events = [event async for event in openai_stream_events(raw_events())]

    assert ModelStreamEventType.TOOL_CALL not in [event.type for event in events]
    completed = [event for event in events if event.type == ModelStreamEventType.COMPLETED]
    assert len(completed) == 1
    assert completed[0].completion is not None
    assert completed[0].completion.finish_reason == ModelFinishReason.LENGTH
    assert completed[0].payload["provider_state"] == []


@pytest.mark.anyio
async def test_openai_stream_events_uses_done_function_call_arguments() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "echo",
                "arguments": "",
            },
        }
        yield {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "output_index": 0,
            "name": "echo",
            "arguments": '{"text":"from done event"}',
            "sequence_number": 2,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
            },
        }

    events = [event async for event in openai_module.openai_stream_events(raw_events())]

    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].payload == {
        "id": "call_1",
        "name": "echo",
        "arguments": {"text": "from done event"},
    }


@pytest.mark.anyio
async def test_openai_stream_completion_uses_fallback_output_items_for_finish_reason() -> None:
    async def raw_events():
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "echo",
                "arguments": "",
            },
        }
        yield {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "output_index": 0,
            "name": "echo",
            "arguments": '{"text":"from done event"}',
            "sequence_number": 2,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
            },
        }

    events = [event async for event in openai_module.openai_stream_events(raw_events())]

    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[1].completion is not None
    assert events[1].completion.finish_reason == ModelFinishReason.TOOL_CALLS
    assert events[1].payload["provider_state"] == [
        {
            "provider": "openai",
            "state": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "echo",
                "arguments": '{"text":"from done event"}',
                "status": "completed",
            },
        }
    ]


def test_openai_completion_respects_explicit_empty_output_items() -> None:
    response = {
        "id": "resp_1",
        "model": "gpt-test",
        "status": "completed",
        "output": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "echo",
                "arguments": "{}",
            }
        ],
    }

    event = openai_module._completed_event_from_response(
        response,
        completion_output_items=[],
    )

    assert event.completion is not None
    assert event.completion.finish_reason == ModelFinishReason.STOP


@pytest.mark.anyio
async def test_openai_stream_events_emits_refusal_text() -> None:
    async def raw_events():
        yield {
            "type": "response.refusal.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "I cannot help with that.",
            "sequence_number": 1,
        }
        yield {
            "type": "response.refusal.done",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "refusal": "I cannot help with that.",
            "sequence_number": 2,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "refusal",
                                "refusal": "I cannot help with that.",
                            }
                        ],
                    }
                ],
            },
        }

    events = [event async for event in openai_module.openai_stream_events(raw_events())]

    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "I cannot help with that."


@pytest.mark.anyio
async def test_openai_stream_events_rejects_function_call_done_without_call_id() -> None:
    async def raw_events():
        yield {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "output_index": 0,
            "name": "echo",
            "arguments": '{"text":"hello"}',
            "sequence_number": 1,
        }

    with pytest.raises(OpenAIProtocolError, match="arrived before output_item.added"):
        [event async for event in openai_module.openai_stream_events(raw_events())]


@pytest.mark.anyio
async def test_openai_stream_events_extracts_response_failed_error() -> None:
    async def raw_events():
        yield {
            "type": "response.failed",
            "response": {
                "id": "resp_1",
                "request_id": "req_stream",
                "status": "failed",
                "error": {
                    "code": "server_error",
                    "type": "server_error",
                    "param": "input",
                    "message": "The model failed.",
                    "debug": "not persisted",
                },
            },
            "sequence_number": 1,
        }

    with pytest.raises(OpenAIAPIError) as exc_info:
        [event async for event in openai_module.openai_stream_events(raw_events())]

    message = str(exc_info.value)
    assert message == "OpenAI streaming error: [provider response body omitted]"
    assert "debug" not in message
    assert "not persisted" not in message
    assert exc_info.value.error_type == "server_error"
    assert exc_info.value.error_code == "server_error"
    assert exc_info.value.param == "input"
    assert exc_info.value.request_id == "req_stream"
    assert exc_info.value.status_code == 500
    assert exc_info.value.retryable is True
    assert exc_info.value.response_body is None


@pytest.mark.anyio
async def test_openai_stream_events_extracts_top_level_error_event() -> None:
    async def raw_events():
        yield {
            "type": "error",
            "code": "rate_limit_exceeded",
            "message": "Too many requests.",
            "param": None,
            "request_id": "req_top_level",
            "sequence_number": 1,
        }

    with pytest.raises(OpenAIAPIError) as exc_info:
        [event async for event in openai_module.openai_stream_events(raw_events())]

    assert str(exc_info.value) == "OpenAI streaming error: [provider response body omitted]"
    assert exc_info.value.error_type == "error"
    assert exc_info.value.error_code == "rate_limit_exceeded"
    assert exc_info.value.request_id == "req_top_level"
    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error_type", "error_code", "expected_status", "expected_retryable"),
    [
        pytest.param("authentication_error", None, 401, False, id="authentication"),
        pytest.param("permission_error", None, 403, False, id="permission"),
        pytest.param("not_found_error", None, 404, False, id="not-found"),
        pytest.param(
            "insufficient_quota",
            "insufficient_quota",
            429,
            False,
            id="insufficient-quota",
        ),
        pytest.param("invalid_request_error", "bad_request", 400, False, id="request"),
        pytest.param(
            "invalid_request_error",
            "previous_response_not_found",
            404,
            False,
            id="stale-chain",
        ),
        pytest.param("future_error", "future_code", None, None, id="unknown"),
        pytest.param("authentication_error", "server_error", None, False, id="conflict"),
        pytest.param(
            "authentication_error",
            "previous_response_not_found",
            None,
            False,
            id="stale-chain-conflict",
        ),
    ],
)
async def test_openai_stream_error_classifies_only_consistent_known_identity(
    error_type: str,
    error_code: str | None,
    expected_status: int | None,
    expected_retryable: bool | None,
) -> None:
    async def raw_events():
        yield {
            "type": "response.failed",
            "response": {
                "error": {
                    "type": error_type,
                    "code": error_code,
                    "message": "server_error overloaded authentication_error",
                }
            },
        }

    with pytest.raises(OpenAIAPIError) as exc_info:
        [event async for event in openai_stream_events(raw_events())]

    assert exc_info.value.status_code == expected_status
    assert exc_info.value.retryable is expected_retryable


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
async def test_openai_http_and_sse_errors_have_equal_retry_classification(
    status_code: int,
) -> None:
    error_type = "rate_limit_error" if status_code == 429 else "server_error"
    error_code = "rate_limit_exceeded" if status_code == 429 else "server_error"
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(
        status_code,
        headers={"content-type": "application/json"},
        json={"error": {"type": error_type, "code": error_code}},
        request=request,
    )
    http_error = openai_module._openai_api_error_from_response(
        response,
        "OpenAI HTTP error",
        None,
    )

    async def raw_events():
        yield {
            "type": "response.failed",
            "response": {
                "status_code": status_code,
                "error": {"type": error_type, "code": error_code},
            },
        }

    with pytest.raises(OpenAIAPIError) as exc_info:
        [event async for event in openai_stream_events(raw_events())]

    assert (exc_info.value.status_code, exc_info.value.retryable) == (
        http_error.status_code,
        http_error.retryable,
    )
    assert exc_info.value.status_code == status_code
    assert exc_info.value.retryable is True


@pytest.mark.anyio
async def test_openai_stream_error_conflicting_status_fields_fail_closed() -> None:
    async def raw_events():
        yield {
            "type": "response.failed",
            "response": {
                "status_code": 503,
                "error": {
                    "type": "server_error",
                    "code": "server_error",
                    "status_code": 502,
                },
            },
        }

    with pytest.raises(OpenAIAPIError) as exc_info:
        [event async for event in openai_stream_events(raw_events())]

    assert exc_info.value.status_code is None
    assert exc_info.value.retryable is False


@pytest.mark.anyio
async def test_openai_stream_error_conflicting_statuses_cannot_authorize_overflow() -> None:
    async def raw_events():
        yield {
            "type": "response.failed",
            "response": {
                "status_code": 503,
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "status_code": 400,
                    "message": "This model's maximum context length was exceeded.",
                },
            },
        }

    with pytest.raises(OpenAIAPIError) as exc_info:
        [event async for event in openai_stream_events(raw_events())]

    assert type(exc_info.value) is OpenAIAPIError
    assert exc_info.value.status_code is None
    assert exc_info.value.retryable is False


@pytest.mark.anyio
@pytest.mark.parametrize("event_type", ["response.failed", "error"])
@pytest.mark.parametrize(
    "secret_start",
    [
        MAX_PROVIDER_ERROR_BODY_CHARS - len("workload-secret-canary-ABCDEFGHIJKLMNOP"),
        MAX_PROVIDER_ERROR_BODY_CHARS - 10,
        MAX_PROVIDER_ERROR_BODY_CHARS,
    ],
    ids=("ends-at-old-bound", "crosses-old-bound", "starts-at-old-bound"),
)
async def test_openai_stream_error_omits_raw_message_at_old_cutoff(
    event_type: str,
    secret_start: int,
) -> None:
    secret = "workload-secret-canary-ABCDEFGHIJKLMNOP"
    error = {
        "type": "server_error",
        "code": "internal_error",
        "message": "x" * secret_start + secret,
    }
    event = (
        {
            "type": "response.failed",
            "response": {
                "request_id": "req_cutoff",
                "error": error,
            },
        }
        if event_type == "response.failed"
        else {**error, "type": "error", "request_id": "req_cutoff"}
    )

    async def raw_events():
        yield event

    with pytest.raises(OpenAIAPIError) as exc_info:
        [event async for event in openai_stream_events(raw_events())]

    rendered = repr((str(exc_info.value), vars(exc_info.value)))
    assert str(exc_info.value) == "OpenAI streaming error: [provider response body omitted]"
    assert not any(secret[:size] in rendered for size in range(8, len(secret) + 1))
    assert exc_info.value.error_code == "internal_error"
    assert exc_info.value.request_id == "req_cutoff"
    assert_cayu_traceback_does_not_retain(exc_info.value, event)


@pytest.mark.anyio
async def test_openai_provider_stream_omits_cutoff_secret_fragment() -> None:
    secret = "workload-secret-canary-ABCDEFGHIJKLMNOP"
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.failed",
                    "response": {
                        "request_id": "req_provider_cutoff",
                        "error": {
                            "type": "server_error",
                            "code": "internal_error",
                            "message": ("x" * (MAX_PROVIDER_ERROR_BODY_CHARS - 10) + secret),
                        },
                    },
                }
            ]
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    request = ModelRequest(model="test-model", messages=[Message.text("user", "hello")])

    events = [event async for event in provider.stream(request)]

    rendered = repr([event.model_dump(mode="json") for event in events])
    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert not any(secret[:size] in rendered for size in range(8, len(secret) + 1))
    assert events[0].payload["provider_error_type"] == "server_error"
    assert events[0].payload["provider_error_code"] == "internal_error"
    assert events[0].payload["request_id"] == "req_provider_cutoff"


@pytest.mark.anyio
async def test_runtime_retries_openai_stream_server_error_then_completes() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.failed",
                    "response": {
                        "error": {
                            "type": "server_error",
                            "code": "server_error",
                            "message": "temporary provider failure",
                        }
                    },
                }
            ],
            [
                {"type": "response.output_text.delta", "delta": "recovered"},
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_retry",
                        "model": "gpt-test",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "id": "msg_retry",
                                "status": "completed",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "recovered",
                                        "annotations": [],
                                    }
                                ],
                            }
                        ],
                        "usage": {},
                    },
                },
            ],
        ]
    )
    provider = OpenAIProvider(
        api_key="test-key",
        client_tool_search_models=("gpt-test",),
        transport=transport,
    )
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-test"),
        tool_discovery_mode="openai_tool_search_client",
    )

    events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "hello")],
                max_steps=1,
                retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
            )
        )
    ]

    assert len(transport.calls) == 2
    assert transport.calls[0]["payload"] == transport.calls[1]["payload"]
    assert transport.calls[0]["payload"]["tools"][0]["type"] == "tool_search"
    retry = next(event for event in events if event.type == EventType.MODEL_RETRY)
    assert retry.payload["status_code"] == 500
    assert retry.payload["reason"] == "http_status"
    discarded = next(event for event in events if event.type == EventType.MODEL_ATTEMPT_DISCARDED)
    assert discarded.payload["status_code"] == 500
    assert events[-1].type == EventType.SESSION_COMPLETED


@pytest.mark.anyio
async def test_runtime_honors_bounded_retry_after_from_successful_http_stream() -> None:
    requests: list[httpx.Request] = []
    response_events = [
        {
            "type": "response.failed",
            "response": {
                "error": {
                    "type": "server_error",
                    "code": "server_error",
                    "message": "temporary provider failure",
                }
            },
        },
        _completed_sse("resp_retry_after"),
    ]

    class ResponseStream(httpx.AsyncByteStream):
        def __init__(self, body: bytes) -> None:
            self._body = body

        async def __aiter__(self):
            yield self._body

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        event = response_events[len(requests) - 1]
        body = f"data: {json.dumps(event)}\n\n".encode()
        headers = {"retry-after": "120"} if len(requests) == 1 else {}
        return httpx.Response(
            200,
            headers=headers,
            stream=ResponseStream(body),
            request=request,
        )

    http_transport = HttpxOpenAITransport()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        http_transport._client._client = client
        provider = OpenAIProvider(api_key="test-key", transport=http_transport)
        app = CayuApp()
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="gpt-test"))

        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    messages=[Message.text("user", "hello")],
                    max_steps=1,
                    retry_policy=RetryPolicy(
                        max_attempts=2,
                        initial_delay_s=0.0,
                        max_delay_s=0.01,
                    ),
                )
            )
        ]

    assert len(requests) == 2
    assert all(request.headers["accept-encoding"] == "identity" for request in requests)
    model_error = next(event for event in events if event.type == EventType.MODEL_ERROR)
    assert model_error.payload["retry_after_s"] == 120.0
    retry = next(event for event in events if event.type == EventType.MODEL_RETRY)
    assert retry.payload["delay_seconds"] == 0.01
    assert events[-1].type == EventType.SESSION_COMPLETED


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [429, 500])
async def test_runtime_retries_compressed_http_error_without_reading_body(
    status_code: int,
) -> None:
    requests: list[httpx.Request] = []

    class ResponseStream(httpx.AsyncByteStream):
        def __init__(self, body: bytes) -> None:
            self._body = body
            self.yielded_chunks = 0

        async def __aiter__(self):
            self.yielded_chunks += 1
            yield self._body

    compressed_stream = ResponseStream(
        gzip.compress(b'{"error":{"message":"temporary provider failure"}}')
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                status_code,
                headers={
                    "content-encoding": "gzip",
                    "content-type": "application/json",
                    "retry-after": "120",
                },
                stream=compressed_stream,
                request=request,
            )
        body = f"data: {json.dumps(_completed_sse('resp_compressed_retry'))}\n\n".encode()
        return httpx.Response(
            200,
            stream=ResponseStream(body),
            request=request,
        )

    http_transport = HttpxOpenAITransport()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        http_transport._client._client = client
        provider = OpenAIProvider(api_key="test-key", transport=http_transport)
        app = CayuApp()
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="gpt-test"))

        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    messages=[Message.text("user", "hello")],
                    max_steps=1,
                    retry_policy=RetryPolicy(
                        max_attempts=2,
                        initial_delay_s=0.0,
                        max_delay_s=0.01,
                    ),
                )
            )
        ]

    assert len(requests) == 2
    assert compressed_stream.yielded_chunks == 0
    model_error = next(event for event in events if event.type == EventType.MODEL_ERROR)
    assert model_error.payload["status_code"] == status_code
    assert model_error.payload["retry_after_s"] == 120.0
    retry = next(event for event in events if event.type == EventType.MODEL_RETRY)
    assert retry.payload["status_code"] == status_code
    assert retry.payload["reason"] == "http_status"
    assert retry.payload["delay_seconds"] == 0.01
    assert events[-1].type == EventType.SESSION_COMPLETED


@pytest.mark.anyio
async def test_runtime_does_not_recover_conflicting_openai_context_identity() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.failed",
                    "response": {
                        "error": {
                            "type": "authentication_error",
                            "code": "context_length_exceeded",
                            "message": "This model's maximum context length was exceeded.",
                        }
                    },
                }
            ]
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-test"),
        context_overflow_policy=RecentTurnsContextPolicy(max_user_turns=1),
    )

    events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "hello")],
                max_steps=1,
                retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
            )
        )
    ]

    assert len(transport.calls) == 1
    assert EventType.MODEL_RETRY not in [event.type for event in events]
    assert EventType.CONTEXT_OVERFLOW_RECOVERING not in [event.type for event in events]
    model_error = next(event for event in events if event.type == EventType.MODEL_ERROR)
    assert model_error.payload["retryable"] is False
    assert model_error.payload["provider_error_type"] == "authentication_error"
    assert model_error.payload["provider_error_code"] == "context_length_exceeded"
    assert events[-1].type == EventType.SESSION_FAILED


@pytest.mark.anyio
async def test_runtime_does_not_recover_conflicting_openai_context_statuses() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.failed",
                    "response": {
                        "status_code": 503,
                        "error": {
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded",
                            "status_code": 400,
                            "message": "This model's maximum context length was exceeded.",
                        },
                    },
                }
            ]
        ]
    )
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-test"),
        context_overflow_policy=RecentTurnsContextPolicy(max_user_turns=1),
    )

    events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "hello")],
                max_steps=1,
                retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0),
            )
        )
    ]

    assert len(transport.calls) == 1
    assert EventType.MODEL_RETRY not in [event.type for event in events]
    assert EventType.CONTEXT_OVERFLOW_RECOVERING not in [event.type for event in events]
    model_error = next(event for event in events if event.type == EventType.MODEL_ERROR)
    assert "status_code" not in model_error.payload
    assert model_error.payload["retryable"] is False
    assert model_error.payload["provider_error_type"] == "invalid_request_error"
    assert model_error.payload["provider_error_code"] == "context_length_exceeded"
    assert events[-1].type == EventType.SESSION_FAILED


def test_openai_response_events_normalizes_web_search_sources_and_citations() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {
                        "type": "search",
                        "query": "Cayu runtime",
                        "sources": [
                            {
                                "type": "url",
                                "url": "https://github.com/example/cayu",
                                "title": "Cayu",
                            }
                        ],
                    },
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Cayu is a runtime.",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://github.com/example/cayu",
                                    "title": "Cayu",
                                    "start_index": 0,
                                    "end_index": 4,
                                }
                            ],
                        }
                    ],
                },
            ],
            "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        }
    )

    assert [event.type for event in events] == [
        ModelStreamEventType.HOSTED_TOOL_CALL,
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.CITATION,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].payload == {
        "tool_type": "web_search",
        "call_id": "ws_1",
        "status": "completed",
        "source_count": 1,
        "action": {
            "type": "search",
            "query": "Cayu runtime",
            "sources": [
                {
                    "type": "url",
                    "url": "https://github.com/example/cayu",
                    "title": "Cayu",
                }
            ],
        },
    }
    assert events[2].payload == {
        "citation_type": "url_citation",
        "url": "https://github.com/example/cayu",
        "title": "Cayu",
        "start_index": 0,
        "end_index": 4,
    }
    assert events[-1].payload["provider_state"][0] == {
        "provider": "openai",
        "state": {
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "Cayu runtime",
                "sources": [
                    {
                        "type": "url",
                        "url": "https://github.com/example/cayu",
                        "title": "Cayu",
                    }
                ],
            },
        },
    }
    assert events[-1].payload["hosted_tool_usage"] == {
        "web_search_calls": 1,
        "web_search_outcome_unknown": 0,
    }


def test_openai_response_events_preserves_multi_query_and_optional_citation_metadata() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {
                        "type": "search",
                        "queries": ["Cayu runtime", "Cayu documentation"],
                        "sources": [{"type": "url", "url": "https://github.com/example/cayu"}],
                    },
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Cayu",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://github.com/example/cayu",
                                }
                            ],
                        }
                    ],
                },
            ],
        }
    )

    assert events[0].payload["action"] == {
        "type": "search",
        "queries": ["Cayu runtime", "Cayu documentation"],
        "sources": [{"type": "url", "url": "https://github.com/example/cayu"}],
    }
    assert events[2].payload == {
        "citation_type": "url_citation",
        "url": "https://github.com/example/cayu",
    }


def test_openai_response_events_projects_citation_offsets_over_final_text() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Prefix ", "annotations": []},
                        {
                            "type": "output_text",
                            "text": "Cayu",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://github.com/example/cayu",
                                    "start_index": 0,
                                    "end_index": 4,
                                }
                            ],
                        },
                    ],
                }
            ],
        }
    )

    citation = next(event for event in events if event.type is ModelStreamEventType.CITATION)
    assert citation.payload["start_index"] == 7
    assert citation.payload["end_index"] == 11


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "//example.com/no-scheme",
        "https:///missing-host",
        "https://@",
        "https://:443",
        "https://user@example.com/private",
        "https://bad host.example/source",
        "https://_service.example/source",
    ],
)
def test_openai_response_events_rejects_unsafe_web_search_urls(url: str) -> None:
    with pytest.raises(OpenAIProtocolError, match="must use http or https"):
        openai_response_events(
            {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "type": "web_search_call",
                        "id": "ws_1",
                        "status": "completed",
                        "action": {
                            "type": "search",
                            "query": "Cayu",
                            "sources": [{"type": "url", "url": url}],
                        },
                    }
                ],
            }
        )


def test_openai_response_events_counts_but_does_not_replay_incomplete_search() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "incomplete",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "incomplete",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
        }
    )

    assert events[0].payload["status"] == "incomplete"
    assert events[-1].payload["hosted_tool_usage"] == {
        "web_search_calls": 1,
        "web_search_outcome_unknown": 0,
    }
    assert events[-1].payload["provider_state"] == []


@pytest.mark.parametrize("status", ["in_progress", "searching"])
def test_openai_response_events_rejects_nonterminal_search_in_completed_response(
    status: str,
) -> None:
    with pytest.raises(
        OpenAIProtocolError,
        match="terminal response contains a nonterminal web search call",
    ):
        openai_response_events(
            {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "type": "web_search_call",
                        "id": "ws_1",
                        "status": status,
                    }
                ],
            }
        )


def test_openai_response_events_marks_nonterminal_search_unknown_in_incomplete_response() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "incomplete",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "in_progress",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
        }
    )

    assert events[0].payload == {
        "tool_type": "web_search",
        "call_id": "ws_1",
        "status": "outcome_unknown",
    }
    assert events[-1].payload["hosted_tool_usage"] == {
        "web_search_calls": 0,
        "web_search_outcome_unknown": 1,
    }
    assert events[-1].payload["provider_state"] == []


def test_openai_response_events_rejects_duplicate_web_search_call_identity() -> None:
    with pytest.raises(OpenAIProtocolError, match="duplicated across output items"):
        openai_response_events(
            {
                "id": "resp_1",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "type": "web_search_call",
                        "id": "ws_same",
                        "status": "completed",
                        "action": {"type": "search", "query": query},
                    }
                    for query in ("Cayu", "Cayu docs")
                ],
            }
        )


def test_openai_response_events_counts_multiple_search_calls_independently() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "web_search_call",
                    "id": f"ws_{index}",
                    "status": "completed",
                    "action": {"type": "search", "query": query},
                }
                for index, query in enumerate(("Cayu", "Cayu docs"), start=1)
            ],
            "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
        }
    )

    assert [event.payload["call_id"] for event in events[:-1]] == ["ws_1", "ws_2"]
    assert events[-1].payload["hosted_tool_usage"] == {
        "web_search_calls": 2,
        "web_search_outcome_unknown": 0,
    }
    assert len(events[-1].payload["provider_state"]) == 2


def test_openai_response_events_ignores_reasoning_items() -> None:
    events = openai_response_events(
        {
            "id": "resp_1",
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ],
        }
    )

    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "done"


@pytest.mark.parametrize("reserved_option", ["include", "input", "store", "previous_response_id"])
def test_openai_options_must_not_override_reserved_payload_fields(
    reserved_option: str,
) -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "hello")],
        options={"openai": {reserved_option: "bad"}},
    )

    with pytest.raises(ValueError, match="reserved"):
        build_openai_payload(request)


def test_openai_payload_replays_provider_state_items() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "hello"),
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "reasoning",
                            "id": "rs_1",
                            "summary": [],
                            "phase": "tool_use",
                        },
                    ),
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "function_call",
                            "id": "fc_1",
                            "call_id": "call_1",
                            "name": "echo",
                            "arguments": '{"text":"hello"}',
                            "status": "completed",
                        },
                    ),
                    ToolCallPart(
                        tool_call_id="call_1",
                        tool_name="echo",
                        arguments={"text": "hello"},
                    ),
                ],
            ),
            Message.tool_result(
                tool_call_id="call_1",
                tool_name="echo",
                content="hello",
            ),
        ],
    )

    payload = build_openai_payload(request)

    assert payload["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        },
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "phase": "tool_use",
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "echo",
            "arguments": '{"text":"hello"}',
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "hello",
        },
    ]


def test_openai_payload_ignores_other_provider_state_items() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "hello"),
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ProviderStatePart(
                        provider="other-provider",
                        state={"type": "opaque", "id": "state_1"},
                    ),
                    TextPart(text="assistant text"),
                ],
            ),
        ],
    )

    payload = build_openai_payload(request)

    assert payload["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        },
        {
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "assistant text"}],
        },
    ]


def test_openai_provider_rejects_invalid_tool_names() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "hello")],
        tools=[
            {
                "name": "invalid tool name",
                "description": "Bad name.",
                "input_schema": {"type": "object"},
            }
        ],
    )

    with pytest.raises(ValueError, match="tool names"):
        build_openai_payload(request)


def test_openai_provider_rejects_protected_extra_headers() -> None:
    with pytest.raises(ValueError, match="extra_headers cannot override"):
        OpenAIProvider(
            api_key="test-key",
            extra_headers={"authorization": "other-key"},
        )


def test_openai_provider_requires_https_base_url() -> None:
    with pytest.raises(ValueError, match="https"):
        OpenAIProvider(
            api_key="test-key",
            base_url="http://api.openai.com",
        )


def test_openai_provider_declares_usage_dialect_when_renamed_for_a_gateway() -> None:
    provider = OpenAIProvider(
        api_key="test-key",
        name="company-gateway",
        base_url="https://gateway.example.com/openai",
    )

    assert provider.usage_dialect is UsageDialect.OPENAI


@pytest.mark.anyio
async def test_httpx_openai_transport_requires_https_url() -> None:
    with pytest.raises(ValueError, match="https"):
        await HttpxOpenAITransport().create_response(
            url="http://api.openai.com/v1/responses",
            headers={},
            payload={},
            timeout_s=1,
        )


@pytest.mark.anyio
async def test_httpx_openai_transport_includes_url_in_network_errors(monkeypatch) -> None:
    class FailingClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FailingClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, Any],
            timeout: Any = None,
        ) -> httpx.Response:
            request = httpx.Request("POST", url)
            raise httpx.ConnectError(
                "[Errno 8] nodename nor servname provided, or not known",
                request=request,
            )

    monkeypatch.setattr(
        "cayu.providers._http.httpx.AsyncClient",
        FailingClient,
    )

    with pytest.raises(OpenAIAPIError, match="https://api.openai.com/v1/responses"):
        await HttpxOpenAITransport().create_response(
            url="https://api.openai.com/v1/responses",
            headers={},
            payload={},
            timeout_s=1,
        )


@pytest.mark.anyio
async def test_httpx_openai_transport_sanitizes_error_body(monkeypatch) -> None:
    class FailingClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FailingClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, Any],
            timeout: Any = None,
        ) -> httpx.Response:
            request = httpx.Request("POST", url)
            response = httpx.Response(
                400,
                request=request,
                headers={"content-type": "application/json"},
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "code": "bad_request",
                        "message": "bad request",
                        "debug": "not persisted",
                    },
                    "request_id": "req_123",
                    "extra": "not persisted",
                },
            )
            raise httpx.HTTPStatusError(
                "bad request",
                request=request,
                response=response,
            )

    monkeypatch.setattr(
        "cayu.providers._http.httpx.AsyncClient",
        FailingClient,
    )

    with pytest.raises(OpenAIAPIError) as exc_info:
        await HttpxOpenAITransport().create_response(
            url="https://api.openai.com/v1/responses",
            headers={},
            payload={},
            timeout_s=1,
        )

    message = str(exc_info.value)
    assert message == ("OpenAI API request failed with HTTP 400: [provider response body omitted]")
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "invalid_request_error"
    assert exc_info.value.error_code == "bad_request"
    assert exc_info.value.request_id == "req_123"
    assert "debug" not in message
    assert "not persisted" not in message


@pytest.mark.anyio
async def test_httpx_openai_transport_classifies_context_overflow(monkeypatch) -> None:
    class FailingClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FailingClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, Any],
            timeout: Any = None,
        ) -> httpx.Response:
            request = httpx.Request("POST", url)
            response = httpx.Response(
                400,
                request=request,
                headers={"content-type": "application/json"},
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                        "message": "This model's maximum context length was exceeded.",
                    },
                    "request_id": "req_context",
                },
            )
            raise httpx.HTTPStatusError(
                "bad request",
                request=request,
                response=response,
            )

    monkeypatch.setattr(
        "cayu.providers._http.httpx.AsyncClient",
        FailingClient,
    )

    with pytest.raises(OpenAIContextOverflowError) as exc_info:
        await HttpxOpenAITransport().create_response(
            url="https://api.openai.com/v1/responses",
            headers={},
            payload={},
            timeout_s=1,
        )

    assert exc_info.value.provider == "openai"
    assert isinstance(exc_info.value, ModelContextOverflowError)
    assert isinstance(exc_info.value, OpenAIAPIError)
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "invalid_request_error"
    assert exc_info.value.error_code == "context_length_exceeded"
    assert exc_info.value.request_id == "req_context"
    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.anyio
async def test_httpx_openai_transport_rejects_conflicting_context_identity(monkeypatch) -> None:
    class FailingClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        async def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, Any],
            timeout: Any = None,
        ) -> httpx.Response:
            del headers, json, timeout
            request = httpx.Request("POST", url)
            response = httpx.Response(
                401,
                request=request,
                json={
                    "error": {
                        "type": "authentication_error",
                        "code": "context_length_exceeded",
                        "message": "This model's maximum context length was exceeded.",
                    }
                },
            )
            raise httpx.HTTPStatusError("unauthorized", request=request, response=response)

    monkeypatch.setattr("cayu.providers._http.httpx.AsyncClient", FailingClient)

    with pytest.raises(OpenAIAPIError) as exc_info:
        await HttpxOpenAITransport().create_response(
            url="https://api.openai.com/v1/responses",
            headers={},
            payload={},
            timeout_s=1,
        )

    assert not isinstance(exc_info.value, OpenAIContextOverflowError)
    assert exc_info.value.status_code == 401
    assert exc_info.value.error_type == "authentication_error"
    assert exc_info.value.error_code == "context_length_exceeded"


@pytest.mark.anyio
async def test_openai_stream_events_classifies_context_overflow() -> None:
    secret = "workload-secret-canary-ABCDEFGHIJKLMNOP"

    async def raw_events():
        yield {
            "type": "response.failed",
            "response": {
                "id": "resp_1",
                "status": "failed",
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": (
                        "x" * (MAX_PROVIDER_ERROR_BODY_CHARS + 1)
                        + " Context length exceeded. "
                        + secret
                    ),
                },
            },
            "sequence_number": 1,
        }

    with pytest.raises(OpenAIContextOverflowError) as exc_info:
        [event async for event in openai_module.openai_stream_events(raw_events())]

    assert exc_info.value.provider == "openai"
    assert isinstance(exc_info.value, ModelContextOverflowError)
    assert isinstance(exc_info.value, OpenAIAPIError)
    assert exc_info.value.error_code == "context_length_exceeded"
    assert str(exc_info.value) == "OpenAI model context overflow"
    assert secret not in repr((str(exc_info.value), vars(exc_info.value)))
    assert exc_info.value.response_body is None


@pytest.mark.anyio
async def test_openai_provider_emits_nonblank_error_for_blank_exception() -> None:
    provider = OpenAIProvider(api_key="test-key", transport=BlankFailingTransport())
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "hello")],
    )

    events = [event async for event in provider.stream(request)]

    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert events[0].payload == {
        "error": "RuntimeError: OpenAI provider failed",
        "error_type": "RuntimeError",
    }


@pytest.mark.anyio
async def test_openai_protocol_failure_uses_bounded_unknown_retry_path() -> None:
    class ProtocolFailingTransport(RecordingTransport):
        async def stream_response_events(self, **kwargs):
            self.calls.append(dict(kwargs))
            raise OpenAIProtocolError("malformed compatible endpoint stream")
            yield {}

    transport = ProtocolFailingTransport()
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="gpt-test"))

    events = await _collect_events(
        app,
        RunRequest(
            agent_name="assistant",
            session_id="standard-openai-unknown-protocol-retry",
            messages=[Message.text("user", "hello")],
            retry_policy=RetryPolicy(
                max_attempts=5,
                max_unknown_attempts=2,
                initial_delay_s=0.0,
            ),
        ),
    )

    errors = [event for event in events if event.type == EventType.MODEL_ERROR]
    retries = [event for event in events if event.type == EventType.MODEL_RETRY]
    assert errors[0].payload.get("provider_error_type") == "protocol_error"
    assert len(transport.calls) == 2, [
        (event.type, event.payload) for event in events if event.type == EventType.MODEL_ERROR
    ]
    assert [event.payload["effective_max_attempts"] for event in errors] == [2, 2]
    assert len(retries) == 1
    assert retries[0].payload["reason"] == "unknown_provider"


@pytest.mark.anyio
async def test_openai_server_completion_validation_uses_bounded_unknown_retry_path() -> None:
    class InvalidServerCompletionTransport(RecordingTransport):
        async def stream_response_events(self, **kwargs):
            self.calls.append(dict(kwargs))
            yield {
                "type": "response.completed",
                "response": {
                    "model": "gpt-test",
                    "status": "completed",
                    "output": [],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            }

    transport = InvalidServerCompletionTransport()
    provider = OpenAIProvider(
        api_key="test-key",
        reasoning_state="server",
        transport=transport,
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="gpt-test"))

    events = await _collect_events(
        app,
        RunRequest(
            agent_name="assistant",
            session_id="openai-server-completion-validation-retry",
            messages=[Message.text("user", "hello")],
            retry_policy=RetryPolicy(
                max_attempts=5,
                max_unknown_attempts=2,
                initial_delay_s=0.0,
            ),
        ),
    )

    errors = [event for event in events if event.type == EventType.MODEL_ERROR]
    retries = [event for event in events if event.type == EventType.MODEL_RETRY]
    assert len(transport.calls) == 2
    assert [event.payload["provider_error_type"] for event in errors] == [
        "protocol_error",
        "protocol_error",
    ]
    assert [event.payload["effective_max_attempts"] for event in errors] == [2, 2]
    assert len(retries) == 1
    assert retries[0].payload["reason"] == "unknown_provider"


@pytest.mark.anyio
async def test_openai_provider_stream_propagates_context_overflow() -> None:
    overflow = OpenAIContextOverflowError(
        "OpenAI model context overflow",
        status_code=400,
        error_code="context_length_exceeded",
    )

    class OverflowTransport:
        async def create_response(
            self,
            *,
            url: str,
            headers: Mapping[str, str],
            payload: Mapping[str, Any],
            timeout_s: float,
        ) -> Mapping[str, Any]:
            raise AssertionError("create_response should not be called.")

        async def stream_response_events(
            self,
            *,
            url: str,
            headers: Mapping[str, str],
            payload: Mapping[str, Any],
            timeout_s: float,
            transport_idle_timeout_s: float,
            protocol_idle_timeout_s: float,
            semantic_progress_timeout_s: float,
            absolute_stream_timeout_s: float,
        ):
            raise overflow
            yield {}

    provider = OpenAIProvider(api_key="test-key", transport=OverflowTransport())
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "hello")],
    )

    with pytest.raises(OpenAIContextOverflowError) as exc_info:
        [event async for event in provider.stream(request)]

    # Overflow escapes as a fresh detached typed exception so runtime recovery
    # can retry without retaining transport traceback locals containing headers.
    assert exc_info.value is not overflow
    assert isinstance(exc_info.value, ModelContextOverflowError)
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "context_length_exceeded"
    assert exc_info.value.retryable is False


@pytest.mark.anyio
async def test_openai_sse_comments_do_not_refresh_protocol_progress() -> None:
    async def lines():
        for _ in range(5):
            await asyncio.sleep(0.04)
            yield ": keepalive"
        yield 'data: {"ok": true}'
        yield ""

    controller = ProviderStreamDeadlineController(
        ProviderStreamDeadlines(
            transport_idle_timeout_s=1,
            protocol_idle_timeout_s=0.1,
            semantic_progress_timeout_s=1,
            absolute_stream_timeout_s=1,
        )
    )
    with pytest.raises(ProviderStreamDeadlineExceeded) as captured:
        [
            event
            async for event in aiter_sse_json_events(
                lines(),
                deadline_controller=controller,
                provider_label="OpenAI",
                protocol_error=OpenAIProtocolError,
            )
        ]
    assert captured.value.evidence.deadline_kind is ProviderDeadlineKind.PROTOCOL_IDLE


@pytest.mark.anyio
async def test_openai_sse_parser_times_out_a_silent_stream() -> None:
    async def lines():
        await asyncio.sleep(0.05)
        yield ""

    controller = ProviderStreamDeadlineController(
        ProviderStreamDeadlines(
            transport_idle_timeout_s=1,
            protocol_idle_timeout_s=0.001,
            semantic_progress_timeout_s=1,
            absolute_stream_timeout_s=1,
        )
    )
    with pytest.raises(ProviderStreamDeadlineExceeded) as captured:
        [
            event
            async for event in aiter_sse_json_events(
                lines(),
                deadline_controller=controller,
                provider_label="OpenAI",
                protocol_error=OpenAIProtocolError,
            )
        ]
    assert captured.value.evidence.deadline_kind is ProviderDeadlineKind.PROTOCOL_IDLE


def _simple_request():
    return ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "hi")],
    )


def test_inline_payload_sets_store_false_and_include():
    payload = build_openai_payload(_simple_request(), reasoning_state="inline")
    assert payload["store"] is False
    assert payload["include"] == ["reasoning.encrypted_content"]
    assert "previous_response_id" not in payload


def test_reasoning_state_defaults_to_inline():
    p = OpenAIProvider(api_key="k")
    assert p.reasoning_state == "inline"


def test_reasoning_state_accepts_server():
    p = OpenAIProvider(api_key="k", reasoning_state="server")
    assert p.reasoning_state == "server"


def test_reasoning_state_rejects_unknown():
    with pytest.raises(ValueError):
        OpenAIProvider(api_key="k", reasoning_state="bogus")


def test_build_openai_payload_rejects_unknown_reasoning_state():
    with pytest.raises(ValueError, match="reasoning_state"):
        build_openai_payload(_simple_request(), reasoning_state="bogus")


def test_build_openai_payload_rejects_non_boolean_chain():
    bad_chain: Any = "yes"
    with pytest.raises(TypeError, match="chain"):
        build_openai_payload(_simple_request(), chain=bad_chain)


def _assistant_with_reasoning():
    return Message(
        role=MessageRole.ASSISTANT,
        content=[
            ProviderStatePart(
                provider="openai",
                state={"type": "reasoning", "id": "rs_1", "encrypted_content": "blob"},
            ),
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "f",
                    "arguments": "{}",
                    "status": "completed",
                },
            ),
        ],
    )


def test_server_first_call_payload():
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "go"), _assistant_with_reasoning()],
    )
    payload = build_openai_payload(request, reasoning_state="server")
    assert payload["store"] is True
    assert "include" not in payload
    assert "previous_response_id" not in payload
    types = [item.get("type") for item in payload["input"]]
    assert "reasoning" not in types
    assert "function_call" in types


async def _drain(events, **kwargs):
    async def gen():
        for e in events:
            yield e

    out = []
    async for ev in openai_stream_events(gen(), **kwargs):
        out.append(ev)
    return out


def _completed_sse(resp_id):
    return {
        "type": "response.completed",
        "response": {
            "id": resp_id,
            "model": "gpt-test",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello"}],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    }


@pytest.mark.anyio
async def test_server_mode_emits_response_ref() -> None:
    events = await _drain([_completed_sse("resp_123")], reasoning_state="server")
    completed = events[-1]
    states = [s["state"] for s in completed.payload["provider_state"]]
    assert {"type": "response_ref", "id": "resp_123"} in states


@pytest.mark.anyio
async def test_inline_mode_emits_no_response_ref() -> None:
    events = await _drain([_completed_sse("resp_123")], reasoning_state="inline")
    completed = events[-1]
    types = [s["state"].get("type") for s in completed.payload["provider_state"]]
    assert "response_ref" not in types


def test_server_later_call_sends_delta_and_previous_response_id():
    prior_assistant = Message(
        role=MessageRole.ASSISTANT,
        content=[
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok"}],
                },
            ),
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_prev",
                    "targeted_tool_marker_id": None,
                },
            ),
        ],
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "first"),
            prior_assistant,
            Message.text("user", "second"),  # the new turn
        ],
    )
    payload = build_openai_payload(request, reasoning_state="server")
    assert payload["previous_response_id"] == "resp_prev"
    assert len(payload["input"]) == 1
    assert payload["input"][0]["content"][0]["text"] == "second"


def _targeted_projection_fixture() -> tuple[Message, TargetedToolProjectionRequest]:
    marker_id = f"sha256:{'a' * 64}"
    marker = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": TARGETED_TOOL_PROJECTION_MARKER_TYPE,
                    "protocol": OPENAI_ADDITIONAL_TOOLS_PROTOCOL,
                    "marker_id": marker_id,
                },
            ),
        ),
    )
    projection = TargetedToolProjectionRequest(
        marker_id=marker_id,
        tools=(
            {
                "name": "remember",
                "description": "Remember one reviewed fact.",
                "input_schema": {
                    "type": "object",
                    "properties": {"fact": {"type": "string"}},
                    "required": ["fact"],
                    "additionalProperties": False,
                },
            },
        ),
    )
    return marker, projection


@pytest.mark.parametrize(
    ("reasoning_state", "chain"),
    (("inline", True), ("server", False)),
)
def test_openai_rematerializes_redacted_call_tool_history_as_non_authority(
    reasoning_state: str,
    chain: bool,
) -> None:
    arguments = {
        "tool_ref": TARGETED_TOOL_TRANSCRIPT_REFERENCE,
        "arguments": {"query": "history must not become executable"},
    }
    assistant = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ToolCallPart(
                tool_call_id="call_history",
                tool_name=CALL_TOOL_NAME,
                arguments=arguments,
            ),
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "function_call",
                    "call_id": "call_history",
                    "name": CALL_TOOL_NAME,
                    "arguments": json.dumps(arguments),
                    "status": "completed",
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "search"),
            assistant,
            Message.tool_result(
                tool_call_id="call_history",
                tool_name=CALL_TOOL_NAME,
                content="done",
            ),
        ],
        tools=[call_tool_spec()],
    )

    payload = build_openai_payload(
        request,
        reasoning_state=reasoning_state,
        chain=chain,
    )

    history_call = next(item for item in payload["input"] if item.get("type") == "function_call")
    rematerialized = json.loads(history_call["arguments"])
    assert rematerialized["tool_ref"].startswith("cayu_provider_history_v1.")
    assert TARGETED_TOOL_TRANSCRIPT_REFERENCE not in history_call["arguments"]
    assert assistant.content[0].arguments == arguments


def _native_cache_anchor_fields() -> dict[str, object]:
    return {
        "tools": [call_tool_spec()],
        "options": {TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME},
    }


def test_openai_native_targeting_allows_the_native_search_surface_not_portable_alias() -> None:
    marker, targeted_projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "find and remember"), marker],
        tools=[search_tools_spec(), call_tool_spec()],
        targeted_tool_projection=targeted_projection,
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            loaded_tools=(
                {
                    "name": "search_knowledge",
                    "description": "Search knowledge.",
                    "input_schema": {"type": "object"},
                },
            )
        ),
        options={TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME},
    )

    payload = build_openai_payload(request)

    assert payload["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [
            {"type": "tool_search"},
            {"type": "function", "name": "remember"},
            {"type": "function", "name": "search_knowledge"},
        ],
    }
    assert all(
        selector.get("name") != "search_tools" for selector in payload["tool_choice"]["tools"]
    )

    search_only_payload = build_openai_payload(
        request.model_copy(
            update={
                "options": {
                    TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME,
                    "openai": {
                        "tool_choice": {
                            "type": "allowed_tools",
                            "mode": "required",
                            "tools": [{"type": "tool_search"}],
                        }
                    },
                }
            }
        )
    )
    assert search_only_payload["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "required",
        "tools": [{"type": "tool_search"}],
    }

    inactive_targeted_payload = build_openai_payload(
        request.model_copy(
            update={
                "messages": [Message.text("user", "keep searching")],
                "targeted_tool_projection": None,
            }
        )
    )
    assert [tool.get("name") for tool in inactive_targeted_payload["tools"]] == [
        None,
        "call_tool",
    ]
    assert inactive_targeted_payload["tool_choice"]["tools"] == [
        {"type": "tool_search"},
        {"type": "function", "name": "search_knowledge"},
    ]


def test_openai_payload_renders_targeted_tools_at_the_exact_marker_position() -> None:
    marker, projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "inherited"),
            Message.text("assistant", "reviewed"),
            Message.text("user", "save gotchas"),
            marker,
        ],
        targeted_tool_projection=projection,
        **_native_cache_anchor_fields(),
    )

    payload = build_openai_payload(request)

    assert payload["input"][-1] == {
        "type": "additional_tools",
        "role": "developer",
        "tools": [
            {
                "type": "function",
                "name": "remember",
                "description": "Remember one reviewed fact.",
                "parameters": projection.tools[0]["input_schema"],
                "strict": False,
            }
        ],
    }
    assert [item.get("role") for item in payload["input"][:-1]] == [
        "user",
        "assistant",
        "user",
    ]
    assert payload["tools"] == [
        {
            "type": "function",
            "name": CALL_TOOL_NAME,
            "description": call_tool_spec()["description"],
            "parameters": call_tool_spec()["input_schema"],
            "strict": False,
        }
    ]
    assert payload["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "function", "name": "remember"}],
    }


def test_openai_native_cache_anchor_is_inert_without_a_grant() -> None:
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "continue")],
        **_native_cache_anchor_fields(),
    )

    payload = build_openai_payload(request)

    assert [tool["name"] for tool in payload["tools"]] == [CALL_TOOL_NAME]
    assert payload["tool_choice"] == "none"


def test_openai_native_callability_excludes_only_the_cache_anchor() -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    marker, projection = _targeted_projection_fixture()
    inspect = {
        "name": "inspect",
        "description": "Inspect a path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "inspect and remember"), marker],
        tools=[inspect, call_tool_spec()],
        hosted_tools=(OpenAIWebSearch(),),
        targeted_tool_projection=projection,
        options={TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME},
    )

    payload = build_openai_payload(request)

    assert payload["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [
            {"type": "function", "name": "inspect"},
            {"type": "web_search"},
            {"type": "function", "name": "remember"},
        ],
    }


def test_openai_native_targeting_keeps_discovery_gateway_callable() -> None:
    marker, projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "find or remember"), marker],
        tools=[search_tools_spec(), call_tool_spec()],
        targeted_tool_projection=projection,
        options={
            TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME,
            CALL_TOOL_CORE_CALLABLE_OPTION: True,
        },
    )

    payload = build_openai_payload(request)

    assert payload["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [
            {"type": "function", "name": "search_tools"},
            {"type": "function", "name": CALL_TOOL_NAME},
            {"type": "function", "name": "remember"},
        ],
    }


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("none", "none"),
        (
            "required",
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "remember"}],
            },
        ),
        (
            {"type": "function", "name": "remember"},
            {"type": "function", "name": "remember"},
        ),
        (
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "remember"}],
            },
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "remember"}],
            },
        ),
    ],
)
def test_openai_native_mode_preserves_valid_explicit_tool_choice(
    configured: object,
    expected: object,
) -> None:
    marker, projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "remember"), marker],
        tools=[call_tool_spec()],
        targeted_tool_projection=projection,
        options={
            TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME,
            "openai": {"tool_choice": configured},
        },
    )

    assert build_openai_payload(request)["tool_choice"] == expected


@pytest.mark.parametrize(
    "configured",
    [
        {"type": "function", "name": CALL_TOOL_NAME},
        {"type": "function", "name": "unavailable"},
        {
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "function", "name": CALL_TOOL_NAME}],
        },
    ],
)
def test_openai_native_mode_rejects_tool_choice_outside_callable_authority(
    configured: object,
) -> None:
    marker, projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "remember"), marker],
        tools=[call_tool_spec()],
        targeted_tool_projection=projection,
        options={
            TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME,
            "openai": {"tool_choice": configured},
        },
    )

    with pytest.raises(ValueError, match="unavailable"):
        build_openai_payload(request)


def test_openai_payload_drops_an_inactive_targeted_marker() -> None:
    marker, _projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "inherited"), marker],
    )

    payload = build_openai_payload(request)

    assert len(payload["input"]) == 1
    assert payload["input"][0]["role"] == "user"


@pytest.mark.parametrize("marker_case", ["missing", "duplicate", "noncanonical"])
def test_openai_payload_rejects_unanchored_targeted_projection(marker_case: str) -> None:
    marker, projection = _targeted_projection_fixture()
    messages = [Message.text("user", "go")]
    if marker_case == "duplicate":
        messages.extend((marker, marker))
    elif marker_case == "noncanonical":
        messages.append(
            Message(
                role=MessageRole.ASSISTANT,
                content=(*marker.content, TextPart(text="untrusted suffix")),
            )
        )

    request = ModelRequest(
        model="gpt-test",
        messages=messages,
        targeted_tool_projection=projection,
        **_native_cache_anchor_fields(),
    )

    with pytest.raises(OpenAIProtocolError, match="marker"):
        build_openai_payload(request)


def test_openai_payload_rejects_native_and_direct_tool_overlap() -> None:
    marker, projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-test",
        messages=[Message.text("user", "go"), marker],
        tools=[projection.tools[0], call_tool_spec()],
        targeted_tool_projection=projection,
        options={TARGETED_TOOL_NATIVE_CACHE_ANCHOR_OPTION: CALL_TOOL_NAME},
    )

    with pytest.raises(ValueError, match="cannot also be a direct request tool"):
        build_openai_payload(request)


def test_openai_server_chain_preserves_targeted_item_ownership_and_recovery_position() -> None:
    marker, projection = _targeted_projection_fixture()
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_with_targeted_item",
                    "targeted_tool_marker_id": projection.marker_id,
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "inherited"),
            marker,
            response_ref,
            Message.text("user", "continue"),
        ],
        targeted_tool_projection=projection,
        **_native_cache_anchor_fields(),
    )

    chained = build_openai_payload(request, reasoning_state="server")
    replayed = build_openai_payload(request, reasoning_state="server", chain=False)

    assert chained["previous_response_id"] == "resp_with_targeted_item"
    assert all(item.get("type") != "additional_tools" for item in chained["input"])
    additional_tools_indices = [
        index
        for index, item in enumerate(replayed["input"])
        if item.get("type") == "additional_tools"
    ]
    assert additional_tools_indices == [1]


def test_openai_server_chain_rebuilds_when_current_branch_lacks_retained_discovery_tools() -> None:
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_with_parent_discovery_tools",
                    "targeted_tool_marker_id": None,
                    "tool_discovery_loaded_tool_names": ["remember_knowledge"],
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "parent turn"),
            response_ref,
            Message.text("user", "child turn"),
        ],
        tools=[search_tools_spec(), call_tool_spec()],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(),
    )

    payload = build_openai_payload(request, reasoning_state="server")

    assert "previous_response_id" not in payload
    assert [item["role"] for item in payload["input"]] == ["user", "user"]


def test_openai_server_chain_rebuilds_when_discovery_is_no_longer_projected() -> None:
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_with_inactive_discovery_tools",
                    "targeted_tool_marker_id": None,
                    "tool_discovery_loaded_tool_names": ["remember_knowledge"],
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "discovery-enabled turn"),
            response_ref,
            Message.text("user", "discovery-disabled turn"),
        ],
    )

    payload = build_openai_payload(request, reasoning_state="server")

    assert "previous_response_id" not in payload
    assert [item["role"] for item in payload["input"]] == ["user", "user"]


def test_openai_server_chain_keeps_a_safe_subset_of_current_discovery_authority() -> None:
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_with_existing_discovery_tools",
                    "targeted_tool_marker_id": None,
                    "tool_discovery_loaded_tool_names": ["remember_knowledge"],
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[response_ref, Message.text("user", "continue")],
        tools=[search_tools_spec(), call_tool_spec()],
        tool_discovery_projection=ToolDiscoveryProjectionRequest(
            loaded_tools=(
                {
                    "name": "remember_knowledge",
                    "description": "Remember knowledge.",
                    "input_schema": {"type": "object"},
                },
                {
                    "name": "search_knowledge",
                    "description": "Search knowledge.",
                    "input_schema": {"type": "object"},
                },
            )
        ),
    )

    payload = build_openai_payload(request, reasoning_state="server")

    assert payload["previous_response_id"] == "resp_with_existing_discovery_tools"
    assert len(payload["input"]) == 1


def test_openai_server_chain_requires_the_exact_hosted_candidate_projection() -> None:
    candidate = {
        "name": "remember_knowledge",
        "description": "Save durable knowledge.",
        "input_schema": {"type": "object", "properties": {}},
    }
    projection = ToolDiscoveryProjectionRequest(
        protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
        generation_id=f"sha256:{'d' * 64}",
        candidate_tools=(candidate,),
    )
    [authority_token] = openai_module._openai_discovery_ownership_tokens(projection)
    replay_loaded_projection = ToolDiscoveryProjectionRequest(
        protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
        generation_id=projection.generation_id,
        candidate_tools=projection.candidate_tools,
        loaded_tools=projection.candidate_tools,
    )
    assert openai_module._openai_discovery_ownership_tokens(replay_loaded_projection) == (
        authority_token,
    )
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_with_hosted_candidates",
                    "targeted_tool_marker_id": None,
                    "tool_discovery_loaded_tool_names": [authority_token],
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "parent turn"),
            response_ref,
            Message.text("user", "continue"),
        ],
        tools=[search_tools_spec(), call_tool_spec()],
        tool_discovery_projection=projection,
    )

    chained = build_openai_payload(request, reasoning_state="server")
    changed = build_openai_payload(
        request.model_copy(
            update={
                "tool_discovery_projection": ToolDiscoveryProjectionRequest(
                    protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
                    generation_id=f"sha256:{'d' * 64}",
                    candidate_tools=({**candidate, "description": "Changed authority."},),
                )
            },
            deep=True,
        ),
        reasoning_state="server",
    )
    forked = build_openai_payload(
        request.model_copy(
            update={
                "tool_discovery_projection": ToolDiscoveryProjectionRequest(
                    protocol=OPENAI_HOSTED_TOOL_SEARCH_PROTOCOL,
                    generation_id=f"sha256:{'e' * 64}",
                    candidate_tools=(candidate,),
                )
            },
            deep=True,
        ),
        reasoning_state="server",
    )

    assert chained["previous_response_id"] == "resp_with_hosted_candidates"
    assert len(chained["input"]) == 1
    assert "previous_response_id" not in changed
    assert [item["role"] for item in changed["input"]] == ["user", "user"]
    assert "previous_response_id" not in forked
    assert [item["role"] for item in forked["input"]] == ["user", "user"]
    assert forked["tools"] == chained["tools"]


def test_openai_server_chain_drops_inactive_targeted_provider_authority() -> None:
    marker, _projection = _targeted_projection_fixture()
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={"type": "response_ref", "id": "resp_with_inactive_tool"},
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "inherited"),
            marker,
            response_ref,
            Message.text("user", "new interaction"),
        ],
    )

    payload = build_openai_payload(request, reasoning_state="server")

    assert "previous_response_id" not in payload
    assert [item["role"] for item in payload["input"]] == ["user", "user"]
    assert all(item.get("type") != "additional_tools" for item in payload["input"])


def test_openai_server_chain_rebuilds_before_a_new_targeted_acquisition() -> None:
    old_marker, old_projection = _targeted_projection_fixture()
    marker_id = f"sha256:{'b' * 64}"
    new_marker = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": TARGETED_TOOL_PROJECTION_MARKER_TYPE,
                    "protocol": OPENAI_ADDITIONAL_TOOLS_PROTOCOL,
                    "marker_id": marker_id,
                },
            ),
        ),
    )
    new_projection = old_projection.model_copy(update={"marker_id": marker_id})
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={"type": "response_ref", "id": "resp_with_old_tool"},
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "inherited"),
            old_marker,
            response_ref,
            Message.text("user", "new acquisition"),
            new_marker,
        ],
        targeted_tool_projection=new_projection,
        **_native_cache_anchor_fields(),
    )

    payload = build_openai_payload(request, reasoning_state="server")

    assert "previous_response_id" not in payload
    assert [
        index
        for index, item in enumerate(payload["input"])
        if item.get("type") == "additional_tools"
    ] == [2]


def test_openai_server_chain_resumes_after_an_explicit_targeted_clear() -> None:
    old_marker, _old_projection = _targeted_projection_fixture()
    cleared_response = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_without_targeted_tools",
                    "targeted_tool_marker_id": None,
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "old interaction"),
            old_marker,
            cleared_response,
            Message.text("user", "ordinary continuation"),
        ],
    )

    payload = build_openai_payload(request, reasoning_state="server")

    assert payload["previous_response_id"] == "resp_without_targeted_tools"
    assert len(payload["input"]) == 1
    assert payload["input"][0]["role"] == "user"


@pytest.mark.parametrize(
    "owned_marker_id",
    [None, f"sha256:{'b' * 64}", "not-a-marker"],
)
def test_openai_server_chain_rebuilds_for_conflicting_or_malformed_explicit_ownership(
    owned_marker_id: str | None,
) -> None:
    marker, projection = _targeted_projection_fixture()
    response_ref = Message(
        role=MessageRole.ASSISTANT,
        content=(
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_with_other_targeted_tools",
                    "targeted_tool_marker_id": owned_marker_id,
                },
            ),
        ),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "old interaction"),
            marker,
            response_ref,
            Message.text("user", "continue"),
        ],
        targeted_tool_projection=projection,
        **_native_cache_anchor_fields(),
    )

    payload = build_openai_payload(request, reasoning_state="server")

    assert "previous_response_id" not in payload
    assert any(item.get("type") == "additional_tools" for item in payload["input"])


def test_openai_targeted_projection_capability_is_an_exact_explicit_opt_in() -> None:
    provider = OpenAIProvider(
        api_key="k",
        additional_tools_models=("gpt-verified",),
    )

    assert provider.supports_targeted_tool_projection(
        model="gpt-verified",
        protocol=OPENAI_ADDITIONAL_TOOLS_PROTOCOL,
    )
    assert not provider.supports_targeted_tool_projection(
        model="gpt-verified-snapshot",
        protocol=OPENAI_ADDITIONAL_TOOLS_PROTOCOL,
    )
    with pytest.raises(ValueError, match="not established"):
        provider.preflight_targeted_tool_projection(
            model="gpt-verified-snapshot",
            protocol=OPENAI_ADDITIONAL_TOOLS_PROTOCOL,
        )


@pytest.mark.anyio
async def test_openai_unverified_native_projection_never_reaches_provider_transport() -> None:
    marker, projection = _targeted_projection_fixture()
    request = ModelRequest(
        model="gpt-unverified",
        messages=[Message.text("user", "go"), marker],
        targeted_tool_projection=projection,
        **_native_cache_anchor_fields(),
    )
    transport = RecordingTransport()
    provider = OpenAIProvider(api_key="k", transport=transport)

    events = [event async for event in provider.stream(request)]

    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert events[0].payload["error"]
    assert transport.calls == []

    with pytest.raises(ValueError, match="not established"):
        await provider.count_input_tokens(request)
    assert transport.count_calls == []


def test_openai_targeted_projection_configuration_is_bounded() -> None:
    with pytest.raises(TypeError, match="iterable of model names"):
        OpenAIProvider(api_key="k", additional_tools_models={"gpt-verified": True})

    with pytest.raises(ValueError, match="cannot contain more than 256"):
        OpenAIProvider(
            api_key="k",
            additional_tools_models=(f"model-{index}" for index in range(257)),
        )

    with pytest.raises(ValueError, match="unique"):
        OpenAIProvider(
            api_key="k",
            additional_tools_models=("gpt-verified", "gpt-verified"),
        )

    with pytest.raises(ValueError, match="1024 UTF-8 bytes"):
        OpenAIProvider(api_key="k", additional_tools_models=("m" * 1025,))

    with pytest.raises(ValueError, match="surrogate"):
        OpenAIProvider(api_key="k", additional_tools_models=("model-\ud800",))


def test_targeted_projection_request_is_bounded() -> None:
    with pytest.raises(ValidationError, match="at most 32 items"):
        TargetedToolProjectionRequest(
            marker_id=f"sha256:{'a' * 64}",
            tools=tuple(
                {
                    "name": f"tool_{index:02d}",
                    "description": "Bounded targeted tool.",
                    "input_schema": {"type": "object"},
                }
                for index in range(33)
            ),
        )


class StaleChainRecoveryTransport:
    """404s on the first call (stale chain), succeeds on the second."""

    def __init__(self):
        self.payloads = []
        self._calls = 0

    async def stream_response_events(
        self,
        *,
        url,
        headers,
        payload,
        timeout_s,
        transport_idle_timeout_s,
        protocol_idle_timeout_s,
        semantic_progress_timeout_s,
        absolute_stream_timeout_s,
    ):
        self.payloads.append(payload)
        self._calls += 1
        if self._calls == 1:
            raise OpenAIAPIError(
                "OpenAI API request failed with HTTP 404: "
                '{"message":"Previous response with id resp_prev not found.","type":"invalid_request_error"}',
                status_code=404,
                error_type="invalid_request_error",
                error_code="previous_response_not_found",
                param="previous_response_id",
            )
            yield {}  # unreachable; makes this an async generator
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_new",
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        }


class NonStalePreviousResponseErrorTransport:
    def __init__(self):
        self.payloads = []

    async def stream_response_events(
        self,
        *,
        url,
        headers,
        payload,
        timeout_s,
        transport_idle_timeout_s,
        protocol_idle_timeout_s,
        semantic_progress_timeout_s,
        absolute_stream_timeout_s,
    ):
        self.payloads.append(payload)
        raise OpenAIAPIError(
            "OpenAI API request failed with HTTP 400: "
            '{"message":"previous_response_id cannot be used with conversation.",'
            '"type":"invalid_request_error"}',
            status_code=400,
            error_type="invalid_request_error",
            param="previous_response_id",
        )
        yield {}  # unreachable; makes this an async generator


@pytest.mark.anyio
async def test_server_mode_recovers_from_stale_previous_response_id() -> None:
    transport = StaleChainRecoveryTransport()
    provider = OpenAIProvider(api_key="k", reasoning_state="server", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "first"),
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "response_ref",
                            "id": "resp_prev",
                            "targeted_tool_marker_id": None,
                        },
                    )
                ],
            ),
            Message.text("user", "second"),
        ],
    )
    events = [e async for e in provider.stream(request)]
    assert any(e.type.name == "COMPLETED" for e in events)
    assert transport.payloads[0].get("previous_response_id") == "resp_prev"
    assert "previous_response_id" not in transport.payloads[1]
    assert transport.payloads[1]["store"] is True
    assert len(transport.payloads) == 2
    completed = next(event for event in events if event.type is ModelStreamEventType.COMPLETED)
    response_ref = next(
        item["state"]
        for item in completed.payload["provider_state"]
        if item["state"].get("type") == "response_ref"
    )
    assert response_ref["targeted_tool_marker_id"] is None


@pytest.mark.anyio
async def test_server_mode_stale_chain_replays_targeted_item_at_its_exact_position() -> None:
    marker, projection = _targeted_projection_fixture()
    transport = StaleChainRecoveryTransport()
    provider = OpenAIProvider(
        api_key="k",
        reasoning_state="server",
        transport=transport,
        additional_tools_models=("gpt-test",),
    )
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "inherited"),
            marker,
            Message(
                role=MessageRole.ASSISTANT,
                content=(
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "response_ref",
                            "id": "resp_prev",
                            "targeted_tool_marker_id": projection.marker_id,
                        },
                    ),
                ),
            ),
            Message.text("user", "continue"),
        ],
        targeted_tool_projection=projection,
        **_native_cache_anchor_fields(),
    )

    events = [event async for event in provider.stream(request)]

    assert any(event.type is ModelStreamEventType.COMPLETED for event in events)
    assert len(transport.payloads) == 2
    assert transport.payloads[0]["previous_response_id"] == "resp_prev"
    assert all(item.get("type") != "additional_tools" for item in transport.payloads[0]["input"])
    assert "previous_response_id" not in transport.payloads[1]
    assert [
        index
        for index, item in enumerate(transport.payloads[1]["input"])
        if item.get("type") == "additional_tools"
    ] == [1]
    completed = next(event for event in events if event.type is ModelStreamEventType.COMPLETED)
    response_ref = next(
        item["state"]
        for item in completed.payload["provider_state"]
        if item["state"].get("type") == "response_ref"
    )
    assert response_ref["targeted_tool_marker_id"] == projection.marker_id


@pytest.mark.anyio
async def test_server_mode_stale_chain_rebuilds_completed_hosted_search_in_order() -> None:
    from cayu.messages import (
        CitationPart,
        CitationProvenance,
        HostedToolCallPart,
        WebSearchAction,
        WebSearchSource,
    )

    model_step_id = "mstep_00000000000000000000000000000000"
    model_attempt_id = "matt_00000000000000000000000000000000"
    prior_assistant = Message(
        role=MessageRole.ASSISTANT,
        content=[
            HostedToolCallPart(
                call_id="ws_unknown",
                status="outcome_unknown",
                provider_name="openai",
                model="gpt-test",
                model_step_id=model_step_id,
                model_attempt_id=model_attempt_id,
            ),
            HostedToolCallPart(
                call_id="ws_completed",
                status="completed",
                action=WebSearchAction(
                    type="search",
                    query="Cayu",
                    sources=(
                        WebSearchSource(
                            url="https://github.com/example/cayu",
                            title="Cayu",
                        ),
                    ),
                ),
                provider_name="openai",
                model="gpt-test",
                model_step_id=model_step_id,
                model_attempt_id=model_attempt_id,
            ),
            TextPart(text="Cayu source"),
            CitationPart(
                url="https://github.com/example/cayu",
                title="Cayu",
                start_index=0,
                end_index=4,
                provenance=CitationProvenance(provider_name="openai"),
                model_step_id=model_step_id,
                model_attempt_id=model_attempt_id,
            ),
            ToolCallPart(
                tool_call_id="call_1",
                tool_name="read_file",
                arguments={"path": "README.md"},
            ),
            ProviderStatePart(
                provider="openai",
                state={
                    "type": "response_ref",
                    "id": "resp_prev",
                    "targeted_tool_marker_id": None,
                },
            ),
        ],
    )
    transport = StaleChainRecoveryTransport()
    provider = OpenAIProvider(api_key="k", reasoning_state="server", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "first"),
            prior_assistant,
            Message.text("user", "second"),
        ],
    )

    events = [event async for event in provider.stream(request)]

    assert any(event.type is ModelStreamEventType.COMPLETED for event in events)
    replay_input = transport.payloads[1]["input"]
    assert [item.get("type") for item in replay_input] == [
        None,
        "web_search_call",
        "message",
        "function_call",
        None,
    ]
    assert replay_input[1] == {
        "type": "web_search_call",
        "id": "ws_completed",
        "status": "completed",
        "action": {
            "type": "search",
            "query": "Cayu",
            "sources": [
                {
                    "type": "url",
                    "url": "https://github.com/example/cayu",
                    "title": "Cayu",
                }
            ],
        },
    }
    assert replay_input[2]["content"] == [
        {
            "type": "output_text",
            "text": "Cayu source",
            "annotations": [
                {
                    "type": "url_citation",
                    "url": "https://github.com/example/cayu",
                    "title": "Cayu",
                    "start_index": 0,
                    "end_index": 4,
                }
            ],
        }
    ]
    assert replay_input[3]["call_id"] == "call_1"


@pytest.mark.anyio
async def test_server_mode_does_not_recover_non_stale_previous_response_error() -> None:
    transport = NonStalePreviousResponseErrorTransport()
    provider = OpenAIProvider(api_key="k", reasoning_state="server", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "response_ref",
                            "id": "resp_prev",
                            "targeted_tool_marker_id": None,
                        },
                    )
                ],
            ),
            Message.text("user", "second"),
        ],
    )

    events = [e async for e in provider.stream(request)]

    assert len(transport.payloads) == 1
    assert any(e.type.name == "ERROR" for e in events)


@pytest.mark.anyio
async def test_server_mode_does_not_recover_conflicting_stale_chain_identity() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.failed",
                    "response": {
                        "error": {
                            "type": "authentication_error",
                            "code": "previous_response_not_found",
                            "param": "previous_response_id",
                            "message": "Conflicting error identity.",
                        }
                    },
                }
            ]
        ]
    )
    provider = OpenAIProvider(api_key="k", reasoning_state="server", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "response_ref",
                            "id": "resp_prev",
                            "targeted_tool_marker_id": None,
                        },
                    )
                ],
            ),
            Message.text("user", "second"),
        ],
    )

    events = [event async for event in provider.stream(request)]

    assert len(transport.calls) == 1
    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert events[0].payload["retryable"] is False
    assert events[0].payload["provider_error_type"] == "authentication_error"
    assert events[0].payload["provider_error_code"] == "previous_response_not_found"


@pytest.mark.anyio
async def test_server_mode_recovers_from_in_band_stale_chain_identity() -> None:
    transport = RecordingTransport(
        stream_events=[
            [
                {
                    "type": "response.failed",
                    "response": {
                        "error": {
                            "type": "invalid_request_error",
                            "code": "previous_response_not_found",
                            "param": "previous_response_id",
                            "message": "Previous response not found.",
                        }
                    },
                }
            ],
            [_completed_sse("resp_new")],
        ]
    )
    provider = OpenAIProvider(api_key="k", reasoning_state="server", transport=transport)
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ProviderStatePart(
                        provider="openai",
                        state={
                            "type": "response_ref",
                            "id": "resp_prev",
                            "targeted_tool_marker_id": None,
                        },
                    )
                ],
            ),
            Message.text("user", "second"),
        ],
    )

    events = [event async for event in provider.stream(request)]

    assert len(transport.calls) == 2
    assert transport.calls[0]["payload"]["previous_response_id"] == "resp_prev"
    assert "previous_response_id" not in transport.calls[1]["payload"]
    assert events[-1].type == ModelStreamEventType.COMPLETED


def test_is_stale_chain_error_uses_typed_identity_not_message_text() -> None:
    assert openai_module._is_stale_chain_error(
        OpenAIAPIError(
            "chain gone",
            status_code=404,
            error_type="invalid_request_error",
            error_code="previous_response_not_found",
        )
    )
    assert openai_module._is_stale_chain_error(
        OpenAIAPIError("chain gone", status_code=404, param="previous_response_id")
    )
    # A stale code without the provider's 404 classification is insufficient.
    assert not openai_module._is_stale_chain_error(
        OpenAIAPIError("chain gone", error_code="previous_response_not_found")
    )
    # Recognized identities that contradict a stale 404 fail closed.
    assert not openai_module._is_stale_chain_error(
        OpenAIAPIError(
            "chain gone",
            status_code=404,
            error_type="authentication_error",
            error_code="previous_response_not_found",
            param="previous_response_id",
        )
    )
    assert not openai_module._is_stale_chain_error(
        OpenAIAPIError(
            "chain gone",
            status_code=404,
            error_code="server_error",
            param="previous_response_id",
        )
    )
    assert not openai_module._is_stale_chain_error(
        OpenAIAPIError(
            "chain gone",
            status_code=404,
            error_code="previous_response_not_found",
            param="api_key",
        )
    )
    # Message text alone no longer classifies: only structured identity does.
    assert not openai_module._is_stale_chain_error(
        OpenAIAPIError("Previous response with id resp_prev not found.")
    )
    # A different error about the same param (e.g. invalid combination) is not
    # a stale chain even though its message names previous_response_id.
    assert not openai_module._is_stale_chain_error(
        OpenAIAPIError(
            "previous_response_id resp_prev not found in conversation state.",
            status_code=400,
            error_type="invalid_request_error",
            param="previous_response_id",
        )
    )
    assert not openai_module._is_stale_chain_error(RuntimeError("previous response not found"))


def test_openai_api_error_from_response_captures_typed_identity() -> None:
    response = httpx.Response(
        404,
        headers={"content-type": "application/json", "retry-after": "3.5"},
        json={
            "error": {
                "message": "Previous response with id 'resp_prev' not found.",
                "type": "invalid_request_error",
                "param": "previous_response_id",
                "code": "previous_response_not_found",
            },
            "request_id": "req_123",
        },
    )

    error = openai_module._openai_api_error_from_response(
        response,
        "OpenAI API request failed",
        3.5,
    )

    assert isinstance(error, OpenAIAPIError)
    assert str(error) == "OpenAI API request failed"
    assert error.status_code == 404
    assert error.error_type == "invalid_request_error"
    assert error.error_code == "previous_response_not_found"
    assert error.param == "previous_response_id"
    assert error.request_id == "req_123"
    assert error.retryable is False
    assert error.retry_after_s == 3.5
    assert openai_module._is_stale_chain_error(error)


def test_openai_api_error_from_response_tolerates_non_json_body() -> None:
    response = httpx.Response(502, headers={"content-type": "text/html"}, text="bad gateway")

    error = openai_module._openai_api_error_from_response(
        response,
        "OpenAI API request failed",
        None,
    )

    assert error.status_code == 502
    assert error.error_type is None
    assert error.error_code is None
    assert error.param is None
    assert error.retryable is None
    assert not openai_module._is_stale_chain_error(error)


@pytest.mark.parametrize(
    ("status_code", "error_type", "error_code", "expected_retryable"),
    [
        pytest.param(401, "authentication_error", None, False, id="permanent"),
        pytest.param(500, "server_error", "server_error", True, id="transient"),
        pytest.param(500, "future_error", "future_code", None, id="unknown"),
        pytest.param(500, "authentication_error", "server_error", False, id="body-conflict"),
        pytest.param(429, "server_error", "server_error", False, id="status-conflict"),
    ],
)
def test_openai_http_error_uses_stream_identity_classification(
    status_code: int,
    error_type: str,
    error_code: str | None,
    expected_retryable: bool | None,
) -> None:
    response = httpx.Response(
        status_code,
        headers={"content-type": "application/json", "retry-after": "4"},
        json={"error": {"type": error_type, "code": error_code}},
    )

    error = openai_module._openai_api_error_from_response(response, "OpenAI failed", 4.0)

    assert error.status_code == status_code
    assert error.error_type == error_type
    assert error.error_code == error_code
    assert error.retryable is expected_retryable
    assert error.retry_after_s == 4.0


@pytest.mark.anyio
async def test_inline_mode_does_not_recover_on_stale_chain_error() -> None:
    transport = StaleChainRecoveryTransport()
    provider = OpenAIProvider(api_key="k", reasoning_state="inline", transport=transport)
    request = ModelRequest(model="gpt-test", messages=[Message.text("user", "hi")])
    events = [e async for e in provider.stream(request)]
    # Inline mode never recovers: exactly one transport call, error surfaces as MODEL_ERROR.
    assert len(transport.payloads) == 1
    assert any(e.type.name == "ERROR" for e in events)


def test_server_recovery_payload_drops_chain_and_provider_state():
    request = ModelRequest(
        model="gpt-test",
        messages=[
            Message.text("user", "first"),
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ProviderStatePart(
                        provider="openai",
                        state={"type": "reasoning", "id": "rs_1", "encrypted_content": "b"},
                    ),
                    ProviderStatePart(
                        provider="openai", state={"type": "response_ref", "id": "resp_prev"}
                    ),
                ],
            ),
            Message.text("user", "second"),
        ],
    )
    payload = build_openai_payload(request, reasoning_state="server", chain=False)
    assert "previous_response_id" not in payload
    assert payload["store"] is True
    texts = [c.get("text") for item in payload["input"] for c in item.get("content", [])]
    assert "first" in texts and "second" in texts
    types = [item.get("type") for item in payload["input"]]
    assert "reasoning" not in types and "response_ref" not in types


@pytest.mark.parametrize(
    "failure_kind",
    ["cleanup", "post_completion_provider", "post_completion_overflow", "post_completion_overload"],
)
def test_cayu_app_preserves_completion_when_tail_or_cleanup_fails(
    failure_kind: str,
) -> None:
    class CompletedThenFailureStream:
        def __init__(self) -> None:
            self._index = 0
            self.closed = False
            self.tail_reads = 0

        def __aiter__(self) -> CompletedThenFailureStream:
            return self

        async def __anext__(self) -> Mapping[str, Any]:
            self._index += 1
            if self._index == 1:
                return {"type": "response.output_text.delta", "delta": "ok"}
            if self._index == 2:
                return {
                    "type": "response.completed",
                    "response": {
                        "id": "response-1",
                        "model": "fake-model",
                        "status": "completed",
                        "output": [],
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                    },
                }
            if self._index == 3 and failure_kind.startswith("post_completion_"):
                self.tail_reads += 1
                error = (
                    {
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                        "message": "context overflow after completion",
                    }
                    if failure_kind == "post_completion_overflow"
                    else {
                        "type": "server_error",
                        "code": "server_error",
                        "message": "retryable failure after completion",
                    }
                )
                if failure_kind == "post_completion_overload":
                    error = {"code": "server_is_overloaded"}
                return {
                    "type": "response.failed",
                    "response": {"error": error},
                }
            raise StopAsyncIteration

        async def aclose(self) -> None:
            self.closed = True
            if failure_kind == "cleanup":
                raise RuntimeError("provider stream close failed")

    class CompletingTransport:
        def __init__(self) -> None:
            self.calls = 0
            self.source = CompletedThenFailureStream()

        def stream_response_events(self, **_kwargs: Any) -> CompletedThenFailureStream:
            self.calls += 1
            return self.source

    store = InMemorySessionStore()
    transport = CompletingTransport()
    provider = OpenAIProvider(api_key="test-key", transport=transport)
    app = CayuApp(
        session_store=store,
        config=CayuConfig(
            run=RunDefaults(retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0.0))
        ),
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))

    session_id = f"sess_completion_cleanup_{failure_kind}"
    events = asyncio.run(
        _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "hi")],
            ),
        )
    )
    transcript = asyncio.run(store.load_transcript(session_id))
    durable_events = asyncio.run(store.load_events(session_id))

    assert transport.calls == 1
    assert transport.source.closed
    assert transport.source.tail_reads == (0 if failure_kind == "cleanup" else 1)
    assert EventType.MODEL_RETRY not in {event.type for event in events}
    model_completions = [
        event for event in durable_events if event.type == EventType.MODEL_COMPLETED
    ]
    assert len(model_completions) == 1
    completion = model_completions[0]
    assert completion.payload["usage"] == {
        "input_tokens": 2,
        "output_tokens": 1,
    }
    assert completion.payload["usage_metrics"]["input_tokens"] == 2
    assert completion.payload["usage_metrics"]["output_tokens"] == 1
    assert completion.payload["usage_metrics"]["total_tokens"] == 3
    if failure_kind == "cleanup":
        assert EventType.MODEL_ERROR not in {event.type for event in events}
        assert completion.payload["stream_cleanup_failed"] is True
        assert completion.payload["step_classification"]["type"] == "final"
        assert events[-1].type == EventType.SESSION_COMPLETED
        assert [message.role for message in transcript] == ["user", "assistant"]
        assert transcript[-1].content[0].text == "ok"
    else:
        assert sum(event.type is EventType.MODEL_ERROR for event in events) == 1
        assert completion.payload["step_classification"]["type"] == "failed"
        assert events[-1].type == EventType.SESSION_FAILED
        assert [message.role for message in transcript] == ["user"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "reason", "stage", "field"),
    [
        (
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "web_search_call",
                    "id": "ws_safe",
                    "status": "completed",
                    "action": {"type": "sk-secret-malicious-action"},
                },
            },
            "web_search_action_type_is_unsupported",
            "hosted_tool",
            "output[].action.type",
        ),
        (
            {
                "type": "response.web_search_call.searching",
                "output_index": 0,
                "item_id": "sk-secret-malicious-identity",
            },
            "web_search_lifecycle_item_id_mismatch",
            "stream",
            None,
        ),
        (
            {"type": "response.created", "response": {"id": "sk-secret-other-response"}},
            "stream_emitted_conflicting_response_identities",
            "stream",
            None,
        ),
    ],
)
async def test_openai_protocol_diagnostics_survive_sqlite_and_unknown_retries(
    tmp_path,
    failure,
    reason,
    stage,
    field,
) -> None:
    from cayu.providers.hosted import OpenAIWebSearch

    raw = [
        {"type": "response.created", "response": {"id": "resp_safe"}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_safe", "status": "in_progress"},
        },
        failure,
    ]
    provider = OpenAIProvider(
        api_key="sk-secret",
        transport=RecordingTransport(stream_events=[raw]),
    )
    public = [
        event
        async for event in provider.stream(
            ModelRequest(
                model="gpt-5.6",
                messages=[Message.text("user", "hello")],
            )
        )
    ]
    public_error = next(event for event in public if event.type == ModelStreamEventType.ERROR)
    expected = {"provider_protocol_reason": reason, "provider_protocol_stage": stage}
    trace_tail, type_tail, identity_tail, native_tail = {
        "web_search_action_type_is_unsupported": (
            [3, "response.output_item.done", 0, "pending", "matches", "missing"],
            [3, "web_search_call", "web_search_call"],
            [3, "pending_here", 0],
            [
                3,
                "response.output_item.done",
                "present",
                0,
                "web_search_call",
                "missing",
                -1,
                "present",
                1,
            ],
        ),
        "web_search_lifecycle_item_id_mismatch": (
            [3, "response.web_search_call.searching", 0, "pending", "differs", "missing"],
            [3, "missing", "web_search_call"],
            [3, "unknown", -1],
            [
                3,
                "response.web_search_call.searching",
                "present",
                0,
                "missing",
                "missing",
                -1,
                "present",
                2,
            ],
        ),
        "stream_emitted_conflicting_response_identities": (
            [3, "response.created", -1, "absent", "missing", "differs"],
            [3, "missing", "missing"],
            [3, "missing", -1],
            [3, "response.created", "missing", -1, "missing", "missing", -1, "missing", 0],
        ),
    }[reason]
    expected.update(
        {
            "provider_protocol_stream_boundary": "native_adapter",
            "provider_protocol_stream_trace": json.dumps(
                [
                    [1, "response.created", -1, "absent", "missing", "unregistered"],
                    [2, "response.output_item.added", 0, "absent", "unregistered", "missing"],
                    trace_tail,
                ],
                separators=(",", ":"),
            ),
            "provider_protocol_stream_trace_truncated": 0,
            "provider_protocol_stream_item_types": json.dumps(
                [[1, "missing", "missing"], [2, "web_search_call", "missing"], type_tail],
                separators=(",", ":"),
            ),
            "provider_protocol_stream_identities": json.dumps(
                [[1, "missing", -1], [2, "unknown", -1], identity_tail],
                separators=(",", ":"),
            ),
            "provider_protocol_native_structure": json.dumps(
                [
                    [1, "response.created", "missing", -1, "missing", "missing", -1, "missing", 0],
                    [
                        2,
                        "response.output_item.added",
                        "present",
                        0,
                        "web_search_call",
                        "missing",
                        -1,
                        "present",
                        1,
                    ],
                    native_tail,
                ],
                separators=(",", ":"),
            ),
            "provider_protocol_native_structure_truncated": 0,
            "provider_protocol_native_aliases_exhausted": 0,
        }
    )
    if field is not None:
        expected["provider_protocol_field"] = field
    protocol_payload = {
        key: value
        for key, value in public_error.payload.items()
        if key.startswith("provider_protocol_")
    }
    # Protocol diagnostics may grow with additive provider evidence.  Preserve
    # assertions for the fields required by this regression without rejecting
    # newer, valid diagnostic fields emitted by the adapter.
    assert {key: protocol_payload[key] for key in expected} == expected
    assert "sk-secret" not in repr(public_error.payload)

    database = tmp_path / "protocol.sqlite3"
    store = SQLiteSessionStore(database)
    transport = RecordingTransport(stream_events=[raw, raw])
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(OpenAIProvider(api_key="sk-secret", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="gpt-5.6"), hosted_tools=[OpenAIWebSearch()]
    )
    events = await _collect_events(
        app,
        RunRequest(
            agent_name="assistant",
            session_id="protocol-diagnostics",
            messages=[Message.text("user", "hello")],
            retry_policy=RetryPolicy(max_attempts=5, max_unknown_attempts=2, initial_delay_s=0),
        ),
    )
    assert len(transport.calls) == 2
    retries = [event for event in events if event.type == EventType.MODEL_RETRY]
    assert len(retries) == 1
    assert retries[0].payload["reason"] == "unknown_provider"
    persisted = await SQLiteSessionStore(database).load_events("protocol-diagnostics")
    errors = [event for event in persisted if event.type == EventType.MODEL_ERROR]
    assert len(errors) == 2
    public_errors = [event for event in events if event.type == EventType.MODEL_ERROR]
    assert len(public_errors) == 2
    for event in [*errors, *public_errors]:
        assert event.payload["provider_error_type"] == "protocol_error"
        assert event.payload["effective_max_attempts"] == 2
        assert {
            key: value
            for key, value in event.payload.items()
            if key.startswith("provider_protocol_")
        } == protocol_payload
        assert "sk-secret" not in repr(event.payload)
    hosted = [event for event in persisted if event.type == EventType.MODEL_HOSTED_TOOL_CALL]
    assert [event.payload["status"] for event in hosted] == [
        "in_progress",
        "outcome_unknown",
        "in_progress",
        "outcome_unknown",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("reason", ["sk-secret", "x" * 10000, ["unhashable"], None])
async def test_openai_protocol_diagnostics_reject_untrusted_exception_attributes(reason) -> None:
    class MaliciousTransport(RecordingTransport):
        async def stream_response_events(self, **kwargs):
            error = OpenAIProtocolError("sk-secret prompt encrypted reasoning body")
            error.reason_code = reason
            error.provider_protocol_stage = "sk-secret"
            error.provider_protocol_field = "sk-secret"
            raise error
            yield {}

    provider = OpenAIProvider(api_key="sk-secret", transport=MaliciousTransport())
    events = [
        event
        async for event in provider.stream(
            ModelRequest(
                model="gpt-5.6",
                messages=[Message.text("user", "hello")],
            )
        )
    ]
    assert len(events) == 1
    assert events[0].payload == {
        "error": "OpenAIProtocolError: OpenAI provider failed",
        "error_type": "OpenAIProtocolError",
        "provider_error_type": "protocol_error",
        "provider_protocol_reason": "unspecified",
        "provider_protocol_stage": "unknown",
    }


@pytest.mark.anyio
async def test_openai_protocol_diagnostics_reject_string_subclass_without_inspecting_it() -> None:
    class UntrustedReason(str):
        def __hash__(self):
            raise AssertionError("Untrusted reason must not be hashed")

        def __str__(self):
            raise AssertionError("Untrusted reason must not be stringified")

    class FailingTransport(RecordingTransport):
        async def stream_response_events(self, **kwargs):
            raise OpenAIProtocolError(
                "secret response body",
                reason_code=UntrustedReason("web_search_action_type_is_unsupported"),
            )
            yield {}

    provider = OpenAIProvider(api_key="secret", transport=FailingTransport())
    events = [
        event
        async for event in provider.stream(
            ModelRequest(model="gpt-test", messages=[Message.text("user", "hello")])
        )
    ]
    assert events[0].payload["provider_protocol_reason"] == "unspecified"
    assert events[0].payload["provider_protocol_stage"] == "unknown"
    assert "secret" not in repr(events[0].payload)
