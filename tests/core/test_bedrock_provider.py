from __future__ import annotations

import asyncio
import base64
import threading
import time
import traceback
from collections.abc import AsyncIterator, Iterable, Iterator
from concurrent.futures import TimeoutError as FutureTimeoutError
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from tests.provider_traceback_assertions import (
    assert_cayu_traceback_does_not_retain,
    is_cayu_source_filename,
)

import cayu.providers.bedrock as bedrock_module
import cayu.providers.deadlines as provider_deadlines_module
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.artifacts import RESOLVED_FILE_ATTACHMENTS_OPTION, FileAttachmentKind, file_attachment
from cayu.budgets import ModelPrice, PriceBook
from cayu.context import StructuredOutputSpec
from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME
from cayu.messages import FilePart, ProviderStatePart, TextPart, ThinkingPart, ToolCallPart
from cayu.providers import (
    BedrockAPIError,
    BedrockContextOverflowError,
    BedrockError,
    BedrockProvider,
    ModelRequest,
    ModelStreamEvent,
    ModelStreamEventType,
    bedrock_billing_identity,
)
from cayu.providers.deadlines import (
    ProviderDeadlineKind,
    ProviderProgressKind,
    ProviderStreamDeadlineController,
    ProviderStreamDeadlines,
    bind_provider_deadline_controller,
    reset_provider_deadline_controller,
)
from cayu.tools import Tool, ToolContext, ToolResult, ToolSpec


class FakeBedrockClient:
    def __init__(self, events: Iterable[dict[str, Any]]) -> None:
        self.events = list(events)
        self.converse_calls: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []
        self.closed = False
        self.meta = SimpleNamespace(region_name="us-east-1")

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.converse_calls.append(kwargs)
        return {"stream": iter(self.events)}

    def count_tokens(self, **kwargs: Any) -> dict[str, Any]:
        self.count_calls.append(kwargs)
        return {"inputTokens": 17}

    def close(self) -> None:
        self.closed = True


class FakeClientError(RuntimeError):
    def __init__(
        self,
        *,
        code: str,
        message: str,
        status: int,
        request_id: str,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        headers = {} if retry_after is None else {"retry-after": retry_after}
        self.response = {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {
                "HTTPStatusCode": status,
                "RequestId": request_id,
                "HTTPHeaders": headers,
            },
        }


class FailingBedrockClient:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        raise self.error

    def count_tokens(self, **kwargs: Any) -> dict[str, Any]:
        raise self.error


def test_bedrock_request_footprint_options_include_effective_output_limit() -> None:
    provider = BedrockProvider(client=FakeBedrockClient([]), max_tokens=1234)
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Say hello")],
        options={
            "bedrock": {
                "inferenceConfig": {"temperature": 0.5},
                "additionalModelRequestFields": {"custom": "active-value"},
            }
        },
    )

    assert provider.request_footprint_options(request) == {
        "bedrock": {"inferenceConfig": {"maxTokens": 1234, "temperature": 0.5}}
    }
    assert provider.request_fingerprint_options(request) == {
        "bedrock": {
            "inferenceConfig": {"maxTokens": 1234, "temperature": 0.5},
            "additionalModelRequestFields": {"custom": "active-value"},
        }
    }


def test_bedrock_stream_error_projection_drops_unresolved_credential_strings() -> None:
    canaries = (
        "opaque-provider-field-7f3a9c1e5b2d4f6a8c0e",
        "opaque-message-value-1b3d5f7a9c2e4a6c8e0f",
        "123e4567-e89b-42d3-a456-426614174099",
    )
    client = FailingBedrockClient(
        FakeClientError(
            code=canaries[0],
            message=f"Authorization: Bearer {canaries[1]}",
            status=403,
            request_id=canaries[2],
        )
    )
    provider = BedrockProvider(client=client)

    events = collect(
        provider,
        ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")]),
    )

    retained = repr(events[0]) + events[0].model_dump_json()
    assert all(canary not in retained for canary in canaries)
    assert events[0].payload["error"] == "Bedrock provider failed"
    assert events[0].payload["status_code"] == 403
    assert "provider_error_code" not in events[0].payload
    assert "request_id" not in events[0].payload


def test_bedrock_count_error_drops_signer_credentials_and_raw_exception_graph() -> None:
    canary = "provider-aws-session-canary-0123456789"
    client = FailingBedrockClient(
        FakeClientError(
            code="AccessDeniedException",
            message=f"request signed with {canary}",
            status=403,
            request_id=canary,
        )
    )
    provider = BedrockProvider(client=client)
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Hello")],
    )

    with pytest.raises(BedrockAPIError) as exc_info:
        asyncio.run(provider.count_input_tokens(request))

    assert_cayu_traceback_does_not_retain(exc_info.value, provider)
    retained = str(exc_info.value) + repr(exc_info.value) + repr(vars(exc_info.value))
    assert canary not in retained
    assert str(exc_info.value) == "Bedrock provider failed"
    assert exc_info.value.response_body is None
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


class BlockingBedrockStream:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.released = threading.Event()
        self.closed = False

    def __iter__(self) -> BlockingBedrockStream:
        return self

    def __next__(self) -> dict[str, Any]:
        self.started.set()
        self.released.wait(timeout=5)
        raise StopIteration

    def close(self) -> None:
        self.closed = True
        self.released.set()


class BlockingBedrockClient:
    def __init__(self, stream: BlockingBedrockStream) -> None:
        self.stream = stream

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        return {"stream": self.stream}


class BlockingCloseBedrockStream(BlockingBedrockStream):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = threading.Event()
        self.close_released = threading.Event()

    def close(self) -> None:
        self.closed = True
        self.close_started.set()
        self.close_released.wait(timeout=5)


def collect(provider: BedrockProvider, request: ModelRequest) -> list[ModelStreamEvent]:
    async def run() -> list[ModelStreamEvent]:
        return [event async for event in provider.stream(request)]

    return asyncio.run(run())


def test_bedrock_provider_streams_text_and_usage_through_converse() -> None:
    client = FakeBedrockClient(
        [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hello"}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "end_turn"}},
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 11,
                        "outputTokens": 2,
                        "totalTokens": 13,
                        "cacheReadInputTokens": 3,
                        "cacheWriteInputTokens": 1,
                        "cacheDetails": [{"ttl": "5m", "inputTokens": 1}],
                    },
                    "metrics": {"latencyMs": 42},
                    "serviceTier": {"type": "default"},
                }
            },
        ]
    )
    provider = BedrockProvider(client=client, region_name="us-west-2")
    request = ModelRequest(
        model="us.anthropic.claude-sonnet-4-6-v1",
        messages=[
            Message.text("system", "Be concise."),
            Message.text("user", "Say hello."),
        ],
    )

    events = collect(provider, request)

    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "hello"
    assert events[1].completion is not None
    assert events[1].completion.finish_reason == "stop"
    assert events[1].payload == {
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 11,
            "output_tokens": 2,
            "total_tokens": 13,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 1,
            "cache_details": [{"ttl": "5m", "input_tokens": 1}],
        },
        "bedrock_usage": {
            "inputTokens": 11,
            "outputTokens": 2,
            "totalTokens": 13,
            "cacheReadInputTokens": 3,
            "cacheWriteInputTokens": 1,
            "cacheDetails": [{"ttl": "5m", "inputTokens": 1}],
        },
        "metrics": {"latencyMs": 42},
        "bedrock_service_tier": "default",
    }
    assert client.converse_calls == [
        {
            "modelId": "us.anthropic.claude-sonnet-4-6-v1",
            # Claude Sonnet 4 models cache by default on Bedrock.
            "system": [{"text": "Be concise."}, {"cachePoint": {"type": "default"}}],
            "messages": [{"role": "user", "content": [{"text": "Say hello."}]}],
            "inferenceConfig": {"maxTokens": 32_000},
        }
    ]


def test_bedrock_billing_identity_uses_actual_client_region_and_service_tier() -> None:
    client = FakeBedrockClient([])
    provider = BedrockProvider(client=client, region_name="eu-west-1")
    request = ModelRequest(
        model="global.anthropic.claude-sonnet-4-6",
        messages=[Message.text("user", "hello")],
        options={"bedrock": {"serviceTier": {"type": "reserved"}}},
    )

    identity = asyncio.run(provider.billing_identity_for_request(request))
    completed = provider.billing_identity_for_completion(
        identity,
        {"bedrock_service_tier": "default"},
    )

    assert identity.provider_name == "bedrock"
    assert identity.resource_id == request.model
    assert identity.request_evidence["source_region"] == "us-east-1"
    assert identity.request_evidence["profile_scope"] == "global"
    assert identity.request_evidence["requested_service_tier"] == "reserved"
    assert completed is not None
    assert completed.completion_evidence["effective_service_tier"] == "default"


def test_bedrock_billing_identity_drops_raw_credential_resolution_failure() -> None:
    canary = "provider-bedrock-billing-canary-0123456789"

    class FailingBillingProvider(BedrockProvider):
        async def _get_client(self) -> Any:
            error = RuntimeError(f"AWS credential resolution failed near {canary}")
            error.headers = {"Authorization": canary}
            error.add_note(f"resolver retained {canary}")
            raise error

    provider = FailingBillingProvider()
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "hello")],
    )

    with pytest.raises(BedrockError) as exc_info:
        asyncio.run(provider.billing_identity_for_request(request))

    assert_cayu_traceback_does_not_retain(exc_info.value, provider)
    retained = str(exc_info.value) + repr(exc_info.value) + repr(vars(exc_info.value))
    assert retained == "Bedrock provider failedBedrockError('Bedrock provider failed'){}"
    assert canary not in retained
    captured = traceback.TracebackException.from_exception(
        exc_info.value,
        capture_locals=True,
    )
    cayu_frames = [frame for frame in captured.stack if is_cayu_source_filename(frame.filename)]
    assert canary not in repr([(frame.name, frame.locals) for frame in cayu_frames])
    assert all(frame.name != "_get_client" for frame in captured.stack)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


@pytest.mark.parametrize(
    ("resource_type", "profile_scope", "message"),
    [
        ("invalid", None, "resource_type"),
        ("inference_profile", "invalid", "profile_scope"),
    ],
)
def test_bedrock_billing_identity_rejects_invalid_classification_literals(
    resource_type: Any,
    profile_scope: Any,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        bedrock_billing_identity(
            invoked_model="global.anthropic.claude-sonnet-4-6",
            source_region="us-east-1",
            resource_type=resource_type,
            profile_scope=profile_scope,
        )


@pytest.mark.parametrize(
    ("model_id", "resource_type", "profile_scope"),
    [
        (
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-v1:0",
            "foundation_model",
            None,
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:"
            "inference-profile/global.anthropic.claude-sonnet-v1:0",
            "inference_profile",
            "global",
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:"
            "inference-profile/us.anthropic.claude-sonnet-v1:0",
            "inference_profile",
            "geographic",
        ),
        (
            "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:"
            "inference-profile/us-gov.anthropic.claude-sonnet-v1:0",
            "inference_profile",
            "geographic",
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:prompt/ABCDEFGHIJ:1",
            "prompt",
            None,
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/profile-1",
            "application_inference_profile",
            None,
        ),
        ("arn:aws:bedrock", "unknown", None),
        ("arn:aws:s3:::bucket", "unknown", None),
        (
            "arn:aws:bedrock:us-east-1:123456789012:unsupported-resource/value:1",
            "unknown",
            None,
        ),
    ],
)
def test_bedrock_billing_identity_classifies_complete_arn_resource(
    model_id: str,
    resource_type: str,
    profile_scope: str | None,
) -> None:
    assert bedrock_module._bedrock_resource_identity(model_id) == (
        resource_type,
        profile_scope,
    )


def test_bedrock_provider_round_trips_tools_through_converse() -> None:
    client = FakeBedrockClient(
        [
            {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "tool-1", "name": "read_file"}},
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": '{"path":'}},
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": '"README.md"}'}},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "tool_use"}},
        ]
    )
    provider = BedrockProvider(client=client)
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[
            Message.text("user", "Read a file."),
            Message(
                role="assistant",
                content=[
                    TextPart(text="I'll read it."),
                    ToolCallPart(
                        tool_call_id="previous-tool",
                        tool_name="read_file",
                        arguments={"path": "OLD.md"},
                    ),
                ],
            ),
            Message.tool_result(
                tool_call_id="previous-tool",
                tool_name="read_file",
                content="old contents",
            ),
        ],
        tools=[
            {
                "name": "read_file",
                "description": "Read a file.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
    )

    events = collect(provider, request)

    assert events[0].type == ModelStreamEventType.TOOL_CALL
    assert events[0].payload == {
        "id": "tool-1",
        "name": "read_file",
        "arguments": {"path": "README.md"},
    }
    assert events[1].completion is not None
    assert events[1].completion.finish_reason == "tool_calls"
    assert client.converse_calls[0]["messages"] == [
        {"role": "user", "content": [{"text": "Read a file."}]},
        {
            "role": "assistant",
            "content": [
                {"text": "I'll read it."},
                {
                    "toolUse": {
                        "toolUseId": "previous-tool",
                        "name": "read_file",
                        "input": {"path": "OLD.md"},
                    }
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "previous-tool",
                        "content": [{"text": "old contents"}],
                        "status": "success",
                    }
                }
            ],
        },
    ]


def test_bedrock_provider_round_trips_reasoning_content_through_converse() -> None:
    client = FakeBedrockClient(
        [
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"reasoningContent": {"text": "think "}},
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"reasoningContent": {"text": "hard"}},
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"reasoningContent": {"signature": "signed"}},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 1,
                    "delta": {"reasoningContent": {"redactedContent": b"\x00\x01"}},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"messageStop": {"stopReason": "end_turn"}},
        ]
    )
    provider = BedrockProvider(client=client)
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[
            Message.text("user", "Reason first."),
            Message(
                role="assistant",
                content=[
                    ThinkingPart(
                        text="earlier thought",
                        provider_state={
                            "provider": "bedrock",
                            "protocol": "converse",
                            "protocol_version": "1",
                            "type": "reasoning_text",
                            "signature": "prior-sig",
                        },
                    ),
                    ThinkingPart(
                        provider_state={
                            "provider": "bedrock",
                            "protocol": "converse",
                            "protocol_version": "1",
                            "type": "redacted_content",
                            "data_base64": "AgM=",
                        }
                    ),
                    ProviderStatePart(provider="other", state={"opaque": True}),
                    TextPart(text="Earlier answer."),
                ],
            ),
            Message.text("user", "Continue."),
        ],
    )

    events = collect(provider, request)

    assert [event.type for event in events] == [
        ModelStreamEventType.THINKING,
        ModelStreamEventType.THINKING,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "think hard"
    assert events[0].payload == {
        "provider_state": {
            "provider": "bedrock",
            "protocol": "converse",
            "protocol_version": "1",
            "type": "reasoning_text",
            "signature": "signed",
        }
    }
    assert events[1].delta == ""
    assert events[1].payload == {
        "provider_state": {
            "provider": "bedrock",
            "protocol": "converse",
            "protocol_version": "1",
            "type": "redacted_content",
            "data_base64": "AAE=",
        }
    }
    assert client.converse_calls[0]["messages"][1] == {
        "role": "assistant",
        "content": [
            {
                "reasoningContent": {
                    "reasoningText": {"text": "earlier thought", "signature": "prior-sig"}
                }
            },
            {"reasoningContent": {"redactedContent": b"\x02\x03"}},
            {"text": "Earlier answer."},
        ],
    }


def test_bedrock_provider_counts_the_projected_conversation() -> None:
    client = FakeBedrockClient([])
    provider = BedrockProvider(client=client)
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("system", "Be concise."), Message.text("user", "Hello")],
        options={
            "bedrock": {
                "additionalModelRequestFields": {"top_k": 12},
                "inferenceConfig": {"temperature": 0.2},
            }
        },
    )

    result = asyncio.run(provider.count_input_tokens(request))

    assert result is not None
    assert result.input_tokens == 17
    assert result.method == "official"
    assert result.confidence == "high"
    assert client.count_calls == [
        {
            "modelId": "anthropic.claude-test",
            "input": {
                "converse": {
                    "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
                    "system": [{"text": "Be concise."}],
                    "additionalModelRequestFields": {"top_k": 12},
                }
            },
        }
    ]


@pytest.mark.parametrize(
    "message",
    [
        "The provided model doesn't support counting tokens.",
        "The provided model does not support CountTokens.",
    ],
)
def test_bedrock_provider_returns_none_when_model_does_not_support_count_tokens(
    message: str,
) -> None:
    provider = BedrockProvider(
        client=FailingBedrockClient(
            FakeClientError(
                code="ValidationException",
                message=message,
                status=400,
                request_id="aws-count-unsupported",
            )
        )
    )
    request = ModelRequest(
        model="us.anthropic.claude-sonnet-4-6",
        messages=[Message.text("user", "Hello")],
    )

    assert asyncio.run(provider.count_input_tokens(request)) is None


def test_bedrock_provider_preserves_other_count_tokens_validation_errors() -> None:
    provider = BedrockProvider(
        client=FailingBedrockClient(
            FakeClientError(
                code="ValidationException",
                message="The tool configuration is invalid.",
                status=400,
                request_id="aws-count-invalid",
            )
        )
    )
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Hello")],
    )

    with pytest.raises(BedrockAPIError, match="Bedrock provider failed"):
        asyncio.run(provider.count_input_tokens(request))


def test_bedrock_provider_preserves_typed_aws_error_fields() -> None:
    provider = BedrockProvider(
        client=FailingBedrockClient(
            FakeClientError(
                code="ThrottlingException",
                message="slow down",
                status=429,
                request_id="123e4567-e89b-42d3-a456-426614174001",
                retry_after="2.5",
            )
        )
    )

    events = collect(
        provider,
        ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")]),
    )

    assert len(events) == 1
    assert events[0].type == ModelStreamEventType.ERROR
    assert events[0].payload["provider"] == "bedrock"
    assert events[0].payload["status_code"] == 429
    assert events[0].payload["provider_error_code"] == "ThrottlingException"
    assert "request_id" not in events[0].payload
    assert events[0].payload["retryable"] is True
    assert events[0].payload["retry_after_s"] == 2.5


@pytest.mark.parametrize("retry_after", ["NaN", "Infinity", "-Infinity"])
def test_bedrock_provider_drops_non_finite_retry_after(retry_after: str) -> None:
    provider = BedrockProvider(
        client=FailingBedrockClient(
            FakeClientError(
                code="ThrottlingException",
                message="slow down",
                status=429,
                request_id="123e4567-e89b-42d3-a456-426614174001",
                retry_after=retry_after,
            )
        )
    )

    events = collect(
        provider,
        ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")]),
    )

    assert len(events) == 1
    assert events[0].type == ModelStreamEventType.ERROR
    assert events[0].payload["provider"] == "bedrock"
    assert events[0].payload["status_code"] == 429
    assert events[0].payload["retryable"] is True
    assert "retry_after_s" not in events[0].payload


def test_bedrock_provider_propagates_context_overflow_for_runtime_recovery() -> None:
    provider = BedrockProvider(
        client=FailingBedrockClient(
            FakeClientError(
                code="ValidationException",
                message="Input exceeds the maximum context window",
                status=400,
                request_id="123e4567-e89b-42d3-a456-426614174002",
            )
        )
    )

    async def run() -> None:
        request = ModelRequest(
            model="anthropic.claude-test", messages=[Message.text("user", "Hello")]
        )
        async for _event in provider.stream(request):
            pass

    try:
        asyncio.run(run())
    except BedrockContextOverflowError as exc:
        assert exc.request_id is None
        assert exc.retryable is False
    else:
        raise AssertionError("Expected BedrockContextOverflowError")


def test_bedrock_provider_preserves_original_stream_error_status() -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                {
                    "modelStreamErrorException": {
                        "message": "stream failed",
                        "originalStatusCode": 529,
                        "originalMessage": "upstream overloaded",
                    }
                }
            ]
        )
    )

    events = collect(
        provider,
        ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")]),
    )

    assert len(events) == 1
    assert events[0].type == ModelStreamEventType.ERROR
    assert events[0].payload["status_code"] == 529
    assert events[0].payload["provider_error_code"] == "modelStreamErrorException"
    assert events[0].payload["retryable"] is True
    assert events[0].payload["error"] == "Bedrock provider failed"


def test_bedrock_provider_types_streamed_context_overflow_for_runtime_recovery() -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [{"validationException": {"message": "Input exceeds the maximum context window"}}]
        )
    )

    async def run() -> None:
        request = ModelRequest(
            model="anthropic.claude-test", messages=[Message.text("user", "Hello")]
        )
        async for _event in provider.stream(request):
            pass

    with pytest.raises(BedrockContextOverflowError):
        asyncio.run(run())


def test_bedrock_provider_rejects_ambiguous_injected_client_configuration() -> None:
    with pytest.raises(ValueError, match="injected client"):
        BedrockProvider(client=FakeBedrockClient([]), profile_name="prod")


def test_bedrock_provider_projects_resolved_image_attachments() -> None:
    client = FakeBedrockClient([{"messageStop": {"stopReason": "end_turn"}}])
    provider = BedrockProvider(client=client)
    attachment = file_attachment(
        artifact_id="image-1",
        kind=FileAttachmentKind.IMAGE,
        filename="screen.png",
        content_type="image/png",
        size_bytes=3,
    )
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[
            Message(
                role="user",
                content=[TextPart(text="Inspect this."), FilePart(attachment=attachment)],
            )
        ],
        options={
            RESOLVED_FILE_ATTACHMENTS_OPTION: {
                "image-1": {
                    "artifact_id": "image-1",
                    "kind": "image",
                    "filename": "screen.png",
                    "content_type": "image/png",
                    "data_base64": base64.b64encode(b"png").decode("ascii"),
                    "metadata": {},
                }
            }
        },
    )

    collect(provider, request)

    assert client.converse_calls[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"text": "Inspect this."},
                {"image": {"format": "png", "source": {"bytes": b"png"}}},
            ],
        }
    ]


@pytest.mark.anyio
async def test_bedrock_provider_supports_structured_output_via_tools() -> None:
    client = FakeBedrockClient(
        [
            {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {
                        "toolUse": {
                            "toolUseId": "final-1",
                            "name": STRUCTURED_OUTPUT_TOOL_NAME,
                        }
                    },
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": '{"output":{"answer":"ok"}}'}},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "tool_use"}},
            {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12}}},
        ]
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(BedrockProvider(client=client), default=True)
    app.register_agent(AgentSpec(name="assistant", model="anthropic.claude-test"))

    events = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "Answer with structured output.")],
                structured_output=StructuredOutputSpec(
                    name="answer",
                    json_schema={
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                        "additionalProperties": False,
                    },
                ),
            )
        )
    ]

    validated = next(
        event for event in events if event.type == EventType.STRUCTURED_OUTPUT_VALIDATED
    )
    completed = next(event for event in events if event.type == EventType.MODEL_COMPLETED)
    assert validated.payload["output"] == {"answer": "ok"}
    usage_metrics = completed.payload["usage_metrics"]
    assert usage_metrics["provider_name"] == "bedrock"
    assert usage_metrics["input_tokens"] == 10
    assert usage_metrics["output_tokens"] == 2
    assert usage_metrics["total_tokens"] == 12
    cost = await app.get_session_cost(
        completed.session_id,
        PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="bedrock",
                    model="anthropic.claude-test",
                    match="exact",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("2"),
                    pricing_context={
                        "source_region": ("us-east-1",),
                        "service_tier": ("default",),
                    },
                ),
            )
        ),
    )
    assert cost.priced_model_steps == 1
    assert cost.line_items[0].provider_name == "bedrock"
    assert cost.line_items[0].model == "anthropic.claude-test"
    assert cost.line_items[0].total_cost == Decimal("0.000014")
    sent_tools = client.converse_calls[0]["toolConfig"]["tools"]
    assert any(tool["toolSpec"]["name"] == STRUCTURED_OUTPUT_TOOL_NAME for tool in sent_tools)


@pytest.mark.parametrize(
    ("raw_reason", "normalized"),
    [
        ("stop_sequence", "stop"),
        ("guardrail_intervened", "content_filter"),
        ("content_filtered", "content_filter"),
        ("model_context_window_exceeded", "length"),
        ("malformed_model_output", "error"),
        ("malformed_tool_use", "error"),
    ],
)
def test_bedrock_provider_normalizes_documented_stop_reasons(
    raw_reason: str, normalized: str
) -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient([{"messageStop": {"stopReason": raw_reason}}])
    )

    events = collect(
        provider,
        ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")]),
    )

    assert events[-1].completion is not None
    assert events[-1].completion.raw_finish_reason == raw_reason
    assert events[-1].completion.finish_reason == normalized


@pytest.mark.anyio
async def test_bedrock_provider_closes_blocking_sdk_stream_on_cancellation() -> None:
    canary = "provider-bedrock-cancel-canary-0123456789"
    stream = BlockingBedrockStream()
    provider = BedrockProvider(client=BlockingBedrockClient(stream), stream_close_timeout_s=1)
    request = ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")])

    async def consume() -> None:
        async for _event in provider.stream(request):
            pass

    task = asyncio.create_task(consume())
    started = await asyncio.to_thread(stream.started.wait, 1)
    assert started is True
    task.cancel(f"cancelled near {canary}")
    with pytest.raises(asyncio.CancelledError) as exc_info:
        await task

    assert_cayu_traceback_does_not_retain(exc_info.value, provider)
    assert stream.closed is True
    captured = traceback.TracebackException.from_exception(
        exc_info.value,
        capture_locals=True,
    )
    cayu_frames = [frame for frame in captured.stack if is_cayu_source_filename(frame.filename)]
    assert canary not in repr([(frame.name, frame.locals) for frame in cayu_frames])
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


def test_bedrock_context_overflow_traceback_drops_raw_sdk_credential_locals() -> None:
    canary = "provider-bedrock-overflow-canary-0123456789"
    provider = BedrockProvider(
        client=FailingBedrockClient(
            FakeClientError(
                code="ValidationException",
                message=f"maximum context exceeded near {canary}",
                status=400,
                request_id=canary,
            )
        )
    )

    async def consume() -> None:
        request = ModelRequest(
            model="anthropic.claude-test",
            messages=[Message.text("user", "Hello")],
        )
        async for _event in provider.stream(request):
            pass

    with pytest.raises(BedrockContextOverflowError) as exc_info:
        asyncio.run(consume())

    assert_cayu_traceback_does_not_retain(exc_info.value, provider)
    captured = traceback.TracebackException.from_exception(
        exc_info.value,
        capture_locals=True,
    )
    cayu_frames = [frame for frame in captured.stack if is_cayu_source_filename(frame.filename)]
    assert canary not in repr([(frame.name, frame.locals) for frame in cayu_frames])
    assert all(frame.name != "converse_stream" for frame in captured.stack)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


@pytest.mark.anyio
async def test_bedrock_provider_bounds_blocking_sdk_stream_close() -> None:
    stream = BlockingCloseBedrockStream()
    provider = BedrockProvider(
        client=BlockingBedrockClient(stream),
        stream_close_timeout_s=0.01,
    )
    request = ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")])

    async def consume() -> None:
        async for _event in provider.stream(request):
            pass

    task = asyncio.create_task(consume())
    assert await asyncio.to_thread(stream.started.wait, 1) is True
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=0.25)
        assert stream.close_started.is_set()
    finally:
        stream.close_released.set()
        stream.released.set()


@pytest.mark.anyio
async def test_bedrock_real_cancellation_during_deadline_worker_settlement_wins() -> None:
    class SettlementBlockingBedrockStream(BlockingBedrockStream):
        def __init__(self) -> None:
            super().__init__()
            self.close_started = threading.Event()

        def close(self) -> None:
            self.closed = True
            self.close_started.set()

    stream = SettlementBlockingBedrockStream()
    provider = BedrockProvider(
        client=BlockingBedrockClient(stream),
        stream_deadlines=ProviderStreamDeadlines(
            transport_idle_timeout_s=0.01,
            semantic_progress_timeout_s=1,
            protocol_idle_timeout_s=1,
            absolute_stream_timeout_s=1,
        ),
        stream_close_timeout_s=1,
    )
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Hello")],
    )

    async def consume() -> None:
        async for _event in provider.stream(request):
            pass

    task = asyncio.create_task(consume())
    try:
        assert await asyncio.to_thread(stream.close_started.wait, 1) is True
        task.cancel("caller cancellation during worker settlement")
        stream.released.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=0.25)
    finally:
        stream.released.set()


@pytest.mark.anyio
async def test_bedrock_provider_does_not_duplicate_events_after_queue_put_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_run_coroutine_threadsafe = asyncio.run_coroutine_threadsafe
    forced_timeout = threading.Event()

    class TimeoutOnceFuture:
        def __init__(self, future: Any) -> None:
            self.future = future

        def result(self, timeout: float | None = None) -> Any:
            result = self.future.result(timeout)
            if not forced_timeout.is_set():
                forced_timeout.set()
                raise FutureTimeoutError
            return result

        def cancel(self) -> bool:
            return self.future.cancel()

    def run_coroutine_threadsafe(coro: Any, loop: asyncio.AbstractEventLoop) -> Any:
        return TimeoutOnceFuture(original_run_coroutine_threadsafe(coro, loop))

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", run_coroutine_threadsafe)
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "once"}}},
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
    )
    request = ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")])

    events = [event async for event in provider.stream(request)]

    assert forced_timeout.is_set()
    assert [event.delta for event in events if event.type == ModelStreamEventType.TEXT_DELTA] == [
        "once"
    ]


@pytest.mark.anyio
async def test_bedrock_provider_excludes_consumer_pause_from_idle_deadlines() -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"text": "first"},
                    }
                },
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"text": "second"},
                    }
                },
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        ),
        stream_deadlines=ProviderStreamDeadlines(
            transport_idle_timeout_s=0.1,
            semantic_progress_timeout_s=1,
            protocol_idle_timeout_s=0.1,
            absolute_stream_timeout_s=2,
        ),
    )
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Hello")],
    )
    events = provider.stream(request)

    first = await anext(events)
    await asyncio.sleep(0.2)
    remaining = [event async for event in events]

    assert [event.type for event in [first, *remaining]] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert [first.delta, remaining[0].delta] == ["first", "second"]


class FakeBotocoreConfig:
    Config = dict


@pytest.mark.anyio
async def test_bedrock_provider_creates_lazy_client_once_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_loop_thread = threading.get_ident()
    creation_started = threading.Event()
    release_creation = threading.Event()
    creation_threads: list[int] = []
    client = FakeBedrockClient([])

    class FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            creation_threads.append(threading.get_ident())
            creation_started.set()
            release_creation.wait(timeout=1)

        def client(self, service_name: str, **kwargs: Any) -> FakeBedrockClient:
            assert service_name == "bedrock-runtime"
            return client

    class FakeBoto3:
        Session = FakeSession

    monkeypatch.setattr(bedrock_module, "_boto3_module", lambda: FakeBoto3)
    monkeypatch.setattr(bedrock_module, "_botocore_config_module", lambda: FakeBotocoreConfig)
    provider = BedrockProvider(region_name="us-west-2")
    tasks = [asyncio.create_task(provider._get_client()) for _ in range(8)]
    assert await asyncio.to_thread(creation_started.wait, 1) is True
    release_creation.set()

    clients = await asyncio.gather(*tasks)

    assert clients == [client] * 8
    assert len(creation_threads) == 1
    assert creation_threads[0] != event_loop_thread


@pytest.mark.anyio
async def test_bedrock_provider_aclose_only_closes_owned_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned_client = FakeBedrockClient([])
    injected_client = FakeBedrockClient([])

    class FakeSession:
        def client(self, service_name: str, **kwargs: Any) -> FakeBedrockClient:
            assert service_name == "bedrock-runtime"
            return owned_client

    class FakeBoto3:
        Session = FakeSession

    monkeypatch.setattr(bedrock_module, "_boto3_module", lambda: FakeBoto3)
    monkeypatch.setattr(bedrock_module, "_botocore_config_module", lambda: FakeBotocoreConfig)
    owned_provider = BedrockProvider()
    injected_provider = BedrockProvider(client=injected_client)
    assert await owned_provider._get_client() is owned_client

    await owned_provider.aclose()
    await injected_provider.aclose()

    assert owned_client.closed is True
    assert owned_provider._client is None
    assert injected_client.closed is False


@pytest.mark.anyio
async def test_bedrock_provider_reports_idle_stream_timeout_and_closes_stream() -> None:
    stream = BlockingBedrockStream()
    provider = BedrockProvider(
        client=BlockingBedrockClient(stream),
        stream_deadlines=ProviderStreamDeadlines(
            transport_idle_timeout_s=0.01,
            semantic_progress_timeout_s=1,
            protocol_idle_timeout_s=1,
            absolute_stream_timeout_s=1,
        ),
        stream_close_timeout_s=1,
    )
    request = ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")])

    events = [event async for event in provider.stream(request)]

    assert len(events) == 1
    assert events[0].type == ModelStreamEventType.ERROR
    assert events[0].payload["provider_deadline_kind"] == "transport_idle"
    assert events[0].payload["provider_effect_outcome"] == "unknown"
    assert events[0].payload["retryable"] is False
    assert stream.closed is True


@pytest.mark.anyio
async def test_bedrock_nonsettling_workers_hold_deadline_capacity_until_settlement() -> None:
    existing_owners = set(provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS)
    capacity = len(existing_owners) + 1

    class NonsettlingBedrockStream:
        def __init__(self) -> None:
            self.worker_started = threading.Event()
            self.worker_release = threading.Event()
            self.worker_finished = threading.Event()
            self.close_started = threading.Event()
            self.close_release = threading.Event()
            self.close_finished = threading.Event()

        def __iter__(self) -> NonsettlingBedrockStream:
            return self

        def __next__(self) -> dict[str, Any]:
            self.worker_started.set()
            self.worker_release.wait()
            self.worker_finished.set()
            raise StopIteration

        def close(self) -> None:
            self.close_started.set()
            self.close_release.wait()
            self.close_finished.set()

    class NonsettlingBedrockClient:
        def __init__(self, owned_stream: NonsettlingBedrockStream) -> None:
            self.stream = owned_stream
            self.converse_calls = 0

        def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            self.converse_calls += 1
            return {"stream": self.stream}

    stream = NonsettlingBedrockStream()
    first_client = NonsettlingBedrockClient(stream)
    first = BedrockProvider(
        client=first_client,
        stream_deadlines=ProviderStreamDeadlines(
            max_concurrent_streams=capacity,
            semantic_progress_timeout_s=1,
            protocol_idle_timeout_s=1,
            transport_idle_timeout_s=0.01,
            absolute_stream_timeout_s=1,
        ),
        stream_close_timeout_s=0.01,
    )
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Hello")],
    )

    try:
        first_events = [event async for event in first.runtime_stream(request)]

        assert [event.type for event in first_events] == [ModelStreamEventType.ERROR]
        assert first_events[0].payload["provider_deadline_kind"] == "transport_idle"
        assert stream.worker_started.is_set()
        assert stream.close_started.is_set()
        retained_owners = (
            provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS - existing_owners
        )
        assert len(retained_owners) == 1
        retained_owner = next(iter(retained_owners))
        rejected_client = FakeBedrockClient([{"messageStop": {"stopReason": "end_turn"}}])
        rejected = BedrockProvider(
            client=rejected_client,
            stream_deadlines=ProviderStreamDeadlines(max_concurrent_streams=capacity),
        )
        with pytest.raises(RuntimeError, match="deadline-read capacity is exhausted"):
            await anext(rejected.runtime_stream(request))
        assert rejected_client.converse_calls == []

        stream.worker_release.set()
        assert await asyncio.to_thread(stream.worker_finished.wait, 1) is True
        await asyncio.sleep(0)
        assert retained_owner in provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS

        stream.close_release.set()
        assert await asyncio.to_thread(stream.close_finished.wait, 1) is True
        for _ in range(20):
            await asyncio.sleep(0)
            if retained_owner not in provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS:
                break
        assert retained_owner not in provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS

        admitted_client = FakeBedrockClient([{"messageStop": {"stopReason": "end_turn"}}])
        admitted = BedrockProvider(
            client=admitted_client,
            stream_deadlines=ProviderStreamDeadlines(max_concurrent_streams=capacity),
        )
        admitted_events = [event async for event in admitted.runtime_stream(request)]
        assert [event.type for event in admitted_events] == [ModelStreamEventType.COMPLETED]
        assert len(admitted_client.converse_calls) == 1
    finally:
        stream.worker_release.set()
        stream.close_release.set()


@pytest.mark.anyio
async def test_bedrock_deadline_preserves_bounded_close_failure_diagnostic() -> None:
    secret = "bedrock-close-secret-must-not-survive"

    class FailingCloseBedrockStream(BlockingBedrockStream):
        def close(self) -> None:
            self.closed = True
            self.released.set()
            raise RuntimeError(secret)

    stream = FailingCloseBedrockStream()
    provider = BedrockProvider(
        client=BlockingBedrockClient(stream),
        stream_deadlines=ProviderStreamDeadlines(
            transport_idle_timeout_s=0.01,
            semantic_progress_timeout_s=1,
            protocol_idle_timeout_s=1,
            absolute_stream_timeout_s=1,
        ),
        stream_close_timeout_s=1,
    )
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Hello")],
    )

    events = [event async for event in provider.stream(request)]

    assert len(events) == 1
    payload = events[0].payload
    assert payload["provider_deadline_kind"] == "transport_idle"
    assert payload["stream_cleanup_failed"] is True
    assert payload["provider_effect_outcome"] == "unknown"
    assert secret not in repr(payload)


@pytest.mark.anyio
async def test_bedrock_provider_rejects_duplicate_content_block_start() -> None:
    block = {
        "contentBlockStart": {
            "contentBlockIndex": 0,
            "start": {"toolUse": {"toolUseId": "tool-1", "name": "read_file"}},
        }
    }
    provider = BedrockProvider(client=FakeBedrockClient([block, block]))
    request = ModelRequest(
        model="anthropic.claude-test",
        messages=[Message.text("user", "Hello")],
    )

    events = [event async for event in provider.runtime_stream(request)]

    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert events[0].payload["error_type"] == "BedrockProtocolError"
    assert "provider_deadline_kind" not in events[0].payload


def test_bedrock_provider_reports_unfinished_tool_blocks() -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                {
                    "contentBlockStart": {
                        "contentBlockIndex": 0,
                        "start": {"toolUse": {"toolUseId": "tool-1", "name": "read_file"}},
                    }
                },
                {"messageStop": {"stopReason": "tool_use"}},
            ]
        )
    )
    request = ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")])

    events = collect(provider, request)

    assert len(events) == 1
    assert events[0].type == ModelStreamEventType.ERROR
    assert events[0].payload["error"] == "Bedrock provider protocol failure"


_MALFORMED_TOOL_CANARY = "bedrock-malformed-tool-canary-0123456789"


def _tool_block(index: int, tool_use_id: str, tool_input: str) -> list[dict[str, Any]]:
    return [
        {
            "contentBlockStart": {
                "contentBlockIndex": index,
                "start": {"toolUse": {"toolUseId": tool_use_id, "name": "read_file"}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": index,
                "delta": {"toolUse": {"input": tool_input}},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": index}},
    ]


def _malformed_tool_block(index: int = 0) -> list[dict[str, Any]]:
    return _tool_block(index, "tool-bad", '{"path":"' + _MALFORMED_TOOL_CANARY)


def _terminal(stop_reason: str) -> list[dict[str, Any]]:
    return [
        {"messageStop": {"stopReason": stop_reason}},
        {
            "metadata": {
                "usage": {
                    "inputTokens": 10,
                    "outputTokens": 5,
                    "totalTokens": 20,
                    "cacheReadInputTokens": 3,
                    "cacheWriteInputTokens": 2,
                }
            }
        },
    ]


def _hello_request() -> ModelRequest:
    return ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hello")])


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("malformed_tool_use", "error"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
    ],
)
@pytest.mark.parametrize(
    "tool_input",
    [
        '{"path":',
        '["README.md"]',
        "null",
        '{"x":NaN}',
        '{"x":-Infinity}',
        '{"x":1e999}',
        '{"x":' + "9" * 5000 + "}",
        '{"x":' + "[" * 100_000 + "]" * 100_000 + "}",
    ],
    ids=[
        "truncated_json",
        "non_object_json",
        "null_json",
        "nan",
        "negative_infinity",
        "overflowing_float",
        "oversized_integer",
        "deep_nesting",
    ],
)
def test_bedrock_provider_reports_terminal_usage_after_malformed_tool_input(
    stop_reason: str,
    finish_reason: str,
    tool_input: str,
) -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                {"messageStart": {"role": "assistant"}},
                *_tool_block(0, "tool-bad", tool_input),
                *_terminal(stop_reason),
            ]
        )
    )

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [ModelStreamEventType.COMPLETED]
    assert events[0].payload["stop_reason"] == stop_reason
    assert events[0].payload["usage"] == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 20,
        "cache_read_input_tokens": 3,
        "cache_creation_input_tokens": 2,
    }
    assert events[0].completion is not None
    assert events[0].completion.finish_reason == finish_reason


_VALID_TOOL_CALL_PAYLOAD = {
    "id": "tool-good",
    "name": "read_file",
    "arguments": {"path": "README.md"},
}


@pytest.mark.parametrize(
    ("stop_reason", "keeps_complete_calls"),
    [
        ("malformed_tool_use", False),
        ("max_tokens", True),
        ("model_context_window_exceeded", True),
    ],
)
@pytest.mark.parametrize("malformed_first", [False, True], ids=["valid_first", "malformed_first"])
def test_bedrock_provider_emits_complete_tool_calls_only_for_truncation(
    stop_reason: str,
    keeps_complete_calls: bool,
    malformed_first: bool,
) -> None:
    tool_blocks = [
        _tool_block(1, "tool-good", '{"path":"README.md"}'),
        _malformed_tool_block(2),
    ]
    if malformed_first:
        tool_blocks.reverse()
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Reading."}}},
                {"contentBlockStop": {"contentBlockIndex": 0}},
                *tool_blocks[0],
                *tool_blocks[1],
                *_terminal(stop_reason),
            ]
        )
    )

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        *([ModelStreamEventType.TOOL_CALL] if keeps_complete_calls else []),
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "Reading."
    if keeps_complete_calls:
        assert events[1].payload == _VALID_TOOL_CALL_PAYLOAD
    assert events[-1].payload["stop_reason"] == stop_reason
    assert events[-1].payload["usage"]["total_tokens"] == 20


def test_bedrock_provider_keeps_output_after_withheld_tool_calls() -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                *_tool_block(0, "tool-good", '{"path":"README.md"}'),
                {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "And more."}}},
                {"contentBlockStop": {"contentBlockIndex": 1}},
                *_malformed_tool_block(2),
                *_terminal("malformed_tool_use"),
            ]
        )
    )

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].delta == "And more."


@pytest.mark.parametrize("stop_reason", ["malformed_tool_use", "max_tokens"])
def test_bedrock_provider_drops_every_malformed_block_in_a_turn(stop_reason: str) -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [*_malformed_tool_block(0), *_malformed_tool_block(1), *_terminal(stop_reason)]
        )
    )

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [ModelStreamEventType.COMPLETED]
    assert events[0].payload["usage"]["total_tokens"] == 20


@pytest.mark.parametrize(
    ("stop_reason", "keeps_complete_calls"),
    [("malformed_tool_use", False), ("max_tokens", True), ("model_context_window_exceeded", True)],
)
def test_bedrock_provider_drops_a_tool_block_cut_off_by_its_terminal(
    stop_reason: str,
    keeps_complete_calls: bool,
) -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                *_tool_block(0, "tool-good", '{"path":"README.md"}'),
                *_malformed_tool_block(1)[:2],
                *_terminal(stop_reason),
            ]
        )
    )

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [
        *([ModelStreamEventType.TOOL_CALL] if keeps_complete_calls else []),
        ModelStreamEventType.COMPLETED,
    ]
    assert events[-1].payload["stop_reason"] == stop_reason


def test_bedrock_provider_keeps_event_order_for_valid_tool_turns() -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [
                *_tool_block(0, "tool-1", '{"path":"A.md"}'),
                {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "Then B."}}},
                {"contentBlockStop": {"contentBlockIndex": 1}},
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 2,
                        "delta": {"reasoningContent": {"text": "B next."}},
                    }
                },
                {"contentBlockStop": {"contentBlockIndex": 2}},
                *_tool_block(3, "tool-2", ""),
                *_terminal("tool_use"),
            ]
        )
    )

    events = collect(provider, _hello_request())

    assert [(event.type, event.payload.get("id")) for event in events] == [
        (ModelStreamEventType.TOOL_CALL, "tool-1"),
        (ModelStreamEventType.TEXT_DELTA, None),
        (ModelStreamEventType.THINKING, None),
        (ModelStreamEventType.TOOL_CALL, "tool-2"),
        (ModelStreamEventType.COMPLETED, None),
    ]
    assert events[3].payload["arguments"] == {}


class _PacedBedrockClient(FakeBedrockClient):
    def __init__(self, events: Iterable[dict[str, Any]], *, pause_s: float) -> None:
        super().__init__(events)
        self.pause_s = pause_s

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.converse_calls.append(kwargs)

        def paced() -> Iterator[dict[str, Any]]:
            for event in self.events:
                time.sleep(self.pause_s)
                yield event

        return {"stream": paced()}


@pytest.mark.anyio
async def test_bedrock_held_text_after_a_tool_call_counts_as_semantic_progress() -> None:
    text_deltas = [
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": f"part {index} "}}}
        for index in range(6)
    ]
    provider = BedrockProvider(
        client=_PacedBedrockClient(
            [
                *_tool_block(0, "tool-good", '{"path":"README.md"}'),
                *text_deltas,
                {"contentBlockStop": {"contentBlockIndex": 1}},
                *_terminal("tool_use"),
            ],
            pause_s=0.05,
        ),
        stream_deadlines=ProviderStreamDeadlines(semantic_progress_timeout_s=0.2),
    )

    events = [event async for event in provider.runtime_stream(_hello_request())]

    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        *[ModelStreamEventType.TEXT_DELTA] * len(text_deltas),
        ModelStreamEventType.COMPLETED,
    ]


@pytest.mark.anyio
async def test_bedrock_held_output_reports_the_progress_it_reported_when_yielded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[ProviderProgressKind] = []
    monkeypatch.setattr(bedrock_module, "observe_provider_semantic_progress", observed.append)

    async def raw_events() -> AsyncIterator[dict[str, Any]]:
        for raw in [
            *_tool_block(0, "tool-1", '{"path":"A.md"}'),
            {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "  "}}},
            {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "More."}}},
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 2,
                    "delta": {"reasoningContent": {"text": "Next."}},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 2}},
            *_tool_block(3, "tool-2", ""),
        ]:
            yield raw
        yield {"messageStop": {"stopReason": "tool_use"}}

    events = [event async for event in bedrock_module.bedrock_converse_stream_events(raw_events())]

    assert len(events) == 6
    assert observed == [
        ProviderProgressKind.TOOL_CALL,
        ProviderProgressKind.TOOL_CALL,
        ProviderProgressKind.TOOL_CALL,
        ProviderProgressKind.CONTENT,
        ProviderProgressKind.REASONING,
        ProviderProgressKind.REASONING,
        ProviderProgressKind.TOOL_CALL,
        ProviderProgressKind.TOOL_CALL,
        ProviderProgressKind.TERMINAL,
    ]


@pytest.mark.anyio
async def test_bedrock_held_whitespace_text_is_recorded_without_progress() -> None:
    controller = ProviderStreamDeadlineController(
        ProviderStreamDeadlines(semantic_progress_timeout_s=300)
    )
    token = bind_provider_deadline_controller(controller)
    whitespace_evidence: list[bool] = []

    async def raw_events() -> AsyncIterator[dict[str, Any]]:
        for raw in _tool_block(0, "tool-1", '{"path":"A.md"}'):
            yield raw
        yield {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "\n "}}}
        evidence = controller.evidence((ProviderDeadlineKind.SEMANTIC_IDLE,))
        whitespace_evidence.append(evidence.whitespace_since_progress)
        yield {"messageStop": {"stopReason": "tool_use"}}

    try:
        events = [
            event async for event in bedrock_module.bedrock_converse_stream_events(raw_events())
        ]
    finally:
        reset_provider_deadline_controller(token)

    assert whitespace_evidence == [True]
    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        ModelStreamEventType.TEXT_DELTA,
        ModelStreamEventType.COMPLETED,
    ]


def test_bedrock_provider_completes_malformed_tool_turn_without_usage_metadata() -> None:
    provider = BedrockProvider(
        client=FakeBedrockClient(
            [*_malformed_tool_block(), {"messageStop": {"stopReason": "malformed_tool_use"}}]
        )
    )

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [ModelStreamEventType.COMPLETED]
    assert events[0].payload == {"stop_reason": "malformed_tool_use"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tail_events", "error_match"),
    [
        ([], "before messageStop"),
        ([{"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5}}}], "before messageStop"),
    ],
    ids=[
        "no_terminal",
        "metadata_without_message_stop",
    ],
)
async def test_bedrock_stream_fails_malformed_tool_input_without_truncation_terminal(
    tail_events: list[dict[str, Any]],
    error_match: str,
) -> None:
    async def raw_events():
        for raw in [*_malformed_tool_block(), *tail_events]:
            yield raw

    emitted: list[ModelStreamEvent] = []
    with pytest.raises(bedrock_module.BedrockProtocolError, match=error_match) as raised:
        async for event in bedrock_module.bedrock_converse_stream_events(raw_events()):
            emitted.append(event)

    assert emitted == []
    assert _MALFORMED_TOOL_CANARY not in str(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw_input",
    [f'{{"path":"{_MALFORMED_TOOL_CANARY}', f'["{_MALFORMED_TOOL_CANARY}"]'],
    ids=["invalid_json", "json_array"],
)
@pytest.mark.parametrize(
    ("tail_events", "expected_stop_reason"),
    [
        (_terminal("tool_use"), "tool_use"),
        (_terminal("end_turn"), "end_turn"),
        (_terminal("tool_use")[::-1], "tool_use"),
    ],
    ids=["tool_use_stop", "end_turn_stop", "metadata_before_tool_use_stop"],
)
async def test_bedrock_stream_marks_malformed_tool_input_unavailable_on_other_stops(
    raw_input: str,
    tail_events: list[dict[str, Any]],
    expected_stop_reason: str,
) -> None:
    async def raw_events():
        for raw in [*_tool_block(0, "tool-bad", raw_input), *tail_events]:
            yield raw

    events = [event async for event in bedrock_module.bedrock_converse_stream_events(raw_events())]

    assert [event.type for event in events] == [
        ModelStreamEventType.TOOL_CALL,
        ModelStreamEventType.COMPLETED,
    ]
    assert events[0].payload == {
        "id": "tool-bad",
        "name": "read_file",
        "arguments": {},
        "arguments_state": "unavailable",
    }
    assert events[1].payload["stop_reason"] == expected_stop_reason
    assert _MALFORMED_TOOL_CANARY not in repr(events)


def test_bedrock_provider_reports_protocol_error_for_malformed_tool_without_terminal() -> None:
    provider = BedrockProvider(client=FakeBedrockClient(_malformed_tool_block()))

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert events[0].payload == {
        "error": "Bedrock provider protocol failure",
        "error_type": "BedrockProtocolError",
    }
    assert _MALFORMED_TOOL_CANARY not in repr(events[0])


@pytest.mark.parametrize(
    "raw_events",
    [
        [
            *_malformed_tool_block(),
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": "}"}}}},
            *_terminal("malformed_tool_use"),
        ],
        [
            {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {}}}},
            *_terminal("malformed_tool_use"),
        ],
    ],
    ids=["delta_after_stop", "tool_start_without_identity"],
)
def test_bedrock_provider_keeps_invalid_tool_protocol_shapes_as_errors(
    raw_events: list[dict[str, Any]],
) -> None:
    provider = BedrockProvider(client=FakeBedrockClient(raw_events))

    events = collect(provider, _hello_request())

    assert [event.type for event in events] == [ModelStreamEventType.ERROR]
    assert events[0].payload["error_type"] == "BedrockProtocolError"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stop_reason", "classification"),
    [("malformed_tool_use", "failed"), ("max_tokens", "length")],
)
async def test_bedrock_malformed_tool_turn_records_billed_usage_without_tool_calls(
    stop_reason: str,
    classification: str,
) -> None:
    client = FakeBedrockClient(
        [
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Reading."}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            *_malformed_tool_block(1),
            {"messageStop": {"stopReason": stop_reason}},
            {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}},
        ]
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(BedrockProvider(client=client), default=True)
    app.register_agent(AgentSpec(name="assistant", model="anthropic.claude-test"))

    events = [
        event
        async for event in app.run(
            RunRequest(agent_name="assistant", messages=[Message.text("user", "Read it.")])
        )
    ]

    assert not [event for event in events if event.type.value.startswith("tool.call")]
    assert EventType.MODEL_ERROR not in [event.type for event in events]
    completed = next(event for event in events if event.type == EventType.MODEL_COMPLETED)
    assert completed.payload["completion"]["raw_finish_reason"] == stop_reason
    assert completed.payload["step_classification"]["type"] == classification
    usage_metrics = completed.payload["usage_metrics"]
    assert usage_metrics["input_tokens"] == 10
    assert usage_metrics["output_tokens"] == 5
    assert usage_metrics["total_tokens"] == 15
    cost = await app.get_session_cost(
        completed.session_id,
        PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="bedrock",
                    model="anthropic.claude-test",
                    match="exact",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("2"),
                    pricing_context={
                        "source_region": ("us-east-1",),
                        "service_tier": ("default",),
                    },
                ),
            )
        ),
    )
    assert cost.priced_model_steps == 1
    assert cost.line_items[0].total_cost == Decimal("0.00002")
    assert _MALFORMED_TOOL_CANARY not in repr(events)


class _RecordingReadFileTool(Tool):
    spec = ToolSpec(
        name="read_file",
        description="Read a file.",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        max_terminal_payload_bytes=1024,
    )

    def __init__(self) -> None:
        self.paths: list[str] = []

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.paths.append(args["path"])
        return ToolResult(content="contents")


class _TurnsBedrockClient(FakeBedrockClient):
    def __init__(self, turns: list[list[dict[str, Any]]]) -> None:
        super().__init__([])
        self.turns = turns

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.converse_calls.append(kwargs)
        return {"stream": iter(self.turns[len(self.converse_calls) - 1])}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stop_reason", "tool_runs"),
    [("malformed_tool_use", False), ("max_tokens", True)],
)
async def test_bedrock_malformed_tool_turn_runs_complete_calls_only_after_truncation(
    stop_reason: str,
    tool_runs: bool,
) -> None:
    client = _TurnsBedrockClient(
        [
            [
                *_tool_block(0, "tool-good", '{"path":"README.md"}'),
                *_malformed_tool_block(1),
                *_terminal(stop_reason),
            ],
            [
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Done."}}},
                {"contentBlockStop": {"contentBlockIndex": 0}},
                *_terminal("end_turn"),
            ],
        ]
    )
    tool = _RecordingReadFileTool()
    app = CayuApp(enable_logging=False)
    app.register_provider(BedrockProvider(client=client), default=True)
    app.register_agent(AgentSpec(name="assistant", model="anthropic.claude-test"), tools=[tool])

    events = [
        event
        async for event in app.run(
            RunRequest(agent_name="assistant", messages=[Message.text("user", "Read it.")])
        )
    ]

    completions = [event for event in events if event.type == EventType.MODEL_COMPLETED]
    assert completions[0].payload["completion"]["raw_finish_reason"] == stop_reason
    assert completions[0].payload["usage_metrics"]["output_tokens"] == 5
    assert tool.paths == (["README.md"] if tool_runs else [])
    assert len(client.converse_calls) == (2 if tool_runs else 1)
    assert EventType.MODEL_ERROR not in [event.type for event in events]


@pytest.mark.parametrize(
    "field_name",
    [
        "transport_idle_timeout_s",
        "protocol_idle_timeout_s",
        "semantic_progress_timeout_s",
        "absolute_stream_timeout_s",
    ],
)
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 10**1000],
)
def test_bedrock_provider_rejects_nonfinite_stream_deadline(
    field_name: str,
    value: int | float,
) -> None:
    with pytest.raises(ValueError, match=field_name):
        BedrockProvider(
            client=FakeBedrockClient([]),
            stream_deadlines=ProviderStreamDeadlines(**{field_name: value}),
        )


@pytest.mark.parametrize(
    "stream_close_timeout_s",
    [float("nan"), float("inf"), float("-inf"), 10**1000],
)
def test_bedrock_provider_rejects_nonfinite_stream_close_timeout(
    stream_close_timeout_s: int | float,
) -> None:
    with pytest.raises(ValueError, match="stream_close_timeout_s"):
        BedrockProvider(
            client=FakeBedrockClient([]),
            stream_close_timeout_s=stream_close_timeout_s,
        )


@pytest.mark.anyio
async def test_bedrock_stream_rejects_semantic_output_after_message_stop() -> None:
    async def raw_events():
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "late"}}}

    with pytest.raises(bedrock_module.BedrockProtocolError, match="after messageStop"):
        [event async for event in bedrock_module.bedrock_converse_stream_events(raw_events())]


@pytest.mark.parametrize(
    ("prefix_events", "expected_progress", "error_match"),
    [
        (
            (
                {
                    "contentBlockStart": {
                        "contentBlockIndex": 0,
                        "start": {
                            "toolUse": {
                                "toolUseId": "tool-1",
                                "name": "read_file",
                            }
                        },
                    }
                },
            ),
            ProviderProgressKind.TOOL_CALL,
            "unfinished tool blocks",
        ),
        (
            (
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"reasoningContent": {"text": "still thinking"}},
                    }
                },
            ),
            ProviderProgressKind.REASONING,
            "unfinished reasoning blocks",
        ),
    ],
    ids=["tool", "reasoning"],
)
@pytest.mark.anyio
async def test_bedrock_message_stop_rejects_unfinished_assembly_before_tail(
    prefix_events: tuple[dict[str, Any], ...],
    expected_progress: ProviderProgressKind,
    error_match: str,
) -> None:
    tail_read = False

    async def raw_events() -> AsyncIterator[dict[str, Any]]:
        nonlocal tail_read
        for event in prefix_events:
            yield event
        yield {"messageStop": {"stopReason": "end_turn"}}
        tail_read = True
        raise AssertionError("optional Bedrock tail must not be read")

    controller = ProviderStreamDeadlineController(
        ProviderStreamDeadlines(semantic_progress_timeout_s=300)
    )
    token = bind_provider_deadline_controller(controller)
    events = bedrock_module.bedrock_converse_stream_events(raw_events())
    try:
        with pytest.raises(bedrock_module.BedrockProtocolError, match=error_match):
            await anext(events)
        evidence = controller.evidence((ProviderDeadlineKind.SEMANTIC_IDLE,))
    finally:
        await events.aclose()
        reset_provider_deadline_controller(token)

    assert tail_read is False
    assert evidence.last_progress_kind is expected_progress


@pytest.mark.anyio
async def test_bedrock_stream_accepts_metadata_after_message_stop() -> None:
    async def raw_events():
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 2}}}

    events = [event async for event in bedrock_module.bedrock_converse_stream_events(raw_events())]
    assert events[-1].payload["usage"] == {"input_tokens": 1, "output_tokens": 2}


@pytest.mark.anyio
async def test_bedrock_stream_rejects_repeated_metadata_without_refreshing_progress() -> None:
    async def raw_events() -> AsyncIterator[dict[str, Any]]:
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 2}}}
        yield {"metadata": {}}

    controller = ProviderStreamDeadlineController(
        ProviderStreamDeadlines(semantic_progress_timeout_s=300)
    )
    token = bind_provider_deadline_controller(controller)
    events = bedrock_module.bedrock_converse_stream_events(raw_events())
    try:
        completed = await anext(events)
        accepted = controller.evidence((ProviderDeadlineKind.SEMANTIC_IDLE,))
        with pytest.raises(bedrock_module.BedrockProtocolError, match="repeated metadata"):
            await anext(events)
        rejected = controller.evidence((ProviderDeadlineKind.SEMANTIC_IDLE,))
    finally:
        await events.aclose()
        reset_provider_deadline_controller(token)

    assert completed.payload["usage"] == {"input_tokens": 1, "output_tokens": 2}
    assert accepted.last_progress_kind is ProviderProgressKind.USAGE
    assert rejected.last_progress_kind is ProviderProgressKind.USAGE
    assert rejected.last_progress_elapsed_s == accepted.last_progress_elapsed_s


@pytest.mark.anyio
async def test_bedrock_runtime_persists_completion_before_stalled_metadata_tail_failure() -> None:
    class TerminalMetadataBlockingStream(BlockingBedrockStream):
        def __init__(self) -> None:
            super().__init__()
            self.index = 0

        def __iter__(self):
            return self

        def __next__(self) -> dict[str, Any]:
            if self.index == 0:
                self.index += 1
                return {"messageStop": {"stopReason": "end_turn"}}
            if self.index == 1:
                self.index += 1
                return {
                    "metadata": {
                        "usage": {
                            "inputTokens": 3,
                            "outputTokens": 2,
                            "totalTokens": 5,
                        }
                    }
                }
            self.released.wait(timeout=5)
            raise StopIteration

        def close(self) -> None:
            self.closed = True
            self.released.set()

    stream = TerminalMetadataBlockingStream()
    provider = BedrockProvider(
        client=BlockingBedrockClient(stream),
        stream_deadlines=ProviderStreamDeadlines(
            transport_idle_timeout_s=0.02,
            semantic_progress_timeout_s=1,
            protocol_idle_timeout_s=1,
            absolute_stream_timeout_s=1,
        ),
        stream_close_timeout_s=1,
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="anthropic.claude-test"))
    session_id = "bedrock-completed-before-stalled-tail"
    observed = []

    async for event in app.run(
        RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[Message.text("user", "Hello")],
        )
    ):
        observed.append(event)

    durable_events = await app.session_store.load_events(session_id)
    completed = [event for event in durable_events if event.type is EventType.MODEL_COMPLETED]
    assert len(completed) == 1
    assert completed[0].payload["usage_metrics"]["input_tokens"] == 3
    assert completed[0].payload["usage_metrics"]["output_tokens"] == 2
    assert completed[0].payload["step_classification"]["type"] == "failed"
    assert [event.type for event in observed].count(EventType.MODEL_COMPLETED) == 1
    assert observed[-1].type is EventType.SESSION_FAILED
    assert observed[-1].payload["error"] == (
        "Model provider stream exceeded its transport_idle deadline."
    )
    assert observed[-1].payload["error_type"] == "ModelProviderError"
    assert EventType.MODEL_RETRY not in {event.type for event in observed}
    assert await app.session_store.load_active_model_completion_stage(session_id) is None
    assert stream.closed is True


@pytest.mark.anyio
async def test_bedrock_runtime_persists_message_stop_before_stalled_optional_tail() -> None:
    class TerminalBlockingStream(BlockingBedrockStream):
        def __init__(self) -> None:
            super().__init__()
            self.message_stop_emitted = False

        def __next__(self) -> dict[str, Any]:
            if not self.message_stop_emitted:
                self.message_stop_emitted = True
                return {"messageStop": {"stopReason": "end_turn"}}
            return super().__next__()

    stream = TerminalBlockingStream()
    provider = BedrockProvider(
        client=BlockingBedrockClient(stream),
        stream_deadlines=ProviderStreamDeadlines(
            transport_idle_timeout_s=0.02,
            semantic_progress_timeout_s=1,
            protocol_idle_timeout_s=1,
            absolute_stream_timeout_s=1,
        ),
        stream_close_timeout_s=1,
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="anthropic.claude-test"))
    session_id = "bedrock-message-stop-before-stalled-optional-tail"
    observed = [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "Hello")],
            )
        )
    ]

    durable_events = await app.session_store.load_events(session_id)
    completed = [event for event in durable_events if event.type is EventType.MODEL_COMPLETED]
    assert len(completed) == 1
    assert completed[0].payload["completion"]["raw_finish_reason"] == "end_turn"
    assert "usage" not in completed[0].payload
    assert completed[0].payload["step_classification"]["type"] == "failed"
    assert [event.type for event in observed].count(EventType.MODEL_COMPLETED) == 1
    assert observed[-1].type is EventType.SESSION_FAILED
    assert observed[-1].payload["error"] == (
        "Model provider stream exceeded its transport_idle deadline."
    )
    assert observed[-1].payload["error_type"] == "ModelProviderError"
    assert EventType.MODEL_RETRY not in {event.type for event in observed}
    assert await app.session_store.load_active_model_completion_stage(session_id) is None
    assert stream.closed is True


class _BarrierBedrockClient(FakeBedrockClient):
    """Each stream opens only once every other stream has opened too."""

    def __init__(self, parties: int) -> None:
        super().__init__(
            [
                {"messageStart": {"role": "assistant"}},
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok"}}},
                {"contentBlockStop": {"contentBlockIndex": 0}},
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
        self.barrier = threading.Barrier(parties, timeout=10)

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.barrier.wait()
        return super().converse_stream(**kwargs)


@pytest.mark.anyio
async def test_bedrock_streams_do_not_wait_for_the_default_executor() -> None:
    # A one-thread default executor: if streams held its threads, the second
    # stream could never open and the barrier would break.
    from concurrent.futures import ThreadPoolExecutor

    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    parties = 3
    client = _BarrierBedrockClient(parties)
    provider = BedrockProvider(client=client)
    request = ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hi")])

    async def consume() -> list[Any]:
        return [event async for event in provider.stream(request)]

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(consume() for _ in range(parties))), timeout=20
        )
    finally:
        executor.shutdown(wait=False)
    for events in results:
        assert events[-1].completion is not None
    assert len(client.converse_calls) == parties


class _GatedBedrockClient(FakeBedrockClient):
    """The first stream blocks in ``converse_stream`` until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__(
            [
                {"messageStart": {"role": "assistant"}},
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = 0

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        if self.calls == 1:
            self.release.wait(10)
            self.finished.set()
        return super().converse_stream(**kwargs)


def test_bedrock_stream_outliving_its_loop_releases_admission_when_it_finishes() -> None:
    client = _GatedBedrockClient()
    provider = BedrockProvider(
        client=client,
        stream_deadlines=ProviderStreamDeadlines(
            transport_idle_timeout_s=0.2,
            protocol_idle_timeout_s=0.2,
            semantic_progress_timeout_s=0.2,
            absolute_stream_timeout_s=0.3,
            max_concurrent_streams=1,
        ),
        stream_close_timeout_s=0.1,
    )
    request = ModelRequest(model="anthropic.claude-test", messages=[Message.text("user", "Hi")])
    existing_owners = set(provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS)

    async def consume() -> list[Any]:
        return [event async for event in provider.stream(request)]

    # The first stream times out while its read is still blocked, and its loop closes.
    first = asyncio.run(consume())
    assert first[-1].type is ModelStreamEventType.ERROR
    assert provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS - existing_owners

    client.release.set()
    assert client.finished.wait(5)
    deadline = time.monotonic() + 5
    while (
        provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS - existing_owners
        and time.monotonic() < deadline
    ):
        time.sleep(0.02)
    assert not provider_deadlines_module._PROVIDER_DEADLINE_AWAIT_OWNERS - existing_owners

    second = asyncio.run(consume())
    assert second[-1].completion is not None
