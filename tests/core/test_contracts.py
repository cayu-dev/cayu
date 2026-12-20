from __future__ import annotations

import asyncio
import errno
import inspect
import math
import pickle
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from types import SimpleNamespace

import pytest
from pydantic import SecretStr, TypeAdapter, ValidationError
from tests._session_provenance import fixture_session_invocation

import cayu.artifacts
import cayu.artifacts.local as artifact_local_module
import cayu.exceptions
import cayu.runners._subprocess as runner_subprocess_module
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    MAX_DURABLE_JSON_NESTING,
    MIN_DURABLE_JSON_INTEGER,
    DurableValueError,
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_json_value,
    copy_json_object,
    copy_json_value,
    extract_durable_value_error,
    require_clean_nonblank,
    require_durable_json_text,
    require_durable_text,
    require_nonblank,
    safe_durable_value_error_details,
    validate_json_value,
)
from cayu.agents import AgentSpec
from cayu.approvals.business import BusinessApprovalRouting
from cayu.approvals.tools import (
    ResolutionActor,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
    copy_resolution_actor,
)
from cayu.approvals.user_input import UserInputResponse
from cayu.artifacts import (
    ArtifactListResult,
    ArtifactMetadata,
    ArtifactReadResult,
    ArtifactScope,
    ArtifactStoreUnavailableError,
    FileAttachment,
    FileAttachmentKind,
    InvalidArtifactIdError,
    LocalArtifactStore,
    ResolvedFileAttachment,
    copy_artifact_read_result,
    file_attachment,
    file_attachment_from_payload,
)
from cayu.budgets.usage import UsageMetrics
from cayu.configuration import DEFAULT_MAX_STEPS, MAX_STEPS
from cayu.context.structured_output import (
    StructuredOutputSpec,
    StructuredOutputStrategy,
    validate_structured_output_text,
)
from cayu.environments import Environment, EnvironmentSpec
from cayu.events import EVENT_ID_MAX_CHARS, Event, EventType, copy_event
from cayu.mcp import McpServerSpec
from cayu.messages import (
    FilePart,
    Message,
    MessageRole,
    ProviderStatePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    copy_message,
    copy_message_part,
)
from cayu.observability.events import InMemoryEventSink
from cayu.providers import (
    InputTokenCountConfidence,
    InputTokenCountMethod,
    InputTokenCountResult,
    ModelContextOverflowError,
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
    ModelStreamEventType,
    copy_input_token_count_result,
    copy_model_stream_event,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.runners import ExecCommand, ExecResult, LocalRunner
from cayu.runtime._model_errors import (
    copy_provider_hook_error_control,
    model_provider_error_from_payload,
)
from cayu.runtime.loop_policies import LoopPolicy
from cayu.runtime.retry_policy import RetryReason, retry_decision
from cayu.sessions._model_failover import ModelTarget
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import ResumeRequest, RunRequest, copy_resume_request, copy_run_request
from cayu.sessions.store import SessionStore
from cayu.storage import KnowledgeEntry, KnowledgeHit
from cayu.storage.memory import copy_knowledge_entry
from cayu.tasks.dispatch import (
    DispatchHandle,
    DispatchRequest,
    DispatchStatus,
    copy_dispatch_request,
)
from cayu.tools.base import (
    _POLICY_DENIAL_TEXT_MAX_BYTES,
    _POLICY_DENIAL_TRUNCATION_MARKER,
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
    _bound_policy_denial_text,
)
from cayu.tools.policy import (
    StaticToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.vaults import (
    REDACTED_SECRET,
    ResolvedSecret,
    SecretEnv,
    SecretRef,
    StaticVault,
    copy_secret_ref,
)
from cayu.workflows.base import WorkflowSpec
from cayu.workspaces import LocalWorkspace, WorkspaceListResult, WorkspaceReadResult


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

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content=args["text"], structured={"echoed": args["text"]})


def test_message_text_constructor():
    message = Message.text(MessageRole.USER, "hello")

    assert message.role == MessageRole.USER
    assert message.content == (TextPart(text="hello"),)


def test_event_has_stable_contract_fields():
    event = Event(
        type=EventType.SESSION_STARTED,
        session_id="sess_1",
        agent_name="orchestrator",
        environment_name="local",
        payload={"ok": True},
    )

    assert event.type == EventType.SESSION_STARTED
    assert event.session_id == "sess_1"
    assert event.agent_name == "orchestrator"
    assert event.environment_name == "local"
    assert event.payload == {"ok": True}
    assert event.id
    assert event.timestamp


def test_event_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        Event(type=EventType.SESSION_STARTED, session_id="sess_1", typo=True)  # type: ignore[call-arg]


def test_event_rejects_blank_identity_fields():
    with pytest.raises(ValidationError, match="cannot be blank"):
        Event(type=EventType.SESSION_STARTED, session_id=" ")

    with pytest.raises(ValidationError, match="cannot be blank"):
        Event(type=EventType.SESSION_STARTED, session_id="sess_1", id=" ")

    with pytest.raises(ValidationError, match="cannot be blank"):
        Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            environment_name=" ",
        )


def test_event_rejects_ids_beyond_the_public_replay_limit():
    Event(
        type=EventType.SESSION_STARTED,
        session_id="sess_1",
        id="e" * EVENT_ID_MAX_CHARS,
    )

    with pytest.raises(ValidationError, match="at most 512 characters"):
        Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            id="e" * (EVENT_ID_MAX_CHARS + 1),
        )


def test_event_requires_namespace_for_custom_types():
    event = Event(type="custom.pm.status.changed", session_id="sess_1")

    assert event.type == "custom.pm.status.changed"

    with pytest.raises(ValidationError, match="custom"):
        Event(type="model.starteddd", session_id="sess_1")

    malformed_custom_types = [
        "custom..bad",
        "custom. ",
        "custom.foo.",
        "custom.foo..bar",
        "custom.foo bar",
    ]
    for event_type in malformed_custom_types:
        with pytest.raises(ValidationError, match="dot-separated"):
            Event(type=event_type, session_id="sess_1")


def test_dispatch_request_validates_boundary_data():
    structured_output = StructuredOutputSpec(
        json_schema={
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
    )
    request = DispatchRequest(
        session_id="sess_dispatch",
        messages=[Message.text("user", "continue")],
        dispatch_id="dispatch_1",
        metadata={"source": "test"},
        structured_output=structured_output,
    )
    structured_output.json_schema["required"].append("mutated")

    assert request.session_id == "sess_dispatch"
    assert request.dispatch_id == "dispatch_1"
    assert request.max_steps == DEFAULT_MAX_STEPS
    assert "max_steps" not in request.model_fields_set
    assert request.metadata == {"source": "test"}
    assert request.structured_output is not None
    assert request.structured_output.json_schema["required"] == ["answer"]

    with pytest.raises(ValidationError, match="cannot be blank"):
        DispatchRequest(
            session_id=" ",
            messages=[Message.text("user", "continue")],
        )

    with pytest.raises(ValidationError, match="cannot be empty"):
        DispatchRequest(
            session_id="sess_dispatch",
            messages=[],
        )

    with pytest.raises(ValidationError, match="JSON-compatible"):
        DispatchRequest(
            session_id="sess_dispatch",
            messages=[Message.text("user", "continue")],
            metadata={"bad": object()},
        )


def test_runtime_only_loop_policies_do_not_break_request_json_schema():
    class NoopLoopPolicy(LoopPolicy):
        pass

    schema_classes = [
        RunRequest,
        ResumeRequest,
        DispatchRequest,
        ToolApprovalRequest,
        ToolApprovalRecoveryRequest,
    ]
    for schema_class in schema_classes:
        schema = schema_class.model_json_schema()
        assert "loop_policies" not in schema.get("properties", {})

    policy = NoopLoopPolicy()
    request = RunRequest(
        agent_name="assistant",
        messages=[Message.text("user", "hello")],
        loop_policies=(policy,),
    )

    assert request.loop_policies == (policy,)
    assert "loop_policies" not in request.model_dump()

    with pytest.raises(TypeError, match="LoopPolicy"):
        RunRequest(
            agent_name="assistant",
            messages=[Message.text("user", "hello")],
            loop_policies=(object(),),
        )


def test_dispatch_handle_validates_boundary_data():
    handle = DispatchHandle(
        dispatch_id="dispatch_1",
        session_id="sess_dispatch",
        backend="inline",
        status=DispatchStatus.COMPLETED,
        metadata={"events": 3},
    )

    assert handle.dispatch_id == "dispatch_1"
    assert handle.status == DispatchStatus.COMPLETED
    assert handle.metadata == {"events": 3}

    with pytest.raises(ValidationError, match="cannot be blank"):
        DispatchHandle(
            dispatch_id=" ",
            session_id="sess_dispatch",
            backend="inline",
        )

    with pytest.raises(ValidationError, match="JSON-compatible"):
        DispatchHandle(
            dispatch_id="dispatch_1",
            session_id="sess_dispatch",
            backend="inline",
            metadata={"bad": object()},
        )


def test_static_tool_policy_allows_by_default_and_denies_explicit_names():
    session = Session(
        id="sess_policy",
        agent_name="assistant",
        provider_name="fake",
        model="fake-model",
        invocation=fixture_session_invocation("sess_policy"),
        status=SessionStatus.RUNNING,
    )
    request = ToolPolicyRequest(
        session=session,
        agent=AgentSpec(name="assistant", model="fake-model"),
        tool_name="write_file",
        tool_call_id="call_1",
        arguments={"path": "notes/result.txt"},
    )

    default_policy = StaticToolPolicy()
    default_result = asyncio.run(default_policy.authorize(request))
    assert default_result.decision == ToolPolicyDecision.ALLOW

    denied_policy = StaticToolPolicy(deny=["write_file"])
    denied_result = asyncio.run(denied_policy.authorize(request))
    assert denied_result.decision == ToolPolicyDecision.DENY
    assert denied_result.reason == "Tool denied by policy: write_file"


def test_session_defaults_causal_budget_id_to_session_id():
    session = Session(
        id="sess_default_budget",
        agent_name="assistant",
        provider_name="fake",
        model="fake-model",
        invocation=fixture_session_invocation("sess_default_budget"),
    )

    assert session.id
    assert session.causal_budget_id == session.id


def test_static_tool_policy_allowlist_blocks_unlisted_tools_and_deny_wins():
    session = Session(
        id="sess_policy",
        agent_name="assistant",
        provider_name="fake",
        model="fake-model",
        invocation=fixture_session_invocation("sess_policy"),
        status=SessionStatus.RUNNING,
    )
    request = ToolPolicyRequest(
        session=session,
        agent=AgentSpec(name="assistant", model="fake-model"),
        tool_name="exec_command",
        tool_call_id="call_1",
    )

    allowlist_policy = StaticToolPolicy(allow=["read_file"])
    allowlist_result = asyncio.run(allowlist_policy.authorize(request))
    assert allowlist_result.decision == ToolPolicyDecision.DENY
    assert allowlist_result.reason == "Tool not allowed by policy: exec_command"

    deny_wins_policy = StaticToolPolicy(allow=["exec_command"], deny=["exec_command"])
    deny_wins_result = asyncio.run(deny_wins_policy.authorize(request))
    assert deny_wins_result.decision == ToolPolicyDecision.DENY
    assert deny_wins_result.reason == "Tool denied by policy: exec_command"


def test_tool_policy_contract_rejects_invalid_boundary_data():
    session = Session(
        id="sess_policy",
        agent_name="assistant",
        provider_name="fake",
        model="fake-model",
        invocation=fixture_session_invocation("sess_policy"),
        status=SessionStatus.RUNNING,
    )
    agent = AgentSpec(name="assistant", model="fake-model")

    with pytest.raises(ValidationError, match="cannot be blank"):
        ToolPolicyRequest(
            session=session,
            agent=agent,
            tool_name=" ",
            tool_call_id="call_1",
        )

    with pytest.raises(ValidationError, match="JSON-compatible"):
        ToolPolicyRequest(
            session=session,
            agent=agent,
            tool_name="read_file",
            tool_call_id="call_1",
            arguments={"bad": object()},
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason=" ")

    with pytest.raises(ValidationError, match="JSON-compatible"):
        ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            metadata={"bad": object()},
        )

    with pytest.raises(ValueError, match="cannot be blank"):
        StaticToolPolicy(allow=["read_file", " "])

    with pytest.raises(TypeError, match="iterable"):
        StaticToolPolicy(deny="read_file")  # type: ignore[arg-type]


def test_tool_result_supports_text_structured_and_artifacts():
    tool = EchoTool()
    result = asyncio.run(
        tool.run(
            ToolContext(session_id="sess_1", agent_name="agent"),
            {"text": "ok"},
        )
    )

    assert result.content == "ok"
    assert result.structured == {"echoed": "ok"}
    assert result.artifacts == []
    assert result.is_error is False


def test_policy_denial_text_bound_is_utf8_safe_and_idempotent():
    exact = "a" * _POLICY_DENIAL_TEXT_MAX_BYTES
    assert _bound_policy_denial_text(exact) == exact

    oversized = "🙂" * _POLICY_DENIAL_TEXT_MAX_BYTES
    bounded = _bound_policy_denial_text(oversized)
    assert len(bounded.encode("utf-8")) <= _POLICY_DENIAL_TEXT_MAX_BYTES
    assert bounded.endswith(_POLICY_DENIAL_TRUNCATION_MARKER)
    assert _bound_policy_denial_text(bounded) == bounded

    # A custom policy can bypass ordinary input validation and return a lone
    # surrogate. Its denial must remain fail-closed and durably valid UTF-8.
    assert _bound_policy_denial_text("unsafe\ud800reason") == "unsafe?reason"


def test_tool_result_rejects_coerced_error_flags():
    with pytest.raises(ValidationError):
        ToolResult(content="failed", is_error="true")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolResultPart(
            tool_call_id="call_1",
            tool_name="echo",
            is_error="true",  # type: ignore[arg-type]
        )


def test_core_value_objects_own_mutable_constructor_inputs():
    payload = {"nested": {"value": "original"}}
    event = Event(
        type=EventType.SESSION_STARTED,
        session_id="sess_1",
        environment_name="local",
        payload=payload,
    )

    agent_metadata = {"nested": {"value": "original"}}
    agent = AgentSpec(
        name="assistant",
        model="fake-model",
        metadata=agent_metadata,
    )

    workflow_metadata = {"nested": {"value": "original"}}
    workflow = WorkflowSpec(name="workflow", metadata=workflow_metadata)

    tool_result_structured = {"nested": {"values": [{"value": "original"}]}}
    tool_result_artifacts = [{"nested": {"values": [{"value": "original"}]}}]
    tool_result = ToolResult(
        content="ok",
        structured=tool_result_structured,
        artifacts=tool_result_artifacts,
    )

    payload["nested"]["value"] = "mutated"
    agent_metadata["nested"]["value"] = "mutated"
    workflow_metadata["nested"]["value"] = "mutated"
    tool_result_structured["nested"]["values"][0]["value"] = "mutated"
    tool_result_structured["nested"]["values"].append({"value": "added"})
    tool_result_artifacts[0]["nested"]["values"][0]["value"] = "mutated"
    tool_result_artifacts.append({"value": "added"})

    assert event.payload == {"nested": {"value": "original"}}
    assert event.environment_name == "local"
    assert agent.metadata == {"nested": {"value": "original"}}
    assert workflow.metadata == {"nested": {"value": "original"}}
    assert tool_result.structured == {"nested": {"values": [{"value": "original"}]}}
    assert tool_result.artifacts == [{"nested": {"values": [{"value": "original"}]}}]


def test_tool_result_nested_payloads_are_read_only_and_serialize_as_plain_json() -> None:
    result = ToolResult(
        content="ok",
        structured={"nested": {"items": [{"value": "original"}]}},
        artifacts=[{"nested": {"items": [{"value": "original"}]}}],
    )
    expected = {
        "content": "ok",
        "structured": {"nested": {"items": [{"value": "original"}]}},
        "artifacts": [{"nested": {"items": [{"value": "original"}]}}],
        "is_error": False,
    }
    assert result.structured is not None
    structured_nested = result.structured["nested"]
    artifact = result.artifacts[0]
    artifact_nested = artifact["nested"]

    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        result.structured["added"] = True  # type: ignore[index]
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        structured_nested["added"] = True  # type: ignore[index]
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        structured_nested["items"].append({"value": "mutated"})  # type: ignore[union-attr]
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        result.artifacts.append({"added": True})  # type: ignore[union-attr]
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        artifact["added"] = True  # type: ignore[index]
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        artifact_nested["added"] = True  # type: ignore[index]
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        artifact_nested["items"].append({"value": "mutated"})  # type: ignore[union-attr]

    empty = ToolResult()
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        empty.artifacts.append({"added": True})  # type: ignore[union-attr]

    python_dump = result.model_dump(mode="python")
    json_dump = result.model_dump(mode="json")
    assert python_dump == expected
    assert json_dump == expected
    assert type(python_dump["structured"]) is dict
    assert type(python_dump["structured"]["nested"]["items"]) is list
    assert type(python_dump["artifacts"]) is list
    assert type(python_dump["artifacts"][0]) is dict
    assert ToolResult(**python_dump) == result
    assert result.model_dump(exclude={"structured": {"nested"}})["structured"] == {}
    assert result.model_dump(include={"artifacts": {0: {"nested": {"items": {0: {"value"}}}}}}) == {
        "artifacts": [{"nested": {"items": [{"value": "original"}]}}]
    }


def test_tool_result_model_copy_revalidates_and_owns_updated_payloads() -> None:
    structured = {"nested": {"items": ["original"]}}
    artifacts = [{"nested": {"items": ["original"]}}]

    copied = ToolResult(content="before").model_copy(
        update={
            "content": "after",
            "structured": structured,
            "artifacts": artifacts,
        }
    )

    structured["nested"]["items"].append("source mutation")
    artifacts[0]["nested"]["items"].append("source mutation")
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        copied.structured["nested"]["items"].append("result mutation")  # type: ignore[union-attr]
    with pytest.raises(TypeError, match="Frozen JSON values cannot be mutated"):
        copied.artifacts[0]["nested"]["items"].append("result mutation")  # type: ignore[union-attr]

    assert copied.model_dump(mode="json") == {
        "content": "after",
        "structured": {"nested": {"items": ["original"]}},
        "artifacts": [{"nested": {"items": ["original"]}}],
        "is_error": False,
    }
    with pytest.raises(ValidationError, match="JSON-compatible"):
        copied.model_copy(update={"structured": {"invalid": object()}})

    sparse = ToolResult(content="sparse")
    sparse_copy = sparse.model_copy()
    assert sparse_copy.model_fields_set == sparse.model_fields_set == {"content"}
    assert sparse_copy.model_dump(mode="json", exclude_unset=True) == {"content": "sparse"}

    updated_sparse_copy = sparse.model_copy(update={"is_error": True})
    assert updated_sparse_copy.model_fields_set == {"content", "is_error"}
    assert updated_sparse_copy.model_dump(mode="json", exclude_unset=True) == {
        "content": "sparse",
        "is_error": True,
    }


def test_message_parts_own_mutable_constructor_inputs():
    arguments = {"nested": {"value": "original"}}
    call_part = ToolCallPart(
        tool_call_id="call_1",
        tool_name="echo",
        arguments=arguments,
    )
    call_message = Message.tool_call(calls=[call_part])

    structured = {"nested": {"value": "original"}}
    artifacts = [{"nested": {"value": "original"}}]
    result_part = ToolResultPart(
        tool_call_id="call_1",
        tool_name="echo",
        structured=structured,
        artifacts=artifacts,
    )
    result_message = Message.tool_result(results=[result_part])

    arguments["nested"]["value"] = "mutated"
    call_part.arguments["nested"]["value"] = "mutated again"
    structured["nested"]["value"] = "mutated"
    artifacts[0]["nested"]["value"] = "mutated"
    result_part.structured["nested"]["value"] = "mutated again"
    result_part.artifacts[0]["nested"]["value"] = "mutated again"

    assert call_message.content[0].arguments == {"nested": {"value": "original"}}
    assert result_message.content[0].structured == {"nested": {"value": "original"}}
    assert result_message.content[0].artifacts == [{"nested": {"value": "original"}}]


def test_provider_runner_storage_and_secret_models_own_mutable_inputs():
    message = Message.text("user", "start")
    messages = [message]
    tools = [{"input_schema": {"nested": {"value": "original"}}}]
    options = {"nested": {"value": "original"}}
    request = ModelRequest(
        model="fake-model",
        messages=messages,
        tools=tools,
        options=options,
    )

    stream_arguments = {"nested": {"value": "original"}}
    stream_event = ModelStreamEvent.tool_call(
        name="echo",
        arguments=stream_arguments,
    )

    secret_metadata = {"nested": {"value": "original"}}
    secret = SecretRef(name="github_token", metadata=secret_metadata)

    knowledge_metadata = {"nested": {"value": "original"}}
    knowledge_entry = KnowledgeEntry(
        id="item_1",
        text="memory",
        metadata=knowledge_metadata,
    )
    knowledge_hit = KnowledgeHit(entry=knowledge_entry)

    exec_artifacts = [{"nested": {"value": "original"}}]
    exec_result = ExecResult(artifacts=exec_artifacts)

    # Messages are frozen: mutating the shared instance is rejected outright,
    # so the request's transcript cannot be corrupted through the caller list.
    with pytest.raises(ValidationError):
        messages[0].content[0].text = "mutated"  # type: ignore[misc]
    tools[0]["input_schema"]["nested"]["value"] = "mutated"
    options["nested"]["value"] = "mutated"
    stream_arguments["nested"]["value"] = "mutated"
    secret_metadata["nested"]["value"] = "mutated"
    knowledge_metadata["nested"]["value"] = "mutated"
    knowledge_entry.metadata["nested"]["value"] = "mutated again"
    exec_artifacts[0]["nested"]["value"] = "mutated"

    assert request.messages[0].content[0].text == "start"
    assert request.tools == [{"input_schema": {"nested": {"value": "original"}}}]
    assert request.options == {"nested": {"value": "original"}}
    assert stream_event.payload["arguments"] == {"nested": {"value": "original"}}
    assert secret.metadata == {"nested": {"value": "original"}}
    assert knowledge_hit.entry.metadata == {"nested": {"value": "original"}}
    assert exec_result.artifacts == [{"nested": {"value": "original"}}]


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            payload={"bad": value},
        ),
        lambda value: ToolCallPart(
            tool_call_id="call_1",
            tool_name="echo",
            arguments={"bad": value},
        ),
        lambda value: ToolResult(
            content="ok",
            structured={"bad": value},
        ),
        lambda value: ToolResultPart(
            tool_call_id="call_1",
            tool_name="echo",
            structured={"bad": value},
        ),
        lambda value: copy_model_stream_event(
            ModelStreamEvent.model_construct(
                type=ModelStreamEventType.TOOL_CALL,
                delta="",
                payload={"name": "echo", "arguments": {"bad": value}},
                completion=None,
            )
        ),
        lambda value: ModelRequest(
            model="fake-model",
            messages=[Message.text("user", "start")],
            tools=[{"bad": value}],
        ),
        lambda value: ExecResult(artifacts=[{"bad": value}]),
        lambda value: KnowledgeEntry(id="item_1", text="memory", metadata={"bad": value}),
        lambda value: SecretRef(name="github_token", metadata={"bad": value}),
    ],
)
def test_json_boundary_fields_reject_non_json_values(factory):
    with pytest.raises(ValueError, match="JSON-compatible|finite JSON"):
        factory(object())

    with pytest.raises(ValueError, match="JSON-compatible|finite JSON"):
        factory(("tuple", "is", "not", "json"))

    with pytest.raises(ValueError, match="finite JSON"):
        factory(float("nan"))


def test_json_boundary_fields_validate_before_copying():
    class BadDeepcopy:
        def __deepcopy__(self, memo):
            raise RuntimeError("deepcopy should not run")

    with pytest.raises(ValueError, match="JSON-compatible"):
        AgentSpec(
            name="assistant",
            model="fake-model",
            metadata={"bad": BadDeepcopy()},
        )


def test_json_boundary_fields_reject_circular_references():
    cyclic_dict = {}
    cyclic_dict["self"] = cyclic_dict

    cyclic_list = []
    cyclic_list.append(cyclic_list)

    with pytest.raises(ValueError, match="circular references"):
        copy_json_value(cyclic_dict, "payload")

    with pytest.raises(ValueError, match="circular references"):
        copy_json_value(cyclic_list, "payload")

    with pytest.raises(DurableValueError) as durable_dict_error:
        copy_durable_json_value(cyclic_dict, "payload")

    with pytest.raises(DurableValueError) as durable_list_error:
        copy_durable_json_value(cyclic_list, "payload")

    assert durable_dict_error.value.code == "circular_reference"
    assert durable_list_error.value.code == "circular_reference"

    with pytest.raises(ValidationError, match="circular references"):
        Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            payload=cyclic_dict,
        )

    with pytest.raises(ValidationError, match="circular references"):
        ToolSpec(name="bad", input_schema=cyclic_dict)


def test_json_boundary_fields_do_not_preserve_python_aliases():
    shared = {"value": "original"}
    payload = {"first": shared, "second": shared}

    copied = copy_json_value(payload, "payload")
    copied["first"]["value"] = "mutated"

    assert copied == {
        "first": {"value": "mutated"},
        "second": {"value": "original"},
    }
    assert copied["first"] is not copied["second"]

    event = Event(
        type=EventType.SESSION_STARTED,
        session_id="sess_1",
        payload=payload,
    )
    event.payload["first"]["value"] = "changed"

    assert event.payload["second"] == {"value": "original"}
    assert event.payload["first"] is not event.payload["second"]


def test_durable_json_contract_accepts_portable_values_and_owns_its_copy():
    shared = {"unicode": "🙂 e\u0301\n\x01"}
    payload = {
        "minimum": MIN_DURABLE_JSON_INTEGER,
        "maximum": MAX_DURABLE_JSON_INTEGER,
        "negative_zero": -0.0,
        "first": shared,
        "second": shared,
    }

    copied = copy_durable_json_object(payload, "payload")
    shared["unicode"] = "mutated"
    copied["first"]["unicode"] = "changed"

    assert copied["minimum"] == -(2**63)
    assert copied["maximum"] == 2**63 - 1
    assert copied["negative_zero"] == 0
    assert type(copied["negative_zero"]) is int
    assert copied["first"] == {"unicode": "changed"}
    assert copied["second"] == {"unicode": "🙂 e\u0301\n\x01"}
    assert copied["first"] is not copied["second"]


@pytest.mark.parametrize(
    ("value", "expected", "expected_type"),
    [
        (-0.0, 0, int),
        (0.0, 0, int),
        (1.0, 1, int),
        (float(MIN_DURABLE_JSON_INTEGER), MIN_DURABLE_JSON_INTEGER, int),
        (float(2**62), 2**62, int),
        (1e18, 1_000_000_000_000_000_000, int),
        (1e-7, 1e-7, float),
    ],
    ids=[
        "negative-zero",
        "positive-zero",
        "ordinary-integral",
        "int64-minimum",
        "large-power-of-two",
        "exponent-integral",
        "fractional",
    ],
)
def test_durable_json_contract_has_one_backend_stable_number_representation(
    value,
    expected,
    expected_type,
):
    copied = copy_durable_json_value(value, "payload")

    assert copied == expected
    assert type(copied) is expected_type


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (-0.0, 0.0),
        (1e18, 1_000_000_000_000_000_000),
        (1e-7, 0.0000001),
    ],
    ids=["signed-zero", "integral-exponent", "small-exponent"],
)
def test_canonical_durable_json_normalizes_backend_numeric_spellings(left, right):
    left_encoded = canonical_durable_json_bytes({"number": left}, "payload")
    right_encoded = canonical_durable_json_bytes({"number": right}, "payload")

    assert left_encoded == right_encoded


def test_canonical_durable_json_is_independent_of_decimal_context():
    values = ({"number": 1.234}, {"number": 1.199})
    expected = [canonical_durable_json_bytes(value, "payload") for value in values]

    with localcontext() as context:
        context.prec = 2
        actual = [canonical_durable_json_bytes(value, "payload") for value in values]

    assert actual == expected
    assert actual[0] != actual[1]


@pytest.mark.parametrize("value", [float(2**63), 1e20])
def test_durable_json_rejects_integral_float_that_reloads_outside_int64(value):
    with pytest.raises(DurableValueError) as raised:
        copy_durable_json_value({"number": value}, "payload")

    assert raised.value.code == "integral_float_out_of_range"
    assert raised.value.path == "$/#0"


def test_input_token_count_rejects_values_outside_durable_integer_range():
    with pytest.raises(ValidationError):
        InputTokenCountResult(
            input_tokens=MAX_DURABLE_JSON_INTEGER + 1,
            method=InputTokenCountMethod.OFFICIAL,
            confidence=InputTokenCountConfidence.HIGH,
        )

    forged = InputTokenCountResult.model_construct(
        input_tokens=MAX_DURABLE_JSON_INTEGER + 1,
        method=InputTokenCountMethod.OFFICIAL,
        confidence=InputTokenCountConfidence.HIGH,
        components={},
        metadata={},
    )
    with pytest.raises(ValidationError):
        copy_input_token_count_result(forged)


def test_provider_hook_error_snapshot_does_not_publish_forged_diagnostics():
    error = DurableValueError(
        "nul_character",
        "workload-secret-field",
        path="$/#0",
    )
    error.code = "workload-secret-code"
    error.path = "$/workload-secret-path"

    copied, diagnostics = copy_provider_hook_error_control(
        error,
        fallback_provider="fake",
        generic_error_code="billing_identity_resolution_failed",
    )

    assert str(copied) == "Model provider emitted a non-portable error value."
    assert copied.retryable is False
    assert diagnostics == {
        "durable_value_error_code": "invalid_json_type",
        "durable_value_path": "$",
    }
    rendered = repr((copied, diagnostics))
    assert "workload-secret-field" not in rendered
    assert "workload-secret-code" not in rendered
    assert "workload-secret-path" not in rendered


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("bad\x00text", "nul_character"),
        ("bad\ud800text", "unicode_surrogate"),
        (float("nan"), "non_finite_number"),
        (float("inf"), "non_finite_number"),
        (float("-inf"), "non_finite_number"),
        (MAX_DURABLE_JSON_INTEGER + 1, "integer_out_of_range"),
        (MIN_DURABLE_JSON_INTEGER - 1, "integer_out_of_range"),
        (Decimal("1.25"), "invalid_json_type"),
        (b"bytes", "invalid_json_type"),
        (("tuple",), "invalid_json_type"),
    ],
)
def test_durable_json_contract_has_stable_typed_failures(value, code):
    with pytest.raises(DurableValueError) as raised:
        copy_durable_json_value({"bad": value}, "payload")

    assert raised.value.code == code
    assert raised.value.field_name == "payload"
    assert raised.value.path == "$/#0"
    assert len(str(raised.value)) < 1024
    assert str(raised.value).isascii()


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ({1: "value"}, "invalid_json_key"),
        ({"bad\x00key": "value"}, "nul_character"),
        ({"bad\udfffkey": "value"}, "unicode_surrogate"),
    ],
)
def test_durable_json_contract_validates_object_keys_without_echoing_them(value, code):
    raw_key = next(iter(value))

    with pytest.raises(DurableValueError) as raised:
        copy_durable_json_value(value, "payload")

    assert raised.value.code == code
    assert raised.value.path == "$/#0/key"
    assert str(raw_key) not in str(raised.value)


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            payload={"bad": value},
        ),
        lambda value: ToolCallPart(
            tool_call_id="call_1",
            tool_name="echo",
            arguments={"bad": value},
        ),
        lambda value: ToolResult(content="ok", structured={"bad": value}),
        lambda value: ToolResultPart(
            tool_call_id="call_1",
            tool_name="echo",
            structured={"bad": value},
        ),
        lambda value: copy_model_stream_event(
            ModelStreamEvent.model_construct(
                type=ModelStreamEventType.TOOL_CALL,
                delta="",
                payload={"name": "echo", "arguments": {"bad": value}},
                completion=None,
            )
        ),
        lambda value: ModelRequest(
            model="fake-model",
            messages=[Message.text("user", "start")],
            tools=[{"bad": value}],
        ),
    ],
)
@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("bad\x00text", "nul_character"),
        ("bad\ud800text", "unicode_surrogate"),
        (float("nan"), "non_finite_number"),
        (MAX_DURABLE_JSON_INTEGER + 1, "integer_out_of_range"),
    ],
)
def test_core_durable_json_producers_reject_nonportable_nested_values(
    factory,
    value,
    code,
):
    with pytest.raises(ValueError, match=rf"code={code}"):
        factory(value)


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: DispatchRequest(
            session_id="sess_1",
            messages=[Message.text("user", "continue")],
            metadata={"nested": {"bad": value}},
        ),
        lambda value: ToolApprovalRequest(
            session_id="sess_1",
            approval_id="approval_1",
            tool_round_id="round_1",
            tool_call_id="call_1",
            decision="approve",
            metadata={"nested": {"bad": value}},
        ),
        lambda value: ToolApprovalRecoveryRequest(
            session_id="sess_1",
            approval_id="approval_1",
            tool_round_id="round_1",
            tool_call_id="call_1",
            outcome="completed",
            message="completed",
            structured={"nested": {"bad": value}},
        ),
        lambda value: UserInputResponse(
            session_id="sess_1",
            input_id="input_1",
            answer="answer",
            metadata={"nested": {"bad": value}},
        ),
        lambda value: ToolRoundRecoveryRequest(
            session_id="sess_1",
            round_id="round_1",
            tool_call_id="call_1",
            outcome="completed",
            message="completed",
            metadata={"nested": {"bad": value}},
        ),
        lambda value: ResolutionActor(
            subject="operator_1",
            claims={"nested": {"bad": value}},
        ),
        lambda value: BusinessApprovalRouting(
            required_tier="manager",
            chain=("manager",),
            metadata={"nested": {"bad": value}},
        ),
        lambda value: StructuredOutputSpec(
            json_schema={
                "type": "object",
                "x-cayu-portability-probe": {"nested": {"bad": value}},
            }
        ),
    ],
)
@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("bad\x00text", "nul_character"),
        ("bad\ud800text", "unicode_surrogate"),
        (float("nan"), "non_finite_number"),
        (MAX_DURABLE_JSON_INTEGER + 1, "integer_out_of_range"),
    ],
)
def test_durable_runtime_checkpoint_and_recovery_producers_reject_nonportable_values(
    factory,
    value,
    code,
):
    with pytest.raises(ValidationError) as raised:
        factory(value)

    durable_error = extract_durable_value_error(raised.value)
    assert durable_error is not None
    assert durable_error.code == code


def test_runtime_request_copies_revalidate_mutated_messages_and_approval_claims():
    dispatch = DispatchRequest(
        session_id="sess_1",
        messages=[
            Message.tool_call(
                tool_call_id="call_1",
                tool_name="echo",
                arguments={"safe": True},
            )
        ],
    )
    dispatch_part = dispatch.messages[0].content[0]
    assert isinstance(dispatch_part, ToolCallPart)
    dispatch_part.arguments["bad"] = float("nan")

    with pytest.raises(ValidationError) as invalid_dispatch:
        copy_dispatch_request(dispatch)
    dispatch_error = extract_durable_value_error(invalid_dispatch.value)
    assert dispatch_error is not None
    assert dispatch_error.code == "non_finite_number"

    actor = ResolutionActor(
        subject="operator_1",
        claims={"nested": {"safe": True}},
    )
    actor.claims["nested"]["bad"] = "value\ud800"

    with pytest.raises((DurableValueError, ValidationError)) as invalid_actor:
        copy_resolution_actor(actor)
    actor_error = extract_durable_value_error(invalid_actor.value)
    assert actor_error is not None
    assert actor_error.code == "unicode_surrogate"


def test_usage_metrics_reject_token_counts_outside_the_durable_integer_range():
    UsageMetrics(total_tokens=MAX_DURABLE_JSON_INTEGER)

    with pytest.raises(ValidationError):
        UsageMetrics(total_tokens=MAX_DURABLE_JSON_INTEGER + 1)


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: ToolResult(content=value),
        lambda value: ToolResultPart(
            tool_call_id="call_1",
            tool_name="echo",
            content=value,
        ),
        lambda value: ThinkingPart(text=value),
        lambda value: copy_model_stream_event(ModelStreamEvent.text_delta(value)),
        lambda value: ToolSpec(name="echo", description=value),
    ],
)
def test_allowed_empty_core_text_is_portable(factory):
    factory("")
    factory("ordinary 🙂 e\u0301\ntext")

    with pytest.raises(ValueError, match="code=nul_character"):
        factory("bad\x00text")

    with pytest.raises(ValueError, match="code=unicode_surrogate"):
        factory("bad\ud800text")


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: TextPart(text=value),
        lambda value: Event(
            type=EventType.SESSION_STARTED,
            session_id=value,
        ),
        lambda value: ModelRequest(
            model=value,
            messages=[Message.text("user", "start")],
        ),
    ],
)
def test_nonblank_core_text_is_portable(factory):
    with pytest.raises(ValueError, match="code=nul_character"):
        factory("bad\x00text")

    with pytest.raises(ValueError, match="code=unicode_surrogate"):
        factory("bad\ud800text")


def _nested_durable_value(depth: int, kind: str):
    value = "leaf"
    for index in range(depth):
        if kind == "list" or (kind == "alternating" and index % 2 == 0):
            value = [value]
        else:
            value = {"item": value}
    return value


@pytest.mark.parametrize("kind", ["list", "dict", "alternating"])
def test_durable_json_contract_has_an_explicit_nesting_limit(kind):
    accepted = _nested_durable_value(MAX_DURABLE_JSON_NESTING, kind)
    rejected = _nested_durable_value(MAX_DURABLE_JSON_NESTING + 1, kind)

    assert copy_durable_json_value(accepted, "payload") == accepted
    with pytest.raises(DurableValueError) as raised:
        copy_durable_json_value(rejected, "payload")

    assert raised.value.code == "nesting_too_deep"
    assert len(raised.value.path) <= 512


def test_durable_json_contract_bounds_safe_diagnostics():
    invalid_key = "workload-secret-" + "s" * 1000 + "\x00"
    field_name = "payload\n\ud800" + "x" * 1000

    with pytest.raises(DurableValueError) as raised:
        copy_durable_json_value({invalid_key: "value"}, field_name)

    message = str(raised.value)
    assert invalid_key not in message
    assert "\n" not in message
    assert "\ud800" not in message
    assert message.isascii()
    assert len(message) < 1024
    assert len(raised.value.field_name) <= 128
    assert len(raised.value.path) <= 512


def test_legacy_json_helpers_keep_their_previous_contract():
    negative_zero = -0.0
    payload = {
        "nul": "legacy\x00text",
        "surrogate": "legacy\ud800text",
        "large": MAX_DURABLE_JSON_INTEGER + 1,
        "negative_zero": negative_zero,
    }

    copied = copy_json_value(payload, "payload")

    assert copied == payload
    assert math.copysign(1.0, copied["negative_zero"]) == -1.0
    assert copy_json_object(payload, "payload") == payload
    assert validate_json_value(payload, "payload") is None
    assert require_durable_json_text(MAX_DURABLE_JSON_INTEGER + 1, "payload") == (
        MAX_DURABLE_JSON_INTEGER + 1
    )

    with pytest.raises(ValueError, match="NUL"):
        require_durable_json_text("legacy\x00text", "payload")

    assert require_durable_text("ordinary", "content") == "ordinary"

    with pytest.raises(DurableValueError) as object_error:
        copy_durable_json_object([], "payload")
    assert object_error.value.code == "invalid_json_object"


def test_durable_value_error_is_public_and_pickle_safe():
    with pytest.raises(DurableValueError) as raised:
        require_durable_text("bad\x00text", "content")

    restored = pickle.loads(pickle.dumps(raised.value))

    assert cayu.exceptions.DurableValueError is DurableValueError
    assert cayu.exceptions.extract_durable_value_error is extract_durable_value_error
    assert type(restored) is DurableValueError
    assert restored.code == raised.value.code
    assert restored.field_name == raised.value.field_name
    assert restored.path == raised.value.path
    assert str(restored) == str(raised.value)


def test_extract_durable_value_error_handles_direct_and_pydantic_failures():
    secret = "timeout\x00workload-secret-value"

    with pytest.raises(DurableValueError) as direct:
        require_durable_text(secret, "content")
    assert extract_durable_value_error(direct.value) is direct.value

    with pytest.raises(ValidationError) as wrapped:
        Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            payload={"secret": secret},
        )

    extracted = extract_durable_value_error(wrapped.value)
    assert extracted is not None
    assert extracted.code == "nul_character"
    assert extracted.field_name == "payload"
    assert "timeout" not in str(wrapped.value)
    assert "workload-secret" not in str(wrapped.value)
    assert extract_durable_value_error(RuntimeError("ordinary failure")) is None


def test_durable_value_error_details_reject_forged_or_mutated_diagnostics():
    error = DurableValueError(
        "nul_character",
        "payload",
        path="$/workload-secret-path",
    )
    assert safe_durable_value_error_details(error) == ("nul_character", "$")

    error.code = "workload-secret-code"
    error.path = "$/0/workload-secret-path"
    assert safe_durable_value_error_details(error) == ("invalid_json_type", "$")

    error.code = "unicode_surrogate"
    error.path = "$/#12/key/3"
    assert safe_durable_value_error_details(error) == (
        "unicode_surrogate",
        "$/#12/key/3",
    )


def test_durable_value_error_sanitizer_never_reads_subclass_accessors():
    secret = "workload-secret-durable-error-accessor"

    class HostileDurableValueError(DurableValueError):
        def __init__(self) -> None:
            object.__setattr__(self, "_armed", False)
            super().__init__("nul_character", "provider value", path="$/#0")
            object.__setattr__(self, "_armed", True)

        def __getattribute__(self, name: str):
            if name in {"code", "path"} and object.__getattribute__(self, "_armed"):
                raise RuntimeError(secret)
            return object.__getattribute__(self, name)

    hostile = HostileDurableValueError()
    extracted = extract_durable_value_error(hostile)

    assert type(extracted) is DurableValueError
    assert extracted is not hostile
    assert safe_durable_value_error_details(hostile) == ("invalid_json_type", "$")
    assert safe_durable_value_error_details(extracted) == ("invalid_json_type", "$")

    malformed = DurableValueError.__new__(DurableValueError)
    ValueError.__init__(malformed)
    assert safe_durable_value_error_details(malformed) == ("invalid_json_type", "$")


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: Message.text("user", value),
        lambda value: ToolResult(content=value),
        lambda value: ToolSpec(name="echo", description=value),
        lambda value: Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            payload={"secret": value},
        ),
        lambda value: ModelRequest(
            model="fake-model",
            messages=[Message.text("user", "safe")],
            options={"secret": value},
        ),
    ],
)
def test_durable_producer_validation_errors_hide_rejected_inputs(factory):
    secret = "timeout\x00workload-secret-value"

    with pytest.raises(ValidationError) as raised:
        factory(secret)

    rendered = str(raised.value)
    assert "timeout" not in rendered
    assert "workload-secret" not in rendered
    assert "input_value" not in rendered


def test_model_request_detaches_and_revalidates_message_payloads():
    message = Message.tool_call(
        tool_call_id="call_1",
        tool_name="echo",
        arguments={"nested": {"value": "original"}},
    )
    request = ModelRequest(model="fake-model", messages=[message])

    message.content[0].arguments["nested"]["value"] = "mutated"

    assert request.messages[0].content[0].arguments == {"nested": {"value": "original"}}
    assert request.messages[0] is not message

    invalid = "timeout\x00workload-secret-value"
    message.content[0].arguments["nested"]["value"] = invalid
    with pytest.raises(ValidationError) as mutated_error:
        ModelRequest(model="fake-model", messages=[message])
    assert "timeout" not in str(mutated_error.value)
    assert "workload-secret" not in str(mutated_error.value)

    bypassed_part = ToolCallPart.model_construct(
        tool_call_id="call_1",
        tool_name="echo",
        arguments={"secret": invalid},
    )
    bypassed_message = Message.model_construct(
        role=MessageRole.ASSISTANT,
        content=(bypassed_part,),
    )
    with pytest.raises(ValidationError) as bypass_error:
        ModelRequest(model="fake-model", messages=[bypassed_message])
    assert "timeout" not in str(bypass_error.value)
    assert "workload-secret" not in str(bypass_error.value)


def test_run_requests_detach_and_revalidate_message_payloads():
    message = Message.tool_call(
        tool_call_id="call_1",
        tool_name="echo",
        arguments={"nested": {"value": "original"}},
    )
    request = RunRequest(agent_name="assistant", messages=[message])

    message.content[0].arguments["nested"]["value"] = "mutated"

    assert request.messages[0].content[0].arguments == {"nested": {"value": "original"}}
    assert request.messages[0] is not message

    invalid = "timeout\x00workload-secret-value"
    request.messages[0].content[0].arguments["nested"]["value"] = invalid
    for factory in (
        lambda: RunRequest(agent_name="assistant", messages=request.messages),
        lambda: ResumeRequest(session_id="sess_1", messages=request.messages),
    ):
        with pytest.raises(ValidationError) as raised:
            factory()
        assert extract_durable_value_error(raised.value) is not None
        assert "workload-secret" not in str(raised.value)


def test_nonblank_helper_rejects_string_subclasses_before_strip():
    class BadString(str):
        def strip(self, chars=None):
            raise RuntimeError("strip should not run")

    with pytest.raises(ValueError, match="must be a string"):
        require_nonblank(BadString("assistant"), "name")

    agent = AgentSpec(name=BadString("assistant"), model="fake-model")
    event = Event(type=EventType.SESSION_STARTED, session_id=BadString("sess_1"))
    tool = ToolSpec(name=BadString("tool"))

    assert type(agent.name) is str
    assert type(event.session_id) is str
    assert type(tool.name) is str


def test_clean_nonblank_helper_rejects_edge_whitespace_without_stripping():
    with pytest.raises(ValueError, match="must not start or end with whitespace"):
        require_clean_nonblank(" assistant", "name")

    with pytest.raises(ValueError, match="must not start or end with whitespace"):
        require_clean_nonblank("assistant ", "name")

    assert require_clean_nonblank("assistant builder", "name") == "assistant builder"


def test_json_boundary_fields_reject_scalar_subclasses_before_copying():
    class BadString(str):
        def __deepcopy__(self, memo):
            raise RuntimeError("string deepcopy should not run")

    class BadInt(int):
        def __deepcopy__(self, memo):
            raise RuntimeError("integer deepcopy should not run")

    class BadFloat(float):
        def __deepcopy__(self, memo):
            raise RuntimeError("float deepcopy should not run")

    class BadKey(str):
        def __deepcopy__(self, memo):
            raise RuntimeError("key deepcopy should not run")

    for value in [BadString("value"), BadInt(1), BadFloat(1.0)]:
        with pytest.raises(ValueError, match="JSON-compatible"):
            AgentSpec(
                name="assistant",
                model="fake-model",
                metadata={"bad": value},
            )

    with pytest.raises(ValueError, match="keys must be strings"):
        AgentSpec(
            name="assistant",
            model="fake-model",
            metadata={BadKey("bad"): "value"},
        )


def test_json_boundary_fields_reject_custom_container_subclasses():
    class BadDict(dict):
        def items(self):
            raise RuntimeError("custom dict traversal should not run")

    class BadList(list):
        def __iter__(self):
            raise RuntimeError("custom list traversal should not run")

    with pytest.raises(ValueError, match="JSON-compatible"):
        AgentSpec(
            name="assistant",
            model="fake-model",
            metadata=BadDict({"bad": "value"}),
        )

    with pytest.raises(ValueError, match="JSON-compatible"):
        AgentSpec(
            name="assistant",
            model="fake-model",
            metadata={"bad": BadList(["value"])},
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: Message(role="user", content=[value]),
        lambda value: RunRequest(agent_name="assistant", messages=[value]),
        lambda value: ModelRequest(model="fake-model", messages=[value]),
        lambda value: KnowledgeHit(entry=value),
        lambda value: McpServerSpec(
            name="local",
            command=["node"],
            secret_env={"TOKEN": value},
        ),
        lambda value: ExecCommand(argv=[value]),
    ],
)
def test_typed_boundary_fields_validate_before_copying(factory):
    class BadDeepcopy:
        def __deepcopy__(self, memo):
            raise RuntimeError("deepcopy should not run")

    with pytest.raises(ValidationError):
        factory(BadDeepcopy())


def test_json_boundary_fields_accept_json_values_and_dump_to_json():
    payload = {
        "text": "ok",
        "integer": 1,
        "float": 1.25,
        "bool": True,
        "none": None,
        "list": [{"nested": "value"}],
    }
    values = [
        Event(
            type=EventType.SESSION_STARTED,
            session_id="sess_1",
            payload=payload,
        ),
        ToolCallPart(
            tool_call_id="call_1",
            tool_name="echo",
            arguments=payload,
        ),
        ToolResult(content="ok", structured=payload),
        ModelStreamEvent.tool_call(name="echo", arguments=payload),
    ]

    for value in values:
        assert TypeAdapter(type(value)).dump_json(value)


def test_model_stream_completed_rejects_invalid_explicit_payload():
    with pytest.raises(ValueError, match="dictionary|JSON-compatible"):
        ModelStreamEvent.completed([])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="dictionary|JSON-compatible"):
        ModelStreamEvent.completed(())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="dictionary|JSON-compatible"):
        ModelStreamEvent.completed(False)  # type: ignore[arg-type]


def test_model_stream_event_rejects_blank_type():
    with pytest.raises(ValueError, match="cannot be blank"):
        ModelStreamEvent(type="")

    with pytest.raises(ValueError, match="cannot be blank"):
        ModelStreamEvent(type=" ")


def test_model_stream_event_rejects_unknown_type():
    with pytest.raises(ValueError, match="not a valid"):
        ModelStreamEvent(type="custom_provider_event")


def test_model_stream_tool_call_rejects_invalid_helper_inputs():
    with pytest.raises(ValueError, match="cannot be blank"):
        ModelStreamEvent.tool_call(name=" ", arguments={})

    with pytest.raises(ValueError, match="cannot be blank"):
        ModelStreamEvent.tool_call(id=" ", name="echo", arguments={})

    with pytest.raises(ValueError, match="dictionary|JSON-compatible"):
        ModelStreamEvent.tool_call(name="echo", arguments=[])  # type: ignore[arg-type]


def test_model_stream_error_rejects_invalid_helper_inputs():
    with pytest.raises(ValueError, match="cannot be blank"):
        ModelStreamEvent.error(" ")

    with pytest.raises(ValueError, match="string"):
        ModelStreamEvent.error(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Exception"):
        ModelStreamEvent.error("boom", cause="not an exception")  # type: ignore[arg-type]


def test_model_provider_error_carries_typed_classification_fields():
    error = ModelProviderError(
        "HTTP 429: rate limited",
        provider="anthropic",
        status_code=429,
        error_type="rate_limit_error",
        error_code="rate_limited",
        request_id="req_1",
        retryable=True,
        retry_after_s=2,
    )

    assert error.provider == "anthropic"
    assert error.retryable is True
    assert error.retry_after_s == 2.0
    assert type(error.retry_after_s) is float
    assert error.error_payload_fields() == {
        "provider": "anthropic",
        "status_code": 429,
        "provider_error_type": "rate_limit_error",
        "provider_error_code": "rate_limited",
        "request_id": "req_1",
        "retryable": True,
        "retry_after_s": 2.0,
    }

    unclassified = ModelProviderError("boom", provider="anthropic")
    assert unclassified.retryable is None
    assert unclassified.error_payload_fields() == {"provider": "anthropic"}


def test_model_provider_error_rejects_invalid_retryable() -> None:
    with pytest.raises(ValueError, match="retryable must be a boolean"):
        ModelProviderError("boom", provider="p", retryable="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("retry_after_s", "expected"),
    [(0, 0.0), (2, 2.0), (2.5, 2.5)],
)
def test_model_provider_error_accepts_finite_nonnegative_retry_after(
    retry_after_s: int | float,
    expected: float,
) -> None:
    error = ModelProviderError("boom", provider="p", retry_after_s=retry_after_s)

    assert error.retry_after_s == expected
    assert type(error.retry_after_s) is float
    assert error.error_payload_fields()["retry_after_s"] == expected


@pytest.mark.parametrize(
    "retry_after_s",
    [True, -1, -1.0, math.nan, math.inf, -math.inf, 10**1000, "1"],
)
def test_model_provider_error_rejects_invalid_retry_after(retry_after_s: object) -> None:
    with pytest.raises(
        ValueError,
        match=r"^retry_after_s must be a finite non-negative number\.$",
    ):
        ModelProviderError(
            "boom",
            provider="p",
            retry_after_s=retry_after_s,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("status_code", [None, 100, 599])
def test_model_provider_error_accepts_http_status_code_boundaries(
    status_code: int | None,
) -> None:
    error = ModelProviderError("boom", provider="p", status_code=status_code)

    assert error.status_code == status_code
    assert error.error_payload_fields() == (
        {"provider": "p"} if status_code is None else {"provider": "p", "status_code": status_code}
    )


@pytest.mark.parametrize("status_code", [99, 600, True, 100.0, "500", object()])
def test_model_provider_error_rejects_invalid_http_status_codes(status_code: object) -> None:
    with pytest.raises(ValueError, match="status_code must be a valid HTTP status code"):
        ModelProviderError(
            "boom",
            provider="p",
            status_code=status_code,  # type: ignore[arg-type]
        )


def test_model_provider_error_subclasses_inherit_http_status_code_validation() -> None:
    error = ModelContextOverflowError("context too large", provider="p", status_code=599)

    assert error.status_code == 599
    assert error.error_payload_fields()["status_code"] == 599
    with pytest.raises(ValueError, match="status_code must be a valid HTTP status code"):
        ModelContextOverflowError("context too large", provider="p", status_code=600)


def test_model_provider_error_reconstruction_drops_invalid_http_status_code() -> None:
    error = model_provider_error_from_payload(
        {
            "error": "provider failed",
            "error_type": "ModelProviderError",
            "provider": "p",
            "status_code": 600,
        },
        fallback_provider="fallback",
    )

    assert isinstance(error, ModelProviderError)
    assert error.status_code is None
    assert error.error_payload_fields() == {"provider": "p"}


@pytest.mark.parametrize("retry_after_s", [math.nan, math.inf, -math.inf, 10**1000])
def test_model_provider_error_reconstruction_drops_invalid_retry_after(
    retry_after_s: int | float,
) -> None:
    error = model_provider_error_from_payload(
        {
            "error": "provider failed",
            "error_type": "ModelProviderError",
            "provider": "p",
            "retry_after_s": retry_after_s,
        },
        fallback_provider="fallback",
    )

    assert isinstance(error, ModelProviderError)
    assert error.retry_after_s is None
    assert error.error_payload_fields() == {"provider": "p"}


def test_model_context_overflow_error_is_typed_and_never_retryable():
    error = ModelContextOverflowError(
        "context too large",
        provider="anthropic",
        status_code=400,
        error_type="invalid_request_error",
        request_id="req_overflow",
    )

    assert isinstance(error, ModelProviderError)
    assert error.retryable is False
    assert error.retry_after_s is None
    assert error.error_payload_fields() == {
        "provider": "anthropic",
        "status_code": 400,
        "provider_error_type": "invalid_request_error",
        "request_id": "req_overflow",
        "retryable": False,
    }


def test_model_stream_error_event_preserves_typed_provider_fields():
    cause = ModelProviderError(
        "HTTP 429: rate limited",
        provider="anthropic",
        status_code=429,
        error_type="rate_limit_error",
        request_id="req_1",
        retryable=True,
        retry_after_s=1.5,
    )

    event = ModelStreamEvent.error("HTTP 429: rate limited", cause=cause)

    assert event.payload == {
        "error": "HTTP 429: rate limited",
        "error_type": "ModelProviderError",
        "provider": "anthropic",
        "status_code": 429,
        "provider_error_type": "rate_limit_error",
        "request_id": "req_1",
        "retryable": True,
        "retry_after_s": 1.5,
    }


def test_model_stream_error_event_marks_context_overflow_cause():
    cause = ModelContextOverflowError(
        "context too large",
        provider="openai",
        status_code=400,
        error_code="context_length_exceeded",
    )

    event = ModelStreamEvent.error("context too large", cause=cause)

    assert event.payload == {
        "error": "context too large",
        "error_type": "ModelContextOverflowError",
        "provider": "openai",
        "status_code": 400,
        "provider_error_code": "context_length_exceeded",
        "retryable": False,
        "context_overflow": True,
    }
    # Non-overflow provider errors never carry the overflow marker.
    plain = ModelStreamEvent.error("boom", cause=ModelProviderError("boom", provider="openai"))
    assert "context_overflow" not in plain.payload


def test_model_stream_error_event_keeps_plain_payload_without_provider_cause():
    assert ModelStreamEvent.error("boom").payload == {"error": "boom"}
    assert ModelStreamEvent.error("boom", cause=RuntimeError("boom")).payload == {
        "error": "boom",
        "error_type": "RuntimeError",
    }


def test_in_memory_event_sink_collects_events():
    sink = InMemoryEventSink()
    event = Event(type=EventType.SESSION_STARTED, session_id="sess_1")

    asyncio.run(sink.emit(event))

    assert sink.events == [event]


def test_in_memory_event_sink_owns_emitted_events():
    sink = InMemoryEventSink()
    event = Event(
        type=EventType.SESSION_STARTED,
        session_id="sess_1",
        payload={"nested": {"value": "original"}},
    )

    asyncio.run(sink.emit(event))
    event.payload["nested"]["value"] = "mutated"

    assert sink.events[0].payload == {"nested": {"value": "original"}}


def test_in_memory_event_sink_revalidates_constructed_events():
    class BadPayload(dict):
        def items(self):
            raise RuntimeError("sink event payload traversal should not run")

    sink = InMemoryEventSink()

    with pytest.raises(ValueError, match="`session_id` cannot be blank"):
        asyncio.run(
            sink.emit(
                Event.model_construct(
                    type=EventType.SESSION_STARTED,
                    session_id=" ",
                    payload={},
                )
            )
        )

    invalid_event = Event(type=EventType.SESSION_STARTED, session_id="sess_1")
    object.__setattr__(invalid_event, "payload", BadPayload({"ok": True}))
    with pytest.raises(ValueError, match="JSON-compatible"):
        asyncio.run(sink.emit(invalid_event))


def test_event_copy_boundaries_reject_event_subclasses_before_attribute_access():
    class BadEvent(Event):
        def __getattribute__(self, name):
            if name == "type":
                raise RuntimeError("event type access should not run")
            return super().__getattribute__(name)

    event = BadEvent.model_construct(
        type=EventType.SESSION_STARTED,
        session_id="sess_1",
        payload={},
    )

    with pytest.raises(TypeError, match="Event"):
        copy_event(event)

    with pytest.raises(TypeError, match="Event"):
        asyncio.run(InMemoryEventSink().emit(event))


def test_run_request_accepts_messages_and_metadata():
    request = RunRequest(
        agent_name="orchestrator",
        messages=[Message.text("user", "start")],
        metadata={"source": "test"},
    )

    assert request.agent_name == "orchestrator"
    assert request.messages[0].content[0].text == "start"
    assert request.metadata == {"source": "test"}


def test_retry_policy_validates_retry_controls():
    default = RetryPolicy()

    assert default.model_dump(mode="json") == {
        "max_attempts": 5,
        "max_unknown_attempts": 2,
        "initial_delay_s": 0.5,
        "max_delay_s": 60.0,
        "max_retry_elapsed_s": 300.0,
        "backoff_multiplier": 2.0,
        "jitter_s": 0.5,
        "retry_on_status_codes": [429, 500, 502, 503, 504, 529],
        "retry_on_timeout": True,
        "retry_on_connection_error": True,
        "retry_on_rate_limit": True,
    }

    policy = RetryPolicy(
        max_attempts=3,
        initial_delay_s=0.0,
        max_delay_s=2.0,
        backoff_multiplier=1.5,
        retry_on_status_codes=(429, 503),
    )

    assert policy.max_attempts == 3
    assert policy.retry_on_status_codes == (429, 503)

    with pytest.raises(ValidationError):
        RetryPolicy(max_attempts=0)

    with pytest.raises(ValidationError):
        RetryPolicy(retry_on_status_codes=(99,))

    with pytest.raises(ValidationError):
        RetryPolicy(retry_on_status_codes=(600,))

    with pytest.raises(ValidationError):
        RetryPolicy(max_unknown_attempts=0)


def test_retry_policy_classifies_common_status_code_formats():
    policy = RetryPolicy(max_attempts=2, retry_on_status_codes=(429, 500, 503, 529))

    retryable_errors = [
        "OpenAI API request failed with HTTP 500: unavailable",
        "Anthropic API request failed with HTTP 529: overloaded_error",
        "HTTP/2 503 service unavailable",
        "HTTP/1.1 500 internal server error",
        "provider failed with HTTP status 503",
        "provider failed with HTTP status code 503",
        "provider failed with status 429",
        "provider failed with status_code=429",
        "provider failed with status-code: 500",
        "response status code: 503",
    ]

    for error in retryable_errors:
        decision = retry_decision(policy=policy, attempt=1, error=error)
        assert decision.retry is True
        assert decision.reason == RetryReason.HTTP_STATUS
        assert decision.status_code in {429, 500, 503, 529}


def test_retry_policy_does_not_retry_permanent_quota_errors():
    permanent_errors = [
        "OpenAI API request failed with HTTP 429: insufficient_quota",
        "OpenAI API request failed with HTTP 429: You exceeded your current quota",
        "OpenAI API request failed with HTTP 429: run out of credits",
        "OpenAI API request failed with HTTP 429: hit your maximum monthly spend",
        "OpenAI API request failed with HTTP 429: check your plan and billing details",
        "OpenAI API request failed: insufficient_quota",
    ]

    for error in permanent_errors:
        decision = retry_decision(
            policy=RetryPolicy(max_attempts=2),
            attempt=1,
            error=error,
        )
        assert decision.retry is False
        assert decision.reason is None
        assert decision.status_code in {None, 429}


def test_retry_policy_permanent_patterns_do_not_mask_retryable_server_errors():
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2),
        attempt=1,
        error="Provider failed with HTTP 503: billing service temporarily unavailable",
    )

    assert decision.retry is True
    assert decision.reason == RetryReason.HTTP_STATUS
    assert decision.status_code == 503


def test_retry_policy_still_retries_rate_limit_429_errors():
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2),
        attempt=1,
        error="OpenAI API request failed with HTTP 429: Rate limit reached for requests",
    )

    assert decision.retry is True
    assert decision.reason == RetryReason.HTTP_STATUS
    assert decision.status_code == 429


def test_retry_policy_does_not_treat_unlabeled_numbers_as_status_codes():
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2),
        attempt=1,
        error="model emitted 500 tokens before failing validation",
    )

    assert decision.retry is False
    assert decision.status_code is None


def test_retry_policy_prefers_typed_status_code_over_message_text():
    # The message carries no HTTP token, but the typed status code is retryable.
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2, retry_on_status_codes=(429, 529)),
        attempt=1,
        error="Anthropic API request failed: overloaded_error",
        status_code=529,
    )

    assert decision.retry is True
    assert decision.reason == RetryReason.HTTP_STATUS
    assert decision.status_code == 529


def test_retry_policy_typed_retryable_false_is_terminal():
    # Message text looks like a transient timeout, but the provider classified
    # the failure as non-retryable; the typed verdict wins.
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=3),
        attempt=1,
        error="request timed out",
        retryable=False,
    )

    assert decision.retry is False
    assert decision.reason is None


def test_retry_policy_typed_retryable_true_is_honored_without_pattern_match():
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2),
        attempt=1,
        error="provider failed for an unrecognized reason",
        status_code=418,
        retryable=True,
    )

    assert decision.retry is True
    assert decision.reason == RetryReason.CONNECTION
    assert decision.status_code == 418


def test_retry_policy_bounds_typed_unknown_provider_failures() -> None:
    policy = RetryPolicy(
        max_attempts=5,
        max_unknown_attempts=2,
        initial_delay_s=0.0,
    )

    first = retry_decision(
        policy=policy,
        attempt=1,
        error="Provider failed with no safe classification",
        unknown_provider_error=True,
    )
    exhausted = retry_decision(
        policy=policy,
        attempt=2,
        error="Provider failed with no safe classification",
        unknown_provider_error=True,
    )

    assert first.retry is True
    assert first.reason == RetryReason.UNKNOWN_PROVIDER
    assert first.next_attempt == 2
    assert first.max_attempts == 5
    assert first.effective_max_attempts == 2
    assert exhausted.retry is False
    assert exhausted.reason == RetryReason.UNKNOWN_PROVIDER
    assert exhausted.next_attempt is None
    assert exhausted.max_attempts == 5
    assert exhausted.effective_max_attempts == 2


def test_retry_policy_unknown_allowance_requires_typed_provider_boundary() -> None:
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=5, max_unknown_attempts=2),
        attempt=1,
        error="unclassified local runtime failure",
    )

    assert decision.retry is False
    assert decision.reason is None
    assert decision.max_attempts == 5
    assert decision.effective_max_attempts == 1


def test_retry_policy_known_terminal_verdict_overrides_unknown_allowance() -> None:
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=5, max_unknown_attempts=2),
        attempt=1,
        error="OpenAI subscription provider failed.",
        retryable=False,
        unknown_provider_error=True,
    )

    assert decision.retry is False
    assert decision.reason is None
    assert decision.max_attempts == 5
    assert decision.effective_max_attempts == 1


def test_retry_policy_honors_retry_after_directive_capped_by_max_delay():
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2, max_delay_s=10.0),
        attempt=1,
        error="HTTP 429: rate limited",
        status_code=429,
        retry_after_s=45.0,
    )

    assert decision.retry is True
    # Retry-After (45s) is honored but bounded by max_delay_s (10s).
    assert decision.delay_seconds == 10.0


def test_retry_policy_default_caps_retry_after_at_sixty_seconds():
    decision = retry_decision(
        policy=RetryPolicy(),
        attempt=1,
        error="HTTP 429: rate limited",
        status_code=429,
        retry_after_s=75.0,
    )

    assert decision.retry is True
    assert decision.delay_seconds == 60.0


def test_retry_policy_uses_retry_after_below_max_delay_verbatim():
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2, max_delay_s=30.0, initial_delay_s=0.5),
        attempt=1,
        error="HTTP 503: service unavailable",
        status_code=503,
        retry_after_s=7.0,
    )

    assert decision.retry is True
    assert decision.delay_seconds == 7.0


@pytest.mark.parametrize(
    "retry_after_s",
    [True, -1, -1.0, math.nan, math.inf, -math.inf, 10**1000, "1"],
)
def test_retry_policy_rejects_invalid_retry_after(retry_after_s: object) -> None:
    with pytest.raises(
        ValueError,
        match=r"^retry_after_s must be a finite non-negative number\.$",
    ):
        retry_decision(
            policy=RetryPolicy(max_attempts=2),
            attempt=1,
            error="HTTP 503",
            retry_after_s=retry_after_s,  # type: ignore[arg-type]
        )


def test_retry_policy_accepts_integer_zero_retry_after() -> None:
    decision = retry_decision(
        policy=RetryPolicy(max_attempts=2),
        attempt=1,
        error="HTTP 503",
        retry_after_s=0,
    )

    assert decision.retry is True
    assert decision.delay_seconds == 0.0


def test_retry_policy_jitter_does_not_exceed_max_delay():
    policy = RetryPolicy(
        max_attempts=2,
        initial_delay_s=10.0,
        max_delay_s=10.0,
        jitter_s=5.0,
    )

    for _ in range(50):
        decision = retry_decision(
            policy=policy,
            attempt=1,
            error="HTTP 503",
        )
        assert decision.retry is True
        assert decision.delay_seconds <= policy.max_delay_s


def test_retry_policy_default_adds_bounded_jitter(monkeypatch: pytest.MonkeyPatch):
    observed_bounds: list[tuple[float, float]] = []

    def maximum_jitter(lower: float, upper: float) -> float:
        observed_bounds.append((lower, upper))
        return upper

    monkeypatch.setattr("cayu.runtime.retry_policy.random.uniform", maximum_jitter)

    decision = retry_decision(
        policy=RetryPolicy(),
        attempt=1,
        error="HTTP 503: service unavailable",
    )

    assert observed_bounds == [(0, 0.5)]
    assert decision.delay_seconds == 1.0


def test_retry_policy_zero_initial_delay_disables_default_jitter():
    decision = retry_decision(
        policy=RetryPolicy(initial_delay_s=0.0),
        attempt=1,
        error="HTTP 503: service unavailable",
    )

    assert decision.retry is True
    assert decision.delay_seconds == 0.0


def test_agent_spec_uses_explicit_system_prompt_field():
    spec = AgentSpec(
        name="assistant",
        model="fake-model",
        system_prompt="You are careful.",
    )

    assert spec.system_prompt == "You are careful."

    with pytest.raises(ValidationError):
        AgentSpec(name="assistant", model="fake-model", prompt="too vague")  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="did you mean `system_prompt`"):
        AgentSpec(
            name="assistant",
            model="fake-model",
            instructions="Answer carefully.",  # type: ignore[call-arg]
        )


def test_agent_spec_declares_machine_checkable_workflow_tool_names() -> None:
    names = ["read_source", "edit_file"]

    spec = AgentSpec(
        name="reviewer",
        model="fake-model",
        workflow_tool_names=names,
    )
    names.append("stale_name")

    assert spec.workflow_tool_names == ("read_source", "edit_file")

    with pytest.raises(ValidationError, match="workflow_tool_names.*unique"):
        AgentSpec(
            name="reviewer",
            model="fake-model",
            workflow_tool_names=("read_source", "read_source"),
        )


def test_agent_spec_copies_provider_options():
    options = {"openai": {"prompt_cache_key": "tenant-a-agent"}}
    spec = AgentSpec(
        name="assistant",
        model="fake-model",
        provider_options=options,
    )

    options["openai"]["prompt_cache_key"] = "mutated"

    assert spec.provider_options == {"openai": {"prompt_cache_key": "tenant-a-agent"}}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "model": "fake-model"},
        {"name": "   ", "model": "fake-model"},
        {"name": "assistant", "model": ""},
        {"name": "assistant", "model": "   "},
    ],
)
def test_agent_spec_rejects_blank_identity_fields(kwargs):
    with pytest.raises(ValidationError, match="cannot be blank"):
        AgentSpec(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": " assistant", "model": "fake-model"},
        {"name": "assistant ", "model": "fake-model"},
        {"name": "assistant", "model": " fake-model"},
        {"name": "assistant", "model": "fake-model "},
    ],
)
def test_agent_spec_rejects_edge_whitespace_identity_fields(kwargs):
    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        AgentSpec(**kwargs)


def test_agent_spec_allows_internal_spaces_in_identity_fields():
    spec = AgentSpec(name="builder agent", model="fake model")

    assert spec.name == "builder agent"
    assert spec.model == "fake model"


def test_environment_spec_accepts_name_and_metadata():
    metadata = {"nested": {"value": "original"}}
    environment = Environment(EnvironmentSpec(name="local", metadata=metadata))

    metadata["nested"]["value"] = "mutated"

    assert environment.spec.name == "local"
    assert environment.spec.metadata == {"nested": {"value": "original"}}
    assert environment.workspace is None
    assert environment.artifact_store is None
    assert environment.runner is None
    assert environment.vault is None
    assert environment.mcp_servers == ()


def test_structured_output_spec_validates_json_schema_and_options():
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }

    spec = StructuredOutputSpec(name="answer", json_schema=schema, max_retries=2)
    default_spec = StructuredOutputSpec(json_schema=schema)

    assert spec.name == "answer"
    assert spec.json_schema == schema
    assert spec.max_retries == 2
    assert default_spec.max_retries == 2
    assert spec.strategy == StructuredOutputStrategy.TOOL

    native_spec = StructuredOutputSpec(json_schema=schema, strategy="native")
    assert native_spec.strategy == StructuredOutputStrategy.NATIVE

    schema["required"].append("mutated")
    assert spec.json_schema["required"] == ["answer"]
    assert native_spec.json_schema["required"] == ["answer"]

    with pytest.raises(ValidationError, match="Invalid structured output JSON Schema"):
        StructuredOutputSpec(json_schema={"type": "not-a-json-schema-type"})

    with pytest.raises(ValidationError, match="JSON Schema must be an object"):
        StructuredOutputSpec(json_schema=["not", "an", "object"])  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="JSON-compatible"):
        StructuredOutputSpec(json_schema={"bad": object()})  # type: ignore[dict-item]

    with pytest.raises(ValidationError, match="cannot be blank"):
        StructuredOutputSpec(name=" ", json_schema=schema)

    with pytest.raises(ValidationError):
        StructuredOutputSpec(json_schema=schema, max_retries=9)

    with pytest.raises(ValidationError):
        StructuredOutputSpec(json_schema=schema, strategy="unknown")


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        (str(MIN_DURABLE_JSON_INTEGER), MIN_DURABLE_JSON_INTEGER),
        (str(MAX_DURABLE_JSON_INTEGER), MAX_DURABLE_JSON_INTEGER),
    ],
    ids=["minimum", "maximum"],
)
def test_structured_output_text_accepts_signed_int64_boundaries(literal, expected):
    validation = validate_structured_output_text(
        literal,
        StructuredOutputSpec(json_schema={"type": "integer"}),
    )

    assert validation.valid is True
    assert validation.output == expected
    assert type(validation.output) is int


@pytest.mark.parametrize(
    "text",
    [
        str(MIN_DURABLE_JSON_INTEGER - 1),
        str(MAX_DURABLE_JSON_INTEGER + 1),
        "9" * 5000,
        "-" + "9" * 5000,
        "NaN",
        "Infinity",
        "-Infinity",
        '{"secret-key":"secret-a","secret-key":"secret-b"}',
        '{"nested":{"secret-key":"secret-a","secret-key":"secret-b"}}',
        '{"value":"\x00"}',
        '{"value":"\ud800"}',
        r'{"value":"\u0000"}',
        r'{"value":"\ud800"}',
        '{"secret-key":',
    ],
    ids=[
        "below-minimum",
        "above-maximum",
        "huge-positive",
        "huge-negative",
        "nan",
        "positive-infinity",
        "negative-infinity",
        "duplicate-top-level",
        "duplicate-nested",
        "raw-nul",
        "raw-surrogate",
        "escaped-nul",
        "escaped-surrogate",
        "invalid-syntax",
    ],
)
def test_structured_output_text_maps_nonportable_json_to_bounded_validation(text):
    validation = validate_structured_output_text(
        text,
        StructuredOutputSpec(json_schema={}),
    )

    assert validation.valid is False
    assert validation.output is None
    assert [error.model_dump() for error in validation.errors] == [
        {
            "path": "$",
            "message": "Final assistant output is not valid portable JSON.",
            "schema_path": "$",
        }
    ]
    rendered = validation.errors[0].message
    assert "secret-key" not in rendered
    assert "secret-a" not in rendered
    assert "secret-b" not in rendered
    assert "digit" not in rendered.lower()


def test_run_and_resume_requests_copy_structured_output_spec():
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    spec = StructuredOutputSpec(json_schema=schema)
    request = RunRequest(
        agent_name="assistant",
        messages=[Message.text("user", "start")],
        structured_output=spec,
    )
    resume = ResumeRequest(
        session_id="sess_structured",
        messages=[Message.text("user", "continue")],
        structured_output=spec,
    )

    spec.json_schema["required"].append("mutated")

    assert request.structured_output is not spec
    assert resume.structured_output is not spec
    assert request.structured_output is not None
    assert resume.structured_output is not None
    assert request.structured_output.json_schema["required"] == ["answer"]
    assert resume.structured_output.json_schema["required"] == ["answer"]
    assert request.structured_output.strategy == spec.strategy
    assert resume.structured_output.strategy == spec.strategy


def test_runtime_identity_models_reject_blank_fields():
    with pytest.raises(ValidationError, match="cannot be blank"):
        RunRequest(agent_name=" ", messages=[Message.text("user", "start")])

    with pytest.raises(ValidationError, match="cannot be blank"):
        RunRequest(
            agent_name="assistant",
            session_id=" ",
            messages=[Message.text("user", "start")],
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        RunRequest(
            agent_name="assistant",
            task_id=" ",
            messages=[Message.text("user", "start")],
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        RunRequest(
            agent_name="assistant",
            task_id="task_1",
            task_worker_id=" ",
            messages=[Message.text("user", "start")],
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        RunRequest(
            agent_name="assistant",
            environment_name=" ",
            messages=[Message.text("user", "start")],
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        Event(type=EventType.SESSION_STARTED, session_id=" ")

    with pytest.raises(ValidationError, match="cannot be blank"):
        Event(
            type=EventType.TOOL_CALL_STARTED,
            session_id="sess_1",
            environment_name=" ",
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        Event(
            type=EventType.TOOL_CALL_STARTED,
            session_id="sess_1",
            tool_name=" ",
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        ToolContext(session_id=" ")


def test_run_request_requires_task_id_for_task_worker_id():
    with pytest.raises(ValidationError, match="task_worker_id requires task_id"):
        RunRequest(
            agent_name="assistant",
            task_worker_id="worker_1",
            messages=[Message.text("user", "start")],
        )


def test_run_request_requires_exact_task_lease_with_worker_identity() -> None:
    with pytest.raises(ValidationError, match="must be supplied together"):
        RunRequest(
            agent_name="assistant",
            task_id="task_1",
            task_worker_id="worker_1",
            messages=[Message.text("user", "start")],
        )
    with pytest.raises(ValidationError, match="must be supplied together"):
        RunRequest(
            agent_name="assistant",
            task_id="task_1",
            task_lease_expires_at=datetime.now(UTC),
            messages=[Message.text("user", "start")],
        )


def test_runtime_identity_models_reject_edge_whitespace_fields():
    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        RunRequest(agent_name=" assistant", messages=[Message.text("user", "start")])

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        RunRequest(
            agent_name="assistant",
            session_id="sess_1 ",
            messages=[Message.text("user", "start")],
        )

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        RunRequest(
            agent_name="assistant",
            task_id="task_1",
            task_worker_id="worker_1 ",
            messages=[Message.text("user", "start")],
        )

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        Session(
            id=" sess_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            invocation=fixture_session_invocation("sess_1"),
        )

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        Event(type=EventType.TOOL_CALL_STARTED, session_id="sess_1", tool_name=" echo")

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        ToolContext(session_id="sess_1", workspace_id=" workspace")


def test_contract_models_reject_blank_required_strings():
    with pytest.raises(ValidationError, match="cannot be blank"):
        ToolSpec(name=" ")

    with pytest.raises(ValidationError, match="cannot be blank"):
        WorkflowSpec(name=" ")

    with pytest.raises(ValidationError, match="cannot be blank"):
        EnvironmentSpec(name=" ")

    with pytest.raises(ValidationError, match="cannot be blank"):
        ModelRequest(model=" ", messages=[Message.text("user", "start")])

    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(name=" ", command=["node", "server.js"])

    with pytest.raises(ValidationError, match="cannot be blank"):
        SecretRef(name=" ")

    with pytest.raises(ValidationError, match="cannot be blank"):
        ResolvedSecret(name=" ", value=SecretStr("secret"))

    with pytest.raises(ValidationError, match="cannot be blank"):
        KnowledgeEntry(id=" ", text="memory")

    with pytest.raises(ValidationError, match="cannot be blank"):
        KnowledgeEntry(id="memory_1", text=" ")


def test_contract_models_reject_edge_whitespace_identity_fields():
    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        ToolSpec(name=" echo")

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        WorkflowSpec(name="workflow ")

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        EnvironmentSpec(name=" local")

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        ModelRequest(model=" fake-model", messages=[Message.text("user", "start")])

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        McpServerSpec(name=" local", command=["node", "server.js"])

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        McpServerSpec(
            name="local",
            connection_id=" tenant-a/local",
            command=["node", "server.js"],
        )

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        SecretRef(name=" OPENAI_API_KEY")

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        KnowledgeEntry(id=" memory_1", text="memory")

    entry = KnowledgeEntry(id="memory_1", text=" memory text ", source_uri="project-docs")
    assert entry.text == " memory text "
    assert entry.source_uri == "project-docs"


def test_mcp_server_rejects_blank_transport_values():
    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(name="local", connection_id=" ", command=["node"])

    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(name="local", command=["node", " "])

    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(name="remote", url=" ")


def test_mcp_server_rejects_blank_config_keys():
    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(name="local", command=["node"], env={" ": "production"})

    with pytest.raises(ValidationError, match="must not start or end with whitespace"):
        McpServerSpec(name="local", command=["node"], headers={" Authorization": "token"})

    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(
            name="local",
            command=["node"],
            secret_env={" ": SecretRef(name="token")},
        )

    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(name="remote", url="https://example.com", headers={" ": "cayu"})

    with pytest.raises(ValidationError, match="cannot be blank"):
        McpServerSpec(
            name="remote",
            url="https://example.com",
            secret_headers={" ": SecretRef(name="token")},
        )


def test_mcp_server_rejects_invalid_config_maps_with_validation_error():
    class BadDict(dict):
        def __iter__(self):
            raise RuntimeError("secret map iteration should not run")

    with pytest.raises(ValidationError) as env_error:
        McpServerSpec(name="local", command=["node"], env=None)  # type: ignore[arg-type]
    durable_error = extract_durable_value_error(env_error.value)
    assert durable_error is not None
    assert durable_error.code == "invalid_json_object"

    with pytest.raises(ValidationError, match="dictionary"):
        McpServerSpec(
            name="local",
            command=["node"],
            secret_env=None,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError) as headers_error:
        McpServerSpec(
            name="remote",
            url="https://example.com",
            headers=None,  # type: ignore[arg-type]
        )
    durable_error = extract_durable_value_error(headers_error.value)
    assert durable_error is not None
    assert durable_error.code == "invalid_json_object"

    with pytest.raises(ValidationError, match="dictionary"):
        McpServerSpec(
            name="remote",
            url="https://example.com",
            secret_headers=None,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError, match="dictionary"):
        McpServerSpec(
            name="local",
            command=["node"],
            secret_env=BadDict({"TOKEN": SecretRef(name="token")}),
        )


def test_knowledge_hit_rejects_non_finite_scores():
    entry = KnowledgeEntry(id="memory_1", text="memory")

    with pytest.raises(ValidationError, match="must be finite"):
        KnowledgeHit(entry=entry, score=float("nan"))

    with pytest.raises(ValidationError, match="must be finite"):
        KnowledgeHit(entry=entry, score=float("inf"))


def test_knowledge_hit_rejects_non_numeric_scores():
    entry = KnowledgeEntry(id="memory_1", text="memory")

    with pytest.raises(ValidationError, match="must be a number"):
        KnowledgeHit(entry=entry, score="0.3")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="must be a number"):
        KnowledgeHit(entry=entry, score=True)  # type: ignore[arg-type]


def test_knowledge_hit_revalidates_constructed_items():
    class BadMetadata(dict):
        def items(self):
            raise RuntimeError("knowledge metadata traversal should not run")

    with pytest.raises(ValueError, match="`id` cannot be blank"):
        KnowledgeHit(
            entry=KnowledgeEntry.model_construct(
                id=" ",
                text="memory",
                metadata={},
            )
        )

    with pytest.raises(ValueError, match="JSON-compatible"):
        KnowledgeHit(
            entry=KnowledgeEntry.model_construct(
                id="memory_1",
                text="memory",
                metadata=BadMetadata({"bad": "value"}),
            )
        )


def test_knowledge_entry_copy_boundaries_reject_subclasses_before_attribute_access():
    class BadEntry(KnowledgeEntry):
        def __getattribute__(self, name):
            if name == "id":
                raise RuntimeError("knowledge entry id access should not run")
            return super().__getattribute__(name)

    entry = BadEntry.model_construct(
        id="memory_1",
        text="memory",
        metadata={},
    )

    with pytest.raises(TypeError, match="KnowledgeEntry"):
        copy_knowledge_entry(entry)

    with pytest.raises(TypeError, match="KnowledgeEntry"):
        KnowledgeHit(entry=entry)


def test_message_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        Message(role="user", content=[], unexpected=True)  # type: ignore[call-arg]


def test_message_revalidates_constructed_parts():
    with pytest.raises(ValueError, match="`text` cannot be blank"):
        Message(
            role="user",
            content=[TextPart.model_construct(text=" ")],
        )

    with pytest.raises(ValueError, match="`tool_call_id` cannot be blank"):
        Message(
            role="assistant",
            content=[
                ToolCallPart.model_construct(
                    tool_call_id=" ",
                    tool_name="echo",
                    arguments={},
                )
            ],
        )

    with pytest.raises(ValueError, match="`tool_name` cannot be blank"):
        Message(
            role="tool",
            content=[
                ToolResultPart.model_construct(
                    tool_call_id="call_1",
                    tool_name=" ",
                    content="",
                    structured=None,
                    artifacts=[],
                    is_error=False,
                )
            ],
        )

    with pytest.raises(ValidationError):
        Message(
            role="tool",
            content=[
                ToolResultPart.model_construct(
                    tool_call_id="call_1",
                    tool_name="echo",
                    content="",
                    structured=None,
                    artifacts=[],
                    is_error="false",
                )
            ],
        )


def test_request_models_revalidate_constructed_messages():
    message = Message.model_construct(
        role="user",
        content=[TextPart.model_construct(text=" ")],
    )

    with pytest.raises(ValueError, match="`text` cannot be blank"):
        RunRequest(agent_name="assistant", messages=[message])

    with pytest.raises(ValueError, match="`text` cannot be blank"):
        ModelRequest(model="fake-model", messages=[message])


def test_message_copy_boundaries_reject_subclasses_before_attribute_access():
    class BadMessage(Message):
        def __getattribute__(self, name):
            if name == "content":
                raise RuntimeError("message content access should not run")
            return super().__getattribute__(name)

    class BadTextPart(TextPart):
        def __getattribute__(self, name):
            if name == "text":
                raise RuntimeError("text access should not run")
            return super().__getattribute__(name)

    message = BadMessage.model_construct(
        role="user",
        content=[TextPart(text="hi")],
    )
    part = BadTextPart.model_construct(text="hi")

    with pytest.raises(TypeError, match="Message"):
        copy_message(message)

    with pytest.raises(TypeError, match="message parts"):
        copy_message_part(part)

    with pytest.raises(TypeError, match="message parts"):
        Message(role="user", content=[part])


def test_text_part_rejects_blank_text():
    with pytest.raises(ValueError, match="`text` cannot be blank"):
        TextPart(text="")

    with pytest.raises(ValueError, match="`text` cannot be blank"):
        Message.text("user", "   ")


def test_message_supports_structured_tool_call_parts():
    message = Message.tool_call(
        tool_call_id="call_1",
        tool_name="echo",
        arguments={"text": "done"},
    )

    part = message.content[0]
    assert message.role == "assistant"
    assert part.type == "tool_call"
    assert part.tool_call_id == "call_1"
    assert part.tool_name == "echo"
    assert part.arguments == {"text": "done"}


def test_message_supports_provider_state_parts_on_assistant_messages():
    message = Message(
        role="assistant",
        content=[
            ProviderStatePart(
                provider="openai",
                state={"type": "reasoning", "id": "rs_1", "summary": []},
            )
        ],
    )

    part = message.content[0]
    assert isinstance(part, ProviderStatePart)
    assert part.type == "provider_state"
    assert part.provider == "openai"
    assert part.state == {"type": "reasoning", "id": "rs_1", "summary": []}


def test_provider_state_part_is_copied_and_json_validated():
    state = {"nested": {"value": "original"}}
    part = ProviderStatePart(provider="openai", state=state)
    copied = copy_message_part(part)
    state["nested"]["value"] = "mutated"

    assert isinstance(copied, ProviderStatePart)
    assert copied.state == {"nested": {"value": "original"}}

    with pytest.raises(ValueError, match="JSON-compatible"):
        ProviderStatePart(provider="openai", state={"bad": object()})

    with pytest.raises(ValueError, match="cannot be blank"):
        ProviderStatePart(provider=" ", state={})


def test_message_tool_call_rejects_invalid_explicit_arguments():
    with pytest.raises(ValueError, match="dictionary|JSON-compatible"):
        Message.tool_call(
            tool_call_id="call_1",
            tool_name="echo",
            arguments=[],  # type: ignore[arg-type]
        )


def test_tool_call_part_rejects_blank_ids_and_names():
    with pytest.raises(ValueError, match="`tool_call_id` cannot be blank"):
        ToolCallPart(tool_call_id="", tool_name="echo")

    with pytest.raises(ValueError, match="`tool_name` cannot be blank"):
        ToolCallPart(tool_call_id="call_1", tool_name=" ")

    with pytest.raises(ValueError, match="`tool_call_id` cannot be blank"):
        Message.tool_call(tool_call_id="", tool_name="echo")


def test_message_tool_call_rejects_non_string_ids_and_names_cleanly():
    with pytest.raises(ValueError, match="`tool_call_id` must be a string"):
        Message.tool_call(
            tool_call_id=1,  # type: ignore[arg-type]
            tool_name="echo",
        )

    with pytest.raises(ValueError, match="`tool_name` must be a string"):
        Message.tool_call(
            tool_call_id="call_1",
            tool_name=1,  # type: ignore[arg-type]
        )


def test_message_supports_grouped_structured_tool_call_parts():
    message = Message.tool_call(
        calls=[
            ToolCallPart(
                tool_call_id="call_1",
                tool_name="echo",
                arguments={"text": "one"},
            ),
            ToolCallPart(
                tool_call_id="call_2",
                tool_name="echo",
                arguments={"text": "two"},
            ),
        ],
    )

    assert message.role == "assistant"
    assert [part.tool_call_id for part in message.content] == ["call_1", "call_2"]


def test_message_supports_structured_tool_result_parts():
    message = Message.tool_result(
        tool_call_id="call_1",
        tool_name="echo",
        content="done",
        structured={"ok": True},
        is_error=False,
    )

    part = message.content[0]
    assert message.role == "tool"
    assert part.type == "tool_result"
    assert part.tool_call_id == "call_1"
    assert part.tool_name == "echo"
    assert part.content == "done"
    assert part.structured == {"ok": True}
    assert part.artifacts == []
    assert part.is_error is False


def test_message_tool_result_rejects_invalid_explicit_artifacts():
    with pytest.raises(ValueError, match="JSON-compatible"):
        Message.tool_result(
            tool_call_id="call_1",
            tool_name="echo",
            artifacts=(),  # type: ignore[arg-type]
        )


def test_tool_result_part_rejects_blank_ids_and_names():
    with pytest.raises(ValueError, match="`tool_call_id` cannot be blank"):
        ToolResultPart(tool_call_id="", tool_name="echo")

    with pytest.raises(ValueError, match="`tool_name` cannot be blank"):
        ToolResultPart(tool_call_id="call_1", tool_name=" ")

    with pytest.raises(ValueError, match="`tool_name` cannot be blank"):
        Message.tool_result(tool_call_id="call_1", tool_name="")


def test_message_tool_result_rejects_non_string_ids_and_names_cleanly():
    with pytest.raises(ValueError, match="`tool_call_id` must be a string"):
        Message.tool_result(
            tool_call_id=1,  # type: ignore[arg-type]
            tool_name="echo",
        )

    with pytest.raises(ValueError, match="`tool_name` must be a string"):
        Message.tool_result(
            tool_call_id="call_1",
            tool_name=1,  # type: ignore[arg-type]
        )


def test_message_supports_grouped_structured_tool_result_parts():
    message = Message.tool_result(
        results=[
            ToolResultPart(
                tool_call_id="call_1",
                tool_name="echo",
                content="one",
            ),
            ToolResultPart(
                tool_call_id="call_2",
                tool_name="echo",
                content="two",
            ),
        ],
    )

    assert message.role == "tool"
    assert [part.tool_call_id for part in message.content] == ["call_1", "call_2"]


def test_message_grouped_tool_result_rejects_invalid_falsey_scalar_fields():
    result = ToolResultPart(tool_call_id="call_1", tool_name="echo")

    for content in (0, False):
        with pytest.raises(ValueError, match="`content` must be a string"):
            Message.tool_result(
                results=[result],
                content=content,  # type: ignore[arg-type]
            )

    for is_error in (0, "", None):
        with pytest.raises(ValueError, match="`is_error` must be a bool"):
            Message.tool_result(
                results=[result],
                is_error=is_error,  # type: ignore[arg-type]
            )


def test_message_rejects_invalid_role_content_combinations():
    with pytest.raises(ValueError, match="content cannot be empty"):
        Message(role="assistant", content=[])

    with pytest.raises(ValueError, match="user messages only support"):
        Message(
            role="user",
            content=[
                ToolCallPart(
                    tool_call_id="call_1",
                    tool_name="echo",
                )
            ],
        )

    with pytest.raises(ValueError, match="system messages only support"):
        Message(
            role="system",
            content=[ProviderStatePart(provider="openai", state={})],
        )

    with pytest.raises(ValueError, match="assistant messages only support"):
        Message(
            role="assistant",
            content=[
                ToolResultPart(
                    tool_call_id="call_1",
                    tool_name="echo",
                )
            ],
        )

    with pytest.raises(ValueError, match="tool messages only support"):
        Message(role="tool", content=[TextPart(text="not a result")])


def test_message_supports_user_file_parts():
    attachment = file_attachment(
        artifact_id="art_1",
        kind=FileAttachmentKind.IMAGE,
        filename="invoice.png",
        content_type="image/png",
        size_bytes=5,
    )

    message = Message(
        role="user",
        content=[TextPart(text="Read the invoice."), FilePart(attachment=attachment)],
    )

    part = message.content[1]
    assert isinstance(part, FilePart)
    assert part.attachment == attachment

    # JSON round-trip (the storage path) rebuilds the same part type.
    rebuilt = Message(**message.model_dump(mode="json"))
    assert isinstance(rebuilt.content[1], FilePart)
    assert rebuilt.content[1].attachment == attachment

    with pytest.raises(ValueError, match="system messages only support"):
        Message(role="system", content=[FilePart(attachment=attachment)])

    with pytest.raises(ValueError, match="assistant messages only support"):
        Message(role="assistant", content=[FilePart(attachment=attachment)])


def test_file_part_validates_and_detaches_attachment_payload():
    with pytest.raises(ValidationError):
        FilePart(attachment={"artifact_id": "art_1"})

    with pytest.raises(ValidationError):
        FilePart(attachment="not-an-object")  # type: ignore[arg-type]

    payload = file_attachment(
        artifact_id="art_1",
        kind=FileAttachmentKind.DOCUMENT,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=9,
        metadata={"source": "upload"},
    )
    part = FilePart(attachment=payload)
    payload["metadata"]["source"] = "mutated"
    assert part.attachment["metadata"] == {"source": "upload"}

    copied = copy_message_part(part)
    assert isinstance(copied, FilePart)
    assert copied.attachment == part.attachment


def test_tool_message_constructors_reject_ambiguous_grouped_inputs():
    with pytest.raises(ValueError, match="`calls` cannot be empty"):
        Message.tool_call(calls=[])

    with pytest.raises(ValueError, match="`calls` cannot be combined"):
        Message.tool_call(
            tool_call_id="call_1",
            tool_name="echo",
            calls=[
                ToolCallPart(
                    tool_call_id="call_2",
                    tool_name="echo",
                )
            ],
        )

    with pytest.raises(ValueError, match="`results` cannot be empty"):
        Message.tool_result(results=[])

    with pytest.raises(ValueError, match="`results` cannot be combined"):
        Message.tool_result(
            tool_call_id="call_1",
            tool_name="echo",
            results=[
                ToolResultPart(
                    tool_call_id="call_2",
                    tool_name="echo",
                    content="done",
                )
            ],
        )


def test_run_request_session_id_is_explicit_unique_session_id():
    request = RunRequest(
        agent_name="orchestrator",
        messages=[Message.text("user", "resume")],
        session_id="sess_existing",
    )

    assert request.session_id == "sess_existing"
    assert request.max_steps == DEFAULT_MAX_STEPS
    assert "max_steps" not in request.model_fields_set


def test_resume_request_requires_existing_session_id_and_new_messages():
    request = ResumeRequest(
        session_id="sess_existing",
        messages=[Message.text("user", "continue")],
        target=ModelTarget(provider_name="fake", model="upgraded-model"),
        metadata={"source": "test"},
    )

    assert request.session_id == "sess_existing"
    assert request.messages[0].content[0].text == "continue"
    assert request.target == ModelTarget(provider_name="fake", model="upgraded-model")
    assert request.metadata == {"source": "test"}
    assert request.max_steps == DEFAULT_MAX_STEPS
    assert "max_steps" not in request.model_fields_set

    with pytest.raises(ValidationError, match="cannot be blank"):
        ResumeRequest(
            session_id=" ",
            messages=[Message.text("user", "continue")],
        )

    with pytest.raises(ValidationError, match="cannot be empty"):
        ResumeRequest(session_id="sess_existing", messages=[])

    with pytest.raises(ValidationError, match="cannot be blank"):
        ResumeRequest(
            session_id="sess_existing",
            messages=[Message.text("user", "continue")],
            target=ModelTarget(provider_name="fake", model=" "),
        )


def test_run_request_rejects_coerced_max_steps():
    with pytest.raises(ValidationError):
        RunRequest(
            agent_name="orchestrator",
            messages=[Message.text("user", "resume")],
            max_steps="2",  # type: ignore[arg-type]
        )


def test_runtime_request_copies_preserve_omitted_and_explicit_step_budgets():
    run = RunRequest(agent_name="orchestrator", messages=[])
    resume = ResumeRequest(
        session_id="sess_existing",
        messages=[Message.text("user", "resume")],
    )
    dispatch = DispatchRequest(
        session_id="sess_existing",
        messages=[Message.text("user", "dispatch")],
    )

    for copied in (
        copy_run_request(run),
        copy_resume_request(resume),
        copy_dispatch_request(dispatch),
    ):
        assert copied.max_steps == DEFAULT_MAX_STEPS
        assert "max_steps" not in copied.model_fields_set

    explicit = copy_run_request(
        RunRequest(agent_name="orchestrator", messages=[], max_steps=MAX_STEPS)
    )
    assert explicit.max_steps == MAX_STEPS
    assert "max_steps" in explicit.model_fields_set


def test_session_store_is_contract_only():
    with pytest.raises(TypeError):
        SessionStore()


def test_tool_requires_explicit_spec():
    class BrokenTool(Tool):
        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return ToolResult(content="never")

    with pytest.raises(TypeError, match="must define `spec"):
        BrokenTool()


def test_tool_spec_is_shared_from_class_level_definition():
    first = EchoTool()
    second = EchoTool()

    # ToolSpec is frozen and deeply immutable, so instances safely share the
    # class-level spec instead of deep-copying it per instantiation.
    assert first.spec == second.spec
    assert first.spec is second.spec

    with pytest.raises(Exception):
        first.spec.name = "changed"  # type: ignore[misc]

    # Materialized schemas remain isolated per access.
    first.schema["properties"]["text"]["type"] = "number"
    assert second.schema["properties"]["text"]["type"] == "string"


def test_tool_schema_property_returns_copy():
    tool = EchoTool()
    schema = tool.schema

    schema["properties"]["text"]["type"] = "integer"

    assert tool.schema["properties"]["text"]["type"] == "string"
    assert tool.schema["required"] == ["text"]


def test_tool_spec_input_schema_returns_isolated_copy():
    tool = EchoTool()
    schema = tool.spec.input_schema

    schema["type"] = "array"
    schema["properties"]["text"]["type"] = "integer"
    schema["required"].append("other")
    schema |= {"extra": True}
    schema["properties"] |= {"other": {"type": "number"}}

    assert tool.spec.input_schema == {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    assert tool.spec.model_dump()["input_schema"]["required"] == ["text"]
    assert tool.spec.model_dump_json()


def test_tool_spec_copy_preserves_schema_contract():
    tool = EchoTool()
    copied = tool.spec.model_copy(deep=True)

    assert copied == tool.spec
    assert copied.input_schema == tool.spec.input_schema
    assert copied.input_schema is not tool.spec.input_schema


def test_tool_spec_copy_update_handles_input_schema():
    spec = ToolSpec(name="example", input_schema={"old": True})

    copied = spec.model_copy(update={"input_schema": {"new": ["value"]}})

    assert copied.input_schema == {"new": ["value"]}
    assert spec.input_schema == {"old": True}


def test_tool_spec_effect_defaults_and_validates():
    default = ToolSpec(name="example")
    assert default.effect is ToolEffect.EXTERNAL

    idempotent = ToolSpec(name="refund", effect="idempotent")
    assert idempotent.effect is ToolEffect.IDEMPOTENT

    copied = idempotent.model_copy(update={"effect": ToolEffect.NONE})
    assert copied.effect is ToolEffect.NONE

    with pytest.raises(ValidationError):
        ToolSpec(name="bad", effect="retryable")  # type: ignore[arg-type]


def test_tool_spec_validation_errors_are_pydantic_errors():
    with pytest.raises(ValidationError):
        ToolSpec(name="bad", input_schema=[])  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ToolSpec.model_validate({"name": "bad", "input_schema": []})

    with pytest.raises(ValidationError):
        ToolSpec(name="bad", unexpected=True)  # type: ignore[call-arg]


def test_tool_spec_rejects_non_json_input_schema_values():
    with pytest.raises(ValidationError, match="JSON-compatible"):
        ToolSpec(name="bad", input_schema={"bad": object()})

    with pytest.raises(ValidationError, match="JSON-compatible"):
        ToolSpec(name="bad", input_schema={"bad": ("tuple",)})

    with pytest.raises(ValidationError, match="finite JSON"):
        ToolSpec(name="bad", input_schema={"bad": float("nan")})


def test_tool_spec_internal_schema_storage_has_no_mutable_dict():
    spec = ToolSpec(name="example", input_schema={"nested": {"value": 1}})

    assert isinstance(spec._input_schema._items, tuple)

    with pytest.raises(TypeError):
        spec._input_schema._items[0] = ("changed", True)  # type: ignore[index]

    with pytest.raises(Exception):
        spec._input_schema._items += (("changed", True),)

    assert spec.input_schema == {"nested": {"value": 1}}


def test_tool_spec_json_schema_documents_input_schema():
    schema = ToolSpec.model_json_schema()

    assert schema["properties"]["input_schema"]["type"] == "object"
    assert "input_schema" not in schema.get("required", [])


def test_tool_spec_constructor_signature_includes_input_schema():
    signature = inspect.signature(ToolSpec)

    assert "input_schema" in signature.parameters
    assert signature.parameters["input_schema"].default is None


def test_exec_command_separates_process_and_shell_execution():
    process = ExecCommand.process("python", "-m", "pytest")
    shell = ExecCommand.bash("echo ok")

    assert process.kind == "process"
    assert process.argv == ["python", "-m", "pytest"]
    assert shell.kind == "shell"
    assert shell.shell == "echo ok"

    with pytest.raises(ValidationError, match="non-empty argv"):
        ExecCommand(kind="process")

    with pytest.raises(ValidationError, match="must start with a program name"):
        ExecCommand.process("")

    with pytest.raises(ValidationError, match="must start with a program name"):
        ExecCommand.process(" ", "-c")

    with pytest.raises(ValidationError, match="NUL"):
        ExecCommand.process("python", "a\0b")

    assert ExecCommand.process("python", "", " ").argv == ["python", "", " "]

    with pytest.raises(ValidationError, match="cannot define shell"):
        ExecCommand(kind="process", argv=["echo"], shell="echo ok")

    with pytest.raises(ValidationError, match="non-empty script"):
        ExecCommand(kind="shell")

    with pytest.raises(ValidationError, match="non-empty script"):
        ExecCommand.bash("   ")

    with pytest.raises(ValidationError, match="cannot define argv"):
        ExecCommand(kind="shell", argv=["echo"], shell="echo ok")


def test_exec_command_rejects_constructed_string_subclasses_before_strip():
    class BadString(str):
        def strip(self, chars=None):
            raise RuntimeError("strip should not run")

    with pytest.raises(ValueError, match="argv entries"):
        ExecCommand.model_construct(
            kind="process",
            argv=[BadString("python")],
            shell=None,
        ).validate_shape()

    with pytest.raises(ValueError, match="non-empty script"):
        ExecCommand.model_construct(
            kind="shell",
            argv=None,
            shell=BadString("echo ok"),
        ).validate_shape()


def test_exec_result_rejects_coerced_status_fields():
    with pytest.raises(ValidationError):
        ExecResult(exit_code=True)

    with pytest.raises(ValidationError):
        ExecResult(timed_out="yes")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ExecResult(cancelled=1)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ExecResult(stdout_truncated="yes")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ExecResult(stderr_truncated=1)  # type: ignore[arg-type]


def test_secret_ref_does_not_store_raw_value():
    ref = SecretRef(name="github_token", handle="vault://github_token")

    assert ref.model_dump() == {
        "name": "github_token",
        "handle": "vault://github_token",
        "metadata": {},
    }

    with pytest.raises(ValueError):
        SecretRef(name="github_token", value="secret")  # type: ignore[call-arg]


def test_resolved_secret_masks_value_in_dumps():
    secret = ResolvedSecret(name="github_token", value=SecretStr("real-secret"))

    dumped = secret.model_dump()

    assert str(dumped["value"]) == "**********"
    assert secret.value.get_secret_value() == "real-secret"


def test_mcp_server_requires_one_transport():
    McpServerSpec(name="notion", command=["npx", "@notion/mcp"])
    McpServerSpec(name="linear", url="https://mcp.linear.example/sse")

    with pytest.raises(ValueError, match="exactly one"):
        McpServerSpec(name="bad")

    with pytest.raises(ValueError, match="exactly one"):
        McpServerSpec(name="bad", command=["npx"], url="https://example.com")


def test_mcp_server_splits_plain_config_from_secret_refs():
    spec = McpServerSpec(
        name="notion",
        command=["npx", "@notion/mcp"],
        env={"NODE_ENV": "production"},
        secret_env={"NOTION_TOKEN": SecretRef(name="notion_token", handle="vault://notion")},
        headers={"X-Client-Name": "cayu"},
        secret_headers={"Authorization": SecretRef(name="linear_token")},
    )

    dumped = spec.model_dump()

    assert dumped["env"]["NODE_ENV"] == "production"
    assert dumped["secret_env"]["NOTION_TOKEN"]["name"] == "notion_token"
    assert "value" not in dumped["secret_env"]["NOTION_TOKEN"]
    assert dumped["headers"]["X-Client-Name"] == "cayu"
    assert dumped["secret_headers"]["Authorization"]["name"] == "linear_token"


def test_mcp_server_revalidates_constructed_secret_refs():
    class BadMetadata(dict):
        def items(self):
            raise RuntimeError("secret metadata traversal should not run")

    with pytest.raises(ValidationError, match="`name` cannot be blank"):
        McpServerSpec(
            name="notion",
            command=["npx", "@notion/mcp"],
            secret_env={
                "NOTION_TOKEN": SecretRef.model_construct(
                    name=" ",
                    handle=None,
                    metadata={},
                )
            },
        )

    with pytest.raises(ValidationError, match="JSON-compatible"):
        McpServerSpec(
            name="linear",
            url="https://mcp.linear.example/sse",
            secret_headers={
                "Authorization": SecretRef.model_construct(
                    name="linear_token",
                    handle=None,
                    metadata=BadMetadata({"bad": "value"}),
                )
            },
        )


def test_secret_ref_copy_boundaries_reject_subclasses_before_attribute_access():
    class BadRef(SecretRef):
        def __getattribute__(self, name):
            if name == "name":
                raise RuntimeError("secret name access should not run")
            return super().__getattribute__(name)

    ref = BadRef.model_construct(
        name="token",
        handle=None,
        metadata={},
    )

    with pytest.raises(TypeError, match="SecretRef"):
        copy_secret_ref(ref)

    with pytest.raises(TypeError, match="SecretRef"):
        McpServerSpec(
            name="notion",
            command=["npx", "@notion/mcp"],
            secret_env={"NOTION_TOKEN": ref},
        )


def test_mcp_server_rejects_mixed_plain_and_secret_config():
    with pytest.raises(ValidationError):
        McpServerSpec(
            name="notion",
            command=["npx", "@notion/mcp"],
            env={"NOTION_TOKEN": SecretRef(name="notion_token", handle="vault://notion")},  # type: ignore[dict-item]
        )

    with pytest.raises(ValidationError):
        McpServerSpec(
            name="linear",
            url="https://mcp.linear.example/sse",
            headers={"Authorization": SecretRef(name="linear_token")},  # type: ignore[dict-item]
        )

    with pytest.raises(ValidationError):
        McpServerSpec(
            name="github",
            command=["npx", "@github/mcp"],
            secret_env={"GITHUB_API_KEY": "raw-key"},  # type: ignore[dict-item]
        )

    with pytest.raises(ValidationError):
        McpServerSpec(
            name="local",
            command=["node", "server.js"],
            secret_headers={"Authorization": "Bearer raw-token"},  # type: ignore[dict-item]
        )


def test_mcp_server_allows_non_sensitive_raw_config():
    spec = McpServerSpec(
        name="local",
        command=["node", "server.js"],
        env={"NODE_ENV": "production", "KEYBOARD_LAYOUT": "us"},
        headers={"X-Client-Name": "cayu"},
    )

    assert spec.env["NODE_ENV"] == "production"
    assert spec.env["KEYBOARD_LAYOUT"] == "us"


def test_local_workspace_reads_writes_and_lists_files(tmp_path):
    workspace = LocalWorkspace(tmp_path, workspace_id="local")

    asyncio.run(workspace.write_bytes("notes/todo.txt", b"ship it"))

    assert workspace.id == "local"
    read_result = asyncio.run(workspace.read_bytes("notes/todo.txt"))
    list_result = asyncio.run(workspace.list("**/*.txt"))

    assert read_result.content == b"ship it"
    assert read_result.total_bytes == 7
    assert read_result.truncated is False
    assert list_result.paths == ("notes/todo.txt",)
    assert list_result.total_count == 1
    assert list_result.truncated is False


def test_local_artifact_store_puts_reads_lists_and_deletes_artifacts(tmp_path):
    with pytest.raises(ValueError, match="surrogate code points"):
        LocalArtifactStore(tmp_path / "invalid-artifacts", store_id="artifacts_\ud800")

    store = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")

    with pytest.raises(DurableValueError) as invalid_metadata:
        asyncio.run(
            store.put_bytes(
                b"must-not-be-written",
                filename="invalid.txt",
                session_id="sess_1",
                metadata={"nested": {"bad": float("nan")}},
            )
        )
    assert invalid_metadata.value.code == "non_finite_number"
    assert list(store.root.iterdir()) == []

    session_artifact = asyncio.run(
        store.put_bytes(
            b"invoice text",
            filename="invoice.txt",
            content_type="text/plain",
            session_id="sess_1",
            agent_name="assistant",
            environment_name="local-dev",
            metadata={"source": "upload"},
        )
    )
    environment_artifact = asyncio.run(
        store.put_bytes(
            b"shared text",
            filename="shared.txt",
            scope=ArtifactScope.ENVIRONMENT,
            environment_name="local-dev",
        )
    )

    read_result = asyncio.run(store.read_bytes(session_artifact.id))
    session_list = asyncio.run(store.list(scope=ArtifactScope.SESSION, session_id="sess_1"))
    environment_list = asyncio.run(
        store.list(
            scope=ArtifactScope.ENVIRONMENT,
            environment_name="local-dev",
        )
    )

    assert store.id == "artifacts"
    assert read_result.metadata == session_artifact
    assert read_result.content == b"invoice text"
    assert read_result.total_bytes == 12
    assert read_result.truncated is False
    assert session_list.artifacts == (session_artifact,)
    assert session_list.total_count == 1
    assert session_list.truncated is False
    assert environment_list.artifacts == (environment_artifact,)

    asyncio.run(store.delete(session_artifact.id))
    with pytest.raises(FileNotFoundError):
        asyncio.run(store.read_bytes(session_artifact.id))

    store.id = "artifacts_\ud800"
    with pytest.raises(ValueError, match="surrogate code points"):
        Environment(
            EnvironmentSpec(name="invalid-store"),
            artifact_store=store,
        )


def test_local_artifact_store_enforces_scope_owners_and_limits(tmp_path):
    store = LocalArtifactStore(tmp_path / "artifacts")

    with pytest.raises(ValueError, match="session_id"):
        asyncio.run(store.put_bytes(b"content", filename="a.txt"))

    with pytest.raises(ValueError, match="environment_name"):
        asyncio.run(
            store.put_bytes(
                b"content",
                filename="a.txt",
                scope=ArtifactScope.ENVIRONMENT,
            )
        )

    artifact = asyncio.run(
        store.put_bytes(
            b"abcdef",
            filename="a.txt",
            session_id="sess_1",
        )
    )
    read_result = asyncio.run(store.read_bytes(artifact.id, max_bytes=3))

    assert read_result.content == b"abc"
    assert read_result.total_bytes == 6
    assert read_result.truncated is True

    with pytest.raises(TypeError, match="bytes"):
        asyncio.run(
            store.put_bytes(
                "content",  # type: ignore[arg-type]
                filename="a.txt",
                session_id="sess_1",
            )
        )

    with pytest.raises(ValueError, match="limit"):
        asyncio.run(store.list(limit=0))

    for invalid_id in (
        "",
        " ",
        " art_1",
        "not_artifact",
        "art_1",
        f"art_{'a' * 300}",
        "art_\x00x",
        "art_\nx",
        f"art_{'A' * 32}",
    ):
        with pytest.raises(InvalidArtifactIdError):
            asyncio.run(store.read_bytes(invalid_id))
        with pytest.raises(InvalidArtifactIdError):
            asyncio.run(store.delete(invalid_id))

    non_artifact_dir = tmp_path / "artifacts" / "not_artifact"
    non_artifact_dir.mkdir()
    with pytest.raises(ValueError, match="local artifact id"):
        asyncio.run(store.delete("not_artifact"))
    assert non_artifact_dir.exists()

    malformed_artifact_dir = tmp_path / "artifacts" / "art_not_addressable"
    malformed_artifact_dir.mkdir()
    malformed_metadata = ArtifactMetadata(
        id=malformed_artifact_dir.name,
        filename="malformed.txt",
        content_type="text/plain",
        size_bytes=0,
        session_id="sess_1",
    )
    (malformed_artifact_dir / "metadata.json").write_text(
        malformed_metadata.model_dump_json(),
        encoding="utf-8",
    )
    (malformed_artifact_dir / "content").write_bytes(b"")

    listed = asyncio.run(store.list())

    assert malformed_artifact_dir.name not in {artifact.id for artifact in listed.artifacts}


def test_local_artifact_store_repairs_matching_partial_deterministic_write(tmp_path):
    store = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
    artifact_id = f"art_{'a' * 32}"
    partial = store.root / artifact_id
    partial.mkdir()
    (partial / "content").write_bytes(b"retry-safe-content")

    artifact = asyncio.run(
        store.put_bytes(
            b"retry-safe-content",
            artifact_id=artifact_id,
            filename="retry.txt",
            content_type="text/plain",
            session_id="sess_retry",
            metadata={"logical_identity": "same-operation"},
        )
    )

    read = asyncio.run(store.read_bytes(artifact_id))
    assert artifact.id == artifact_id
    assert read.metadata == artifact
    assert read.content == b"retry-safe-content"
    assert [path.name for path in store.root.iterdir()] == [artifact_id]


def test_local_artifact_store_rejects_malformed_partial_metadata(tmp_path):
    from cayu.artifacts.base import ArtifactIdentityConflictError

    store = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
    artifact_id = f"art_{'c' * 32}"
    partial = store.root / artifact_id
    partial.mkdir()
    (partial / "content").write_bytes(b"retry-safe-content")
    (partial / "metadata.json").write_text("{malformed", encoding="utf-8")

    with pytest.raises(ArtifactIdentityConflictError, match="Incomplete artifact metadata"):
        asyncio.run(
            store.put_bytes(
                b"retry-safe-content",
                artifact_id=artifact_id,
                filename="retry.txt",
                content_type="text/plain",
                session_id="sess_retry",
            )
        )

    assert (partial / "content").read_bytes() == b"retry-safe-content"
    assert (partial / "metadata.json").read_text(encoding="utf-8") == "{malformed"


def test_local_artifact_store_atomic_publish_does_not_replace_empty_target(tmp_path):
    store = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
    artifact_id = f"art_{'d' * 32}"
    target = store.root / artifact_id
    target.mkdir()
    artifact = ArtifactMetadata(
        id=artifact_id,
        filename="atomic.txt",
        content_type="text/plain",
        size_bytes=6,
        session_id="sess_atomic",
    )

    with pytest.raises(artifact_local_module._AbsentLocalArtifactError) as captured:
        artifact_local_module._write_artifact(
            store.root,
            store._root_identity,
            artifact,
            b"atomic",
        )

    assert isinstance(captured.value.__cause__, FileExistsError)
    assert target.is_dir()
    assert list(target.iterdir()) == []
    assert [path.name for path in store.root.iterdir()] == [artifact_id]


def test_local_artifact_store_concurrent_deterministic_writes_publish_once(tmp_path):
    store = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
    artifact_id = f"art_{'b' * 32}"
    partial = store.root / artifact_id
    partial.mkdir()
    (partial / "content").write_bytes(b"shared-content")

    async def write_twice():
        return await asyncio.gather(
            *(
                store.put_bytes(
                    b"shared-content",
                    artifact_id=artifact_id,
                    filename="shared.txt",
                    content_type="text/plain",
                    session_id="sess_shared",
                )
                for _ in range(2)
            )
        )

    first, second = asyncio.run(write_twice())

    assert first == second
    assert asyncio.run(store.read_bytes(artifact_id)).content == b"shared-content"
    assert [path.name for path in store.root.iterdir()] == [artifact_id]


@pytest.mark.parametrize("writer_count", (2, 4, 8))
@pytest.mark.parametrize(
    "force_directory_fd_fallback",
    (False, True),
    ids=("native-directory-fd", "directory-fd-fallback"),
)
@pytest.mark.stress
def test_local_artifact_store_concurrent_partial_recovery(
    monkeypatch,
    tmp_path,
    writer_count,
    force_directory_fd_fallback,
):
    if force_directory_fd_fallback:
        monkeypatch.setattr(artifact_local_module, "_SUPPORTS_DIRECTORY_FD", False)

    workers_ready = threading.Barrier(writer_count)
    original_put = artifact_local_module._put_deterministic_artifact
    original_recover = artifact_local_module._remove_matching_incomplete_artifact
    recovery_lock = threading.Lock()
    recovery_calls = 0

    def synchronized_put(*args):
        workers_ready.wait(timeout=10)
        return original_put(*args)

    def counted_recovery(*args):
        nonlocal recovery_calls
        with recovery_lock:
            recovery_calls += 1
        return original_recover(*args)

    monkeypatch.setattr(artifact_local_module, "_put_deterministic_artifact", synchronized_put)
    monkeypatch.setattr(
        artifact_local_module,
        "_remove_matching_incomplete_artifact",
        counted_recovery,
    )

    async def write_concurrently(store):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=writer_count) as executor:
            loop.set_default_executor(executor)
            return await asyncio.gather(
                *(
                    store.put_bytes(
                        b"shared-content",
                        artifact_id=artifact_id,
                        filename="shared.txt",
                        content_type="text/plain",
                        session_id="sess_shared",
                    )
                    for _ in range(writer_count)
                ),
                return_exceptions=True,
            )

    artifact_id = f"art_{'b' * 32}"
    store = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
    partial = store.root / artifact_id
    partial.mkdir()
    (partial / "content").write_bytes(b"shared-content")

    results = asyncio.run(write_concurrently(store))
    failures = [result for result in results if isinstance(result, BaseException)]
    assert failures == []
    artifacts = [result for result in results if isinstance(result, ArtifactMetadata)]
    assert len(artifacts) == writer_count
    assert artifacts == [artifacts[0]] * writer_count
    assert recovery_calls == 1
    assert asyncio.run(store.read_bytes(artifact_id)).content == b"shared-content"
    assert [path.name for path in store.root.iterdir()] == [artifact_id]


def test_local_artifact_store_rejects_symlinked_artifact_files(tmp_path):
    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = asyncio.run(
        store.put_bytes(
            b"artifact-content",
            filename="artifact.txt",
            session_id="sess_1",
        )
    )
    outside_content = tmp_path / "outside.txt"
    outside_content.write_bytes(b"host-secret-data")
    content_path = store.root / artifact.id / "content"
    content_path.unlink()
    try:
        content_path.symlink_to(outside_content)
    except OSError:
        pytest.skip("Symbolic links are unavailable on this platform.")

    with pytest.raises(ValueError, match="not a regular file"):
        asyncio.run(store.read_bytes(artifact.id))

    second = asyncio.run(
        store.put_bytes(
            b"second-content",
            filename="second.txt",
            session_id="sess_1",
        )
    )
    metadata_path = store.root / second.id / "metadata.json"
    outside_metadata = tmp_path / "outside-metadata.json"
    outside_metadata.write_bytes(metadata_path.read_bytes())
    metadata_path.unlink()
    metadata_path.symlink_to(outside_metadata)

    with pytest.raises(ValueError, match="not a regular file"):
        asyncio.run(store.read_bytes(second.id))


def test_local_artifact_store_without_directory_fd_support(monkeypatch, tmp_path):
    monkeypatch.setattr(artifact_local_module, "_SUPPORTS_DIRECTORY_FD", False)
    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = asyncio.run(
        store.put_bytes(
            b"fallback-content",
            filename="fallback.txt",
            session_id="sess_1",
        )
    )

    read = asyncio.run(store.read_bytes(artifact.id, max_bytes=8))
    listed = asyncio.run(store.list())

    assert read.content == b"fallback"
    assert read.total_bytes == len(b"fallback-content")
    assert read.truncated is True
    assert listed.artifacts == (artifact,)

    outside_content = tmp_path / "outside.txt"
    outside_content.write_bytes(b"host-secret-data")
    content_path = store.root / artifact.id / "content"
    content_path.unlink()
    try:
        content_path.symlink_to(outside_content)
    except OSError:
        content_path.write_bytes(b"fallback-content")
    else:
        with pytest.raises(ValueError, match="not a regular file"):
            asyncio.run(store.read_bytes(artifact.id))

    asyncio.run(store.delete(artifact.id))
    assert not (store.root / artifact.id).exists()


def test_local_artifact_store_classifies_permission_failures_as_unavailable(
    monkeypatch,
    tmp_path,
):
    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = asyncio.run(
        store.put_bytes(
            b"artifact-content",
            filename="artifact.txt",
            session_id="sess_1",
        )
    )
    content_path = store.root / artifact.id / "content"
    real_open = artifact_local_module.os.open

    def deny_content_open(path, flags, mode=0o777, *, dir_fd=None):
        if path == "content" or path == content_path:
            raise PermissionError(errno.EACCES, "Permission denied", str(content_path))
        if dir_fd is None:
            return real_open(path, flags, mode)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifact_local_module.os, "open", deny_content_open)

    with pytest.raises(ArtifactStoreUnavailableError) as exc_info:
        asyncio.run(store.read_bytes(artifact.id))

    assert isinstance(exc_info.value.__cause__, PermissionError)


def test_local_artifact_store_does_not_hide_list_backend_failures(monkeypatch, tmp_path):
    store = LocalArtifactStore(tmp_path / "artifacts")
    asyncio.run(
        store.put_bytes(
            b"artifact-content",
            filename="artifact.txt",
            session_id="sess_1",
        )
    )

    def deny_metadata_read(_path, *, parent_fd=None):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(artifact_local_module, "_load_metadata", deny_metadata_read)

    with pytest.raises(ArtifactStoreUnavailableError) as exc_info:
        asyncio.run(store.list())

    assert isinstance(exc_info.value.__cause__, PermissionError)


def test_local_artifact_store_rejects_replaced_root(tmp_path):
    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = asyncio.run(
        store.put_bytes(
            b"artifact-content",
            filename="artifact.txt",
            session_id="sess_1",
        )
    )
    original_root = tmp_path / "original-artifacts"
    store.root.rename(original_root)
    store.root.mkdir()

    operations = (
        lambda: asyncio.run(store.list()),
        lambda: asyncio.run(store.read_bytes(artifact.id)),
        lambda: asyncio.run(
            store.put_bytes(
                b"redirected-content",
                filename="redirected.txt",
                session_id="sess_1",
            )
        ),
        lambda: asyncio.run(store.delete(artifact.id)),
    )
    for operation in operations:
        with pytest.raises(ArtifactStoreUnavailableError, match="root changed"):
            operation()

    assert list(store.root.iterdir()) == []
    assert (original_root / artifact.id / "content").read_bytes() == b"artifact-content"

    store.root.rmdir()
    outside_root = tmp_path / "outside-artifacts"
    outside_root.mkdir()
    try:
        store.root.symlink_to(outside_root, target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(ArtifactStoreUnavailableError, match="root changed"):
            asyncio.run(store.list())
        assert list(outside_root.iterdir()) == []


def test_local_artifact_store_anchors_inflight_write_to_open_root(monkeypatch, tmp_path):
    if not artifact_local_module._SUPPORTS_DIRECTORY_FD:
        pytest.skip("Directory-relative filesystem operations are unavailable.")

    store = LocalArtifactStore(tmp_path / "artifacts")
    original_root = tmp_path / "original-artifacts"
    replacement_root = tmp_path / "replacement-artifacts"
    replacement_root.mkdir()
    real_mkdir = artifact_local_module.os.mkdir
    swapped = False

    def swap_root_before_artifact_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal swapped
        if dir_fd is not None and not swapped:
            store.root.rename(original_root)
            replacement_root.rename(store.root)
            swapped = True
        return real_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifact_local_module.os, "mkdir", swap_root_before_artifact_mkdir)

    with pytest.raises(ArtifactStoreUnavailableError, match="root changed"):
        asyncio.run(
            store.put_bytes(
                b"anchored-content",
                filename="anchored.txt",
                session_id="sess_1",
            )
        )

    assert swapped is True
    assert list(store.root.iterdir()) == []
    created = list(original_root.glob("art_*/content"))
    assert len(created) == 1
    assert created[0].read_bytes() == b"anchored-content"


def test_local_artifact_store_detects_windows_reparse_points():
    assert artifact_local_module._is_windows_reparse_point(
        SimpleNamespace(st_file_attributes=0x400, st_reparse_tag=0)  # type: ignore[arg-type]
    )
    assert artifact_local_module._is_windows_reparse_point(
        SimpleNamespace(st_file_attributes=0, st_reparse_tag=0xA0000003)  # type: ignore[arg-type]
    )
    assert not artifact_local_module._is_windows_reparse_point(
        SimpleNamespace(st_file_attributes=0, st_reparse_tag=0)  # type: ignore[arg-type]
    )


def test_artifact_result_types_validate_boundary_values():
    artifact = ArtifactMetadata(
        id="art_1",
        filename="a.txt",
        content_type="text/plain",
        size_bytes=3,
        session_id="sess_1",
        metadata={"nested": {"items": [1], "integral_float": 1.0, "zero": -0.0}},
    )
    read_result = ArtifactReadResult(
        metadata=artifact,
        content=b"abc",
        total_bytes=3,
    )
    list_result = ArtifactListResult(artifacts=[artifact], total_count=1)

    assert read_result.metadata == artifact
    assert list_result.artifacts == (artifact,)

    with pytest.raises(ValidationError, match="frozen"):
        artifact.content_type = "text/html"  # type: ignore[misc]
    with pytest.raises(TypeError, match="cannot be mutated"):
        artifact.metadata["new"] = True
    with pytest.raises(TypeError, match="cannot be mutated"):
        artifact.metadata["nested"]["items"].append(2)
    with pytest.raises(TypeError):
        dict.__setitem__(artifact.metadata, "base_mutation", True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        list.append(artifact.metadata["nested"]["items"], 2)
    with pytest.raises(TypeError, match="cannot be mutated"):
        artifact.metadata._data = {}  # type: ignore[attr-defined]
    assert artifact.model_dump(mode="json")["metadata"] == {
        "nested": {"items": [1], "integral_float": 1, "zero": 0}
    }
    assert type(artifact.metadata["nested"]["integral_float"]) is int
    assert type(artifact.metadata["nested"]["zero"]) is int

    default_metadata = ArtifactMetadata(
        id="art_default",
        filename="default.txt",
        size_bytes=0,
        session_id="sess_1",
    )
    with pytest.raises(TypeError):
        default_metadata.metadata["new"] = True  # type: ignore[index]
    restored_artifact = pickle.loads(pickle.dumps(artifact))
    assert restored_artifact == artifact
    assert restored_artifact.model_dump(mode="json") == artifact.model_dump(mode="json")

    copied_artifact = artifact.model_copy(
        update={"metadata": {"nested": {"items": [2]}}},
    )
    assert copied_artifact.metadata == {"nested": {"items": [2]}}
    with pytest.raises(TypeError, match="cannot be mutated"):
        copied_artifact.metadata["nested"]["items"].append(3)
    with pytest.raises(ValidationError, match="control characters"):
        artifact.model_copy(update={"content_type": "text/plain\r\nX-Bad: value"})
    with pytest.raises(ValidationError, match="Extra inputs"):
        artifact.model_copy(update={"unknown_field": True})

    sparse_artifact = ArtifactMetadata(
        id="art_sparse",
        filename="sparse.txt",
        size_bytes=0,
        session_id="sess_1",
    )
    sparse_copy = sparse_artifact.model_copy(update={"content_type": "text/plain"})
    assert sparse_copy.model_fields_set == sparse_artifact.model_fields_set | {"content_type"}
    assert sparse_copy.model_dump(mode="json", exclude_unset=True) == {
        "id": "art_sparse",
        "filename": "sparse.txt",
        "content_type": "text/plain",
        "size_bytes": 0,
        "session_id": "sess_1",
    }

    with pytest.raises(ValueError, match="session_id"):
        ArtifactMetadata(
            id="art_1",
            filename="a.txt",
            size_bytes=0,
        )

    with pytest.raises(ValueError, match="environment_name"):
        ArtifactMetadata(
            id="art_1",
            filename="a.txt",
            size_bytes=0,
            scope=ArtifactScope.ENVIRONMENT,
        )

    with pytest.raises(ValueError, match="surrogate code points"):
        ArtifactMetadata(
            id="art_1",
            filename="bad\ud800.txt",
            size_bytes=0,
            session_id="sess_1",
        )

    for field_name in ("id", "session_id", "agent_name", "environment_name"):
        values = {
            "id": "art_1",
            "filename": "a.txt",
            "size_bytes": 0,
            "session_id": "sess_1",
        }
        values[field_name] = f"{field_name}_\ud800"
        with pytest.raises(ValueError, match="surrogate code points"):
            ArtifactMetadata(**values)

    for metadata in ({"bad_\ud800": "value"}, {"nested": ["bad_\ud800"]}):
        with pytest.raises(ValueError, match="surrogate code points"):
            ArtifactMetadata(
                id="art_1",
                filename="a.txt",
                size_bytes=0,
                session_id="sess_1",
                metadata=metadata,
            )

    for metadata, code in (
        ({"nested": {"bad": "value\x00"}}, "nul_character"),
        ({"nested": {"bad": float("inf")}}, "non_finite_number"),
        ({"nested": {"bad": MAX_DURABLE_JSON_INTEGER + 1}}, "integer_out_of_range"),
    ):
        with pytest.raises(ValidationError) as invalid_metadata:
            ArtifactMetadata(
                id="art_1",
                filename="a.txt",
                size_bytes=0,
                session_id="sess_1",
                metadata=metadata,
            )
        durable_error = extract_durable_value_error(invalid_metadata.value)
        assert durable_error is not None
        assert durable_error.code == code

    for content_type in ("text/pläin", "text/\ud800"):
        with pytest.raises(ValueError, match="printable ASCII"):
            ArtifactMetadata(
                id="art_1",
                filename="a.txt",
                content_type=content_type,
                size_bytes=0,
                session_id="sess_1",
            )

    with pytest.raises(ValueError, match="at most 1024"):
        ArtifactMetadata(
            id="art_1",
            filename="a.txt",
            content_type="x" * 1025,
            size_bytes=0,
            session_id="sess_1",
        )

    invalid_constructed_metadata = ArtifactMetadata.model_construct(
        id="art_1",
        filename="a.txt",
        content_type="text/\ud800",
        size_bytes=0,
        scope=ArtifactScope.SESSION,
        session_id="sess_1",
        agent_name=None,
        environment_name=None,
        created_at=artifact.created_at,
        metadata={},
    )
    with pytest.raises(ValueError, match="printable ASCII"):
        ArtifactReadResult(
            metadata=invalid_constructed_metadata,
            content=b"",
            total_bytes=0,
        )
    with pytest.raises(ValueError, match="printable ASCII"):
        ArtifactListResult(
            artifacts=(invalid_constructed_metadata,),
            total_count=1,
        )

    with pytest.raises(TypeError, match="content"):
        ArtifactReadResult(metadata=artifact, content="text", total_bytes=4)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="total_bytes"):
        ArtifactReadResult(metadata=artifact, content=b"", total_bytes=-1)

    with pytest.raises(TypeError, match="truncated"):
        ArtifactReadResult(metadata=artifact, content=b"", total_bytes=0, truncated=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="smaller than content"):
        ArtifactReadResult(metadata=artifact, content=b"abc", total_bytes=1)

    with pytest.raises(ValueError, match="source progress"):
        ArtifactReadResult(
            metadata=artifact,
            content=b"abc",
            total_bytes=3,
            source_bytes_read=1,
        )

    with pytest.raises(ValueError, match="truncated must match"):
        ArtifactReadResult(metadata=artifact, content=b"abc", total_bytes=3, truncated=True)

    with pytest.raises(ValueError, match="truncated must match"):
        ArtifactReadResult(metadata=artifact, content=b"abc", total_bytes=4, truncated=False)

    mismatched_size_metadata = artifact.model_copy(update={"size_bytes": 4})
    with pytest.raises(ValueError, match="size_bytes must equal total_bytes"):
        ArtifactReadResult(
            metadata=mismatched_size_metadata,
            content=b"abc",
            total_bytes=3,
        )

    with pytest.raises(ValueError, match="different artifact id"):
        copy_artifact_read_result(read_result, expected_artifact_id="art_other")
    with pytest.raises(ValueError, match="requested byte limit"):
        copy_artifact_read_result(read_result, max_content_bytes=2)

    with pytest.raises(TypeError, match="artifacts"):
        ArtifactListResult(artifacts="a.txt", total_count=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="artifact entries"):
        ArtifactListResult(artifacts=[artifact, "bad"], total_count=2)  # type: ignore[list-item]

    with pytest.raises(ValueError, match="total_count"):
        ArtifactListResult(artifacts=[], total_count=-1)

    with pytest.raises(TypeError, match="truncated"):
        ArtifactListResult(artifacts=[], total_count=0, truncated=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="required"):
        ArtifactListResult(artifacts=[artifact], total_count=None, truncated=False)

    with pytest.raises(ValueError, match="must equal artifacts"):
        ArtifactListResult(artifacts=[artifact], total_count=2, truncated=False)

    with pytest.raises(ValueError, match="smaller than artifacts"):
        ArtifactListResult(artifacts=[artifact, artifact], total_count=1, truncated=True)


def test_file_attachment_contracts_are_json_safe_references():
    payload = file_attachment(
        artifact_id="art_1",
        kind=FileAttachmentKind.IMAGE,
        filename="invoice.png",
        content_type="image/png",
        size_bytes=123,
        metadata={"source": "upload", "integral_float": 1.0, "zero": -0.0},
    )
    attachment = file_attachment_from_payload(payload)
    resolved = ResolvedFileAttachment(
        artifact_id="art_1",
        kind=FileAttachmentKind.IMAGE,
        filename="invoice.png",
        content_type="image/png",
        data_base64="aGVsbG8=",
    )

    assert payload == {
        "type": "cayu.file_attachment.v1",
        "artifact_id": "art_1",
        "kind": "image",
        "filename": "invoice.png",
        "content_type": "image/png",
        "size_bytes": 123,
        "metadata": {"source": "upload", "integral_float": 1, "zero": 0},
    }
    assert attachment is not None
    assert attachment.artifact_id == "art_1"
    assert type(attachment.metadata["integral_float"]) is int
    assert type(attachment.metadata["zero"]) is int
    assert resolved.kind == FileAttachmentKind.IMAGE
    assert file_attachment_from_payload({"type": "other"}) is None

    with pytest.raises(ValidationError, match="cannot be blank"):
        FileAttachment(
            artifact_id=" ",
            kind=FileAttachmentKind.IMAGE,
            filename="invoice.png",
            content_type="image/png",
            size_bytes=123,
        )

    with pytest.raises(ValidationError, match="greater than zero"):
        FileAttachment(
            artifact_id="art_1",
            kind=FileAttachmentKind.IMAGE,
            filename="invoice.png",
            content_type="image/png",
            size_bytes=0,
        )

    with pytest.raises(ValidationError, match="Image file attachments require"):
        FileAttachment(
            artifact_id="art_1",
            kind=FileAttachmentKind.IMAGE,
            filename="invoice.pdf",
            content_type="application/pdf",
            size_bytes=123,
        )

    with pytest.raises(ValidationError, match="Document file attachments require"):
        FileAttachment(
            artifact_id="art_1",
            kind=FileAttachmentKind.DOCUMENT,
            filename="invoice.png",
            content_type="image/png",
            size_bytes=123,
        )

    with pytest.raises(ValidationError, match="Image file attachments require"):
        ResolvedFileAttachment(
            artifact_id="art_1",
            kind=FileAttachmentKind.IMAGE,
            filename="invoice.pdf",
            content_type="application/pdf",
            data_base64="aGVsbG8=",
        )

    with pytest.raises(ValidationError, match="JSON-compatible"):
        file_attachment(
            artifact_id="art_1",
            kind=FileAttachmentKind.IMAGE,
            filename="invoice.png",
            content_type="image/png",
            size_bytes=123,
            metadata={"bad": object()},
        )

    for invalid_metadata, code in (
        ({"bad": "value\x00"}, "nul_character"),
        ({"bad": "value\ud800"}, "unicode_surrogate"),
        ({"bad": float("nan")}, "non_finite_number"),
        ({"bad": MAX_DURABLE_JSON_INTEGER + 1}, "integer_out_of_range"),
    ):
        with pytest.raises(ValidationError) as invalid_attachment:
            FileAttachment(
                artifact_id="art_1",
                kind=FileAttachmentKind.IMAGE,
                filename="invoice.png",
                content_type="image/png",
                size_bytes=123,
                metadata=invalid_metadata,
            )
        durable_error = extract_durable_value_error(invalid_attachment.value)
        assert durable_error is not None
        assert durable_error.code == code


def test_workspace_result_types_validate_boundary_values():
    list_result = WorkspaceListResult(paths=["a.txt", "b.txt"], total_count=2)
    truncated_read = WorkspaceReadResult(
        content=b"abc",
        total_bytes=6,
        truncated=True,
    )
    truncated_list = WorkspaceListResult(
        paths=["a.txt"],
        total_count=2,
        truncated=True,
    )
    unknown_total_truncated_list = WorkspaceListResult(
        paths=["a.txt"],
        total_count=None,
        truncated=True,
    )

    assert list_result.paths == ("a.txt", "b.txt")
    assert truncated_read.content == b"abc"
    assert truncated_read.total_bytes == 6
    assert truncated_read.truncated is True
    assert truncated_list.paths == ("a.txt",)
    assert truncated_list.total_count == 2
    assert truncated_list.truncated is True
    assert unknown_total_truncated_list.paths == ("a.txt",)
    assert unknown_total_truncated_list.total_count is None
    assert unknown_total_truncated_list.truncated is True

    with pytest.raises(TypeError, match="content"):
        WorkspaceReadResult(content="text", total_bytes=4)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="total_bytes"):
        WorkspaceReadResult(content=b"", total_bytes=-1)

    with pytest.raises(TypeError, match="truncated"):
        WorkspaceReadResult(content=b"", total_bytes=0, truncated=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="smaller than content"):
        WorkspaceReadResult(content=b"abc", total_bytes=1)

    with pytest.raises(ValueError, match="source progress"):
        WorkspaceReadResult(content=b"abc", total_bytes=3, source_bytes_read=1)

    with pytest.raises(ValueError, match="truncated must match"):
        WorkspaceReadResult(content=b"abc", total_bytes=3, truncated=True)

    with pytest.raises(ValueError, match="truncated must match"):
        WorkspaceReadResult(content=b"abc", total_bytes=4, truncated=False)

    with pytest.raises(ValueError, match="forward progress"):
        WorkspaceReadResult(
            content=b"",
            total_bytes=1,
            truncated=True,
            source_bytes_read=0,
        )

    exact_eof = WorkspaceReadResult(
        content=b"",
        total_bytes=1,
        offset=1,
        source_bytes_read=0,
    )
    assert exact_eof.next_offset is None

    fully_redacted_page = WorkspaceReadResult(
        content=b"",
        total_bytes=2,
        truncated=True,
        source_bytes_read=1,
        redaction_truncated=True,
    )
    assert fully_redacted_page.next_offset == 1

    with pytest.raises(TypeError, match="paths"):
        WorkspaceListResult(paths="a.txt", total_count=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="paths entries"):
        WorkspaceListResult(paths=["a.txt", 1], total_count=2)  # type: ignore[list-item]

    with pytest.raises(ValueError, match="total_count"):
        WorkspaceListResult(paths=[], total_count=-1)

    with pytest.raises(TypeError, match="truncated"):
        WorkspaceListResult(paths=[], total_count=0, truncated=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="required"):
        WorkspaceListResult(paths=["a.txt"], total_count=None, truncated=False)

    with pytest.raises(ValueError, match="must equal paths"):
        WorkspaceListResult(paths=["a.txt"], total_count=2, truncated=False)

    with pytest.raises(ValueError, match="smaller than paths"):
        WorkspaceListResult(paths=["a.txt", "b.txt"], total_count=1, truncated=True)


def test_local_workspace_enforces_read_and_list_limits(tmp_path):
    workspace = LocalWorkspace(tmp_path, workspace_id="local")

    asyncio.run(workspace.write_bytes("a.txt", b"abcdef"))
    asyncio.run(workspace.write_bytes("b.txt", b""))

    read_result = asyncio.run(workspace.read_bytes("a.txt", max_bytes=3))
    list_result = asyncio.run(workspace.list("*.txt", limit=1))

    assert read_result.content == b"abc"
    assert read_result.total_bytes == 6
    assert read_result.truncated is True
    assert len(list_result.paths) == 1
    assert list_result.paths[0] in {"a.txt", "b.txt"}
    assert list_result.total_count is None
    assert list_result.truncated is True


def test_local_workspace_bounded_read_uses_extra_byte_for_truncation(tmp_path):
    workspace = LocalWorkspace(tmp_path, workspace_id="local")

    asyncio.run(workspace.write_bytes("a.txt", b"abcdef"))

    result = asyncio.run(workspace.read_bytes("a.txt", max_bytes=3))
    exact_result = asyncio.run(workspace.read_bytes("a.txt", max_bytes=6))

    assert result.content == b"abc"
    assert result.total_bytes == 6
    assert result.truncated is True
    assert exact_result.content == b"abcdef"
    assert exact_result.total_bytes == 6
    assert exact_result.truncated is False


def test_local_workspace_unbounded_read_reports_returned_content_size(tmp_path):
    workspace = LocalWorkspace(tmp_path, workspace_id="local")

    asyncio.run(workspace.write_bytes("a.txt", b"abcdef"))

    result = asyncio.run(workspace.read_bytes("a.txt"))

    assert result.content == b"abcdef"
    assert result.total_bytes == len(result.content)
    assert result.truncated is False


def test_local_workspace_rejects_paths_outside_root(tmp_path):
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(ValueError, match="relative"):
        asyncio.run(workspace.read_bytes(str(tmp_path / "file.txt")))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.read_bytes("../outside.txt"))

    with pytest.raises(ValueError, match="pattern"):
        asyncio.run(workspace.list("../*"))


def test_local_workspace_rejects_symlink_escape(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}_outside.txt"
    outside.write_bytes(b"secret")
    (tmp_path / "link.txt").symlink_to(outside)
    workspace = LocalWorkspace(tmp_path)

    try:
        with pytest.raises(ValueError, match="escapes"):
            asyncio.run(workspace.read_bytes("link.txt"))
    finally:
        outside.unlink(missing_ok=True)


def test_local_workspace_rejects_delete_symlink_leaf_inside_root(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"keep")
    (tmp_path / "link.txt").symlink_to(target)
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.delete("link.txt"))

    assert target.read_bytes() == b"keep"
    assert (tmp_path / "link.txt").is_symlink()


def test_local_workspace_rejects_write_symlink_leaf_inside_root(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"keep")
    (tmp_path / "link.txt").symlink_to(target)
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.write_bytes("link.txt", b"overwrite"))

    assert target.read_bytes() == b"keep"
    assert (tmp_path / "link.txt").is_symlink()


def test_local_workspace_rejects_delete_through_symlink_parent_inside_root(tmp_path):
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    target = target_dir / "a.txt"
    target.write_bytes(b"keep")
    (tmp_path / "link").symlink_to(target_dir)
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.delete("link/a.txt"))

    assert target.read_bytes() == b"keep"
    assert (tmp_path / "link").is_symlink()


def test_local_workspace_rejects_write_through_symlink_parent_inside_root(tmp_path):
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    target = target_dir / "a.txt"
    target.write_bytes(b"keep")
    (tmp_path / "link").symlink_to(target_dir)
    workspace = LocalWorkspace(tmp_path)

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.write_bytes("link/a.txt", b"overwrite"))

    assert target.read_bytes() == b"keep"
    assert (tmp_path / "link").is_symlink()


def test_local_workspace_list_skips_symlink_paths_inside_root(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"keep")
    (tmp_path / "link.txt").symlink_to(target)
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    nested = target_dir / "a.txt"
    nested.write_bytes(b"nested")
    (tmp_path / "link_dir").symlink_to(target_dir)
    workspace = LocalWorkspace(tmp_path)

    result = asyncio.run(workspace.list("**/*.txt"))

    assert result.paths == ("target.txt", "target/a.txt")
    assert result.total_count == 2
    assert result.truncated is False


def test_local_workspace_rejects_invalid_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalWorkspace(tmp_path / "missing")

    file_path = tmp_path / "file.txt"
    file_path.write_text("not a directory")
    with pytest.raises(NotADirectoryError):
        LocalWorkspace(file_path)

    workspace = LocalWorkspace(tmp_path)
    with pytest.raises(TypeError, match="bytes"):
        asyncio.run(workspace.write_bytes("file.txt", "text"))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="max_bytes"):
        asyncio.run(workspace.read_bytes("file.txt", max_bytes="1"))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="limit"):
        asyncio.run(workspace.list("*.txt", limit=0))


def test_local_runner_executes_process_and_shell_commands(tmp_path):
    runner = LocalRunner(tmp_path)

    process_result = asyncio.run(
        runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                "import os,sys; print(os.getcwd()); print(sys.stdin.read())",
            ),
            stdin="hello",
        )
    )
    shell_result = asyncio.run(runner.exec(ExecCommand.bash("printf shell-ok")))

    assert process_result.exit_code == 0
    assert process_result.timed_out is False
    assert str(tmp_path) in process_result.stdout
    assert "hello" in process_result.stdout
    assert shell_result.stdout == "shell-ok"


def test_local_runner_restricts_cwd_to_root(tmp_path):
    runner = LocalRunner(tmp_path)

    root_result = asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd=str(tmp_path)))
    assert root_result.stdout.strip() == str(tmp_path)

    work = tmp_path / "work"
    work.mkdir()
    child_result = asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd=str(work)))
    assert child_result.stdout.strip() == str(work)

    with pytest.raises(ValueError, match="outside the runner root"):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd=str(tmp_path.parent)))

    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    link = tmp_path / "outside-link"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside the runner root"):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd=str(link)))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd="../"))

    with pytest.raises(FileNotFoundError):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd="missing"))

    file_path = tmp_path / "file.txt"
    file_path.write_text("not a directory")
    with pytest.raises(NotADirectoryError):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), cwd="file.txt"))


def test_local_runner_supports_cwd_env_and_stdin(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    runner = LocalRunner(tmp_path)

    result = asyncio.run(
        runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                (
                    "import os,sys; "
                    "print(os.path.basename(os.getcwd())); "
                    "print(os.environ['LOCAL_RUNNER_TEST']); "
                    "print(sys.stdin.read())"
                ),
            ),
            cwd="work",
            env={"LOCAL_RUNNER_TEST": "ok"},
            stdin="input",
        )
    )

    assert result.exit_code == 0
    assert result.stdout.splitlines() == ["work", "ok", "input"]


@pytest.mark.process
def test_local_runner_captures_failure_and_timeout(tmp_path):
    runner = LocalRunner(tmp_path)

    missing = asyncio.run(runner.exec(ExecCommand.process("cayu-command-that-does-not-exist")))
    failed = asyncio.run(
        runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                "import sys; print('bad', file=sys.stderr); sys.exit(7)",
            )
        )
    )

    async def capture_timeouts():
        return await asyncio.gather(
            runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    "import time; time.sleep(30)",
                ),
                timeout_s=1,
            ),
            runner.exec(
                ExecCommand.bash("sleep 30"),
                timeout_s=1,
            ),
        )

    timed_out, shell_timed_out = asyncio.run(capture_timeouts())

    assert missing.exit_code == 127
    assert missing.stderr == "Command not found: cayu-command-that-does-not-exist"
    assert failed.exit_code == 7
    assert failed.stderr.strip() == "bad"
    assert timed_out.timed_out is True
    assert timed_out.exit_code != 0
    assert shell_timed_out.timed_out is True
    assert shell_timed_out.exit_code != 0


def test_local_runner_enforces_output_limit_while_process_runs(tmp_path):
    runner = LocalRunner(tmp_path)

    result = asyncio.run(
        runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                "import sys; sys.stdout.write('abcdef'); sys.stderr.write('uvwxyz')",
            ),
            output_limit_bytes=3,
        )
    )

    assert result.stdout == "abc"
    assert result.stderr == "uvw"
    assert result.stdout_truncated is True
    assert result.stderr_truncated is True


_BLOCKING_PROCESS_PROGRAM = (
    "import pathlib,threading; "
    "pathlib.Path('started.txt').write_text('started'); "
    "threading.Event().wait()"
)


async def _wait_for_process_marker(marker) -> None:
    for _ in range(200):
        if marker.exists():
            return
        await asyncio.sleep(0.01)
    pytest.fail("LocalRunner child did not publish its start marker.")


def _capture_spawned_processes(monkeypatch):
    original_spawn = runner_subprocess_module.asyncio.create_subprocess_exec
    spawned = []

    async def capturing_spawn(*args, **kwargs):
        process = await original_spawn(*args, **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(
        runner_subprocess_module.asyncio,
        "create_subprocess_exec",
        capturing_spawn,
    )
    return spawned


@pytest.mark.process
def test_local_runner_kills_process_on_cancellation(tmp_path, monkeypatch):
    marker = tmp_path / "started.txt"
    runner = LocalRunner(tmp_path)
    spawned = _capture_spawned_processes(monkeypatch)

    async def run_and_cancel() -> None:
        task = asyncio.create_task(
            runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    _BLOCKING_PROCESS_PROGRAM,
                )
            )
        )
        await _wait_for_process_marker(marker)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(spawned) == 1
        assert spawned[0].returncode is not None

    asyncio.run(run_and_cancel())


@pytest.mark.process
def test_local_runner_cleans_up_when_cancelled_during_timeout(tmp_path, monkeypatch):
    marker = tmp_path / "started.txt"
    runner = LocalRunner(tmp_path)
    spawned = _capture_spawned_processes(monkeypatch)
    original_waiter = runner_subprocess_module._await_process_exit

    async def run_and_cancel() -> None:
        cleanup_started = asyncio.Event()
        finish_cleanup = asyncio.Event()

        async def delayed_waiter(wait_task):
            cleanup_started.set()
            await finish_cleanup.wait()
            await original_waiter(wait_task)

        monkeypatch.setattr(runner_subprocess_module, "_await_process_exit", delayed_waiter)
        task = asyncio.create_task(
            runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    _BLOCKING_PROCESS_PROGRAM,
                ),
                timeout_s=1,
            )
        )
        await asyncio.wait_for(cleanup_started.wait(), timeout=10)
        await _wait_for_process_marker(marker)
        task.cancel()
        await asyncio.sleep(0)
        finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(spawned) == 1
        assert spawned[0].returncode is not None

    asyncio.run(run_and_cancel())


def test_local_runner_is_fail_closed_on_host_env_inheritance(tmp_path, monkeypatch):
    monkeypatch.setenv("CAYU_LOCAL_RUNNER_SECRET", "secret")

    probe = ExecCommand.process(
        sys.executable,
        "-c",
        (
            "import os; "
            "print(os.environ.get('CAYU_LOCAL_RUNNER_SECRET', '')); "
            "print(bool(os.environ.get('PATH')))"
        ),
    )
    default = asyncio.run(LocalRunner(tmp_path).exec(probe))
    inherited = asyncio.run(LocalRunner(tmp_path, inherit_env=True).exec(probe))
    isolated = asyncio.run(LocalRunner(tmp_path, inherit_env=False).exec(probe))

    # Default is fail-closed: host secrets are absent, but the minimal safe
    # base env (PATH etc.) is forwarded so commands still resolve binaries.
    assert default.stdout.splitlines() == ["", "True"]
    assert inherited.stdout.splitlines() == ["secret", "True"]
    assert isolated.stdout.splitlines() == ["", "True"]


def test_local_runner_injects_and_redacts_declared_secret_env(tmp_path):
    runner = LocalRunner(
        tmp_path,
        secret_env=[SecretEnv(name="API_TOKEN", ref=SecretRef(name="api_token"))],
        secret_resolver=StaticVault({"api_token": "sk-local-secret-1"}),
    )

    result = asyncio.run(
        runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                (
                    "import os,sys; "
                    "print('token:', os.environ['API_TOKEN']); "
                    "print(os.environ['API_TOKEN'], file=sys.stderr)"
                ),
            )
        )
    )

    assert result.exit_code == 0
    # The secret reached the child process env but is scrubbed from output.
    assert result.stdout.strip() == f"token: {REDACTED_SECRET}"
    assert result.stderr.strip() == REDACTED_SECRET


def test_local_runner_redacts_secret_before_output_truncation(tmp_path):
    secret = "runner-output-split-boundary-canary"
    output_limit_bytes = 48
    visible_secret_prefix = secret[:20]
    prefix = "x" * (output_limit_bytes - len(visible_secret_prefix))
    runner = LocalRunner(
        tmp_path,
        secret_env={"API_TOKEN": SecretRef(name="api_token")},
        secret_resolver=StaticVault({"api_token": secret}),
    )

    result = asyncio.run(
        runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                (
                    "import os,sys; "
                    f"sys.stdout.write({prefix!r} + os.environ['API_TOKEN'] + '-suffix')"
                ),
            ),
            output_limit_bytes=output_limit_bytes,
        )
    )

    assert secret not in result.stdout
    assert visible_secret_prefix not in result.stdout
    assert REDACTED_SECRET in result.stdout
    assert len(result.stdout.encode()) <= output_limit_bytes
    assert result.stdout_truncated is True


def test_local_runner_rejects_env_key_colliding_with_secret_env(tmp_path):
    runner = LocalRunner(
        tmp_path,
        secret_env={"API_TOKEN": SecretRef(name="api_token")},
        secret_resolver=StaticVault({"api_token": "sk-local-secret-1"}),
    )

    with pytest.raises(ValueError, match="collides with declared secret_env"):
        asyncio.run(
            runner.exec(ExecCommand.process("env"), env={"API_TOKEN": "override"}),
        )

    with pytest.raises(ValueError, match="secret_resolver"):
        LocalRunner(tmp_path, secret_env={"API_TOKEN": SecretRef(name="api_token")})


def test_local_runner_rejects_invalid_inputs(tmp_path):
    runner = LocalRunner(tmp_path)

    with pytest.raises(FileNotFoundError):
        LocalRunner(tmp_path / "missing")

    with pytest.raises(TypeError, match="inherit_env"):
        LocalRunner(tmp_path, inherit_env="true")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="ExecCommand"):
        asyncio.run(runner.exec("echo bad"))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="dictionary"):
        asyncio.run(runner.exec(ExecCommand.process("env"), env=[]))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="env key"):
        asyncio.run(runner.exec(ExecCommand.process("env"), env={" ": "bad"}))

    with pytest.raises(ValueError, match="values"):
        asyncio.run(runner.exec(ExecCommand.process("env"), env={"X": 1}))  # type: ignore[dict-item]

    with pytest.raises(ValueError, match="greater than zero"):
        asyncio.run(runner.exec(ExecCommand.process("pwd"), timeout_s=0))

    with pytest.raises(TypeError, match="stdin"):
        asyncio.run(runner.exec(ExecCommand.process("cat"), stdin=b"bad"))  # type: ignore[arg-type]
