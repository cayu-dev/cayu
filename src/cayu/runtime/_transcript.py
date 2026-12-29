from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast
from uuid import uuid4

from cayu._validation import copy_json_value
from cayu.budgets.usage import strip_provider_billing_identity
from cayu.execution_units import (
    ToolRoundIdentity,
    copy_tool_round_identity,
    strip_runtime_owned_execution_identity,
)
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
    copy_message_part,
    detach_message,
)
from cayu.runtime import _message_redaction as message_redaction
from cayu.runtime import _model_target as model_target
from cayu.runtime._runtime_records import ToolCallOutcome, ToolCallRequest
from cayu.sessions.store import SessionStore
from cayu.sessions.transcript_queries import TranscriptSnapshot
from cayu.vaults import SecretRedactor


@dataclass
class AssistantTextPart:
    text: str


@dataclass
class AssistantThinkingPart:
    text: str
    provider_state: dict[str, Any] | None = None
    include: bool = True


AssistantContentPart = (
    AssistantTextPart | AssistantThinkingPart | ToolCallPart | HostedToolCallPart | CitationPart
)


def initial_messages(
    *,
    system_prompt: str | None,
    request_messages: list[Message],
) -> list[Message]:
    messages: list[Message] = []
    if system_prompt and system_prompt.strip():
        messages.append(Message.text("system", system_prompt))
    messages.extend(message.model_copy(deep=True) for message in request_messages)
    return messages


async def tool_round_has_result_messages(
    session_store: SessionStore,
    session_id: str,
    tool_calls: list[ToolCallRequest],
    *,
    tool_round_identity: ToolRoundIdentity,
) -> bool:
    """Return whether one stored tool message closes every call in the round."""
    identity = copy_tool_round_identity(tool_round_identity)
    expected_by_id: dict[str, ToolCallRequest] = {}
    for tool_call in tool_calls:
        existing = expected_by_id.setdefault(tool_call.id, tool_call)
        if (
            existing.transcript_tool_name != tool_call.transcript_tool_name
            or existing.transcript_arguments != tool_call.transcript_arguments
        ):
            raise ValueError(
                "Pending tool round reuses a tool-call identifier for different descriptors."
            )
    if not expected_by_id:
        return True
    expected_ids = set(expected_by_id)
    transcript = await session_store.load_transcript(session_id)
    call_message_seen = False
    result_message_seen = False
    for message in transcript:
        tool_parts: list[ToolCallPart | ToolResultPart] = []
        for part in message.content:
            if not isinstance(part, (ToolCallPart, ToolResultPart)):
                continue
            if type(part) not in {ToolCallPart, ToolResultPart}:
                continue
            tool_parts.append(part)
        matching_parts: list[ToolCallPart | ToolResultPart] = []
        for part in tool_parts:
            if _part_matches_tool_round_identity(part, identity):
                matching_parts.append(part)
        if not matching_parts:
            if call_message_seen and any(part.tool_call_id in expected_ids for part in tool_parts):
                raise ValueError(
                    "Stored transcript contains newer conflicting tool-round evidence."
                )
            continue
        if len(matching_parts) != len(tool_parts):
            raise ValueError(
                "Stored transcript message combines conflicting tool-round identities."
            )
        call_parts = [part for part in matching_parts if type(part) is ToolCallPart]
        result_parts = [part for part in matching_parts if type(part) is ToolResultPart]
        if call_parts and result_parts:
            raise ValueError(
                "Stored transcript message combines tool calls and results for one round."
            )
        if call_parts:
            if call_message_seen:
                raise ValueError("Stored transcript contains duplicate tool-round call messages.")
            if result_message_seen:
                raise ValueError(
                    "Stored transcript contains a tool-round call after its result message."
                )
            _validate_tool_round_call_parts(call_parts, expected_by_id)
            call_message_seen = True
            continue
        if result_parts:
            if not call_message_seen:
                raise ValueError(
                    "Stored transcript contains tool results before the pending round call boundary."
                )
            if result_message_seen:
                raise ValueError("Stored transcript contains duplicate tool-round result messages.")
            _validate_tool_round_result_parts(result_parts, expected_by_id)
            result_message_seen = True
    return call_message_seen and result_message_seen


def _validate_tool_round_call_parts(
    parts: list[ToolCallPart],
    expected_by_id: dict[str, ToolCallRequest],
) -> None:
    part_ids = [part.tool_call_id for part in parts]
    if len(part_ids) != len(set(part_ids)):
        raise ValueError("Stored transcript contains duplicate calls in one tool-round message.")
    if set(part_ids) != set(expected_by_id):
        raise ValueError(
            "Stored transcript tool-round call message does not match the pending call set."
        )
    for part in parts:
        expected_call = expected_by_id[part.tool_call_id]
        if (
            part.tool_name != expected_call.transcript_tool_name
            or part.arguments != expected_call.transcript_arguments
        ):
            raise ValueError(
                "Stored transcript tool-round call descriptor does not match the pending checkpoint."
            )


def _validate_tool_round_result_parts(
    parts: list[ToolResultPart],
    expected_by_id: dict[str, ToolCallRequest],
) -> None:
    part_ids = [part.tool_call_id for part in parts]
    if len(part_ids) != len(set(part_ids)):
        raise ValueError("Stored transcript contains duplicate results in one tool-round message.")
    if set(part_ids) != set(expected_by_id):
        raise ValueError(
            "Stored transcript tool-round result message does not match the pending call set."
        )
    for part in parts:
        if part.tool_name != expected_by_id[part.tool_call_id].transcript_tool_name:
            raise ValueError(
                "Stored transcript tool-round result descriptor does not match the pending checkpoint."
            )


def _part_matches_tool_round_identity(
    part: ToolCallPart | ToolResultPart,
    identity: ToolRoundIdentity,
) -> bool:
    return (
        part.tool_round_id == identity.tool_round_id
        and part.model_step_id == identity.model_step_id
        and part.model_attempt_id == identity.model_attempt_id
    )


def assistant_message(
    *,
    content_parts: list[AssistantContentPart],
    provider_state_parts: list[ProviderStatePart],
) -> Message | None:
    content: list[
        TextPart
        | ToolCallPart
        | ToolResultPart
        | ProviderStatePart
        | ThinkingPart
        | FilePart
        | HostedToolCallPart
        | CitationPart
        | StructuredOutputPart
        | PeerContentPart
    ] = []
    for part in content_parts:
        if type(part) is AssistantTextPart:
            if part.text.strip():
                content.append(TextPart(text=part.text))
            continue
        if type(part) is AssistantThinkingPart:
            thinking = _materialize_thinking(part)
            if thinking is not None:
                content.append(thinking)
            continue
        if type(part) is ToolCallPart:
            content.append(copy_message_part(part))
            continue
        if type(part) is HostedToolCallPart:
            content.append(copy_message_part(part))
            continue
        if type(part) is CitationPart:
            content.append(copy_message_part(part))
            continue
        raise TypeError(
            "Assistant content must contain text buffers, thinking, tool calls, hosted calls, "
            "or citations."
        )
    content.extend(provider_state_parts)
    if not content:
        return None
    return Message(role=MessageRole.ASSISTANT, content=tuple(content))


def _materialize_thinking(part: AssistantThinkingPart) -> ThinkingPart | None:
    # include_in_transcript=False drops reasoning that round-trips out of band (no
    # provider_state — e.g. an OpenAI display-only summary). A signed/redacted Anthropic
    # block is kept INTACT: its signature is computed over the original text, so blanking
    # the text would make it a modified block and break tool-use continuation. So opting
    # out only redacts providers whose reasoning round-trips separately, not Anthropic.
    if part.provider_state is None and (not part.include or not part.text):
        return None
    return ThinkingPart(text=part.text, provider_state=part.provider_state)


def append_assistant_text_delta(
    content_parts: list[AssistantContentPart],
    delta: str,
) -> None:
    if not delta:
        return
    if content_parts and type(content_parts[-1]) is AssistantTextPart:
        previous = content_parts[-1]
        previous.text = f"{previous.text}{delta}"
        return
    content_parts.append(AssistantTextPart(text=delta))


def append_assistant_thinking_delta(
    content_parts: list[AssistantContentPart],
    delta: str,
    *,
    provider_state: dict[str, Any] | None = None,
    include: bool = True,
) -> None:
    # A delta carrying provider_state is a complete, self-contained block (Anthropic
    # emits one event per thinking/redacted block) -> always its own part so each
    # signature round-trips independently. Stateless deltas (OpenAI streamed summary
    # text) accumulate onto a trailing stateless thinking buffer.
    if provider_state is not None:
        content_parts.append(
            AssistantThinkingPart(text=delta, provider_state=provider_state, include=include)
        )
        return
    if not delta:
        return
    if (
        content_parts
        and type(content_parts[-1]) is AssistantThinkingPart
        and content_parts[-1].provider_state is None
    ):
        content_parts[-1].text = f"{content_parts[-1].text}{delta}"
        return
    content_parts.append(AssistantThinkingPart(text=delta, include=include))


def tool_call_part(tool_call: ToolCallRequest) -> ToolCallPart:
    return ToolCallPart(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        arguments=deepcopy(tool_call.arguments),
        arguments_state=tool_call.arguments_state,
    )


def provider_state_parts(payload: dict[str, Any]) -> list[ProviderStatePart]:
    raw_parts = payload.get("provider_state", [])
    if raw_parts is None:
        return []
    if type(raw_parts) is not list:
        raise ValueError("Model completed payload provider_state must be a list.")
    parts: list[ProviderStatePart] = []
    for index, raw_part in enumerate(raw_parts):
        if type(raw_part) is not dict:
            raise ValueError(f"Model completed payload provider_state[{index}] must be an object.")
        raw_part = cast("dict[str, Any]", raw_part)
        provider = raw_part.get("provider")
        state = raw_part.get("state")
        if type(provider) is not str:
            raise ValueError(
                f"Model completed payload provider_state[{index}].provider must be a string."
            )
        if type(state) is not dict:
            raise ValueError(
                f"Model completed payload provider_state[{index}].state must be an object."
            )
        parts.append(ProviderStatePart(provider=provider, state=state))
    return parts


def model_completed_event_payload(payload: dict[str, Any]) -> dict[str, Any]:
    copied = copy_json_value(payload, "payload")
    if type(copied) is not dict:
        raise ValueError("Model completed payload must be an object.")
    strip_runtime_owned_execution_identity(copied)
    copied.pop("provider_state", None)
    copied.pop("stream_cleanup_failed", None)
    strip_provider_billing_identity(copied)
    return copied


def parse_tool_call(payload: dict[str, Any]) -> ToolCallRequest:
    arguments_state = payload.get("arguments_state", "finalized")
    if arguments_state not in {"finalized", "unavailable"}:
        raise ValueError("Tool call payload arguments_state must be 'finalized' or 'unavailable'.")
    arguments = copy_json_value(_require_payload_dict(payload, "arguments"), "arguments")
    if arguments_state == "unavailable" and arguments:
        raise ValueError("Unavailable tool call payload arguments must be empty.")
    return ToolCallRequest(
        id=_optional_payload_string(payload, "id") or str(uuid4()),
        name=_require_payload_string(payload, "name"),
        arguments=arguments,
        arguments_state=arguments_state,
    )


def assistant_message_with_tool_round(
    message: Message,
    identity: ToolRoundIdentity,
) -> Message:
    """Attach runtime-owned lineage to every tool call in an assistant message."""

    identity = copy_tool_round_identity(identity)
    return Message(
        role=message.role,
        content=tuple(
            ToolCallPart(
                tool_call_id=part.tool_call_id,
                tool_name=part.tool_name,
                arguments=deepcopy(part.arguments),
                arguments_state=part.arguments_state,
                tool_round_id=identity.tool_round_id,
                model_step_id=identity.model_step_id,
                model_attempt_id=identity.model_attempt_id,
            )
            if type(part) is ToolCallPart
            else copy_message_part(part)
            for part in message.content
        ),
    )


def assistant_message_without_tool_round(
    message: Message,
    identity: ToolRoundIdentity,
) -> Message:
    """Remove one exact runtime-owned lineage before redacting provider content."""

    if type(message) is not Message:
        raise TypeError("Assistant tool-round projection requires a Message.")
    identity = copy_tool_round_identity(identity)
    tool_call_seen = False
    content: list[
        TextPart
        | ToolCallPart
        | ToolResultPart
        | ProviderStatePart
        | ThinkingPart
        | FilePart
        | HostedToolCallPart
        | CitationPart
        | StructuredOutputPart
        | PeerContentPart
    ] = []
    for part in message.content:
        if type(part) is not ToolCallPart:
            content.append(copy_message_part(part))
            continue
        if not _part_matches_tool_round_identity(part, identity):
            raise ValueError("Assistant message carries conflicting runtime tool-round authority.")
        tool_call_seen = True
        content.append(
            ToolCallPart(
                tool_call_id=part.tool_call_id,
                tool_name=part.tool_name,
                arguments=deepcopy(part.arguments),
                arguments_state=part.arguments_state,
            )
        )
    if not tool_call_seen:
        raise ValueError("Assistant tool-round projection requires at least one tool call.")
    return Message(role=message.role, content=tuple(content))


def redact_untrusted_assistant_message_for_boundary(
    message: Message,
    *,
    tool_round_identity: ToolRoundIdentity | None,
    redactor: SecretRedactor,
    field_name: str,
) -> Message:
    """Redact provider content without treating runtime lineage as workload data."""

    identity = (
        None if tool_round_identity is None else copy_tool_round_identity(tool_round_identity)
    )
    untrusted_message = (
        message if identity is None else assistant_message_without_tool_round(message, identity)
    )
    redacted = message_redaction.redact_untrusted_message_for_boundary(
        untrusted_message,
        redactor=redactor,
        field_name=field_name,
    )
    return redacted if identity is None else assistant_message_with_tool_round(redacted, identity)


def assistant_message_with_projected_tool_arguments(
    message: Message,
    outcomes: list[ToolCallOutcome] | tuple[ToolCallOutcome, ...],
) -> Message:
    """Overlay terminal tool arguments onto a durable safe assistant projection."""

    calls = [outcome.call for outcome in outcomes]
    if len({call.id for call in calls}) != len(calls):
        raise ValueError("Projected tool outcomes cannot repeat tool-call identifiers.")
    return assistant_message_with_tool_call_arguments(message, calls)


def assistant_message_with_tool_call_arguments(
    message: Message,
    calls: list[ToolCallRequest] | tuple[ToolCallRequest, ...],
) -> Message:
    """Overlay one exact private tool-call projection onto an assistant message."""

    projected_by_id = {call.id: call for call in calls}
    if len(projected_by_id) != len(calls):
        raise ValueError("Projected tool calls cannot repeat tool-call identifiers.")
    seen: set[str] = set()
    projected_openai_state_ids: set[str] = set()
    projected_content = []
    for part in message.content:
        if (
            type(part) is ProviderStatePart
            and part.provider == "openai"
            and part.state.get("type") == "function_call"
        ):
            state = copy_json_value(part.state, "provider_state")
            if type(state) is not dict:
                raise AssertionError("Provider-state copy returned a non-object.")
            call_id = state.get("call_id")
            tool_name = state.get("name")
            if type(call_id) is not str or type(tool_name) is not str:
                raise ValueError("OpenAI function-call provider state is missing its identity.")
            projected_call = projected_by_id.get(call_id)
            if projected_call is None or projected_call.transcript_tool_name != tool_name:
                raise ValueError(
                    "OpenAI function-call provider state conflicts with terminal tool evidence."
                )
            if call_id in projected_openai_state_ids:
                raise ValueError(
                    "OpenAI function-call provider state repeats a tool-call identifier."
                )
            projected_openai_state_ids.add(call_id)
            state["arguments"] = json.dumps(
                ToolCallPart(
                    tool_call_id=call_id,
                    tool_name=tool_name,
                    arguments=projected_call.transcript_arguments,
                    arguments_state=projected_call.arguments_state,
                ).continuation_arguments(),
                sort_keys=True,
                separators=(",", ":"),
            )
            projected_content.append(ProviderStatePart(provider="openai", state=state))
            continue
        if type(part) is not ToolCallPart:
            projected_content.append(copy_message_part(part))
            continue
        projected_call = projected_by_id.get(part.tool_call_id)
        if projected_call is None or projected_call.transcript_tool_name != part.tool_name:
            raise ValueError("Quarantined assistant message conflicts with terminal tool evidence.")
        if part.tool_call_id in seen:
            raise ValueError("Quarantined assistant message repeats a tool-call identifier.")
        seen.add(part.tool_call_id)
        projected_content.append(
            ToolCallPart(
                tool_call_id=part.tool_call_id,
                tool_name=part.tool_name,
                arguments=deepcopy(projected_call.transcript_arguments),
                arguments_state=projected_call.arguments_state,
                tool_round_id=part.tool_round_id,
                model_step_id=part.model_step_id,
                model_attempt_id=part.model_attempt_id,
            )
        )
    if seen != set(projected_by_id):
        raise ValueError(
            "Terminal tool evidence contains a call absent from the assistant message."
        )
    return Message(role=message.role, content=tuple(projected_content))


def project_assistant_message_for_tool_round_publication(
    message: Message,
    *,
    redactor: SecretRedactor,
) -> Message | None:
    """Apply one secret scope without modifying opaque provider protocol state.

    Tool arguments are deliberately replaced with unavailable placeholders; the
    terminal execution ledger supplies their authoritative public projection at
    final publication.  Thinking/provider state is integrity-bound and is
    therefore preserved byte-for-byte only when the redactor is a no-op.  A
    ``None`` result means the round must not be sent to another provider.
    """

    if type(message) is not Message:
        raise TypeError("message must be a Message.")
    if not isinstance(redactor, SecretRedactor):
        raise TypeError("redactor must be a SecretRedactor.")

    projected_content = []
    for part in message.content:
        if type(part) is TextPart:
            projected_content.append(TextPart(text=redactor.redact_text(part.text)))
            continue
        if type(part) is ToolCallPart:
            projected_content.append(
                ToolCallPart(
                    tool_call_id=part.tool_call_id,
                    tool_name=part.tool_name,
                    arguments={},
                    arguments_state="unavailable",
                    tool_round_id=part.tool_round_id,
                    model_step_id=part.model_step_id,
                    model_attempt_id=part.model_attempt_id,
                )
            )
            continue
        if type(part) is ThinkingPart:
            if part.provider_state:
                if _redactor_changes_integrity_bound_part(part, redactor=redactor):
                    return None
                projected_content.append(copy_message_part(part))
            else:
                projected_content.append(
                    ThinkingPart(text=redactor.redact_text(part.text), provider_state=None)
                )
            continue
        if type(part) is ProviderStatePart:
            state = copy_json_value(part.state, "provider_state")
            if type(state) is not dict:
                raise AssertionError("Provider-state copy returned a non-object.")
            if (
                part.provider == "openai"
                and state.get("type") == "function_call"
                and "arguments" in state
            ):
                state["arguments"] = "{}"
            projected_part = ProviderStatePart(provider=part.provider, state=state)
            if _redactor_changes_integrity_bound_part(projected_part, redactor=redactor):
                return None
            projected_content.append(projected_part)
            continue
        projected = redactor.redact_json_values(part.model_dump(mode="json"))
        projected_content.append(type(part).model_validate(projected))
    return Message(role=message.role, content=tuple(projected_content))


def _redactor_changes_integrity_bound_part(
    part: ProviderStatePart | ThinkingPart,
    *,
    redactor: SecretRedactor,
) -> bool:
    """Check typed structure plus opaque keys and values without rewriting the part."""

    candidate = Message(role=MessageRole.ASSISTANT, content=(copy_message_part(part),))
    try:
        projected = message_redaction.redact_runtime_message_for_boundary(
            candidate,
            redactor=redactor,
            field_name="assistant_publication",
        )
    except ValueError:
        return True
    return projected != candidate


def tool_result_messages(
    outcomes: list[ToolCallOutcome],
    *,
    tool_round_identity: ToolRoundIdentity | None = None,
) -> list[Message]:
    identity = (
        None if tool_round_identity is None else copy_tool_round_identity(tool_round_identity)
    )
    return [
        Message.tool_result(
            results=[
                ToolResultPart(
                    tool_call_id=outcome.call.id,
                    tool_name=outcome.call.transcript_tool_name,
                    content=outcome.result.content,
                    structured=copy_json_value(outcome.result.structured, "structured"),
                    artifacts=copy_json_value(outcome.result.artifacts, "artifacts"),
                    is_error=outcome.result.is_error,
                    tool_round_id=None if identity is None else identity.tool_round_id,
                    model_step_id=None if identity is None else identity.model_step_id,
                    model_attempt_id=None if identity is None else identity.model_attempt_id,
                )
                for outcome in outcomes
            ],
        )
    ]


def _require_payload_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Model tool call payload requires non-empty string `{key}`.")
    return value


def _require_payload_dict(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if type(value) is not dict:
        raise ValueError(f"Model tool call payload requires object `{key}`.")
    return value


def _optional_payload_string(payload: dict[str, Any], key: str) -> str | None:
    if key not in payload or payload[key] is None:
        return None
    return _require_payload_string(payload, key)


def _transcript_snapshot_messages(snapshot: TranscriptSnapshot) -> list[Message]:
    return [detach_message(record.message) for record in snapshot.records]


def _project_model_target_snapshot(
    snapshot: TranscriptSnapshot,
    projection_cursor: int,
) -> model_target.PortableTranscriptProjection:
    """Project retained rows preceding one permanent absolute cursor."""

    if projection_cursor > snapshot.cursor:
        raise ValueError("Model-target projection cursor exceeds the session transcript.")
    prefix_count = sum(record.index < projection_cursor for record in snapshot.records)
    return model_target.project_portable_transcript_prefix(
        _transcript_snapshot_messages(snapshot),
        prefix_count,
    )
