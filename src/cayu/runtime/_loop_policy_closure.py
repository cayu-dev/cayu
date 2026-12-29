"""The results of a tool round that a loop policy closed before any of its calls ran."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from cayu.events import (
    Event,
    EventType,
    event_with_runtime_envelope_authority,
    event_with_runtime_payload_authority,
)
from cayu.execution_units import ToolRoundIdentity
from cayu.mcp.tools import McpToolAdapter
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _tool_execution as tool_execution
from cayu.runtime._invocation_secrets import registered_environment_secret_resolution_scope
from cayu.runtime._tool_invocation.context import (
    _event_with_targeted_tool_invocation_authority,
    _targeted_tool_invocation_payload,
)
from cayu.runtime.loop_policies import LOOP_POLICY_ANSWERED
from cayu.sessions.records import Session
from cayu.tools import ToolResult, _argument_publication
from cayu.tools.exposure import (
    NOT_EXPOSED_IN_REQUEST_REASON,
    ResolvedToolExposureAuthority,
    unexposed_tool_result,
)
from cayu.vaults import SecretRedactor

LOOP_POLICY_BLOCKED_BY = "loop_policy"
LOOP_POLICY_STOPPED = "loop_policy_stopped"
TOOL_POLICY_FAILURE_BLOCKED_BY = "tool_policy_failed"
TOOL_POLICY_FAILED = "tool_policy_failed"


@dataclass(frozen=True)
class PolicyClosure:
    """A policy's redacted decision about a round. Without ``answers`` the run ends."""

    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)
    #: The policy's text for each call it is about.
    answers: Mapping[str, str] = field(default_factory=dict)
    blocked_by: str = LOOP_POLICY_BLOCKED_BY
    cause: str | None = None
    content: str | None = None
    include_policy_reason: bool = True

    @classmethod
    def tool_policy_failed(cls) -> PolicyClosure:
        """Close a round whose tool policy failed before any call started."""

        return cls(
            reason=TOOL_POLICY_FAILED,
            blocked_by=TOOL_POLICY_FAILURE_BLOCKED_BY,
            cause=TOOL_POLICY_FAILED,
            content="This call was not run: tool policy failed while evaluating this round.",
            include_policy_reason=False,
        )

    def outcome(
        self, call: runtime_records.ToolCallRequest, identity: ToolRoundIdentity
    ) -> runtime_records.ToolCallOutcome:
        if self.cause is not None and self.content is not None:
            cause, content = self.cause, self.content
        elif not self.answers:
            cause = LOOP_POLICY_STOPPED
            content = f"This call was not run: a loop policy ended the run ({self.reason})."
        elif call.id in self.answers:
            cause, content = LOOP_POLICY_ANSWERED, self.answers[call.id]
        else:
            cause = "loop_policy_skipped"
            content = (
                "This call was not run, and it did not fail: a loop policy answered another call "
                "of the same response. Ask for this call again if you still need it."
            )
        structured: dict[str, Any] = {
            "skipped": True,
            "reason": cause,
            "tool_call_id": call.id,
            "tool_name": call.name,
            **identity.payload(),
        }
        if self.include_policy_reason:
            structured["policy_reason"] = self.reason
        return runtime_records.ToolCallOutcome(
            call=call, result=ToolResult(content=content, structured=structured, is_error=True)
        )


def _tool_dispatch_authority_current(
    registered_agent: runtime_records.RegisteredAgentState,
    tool_name: str,
) -> bool:
    registered_tool = registered_agent.executable_tool(tool_name)
    if registered_tool is None or not isinstance(registered_tool.tool, McpToolAdapter):
        return True
    return registered_tool.tool._dispatch_authority_is_current()


def call_is_unexposed_in_round(
    call: runtime_records.ToolCallRequest,
    *,
    registered_agent: runtime_records.RegisteredAgentState,
    tool_exposure: ResolvedToolExposureAuthority | None,
) -> bool:
    """Whether ``call`` is a registered tool excluded from this round's frozen exposure."""

    if tool_exposure is None or call.targeted_tool_invocation is not None:
        return False
    if call.name not in registered_agent.executable_tool_names:
        return False
    if not _tool_dispatch_authority_current(registered_agent, call.name):
        return False
    exposed_names = frozenset((*tool_exposure.tool_names, *registered_agent.runtime_tools))
    return call.name not in exposed_names


def unexposed_policy_outcome(
    call: runtime_records.ToolCallRequest,
) -> runtime_records.ToolCallOutcome:
    """Outcome for a sibling call excluded from its round's frozen tool exposure."""

    return runtime_records.ToolCallOutcome(
        call=runtime_records.copy_tool_call_request(
            call,
            arguments={},
            arguments_state="unavailable",
        ),
        result=unexposed_tool_result(),
    )


def unexposed_policy_blocked_event(
    outcome: runtime_records.ToolCallOutcome,
    *,
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    identity: ToolRoundIdentity,
    tool_exposure: ResolvedToolExposureAuthority,
) -> Event:
    """The exposure refusal terminal for a sibling call excluded from the round's snapshot."""

    call = outcome.call
    identity_payload = identity.payload()
    event = Event(
        type=EventType.TOOL_CALL_BLOCKED,
        session_id=session.id,
        agent_name=registered_agent.spec.name,
        environment_name=(
            None if registered_environment is None else registered_environment.spec.name
        ),
        tool_name=call.name,
        payload={
            "tool_call_id": call.id,
            "idempotency_key": tool_execution.tool_idempotency_key(
                session_id=session.id,
                tool_round_id=identity.tool_round_id,
                tool_call_id=call.id,
            ),
            "blocked_by": "tool_exposure",
            "reason": NOT_EXPOSED_IN_REQUEST_REASON,
            "profile_id": tool_exposure.profile_id,
            "exposure_fingerprint": tool_exposure.fingerprint,
            "result": outcome.result.model_dump(mode="json"),
            **_argument_publication.unavailable_argument_projection().payload_fields(),
            **identity_payload,
        },
    )
    event = event_with_runtime_envelope_authority(event, "session_id")
    return event_with_runtime_payload_authority(
        event,
        *identity_payload,
        "profile_id",
        "exposure_fingerprint",
    )


def policy_blocked_event(
    outcome: runtime_records.ToolCallOutcome,
    *,
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    identity: ToolRoundIdentity,
    redactor: SecretRedactor,
    blocked_by: str = LOOP_POLICY_BLOCKED_BY,
    secret_resolution_scope: Literal["static", "dynamic", "unknown"] | None = None,
    tool_exposure: ResolvedToolExposureAuthority | None = None,
) -> Event:
    """The terminal of a call that never ran: blocked, not failed.

    It shows the arguments only if no secret can turn up in them later.
    """

    call = outcome.call
    tool = registered_agent.executable_tool(call.name)
    effective_secret_resolution_scope = (
        registered_environment_secret_resolution_scope(registered_environment)
        if secret_resolution_scope is None
        else secret_resolution_scope
    )
    arguments = _argument_publication.finalized_argument_projection(
        call.arguments,
        redactor=redactor,
        scope_finalized=call.arguments_state == "finalized"
        and tool is not None
        and _tool_dispatch_authority_current(registered_agent, call.name)
        and not call_is_unexposed_in_round(
            call,
            registered_agent=registered_agent,
            tool_exposure=tool_exposure,
        )
        and tool.publish_arguments
        and effective_secret_resolution_scope == "static",
    )
    if (
        call.targeted_tool_invocation is not None
        and call.targeted_tool_invocation.dispatch_kind == "gateway"
        and arguments.state == "finalized"
        and not _argument_publication.argument_projection_is_exact(
            arguments,
            private_arguments=call.arguments,
        )
    ):
        arguments = _argument_publication.unavailable_argument_projection()
    return _event_with_targeted_tool_invocation_authority(
        Event(
            type=EventType.TOOL_CALL_BLOCKED,
            session_id=session.id,
            agent_name=registered_agent.spec.name,
            environment_name=(
                None if registered_environment is None else registered_environment.spec.name
            ),
            tool_name=call.name,
            payload={
                "tool_call_id": call.id,
                "idempotency_key": tool_execution.tool_idempotency_key(
                    session_id=session.id,
                    tool_round_id=identity.tool_round_id,
                    tool_call_id=call.id,
                ),
                "blocked_by": blocked_by,
                "reason": (outcome.result.structured or {})["reason"],
                "result": outcome.result.model_dump(),
                **arguments.payload_fields(),
                **_targeted_tool_invocation_payload(call),
                **identity.payload(),
            },
        ),
        call,
    )
