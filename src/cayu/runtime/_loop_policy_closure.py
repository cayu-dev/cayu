"""The results of a tool round that a loop policy closed before any of its calls ran."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from cayu.events import Event, EventType
from cayu.execution_units import ToolRoundIdentity
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _tool_execution as tool_execution
from cayu.runtime._invocation_secrets import registered_environment_secret_resolution_scope
from cayu.runtime.loop_policies import LOOP_POLICY_ANSWERED
from cayu.sessions.records import Session
from cayu.tools import ToolResult, _argument_publication
from cayu.vaults import SecretRedactor

LOOP_POLICY_BLOCKED_BY = "loop_policy"
LOOP_POLICY_STOPPED = "loop_policy_stopped"


@dataclass(frozen=True)
class PolicyClosure:
    """A policy's redacted decision about a round. Without ``answers`` the run ends."""

    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)
    #: The policy's text for each call it is about.
    answers: Mapping[str, str] = field(default_factory=dict)

    def outcome(
        self, call: runtime_records.ToolCallRequest, identity: ToolRoundIdentity
    ) -> runtime_records.ToolCallOutcome:
        if not self.answers:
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
        structured = {
            "skipped": True,
            "reason": cause,
            "policy_reason": self.reason,
            "tool_call_id": call.id,
            "tool_name": call.name,
            **identity.payload(),
        }
        return runtime_records.ToolCallOutcome(
            call=call, result=ToolResult(content=content, structured=structured, is_error=True)
        )


def policy_blocked_event(
    outcome: runtime_records.ToolCallOutcome,
    *,
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    identity: ToolRoundIdentity,
    redactor: SecretRedactor,
) -> Event:
    """The terminal of a call that never ran: blocked, not failed.

    It shows the arguments only if no secret can turn up in them later.
    """

    call = outcome.call
    tool = registered_agent.executable_tool(call.name)
    arguments = _argument_publication.finalized_argument_projection(
        call.arguments,
        redactor=redactor,
        scope_finalized=tool is not None
        and tool.publish_arguments
        and registered_environment_secret_resolution_scope(registered_environment) == "static",
    )
    return Event(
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
            "blocked_by": LOOP_POLICY_BLOCKED_BY,
            "reason": (outcome.result.structured or {})["reason"],
            "result": outcome.result.model_dump(),
            **arguments.payload_fields(),
            **identity.payload(),
        },
    )
