"""How the runtime answers a call to a tool a controller's fork simulates.

``simulated_call`` is the one test every path uses: planning, the fail-closed
recovery planner, ``ToolInvocation.execute``, replay election and round
recovery. A call is simulated when the session's runtime-owned record names
its tool and the agent registers the tool. A simulated call is never run and
its policy is never asked. What production would do is still decided
statically: a call production refuses before running (invalid arguments, or a
tool the agent's policy always denies) gets production's blocked terminal,
marked simulated. Every other simulated call gets the simulated result. Each
terminal carries the tool's static policy coverage, so a reader can tell when
production would have asked a person or decided per call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from cayu.events import Event, EventType
from cayu.runtime import _runtime_records as runtime_records
from cayu.sessions._fork_simulation import fork_simulated_tools
from cayu.sessions.records import Session
from cayu.tools.base import ToolResult
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult

#: Which source a simulated call's terminal came from. ``blocked`` is production's
#: refusal of a call it would never run.
SimulationSource = Literal["not_carried_out", "blocked"]

#: What the agent's tool policy decides about the tool, read statically: ``allowed``
#: and ``denied`` are certain; ``approval_required`` means a person approves each
#: call; ``conditional`` and ``unknown`` mean production decides per call.
PolicyCoverage = Literal["allowed", "denied", "approval_required", "conditional", "unknown"]

#: Start-event and terminal fields that mark a simulated call.
SIMULATED_FIELD = "simulated"
SIMULATED_BY_FIELD = "simulated_by"
POLICY_COVERAGE_FIELD = "policy_coverage"

NOT_CARRIED_OUT: SimulationSource = "not_carried_out"
BLOCKED: SimulationSource = "blocked"
NOT_CARRIED_OUT_CONTENT = (
    "This call was recorded and not carried out: the tool is simulated in this fork."
)


@dataclass(frozen=True, slots=True)
class SimulatedCall:
    """What the runtime knows about one simulated call without running or asking anything."""

    policy_coverage: PolicyCoverage
    #: Production's refusal of a call it never runs (invalid arguments, a denied tool), or None.
    refusal: ToolPolicyResult | None

    def fields(self, source: SimulationSource) -> dict[str, Any]:
        """The marks a terminal of this call carries."""

        return {
            SIMULATED_FIELD: True,
            SIMULATED_BY_FIELD: source,
            POLICY_COVERAGE_FIELD: self.policy_coverage,
        }


def session_simulated_tools(session: Session) -> frozenset[str]:
    """The tools ``session`` simulates; empty unless it is a simulating controller's fork."""

    return fork_simulated_tools(session.metadata)


def simulated_call(
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
    tool_call: runtime_records.ToolCallRequest,
) -> SimulatedCall | None:
    """Whether ``tool_call`` is simulated in ``session``, and what production would decide.

    Simulated when the session's runtime-owned record names the tool and the
    agent registers it; a tool a later release dropped takes the unregistered
    path, as in any session. The arguments are validated as ``execute``
    validates them, and the policy's coverage is read statically.
    """

    if tool_call.name not in session_simulated_tools(session):
        return None
    registered = registered_agent.executable_tool(tool_call.name)
    if registered is None:
        return None
    from cayu.runtime._tool_invocation.admission import _registered_tool_argument_error
    from cayu.runtime.manifest import _tool_policy_coverage

    coverage = _tool_policy_coverage(
        registered_agent.tool_policy, tool_call.name, registered.schema
    )
    argument_error = _registered_tool_argument_error(registered, tool_call.arguments)
    refusal: ToolPolicyResult | None = None
    if argument_error is not None:
        refusal = ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason=argument_error,
            metadata={"reason": "invalid_arguments"},
        )
    elif coverage == "denied":
        refusal = ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason=f"Tool denied by policy: {tool_call.name}",
        )
    return SimulatedCall(policy_coverage=coverage, refusal=refusal)


def simulated_in(
    session: Session, registered_agent: runtime_records.RegisteredAgentState
) -> Callable[[Any], bool]:
    """A test over a round's pending calls: whether ``simulated_call`` names each one.

    For the continuations' checks of a call that started without a terminal: a
    simulated call ran nothing, so it is answered again, never handed to a person.
    """

    if not session_simulated_tools(session):
        return lambda _pending: False
    from cayu.runtime._approval_support import tool_call_request_from_pending

    return lambda pending: (
        simulated_call(session, registered_agent, tool_call_request_from_pending(pending))
        is not None
    )


def simulated_policy_result(call: SimulatedCall) -> ToolPolicyResult:
    """The round plan's decision for a simulated call; its policy is never asked.

    A call production refuses before running (invalid arguments, a tool the
    policy always denies) is planned as denied, as production plans it, so it
    adds no taint to the round's later calls. Any other is allowed: it runs
    nothing, so nobody approves it. A policy can have effects of its own, such
    as consuming a preauthorization, so it is not consulted even to preview.
    """

    if call.refusal is not None:
        return call.refusal
    return ToolPolicyResult(
        decision=ToolPolicyDecision.ALLOW,
        reason="Simulated in this fork: the tool does not run.",
        metadata={SIMULATED_FIELD: True, POLICY_COVERAGE_FIELD: call.policy_coverage},
    )


def simulated_refusal(
    call: SimulatedCall,
    refusal: ToolPolicyResult,
    *,
    tool_name: str,
    registered_tool: runtime_records.RegisteredTool,
    secret_resolution_scope: Literal["static", "dynamic", "unknown"],
) -> tuple[ToolResult, dict[str, Any]]:
    """Production's blocked result for a refused simulated call, and its terminal fields.

    Built the way ``execute`` builds a denial, with argument-derived text
    removed unless the arguments may be published, and marked simulated.
    """

    from cayu.runtime import _approval_support as approval_support
    from cayu.runtime import _tool_execution as tool_execution
    from cayu.runtime._tool_invocation.admission import policy_denial_payload_fields
    from cayu.tools.base import _TOOL_POLICY_DENIAL_SOURCE

    public = (
        refusal
        if refusal.metadata.get("reason") == "invalid_arguments"
        else approval_support.public_policy_denial_result(
            secret_resolution_scope=secret_resolution_scope,
            policy_result=refusal,
            publish_arguments=registered_tool.publish_arguments,
            tool_schema=registered_tool.schema,
        )
    )
    reason = tool_execution.policy_denial_reason(public)
    return tool_execution.blocked_tool_result(public, reason=reason), {
        **policy_denial_payload_fields(
            tool_name=tool_name,
            denied_by=_TOOL_POLICY_DENIAL_SOURCE,
            decision=public.decision.value,
            reason=reason,
            metadata=public.metadata,
        ),
        **call.fields(BLOCKED),
    }


def simulated_tool_result() -> tuple[ToolResult, SimulationSource]:
    """The result of a simulated call production would run, and its source."""

    return (
        ToolResult(
            content=NOT_CARRIED_OUT_CONTENT,
            structured={"status": "simulated", "source": NOT_CARRIED_OUT},
        ),
        NOT_CARRIED_OUT,
    )


def is_simulated_terminal(event: Event) -> bool:
    """Whether ``event`` is a simulated call's terminal, whose hooks never run."""

    return (
        event.type
        in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED}
        and event.payload.get(SIMULATED_FIELD) is True
    )


__all__ = [
    "BLOCKED",
    "NOT_CARRIED_OUT",
    "NOT_CARRIED_OUT_CONTENT",
    "POLICY_COVERAGE_FIELD",
    "SIMULATED_BY_FIELD",
    "SIMULATED_FIELD",
    "PolicyCoverage",
    "SimulatedCall",
    "SimulationSource",
    "is_simulated_terminal",
    "session_simulated_tools",
    "simulated_call",
    "simulated_in",
    "simulated_policy_result",
    "simulated_refusal",
    "simulated_tool_result",
]
