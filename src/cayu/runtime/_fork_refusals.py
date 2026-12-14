"""How a fork controller's fork refuses a call: the planned outcome, its marker and its proof.

A leaf module, so the invocation, round, recovery and publication modules can
all share one definition without importing each other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cayu.sessions.fork_overlays import session_metadata_in_fork_lineage
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult

if TYPE_CHECKING:
    from cayu.sessions.records import Session

#: What a fork controller's fork answers a call to a host tool it may no longer run.
FORK_ALLOWANCE_BLOCKED_BY = "fork_controller_allowance"
FORK_ALLOWANCE_REFUSAL = (
    "This tool is no longer allowed in this fork, so this call is not run. "
    "Finish with what you have."
)
#: What a controller's fork answers a call its round left without a decision when it stopped.
FORK_ORPHANED_CALL_REFUSAL = (
    "This call was left without a decision when the fork stopped, so it was not run. "
    "Call the tool again if you still need it."
)


#: The decisions a fork refusal may replace and still prove its call never ran:
#: none (the refusal was the call's first decision), or one that could not run it.
FORK_REFUSAL_NONEXECUTABLE_PRIOR = frozenset({"none", "ambiguous", "require_approval"})


def fork_allowance_refusal(
    reason: str = FORK_ALLOWANCE_REFUSAL, *, prior_decision: str = "none"
) -> ToolPolicyResult:
    """The planned outcome of a call a controller's fork may not run.

    Planned as a denial, it never becomes an approval or a pause, and every
    path that publishes it (``execute``, a paused round's continuation,
    recovery) answers it with one hook-free blocked terminal. ``prior_decision``
    records the decision it replaced, so recovery can tell from the durable plan
    alone that the call never held one that could have run it.
    """

    return ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason=reason,
        metadata={"reason": FORK_ALLOWANCE_BLOCKED_BY, "prior_decision": prior_decision},
    )


def fork_refusal_never_ran(policy_result: ToolPolicyResult | None) -> bool:
    """Whether a fork refusal's plan proves its call never held an executable decision."""

    return (
        policy_result is not None
        and policy_result.metadata.get("prior_decision") in FORK_REFUSAL_NONEXECUTABLE_PRIOR
    )


def is_fork_refusal(session: Session, policy_result: ToolPolicyResult | None) -> bool:
    """Whether ``policy_result`` is a fork refusal planned for a fork controller's lineage."""

    return (
        policy_result is not None
        and policy_result.decision is ToolPolicyDecision.DENY
        and policy_result.metadata.get("reason") == FORK_ALLOWANCE_BLOCKED_BY
        and session_metadata_in_fork_lineage(session.metadata)
    )
