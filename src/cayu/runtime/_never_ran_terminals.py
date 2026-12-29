"""Which tool terminals answer a call that never ran, so no tool hook runs for them.

One rule for every place a terminal is staged or published (a live round, a
paused round's continuation, recovery): a call refused before it ran gets its
terminal and nothing else, never a ``before_tool_call`` or ``after_tool_call``.
"""

from __future__ import annotations

from cayu.events import Event, EventType
from cayu.runtime._fork_refusals import FORK_ALLOWANCE_BLOCKED_BY
from cayu.runtime._fork_simulation import is_simulated_terminal
from cayu.runtime._loop_policy_closure import (
    LOOP_POLICY_BLOCKED_BY,
    TOOL_POLICY_FAILURE_BLOCKED_BY,
)

OPERATOR_STOP_BLOCKED_BY = "operator_stop"

#: ``tool.call.blocked`` sources that refuse a call before it runs.
_NEVER_RAN_BLOCKED_BY = frozenset(
    {
        "tool_exposure",
        OPERATOR_STOP_BLOCKED_BY,
        FORK_ALLOWANCE_BLOCKED_BY,
        LOOP_POLICY_BLOCKED_BY,
        TOOL_POLICY_FAILURE_BLOCKED_BY,
    }
)
#: ``tool.call.failed`` sources that reject a call before it is dispatched.
_NEVER_RAN_FAILED_BLOCKED_BY = frozenset(
    {"mcp_catalogue_authority", "targeted_tool_gateway", "targeted_tool_native"}
)


def terminal_never_ran(event: Event) -> bool:
    """Whether ``event`` is the terminal of a call refused before it ran: its hooks are done.

    A simulated call's terminal is one too, whatever its answer: nothing ran.
    """

    if is_simulated_terminal(event):
        return True
    blocked_by = event.payload.get("blocked_by")
    if event.type is EventType.TOOL_CALL_BLOCKED:
        return blocked_by in _NEVER_RAN_BLOCKED_BY
    if event.type is EventType.TOOL_CALL_FAILED:
        return blocked_by in _NEVER_RAN_FAILED_BLOCKED_BY
    return False
