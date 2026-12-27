"""Try one call of a tool under the runtime's own checks, without a model."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cayu.approvals.proposals import ToolCallProposalOutcome
from cayu.events import Event, EventType
from cayu.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from cayu.environments.base import Environment
    from cayu.observability.hooks import RuntimeHook
    from cayu.tools.policy import ToolPolicy

_AGENT = "tool-trial"
_ENDS = {
    EventType.TOOL_CALL_COMPLETED,
    EventType.TOOL_CALL_FAILED,
    EventType.TOOL_CALL_BLOCKED,
    EventType.TOOL_EFFECT_OUTCOME_UNKNOWN,
}


@dataclass(frozen=True)
class ToolCallTrial:
    """What one call did.

    ``outcome`` says how it ended: completed, failed, blocked, or waiting for approval.
    ``events`` are the session's stored events.
    """

    outcome: ToolCallProposalOutcome
    events: tuple[Event, ...]

    @property
    def result(self) -> ToolResult | None:
        """The tool's result, or None when the call has none."""

        return self.outcome.result

    @property
    def places(self) -> tuple[dict[str, Any], ...]:
        """What ``ctx.tools`` ran and was refused, by place and tool.

        For an ``EXTERNAL`` call that raised, what may have started. Empty when nothing ran, and
        when the list was too large to store.
        """

        for event in self.events:
            if event.type in _ENDS:
                places = event.payload.get("places")
                return tuple(places) if isinstance(places, list) else ()
        return ()


async def try_tool_call(
    tool: Tool,
    arguments: Mapping[str, Any] | None = None,
    *,
    environment: Environment | None = None,
    tool_policy: ToolPolicy | None = None,
    runtime_hooks: Iterable[RuntimeHook] = (),
) -> ToolCallTrial:
    """Run ``tool`` once as an agent's only tool, in an in-memory application.

    The call passes the checks it passes in production: its argument schema, the tool
    policy, hooks, limits, redaction and the record. So does each tool it runs through
    ``ctx.tools``, which exists only inside the runtime. To replace commands or files, give
    the environment, or the ``ToolPlace`` your tool builds, a runner or workspace of your
    own. For a call that needs other tools, a store or a restart, build your application
    and use ``CayuApp.propose_tool_call`` or ``RestartHarness``.
    """

    from cayu.agents import AgentSpec
    from cayu.applications import CayuApp

    app = CayuApp(enable_logging=False)
    if environment is not None:
        app.register_environment(environment, default=True)
    app.register_agent(
        AgentSpec(name=_AGENT, model=_AGENT),
        tools=[tool],
        tool_policy=tool_policy,
        runtime_hooks=list(runtime_hooks),
    )
    outcome = await app.propose_tool_call(_AGENT, tool.name, arguments)
    return ToolCallTrial(
        outcome=outcome,
        events=tuple(await app.session_store.load_events(outcome.session_id)),
    )
