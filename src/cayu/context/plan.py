from __future__ import annotations

from typing import Any

from cayu._validation import require_clean_nonblank
from cayu.context.base import (
    ContextBuildResult,
    ContextPolicy,
    ContextRequest,
    DefaultContextPolicy,
    RuntimeManagedContextPolicy,
    _build_policy_context,
    _with_runtime_projection,
)
from cayu.messages import Message, MessageRole
from cayu.runtime.plans import UPDATE_PLAN_TOOL_NAME, Plan, current_plan, render_plan_as_data


class PlanContextPolicy(RuntimeManagedContextPolicy):
    """Show the model its open plan steps on every request.

    Wraps ``base_policy`` (``DefaultContextPolicy`` when omitted) and appends one
    user message after the context it selects, listing the current plan while
    any step is open. The plan is read from the durable transcript each time
    (see :func:`cayu.runtime.current_plan`), so it is shown even after the
    ``update_plan`` result that recorded it was compacted away. The message is
    not written to the transcript, and nothing is appended once every step is
    ``done`` or ``skipped``.

    Step titles are model-written, so the message gives them no more authority
    than the tool result they came from: they are escaped JSON data under a
    notice that they are the model's own notes, never a system message.

    Wrapping is transparent to the base policy. Its size estimates and provider
    counts include the plan message, its checkpoint updates pass through, and a
    compactor that reuses the previous provider request sees that request as it
    was sent, plan message included.
    """

    def __init__(
        self,
        base_policy: ContextPolicy | None = None,
        *,
        tool_name: str = UPDATE_PLAN_TOOL_NAME,
    ) -> None:
        if base_policy is None:
            base_policy = DefaultContextPolicy()
        if not isinstance(base_policy, ContextPolicy):
            raise TypeError("base_policy must be a ContextPolicy.")
        self.base_policy = base_policy
        self.tool_name = require_clean_nonblank(tool_name, "tool_name")

    def configuration_material(self) -> dict[str, Any]:
        return {"kind": "plan", "version": 1, "tool_name": self.tool_name}

    def _plan_message(self, messages: list[Message]) -> Message | None:
        plan = current_plan(messages, tool_name=self.tool_name)
        if plan is None or not plan.open_steps:
            return None
        return render_plan_message(plan, tool_name=self.tool_name)

    async def build_with_checkpoint(
        self,
        request: ContextRequest,
        *,
        checkpoint: dict[str, Any] | None,
    ) -> ContextBuildResult:
        transcript = request.messages
        plan_message = self._plan_message(transcript)

        def place(messages: list[Message]) -> list[Message]:
            return messages if plan_message is None else [*messages, plan_message]

        def reproject_previous_input(messages: list[Message], cursor: int) -> list[Message]:
            # The earlier request showed the plan as it stood at that cursor.
            earlier = self._plan_message(transcript[:cursor])
            return messages if earlier is None else [*messages, earlier]

        result = await _build_policy_context(
            self.base_policy,
            _with_runtime_projection(
                request, place, reproject_previous_input=reproject_previous_input
            ),
            checkpoint=checkpoint,
        )
        if plan_message is None:
            return result
        return result.model_copy(update={"messages": [*result.messages, plan_message]})


def render_plan_message(plan: Plan, *, tool_name: str = UPDATE_PLAN_TOOL_NAME) -> Message:
    """Return the user message ``PlanContextPolicy`` appends for ``plan``."""

    return Message.text(
        MessageRole.USER,
        "<cayu_plan>\n"
        f"Your current plan, as you last recorded it with {tool_name}. "
        f"Call {tool_name} with every step to update it.\n"
        f"{render_plan_as_data(plan, tool_name=tool_name)}\n"
        "</cayu_plan>",
    )


__all__ = ["PlanContextPolicy", "render_plan_message"]
