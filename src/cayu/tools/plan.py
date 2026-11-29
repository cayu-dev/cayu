from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from cayu.runtime.plans import (
    UPDATE_PLAN_TOOL_NAME,
    Plan,
    PlanStepStatus,
    plan_result_data,
    render_plan_as_data,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.display import ToolDisplay


class PlanTool(Tool):
    """Built-in tool the model uses to keep a plan of its steps and tick them off.

    Opt-in: register it on the agents that should keep a plan. Each call passes
    the whole plan, every step with its status, and replaces the previous one.
    The result carries the plan as structured data in the durable transcript,
    which is where ``current_plan`` reads it from, so the plan survives
    compaction and restarts. A rejected call returns an error and leaves the
    previous plan in place.

    Pair it with ``PlanContextPolicy`` to show open steps to the model on every
    request, and with ``RequirePlanDone`` to keep the session from completing
    while steps are open. Each part works without the others.
    """

    spec = ToolSpec(
        display=ToolDisplay(verb="Updated", noun="plan"),
        name=UPDATE_PLAN_TOOL_NAME,
        description=(
            "Record your plan for this work as a list of steps, and update it as you go. "
            "Pass every step each time, in order, with its status: pending, in_progress, "
            "done, or skipped when a step turns out not to be needed. Mark a step done "
            "as soon as it is finished. Pass an empty list to clear the plan."
        ),
        # Calls replace the plan in order; running two at once would race.
        parallel_safe=False,
        # The plan is the result itself; replaying a call writes the same plan.
        effect=ToolEffect.NONE,
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "title": {
                                "type": "string",
                                "minLength": 1,
                                "description": "What the step does, in a few words on one line.",
                            },
                            "status": {
                                "type": "string",
                                "enum": [status.value for status in PlanStepStatus],
                            },
                        },
                        "required": ["title", "status"],
                    },
                },
            },
            "required": ["steps"],
        },
    )

    def _execution_profile_material(self) -> dict[str, object]:
        return {}

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            plan = Plan.model_validate({"steps": args.get("steps")})
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in exc.errors(include_input=False)
            )
            return ToolResult(content=f"Invalid update_plan arguments: {problems}", is_error=True)
        if not plan.steps:
            content = "Plan cleared."
        else:
            open_count = len(plan.open_steps)
            # Providers send the model a result's ``content``, never ``structured``,
            # so ``content`` carries the plan the model reads; ``structured`` carries
            # the same plan for ``current_plan``.
            content = (
                f"Plan updated: {open_count} of {len(plan.steps)} steps open.\n"
                f"{render_plan_as_data(plan, tool_name=self.spec.name)}"
            )
        return ToolResult(content=content, structured=plan_result_data(plan))
