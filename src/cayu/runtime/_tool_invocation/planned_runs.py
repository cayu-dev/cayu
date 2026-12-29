"""Decide a call together with the runs its tool will make in other places.

``Tool.planned_runs`` names them before the call starts. Each is asked about as the run itself
will be, and the call gets the strongest answer: one denied run denies the call, one that needs
a person makes the whole call wait, held or for an approval. The plan is stored with the waiting
call, so the person sees it and only those runs are covered by the answer.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Any

from cayu._validation import canonical_durable_json_bytes, copy_durable_json_object
from cayu.approvals.tools import PendingPlannedToolRun
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._approval_support import public_policy_denial_result
from cayu.runtime._tool_execution import policy_denial_reason
from cayu.sessions._checkpoint_secret_validation import durable_value_contains_secret
from cayu.tools.base import Tool
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult
from cayu.tools.tool_runs import PlannedToolRun
from cayu.vaults.redaction import SecretRedactor, contains_redacted_secret

#: Asks the agent's policy about one planned run: the tool, its call, the place, taint labels.
AskAboutRun = Callable[
    [runtime_records.RegisteredTool, runtime_records.ToolCallRequest, str, frozenset[str]],
    Awaitable[ToolPolicyResult],
]


def decision_strength(result: ToolPolicyResult) -> int:
    """Of the results for a call, its parts and its planned runs, the greatest decides.

    None of them is a denial: that ends the question before.
    """

    return (
        ToolPolicyDecision.ALLOW,
        ToolPolicyDecision.HOLD,
        ToolPolicyDecision.REQUIRE_APPROVAL,
    ).index(result.decision)


class PlanRefused(Exception):
    """The tool's plan can't be used; the text says why and quotes nothing of the tool's."""


def plans_runs(tool: runtime_records.RegisteredTool | None) -> bool:
    # Without ``runs_tools`` too: a plan that names an undeclared tool refuses the call.
    return tool is not None and type(tool.tool).planned_runs is not Tool.planned_runs


async def read_plan(
    tool: runtime_records.RegisteredTool,
    arguments: dict[str, Any],
    *,
    time_limit: float | None,
) -> tuple[PlannedToolRun, ...]:
    """Ask the tool for its runs and check that each is one it could make."""

    try:
        async with asyncio.timeout(time_limit):
            answer = await tool.tool.planned_runs(copy_durable_json_object(arguments, "arguments"))
    except TimeoutError:
        raise PlanRefused("planned_runs took longer than a call may take") from None
    except Exception as error:
        raise PlanRefused(f"planned_runs raised {type(error).__name__}") from None
    if not isinstance(answer, Sequence) or any(type(run) is not PlannedToolRun for run in answer):
        raise PlanRefused("planned_runs must answer PlannedToolRun instances")
    runs = tuple(answer)
    declared = {inner.name for inner in tool.runs_tools}
    if any(run.tool_name not in declared for run in runs):
        raise PlanRefused("planned_runs names a tool that is not in runs_tools")
    if len({run.key for run in runs}) != len(runs):
        raise PlanRefused("planned_runs names one key twice")
    if any(contains_redacted_secret(run.arguments) for run in runs):
        raise PlanRefused("a planned run's arguments hold a redaction marker")
    return runs


def same_run(
    approved: PendingPlannedToolRun, tool_name: str, arguments: Any, place: str, key: str
) -> bool:
    # Python equality conflates JSON booleans with numbers.
    return (approved.tool_name, approved.place, approved.key) == (
        tool_name,
        place,
        key,
    ) and canonical_durable_json_bytes(
        approved.arguments, "arguments"
    ) == canonical_durable_json_bytes(arguments, "arguments")


def same_plan(approved: Sequence[PendingPlannedToolRun], runs: Sequence[PlannedToolRun]) -> bool:
    return len(approved) == len(runs) and all(
        same_run(before, now.tool_name, now.arguments, now.place, now.key)
        for before, now in zip(approved, runs, strict=True)
    )


def _denied(reason: str) -> ToolPolicyResult:
    return ToolPolicyResult(
        decision=ToolPolicyDecision.DENY,
        reason=f"Nothing ran: {reason}.",
        metadata={"reason": "planned_runs_refused"},
    )


async def approved_plan_refusal(
    tool: runtime_records.RegisteredTool | None,
    tool_call: runtime_records.ToolCallRequest,
    *,
    time_limit: float | None,
) -> ToolPolicyResult | None:
    """Why an approved call may not start: its tool no longer plans what the person approved."""

    if tool is None or not (tool_call.planned_runs or plans_runs(tool)):
        return None
    try:
        runs = await read_plan(tool, tool_call.arguments, time_limit=time_limit)
    except PlanRefused as refused:
        return _denied(str(refused))
    if same_plan(tool_call.planned_runs, runs):
        return None
    return _denied(
        "the runs this tool plans are not the ones a person approved. Make the call again to "
        "ask about them"
    )


async def decide_with_plan(
    decided: ToolPolicyResult,
    *,
    tool: runtime_records.RegisteredTool,
    tool_call: runtime_records.ToolCallRequest,
    proposal_only: Iterable[str],
    taint_labels: Iterable[str],
    labels_from: Callable[[str], set[str]],
    ask: AskAboutRun,
    redactor: SecretRedactor,
    time_limit: float | None,
) -> ToolPolicyResult:
    """``decided`` for the call itself, made as strong as the answers about its runs."""

    try:
        runs = await read_plan(tool, tool_call.arguments, time_limit=time_limit)
    except PlanRefused as refused:
        return _denied(str(refused))
    inner_tools = {inner.name: inner for inner in tool.runs_tools}
    labels = set(taint_labels)
    planned: list[PendingPlannedToolRun] = []
    first: ToolPolicyResult | None = None
    windows = []
    replay_after_worker_loss: list[bool] = []
    if decided.decision is not ToolPolicyDecision.ALLOW:
        windows.append(decided.approval_expires_in_seconds)
        replay_after_worker_loss.append(decided.replay_after_worker_loss)
    for run in runs:
        inner = inner_tools[run.tool_name]
        where = f"{run.tool_name} in {run.place}"
        if run.tool_name in proposal_only:
            return _denied(f"the agent holds {run.tool_name} as proposal-only")
        if durable_value_contains_secret(
            dict(run.arguments), redactor=redactor, path=("arguments",)
        ):
            return _denied(f"the planned run of {where} holds a workload secret")
        call = runtime_records.ToolCallRequest(
            id=tool_call.id, name=run.tool_name, arguments=dict(run.arguments)
        )
        answer = await ask(inner, call, run.place, frozenset(labels))
        if answer.decision is ToolPolicyDecision.DENY:
            if answer.metadata.get("reason") != "invalid_arguments":
                # As for the run itself: a tool that keeps its arguments private keeps what
                # a policy said about them private. The outer call's own rule comes after.
                answer = public_policy_denial_result(
                    secret_resolution_scope="static",
                    policy_result=answer,
                    publish_arguments=inner.publish_arguments,
                    tool_schema=inner.schema,
                )
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason=f"{where} would be refused: {policy_denial_reason(answer)}",
                metadata=answer.metadata,
            )
        if answer.decision is ToolPolicyDecision.ALLOW and inner.tool.approval_reason is not None:
            reason = inner.tool.approval_reason
            try:
                text = reason if isinstance(reason, str) else reason(call.arguments)
                answer = ToolPolicyResult(
                    decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                    reason=text,
                    metadata=answer.metadata,
                )
            except Exception as error:
                return _denied(f"approval_reason of {where} raised {type(error).__name__}")
        # Required or held, a person decides about the run with the call.
        asks = answer.decision is not ToolPolicyDecision.ALLOW
        if asks:
            windows.append(answer.approval_expires_in_seconds)
            replay_after_worker_loss.append(answer.replay_after_worker_loss)
            if first is None or decision_strength(answer) > decision_strength(first):
                text = f"It runs {where}"
                first = answer.model_copy(
                    update={"reason": f"{text}: {answer.reason}" if answer.reason else f"{text}."}
                )
        planned.append(
            PendingPlannedToolRun(
                tool_name=run.tool_name,
                arguments=call.arguments,
                place=run.place,
                key=run.key,
                needs_approval=asks,
                reason=redactor.redact_text(answer.reason) if asks and answer.reason else None,
                taint_labels=sorted(labels),
            )
        )
        labels |= labels_from(run.tool_name)
    if first is not None and decision_strength(first) > decision_strength(decided):
        decided = first
    bounded = [window for window in windows if window is not None]
    decided = decided.model_copy(
        update={
            "approval_expires_in_seconds": min(bounded) if bounded else None,
            **(
                {"replay_after_worker_loss": all(replay_after_worker_loss)}
                if decided.decision is ToolPolicyDecision.REQUIRE_APPROVAL
                and replay_after_worker_loss
                else {}
            ),
        }
    )
    decided._planned_runs = tuple(planned)
    return decided
