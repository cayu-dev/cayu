"""Continuation overrides can ask for less than the run ceiling, never more."""

from __future__ import annotations

from tests.core.test_recovery_coordinator import _pending_approval

from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import PendingUserInput, UserInputResponse
from cayu.budgets.run_limits import RunLimits
from cayu.configuration import RunCeiling
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._manual_recovery.effective_settings import (
    _effective_approval_invocation_semantics,
    _effective_tool_round_invocation_semantics,
    _effective_user_input_invocation_semantics,
)
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.tools.rounds import ToolRoundRecoveryRequest

CEILING = RunCeiling(max_steps=3, max_tool_calls=2)
IDS = {
    "model_step_id": "mstep_" + "1" * 32,
    "model_attempt_id": "matt_" + "2" * 32,
    "tool_round_id": "tround_" + "3" * 32,
}
CALL = {"tool_call_id": "call_1", "tool_name": "side_effect"}


def _retry(policy):
    return policy or RetryPolicy()


def _check(semantics):
    # 50 steps is lowered to the ceiling's 3; one tool call is below its 2 and kept.
    assert (semantics.max_steps, semantics.limits.max_tool_calls) == (3, 1)


def test_an_approval_override_above_the_ceiling_is_lowered():
    request = ToolApprovalRequest(
        session_id="s",
        approval_id="appr_1",
        tool_round_id=IDS["tool_round_id"],
        tool_call_id="call_1",
        decision=ToolApprovalDecision.APPROVE,
        max_steps=50,
        limits=RunLimits(max_tool_calls=1),
    )
    pending = _pending_approval(max_steps=40)
    _check(
        _effective_approval_invocation_semantics(
            request=request,
            pending_approval=pending,
            structured_output=None,
            effective_retry_policy=_retry,
            ceiling=CEILING,
        )
    )
    # An omitted value still inherits what the paused run was admitted with.
    inherited = _effective_approval_invocation_semantics(
        request=request.model_copy(update={"max_steps": None}),
        pending_approval=pending,
        structured_output=None,
        effective_retry_policy=_retry,
        ceiling=CEILING,
    )
    assert inherited.max_steps == 40


def test_a_user_input_override_above_the_ceiling_is_lowered():
    pending = PendingUserInput(
        session_id="s",
        session_instance_id="i",
        source_interaction_id="x",
        source_run_epoch=1,
        input_id="input_1",
        **IDS,
        **CALL,
        question="Continue?",
        agent_name="assistant",
        max_steps=40,
        execution_profile_fingerprint="e" * 64,
        tool_calls=[CALL],
    )
    response = UserInputResponse(
        session_id="s",
        input_id="input_1",
        answer="yes",
        max_steps=50,
        limits=RunLimits(max_tool_calls=1),
    )
    _check(
        _effective_user_input_invocation_semantics(
            response=response,
            pending=pending,
            structured_output=None,
            effective_retry_policy=_retry,
            ceiling=CEILING,
        )
    )


def test_a_tool_round_override_above_the_ceiling_is_lowered():
    pending = pending_rounds.PendingToolRound(
        **IDS, agent_name="assistant", max_steps=40, tool_calls=[{**CALL, "arguments": {}}]
    )
    request = ToolRoundRecoveryRequest(
        session_id="s",
        round_id=IDS["tool_round_id"],
        tool_call_id="call_1",
        outcome=ToolApprovalRecoveryOutcome.COMPLETED,
        message="done",
        max_steps=50,
        limits=RunLimits(max_tool_calls=1),
    )
    _check(
        _effective_tool_round_invocation_semantics(
            request=request,
            pending_round=pending,
            structured_output=None,
            effective_retry_policy=_retry,
            ceiling=CEILING,
        )
    )


def test_an_approval_resolved_with_more_steps_runs_under_the_apps_ceiling():
    from tests.core.test_run_limit_finish import ReadTool

    from cayu.agents import AgentSpec
    from cayu.applications import CayuApp
    from cayu.configuration import CayuConfig, RunDefaults
    from cayu.evals.testing import ScriptedModelProvider
    from cayu.events import EventType
    from cayu.messages import Message
    from cayu.providers import ModelStreamEvent
    from cayu.sessions.requests import RunRequest
    from cayu.tools.policy import AlwaysRequireApprovalToolPolicy

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(id="read-paused", name="read", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(
        enable_logging=False,
        config=CayuConfig(run=RunDefaults(ceiling=RunCeiling(max_steps=10))),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake"),
        tools=[ReadTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )

    async def scenario():
        run = RunRequest(
            agent_name="assistant", session_id="ceiled", messages=[Message.text("user", "Read")]
        )
        events = [event async for event in app.run(run)]
        approval = next(e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        # The ceiling is read once, at admission, so a later change can't reach execution.
        reads = []
        coordinator = app._recovery_coordinator
        live = coordinator._run_ceiling
        coordinator._run_ceiling = lambda: reads.append(live()) or reads[-1]
        resumed = [
            event
            async for event in app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="ceiled",
                    approval_id=approval.payload["approval_id"],
                    tool_round_id=approval.payload["tool_round_id"],
                    tool_call_id=approval.payload["tool_call_id"],
                    decision=ToolApprovalDecision.APPROVE,
                    max_steps=500,
                )
            )
        ]
        # Lowered to the admitted 10 steps, the profile still matches and the run ends.
        assert any(event.type is EventType.SESSION_COMPLETED for event in resumed)
        assert reads == [RunCeiling(max_steps=10)]

    import asyncio

    asyncio.run(scenario())
