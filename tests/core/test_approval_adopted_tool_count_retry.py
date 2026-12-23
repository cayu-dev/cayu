"""The approved call spends the same run limit with or without a close retry."""

import pytest
from tests.core.test_model_completion_recovery import _FailApprovalCloseBeforeCommitStore
from tests.core.test_run_limit_finish import ReadTool
from tests.core.test_tool_approval_profile_adoption import (
    _AdoptExplicitRequests,
    _approve,
    _collect,
    _intent,
    _pause,
)

from cayu import AgentSpec, CayuApp, EventType
from cayu.budgets.run_limits import RunLimits
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult


class _AskOnce(ToolPolicy):
    async def authorize(self, request):
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL
            if request.tool_call_id == "first"
            else ToolPolicyDecision.ALLOW
        )


@pytest.mark.anyio
@pytest.mark.parametrize("fail_close", [False, True])
async def test_first_run_limit_adopted_at_approval_does_not_reset_on_retry(fail_close):
    store = _FailApprovalCloseBeforeCommitStore()
    store.failed_close = not fail_close
    app = CayuApp(
        session_store=store, execution_profile_policy=_AdoptExplicitRequests(), enable_logging=False
    )
    tool = ReadTool()
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(id="first", name="read", arguments={}),
                ModelStreamEvent.completed(),
            ],
            [
                ModelStreamEvent.tool_call(id="second", name="read", arguments={}),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()],
        ]
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="reporter", model="fake"), tools=[tool], tool_policy=_AskOnce()
    )
    try:
        request = _approve(
            await _pause(app),
            limits=RunLimits(scope="run", max_tool_calls=1),
            profile_adoption=_intent("one-call"),
        )
        events = await _collect(app.resolve_tool_approval(request))
        assert any(
            e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
            and e.payload["decision"] == "adopted"
            for e in events
        )
        if fail_close:
            assert store.failed_close and events[-1].type is EventType.SESSION_INTERRUPTED
            assert tool.calls == 1
            events = await _collect(app.resolve_tool_approval(request))
        starts = [
            e.payload["tool_call_id"]
            for e in await store.load_events(request.session_id)
            if e.type is EventType.TOOL_CALL_STARTED
        ]
        assert tool.calls == 1, starts
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert events[-1].payload["limit"] == "tool_calls"
    finally:
        await app.aclose()
