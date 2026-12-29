"""A later deadline for the child must not give new execution time to its parent."""

import pytest
from tests.core.test_continuation_deadlines import skip_ahead as skip_ahead
from tests.core.test_foreground_child_restart import _RestartRecordingTool
from tests.core.test_foreground_subagent_recovery import _identity, _Provider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import ToolApprovalRequest, UserInputResponse
from cayu.deadlines import ExecutionDeadline
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore, PendingActionQuery
from cayu.sessions.records import PendingActionKind, SessionStatus
from cayu.tools import AlwaysRequireApprovalToolPolicy, UserInputTool
from cayu.tools.subagents import SubagentSpec, SubagentTool


@pytest.mark.anyio
@pytest.mark.parametrize("expire", [False, True])
async def test_child_completion_does_not_dispatch_expired_parent_sibling(skip_ahead, expire):
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    recorder = _RestartRecordingTool()
    provider = _Provider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="delegate", name="subagent", arguments={"agent": "child", "task": "work"}
                ),
                ModelStreamEvent.tool_call(id="later", name="record", arguments={"value": 7}),
                ModelStreamEvent.completed(),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="ask", name="ask_user", arguments={"question": "Continue?"}
                ),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("child finished"), ModelStreamEvent.completed()],
            [ModelStreamEvent.text_delta("parent finished"), ModelStreamEvent.completed()],
        ]
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="parent", model="test"),
        tools=[
            SubagentTool(
                app,
                agents={"child": SubagentSpec(agent_name="child")},
                execution_profile_identity=_identity("delegate"),
            ),
            recorder,
        ],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["subagent"]),
    )
    app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])
    try:
        first = [
            e
            async for e in app.run(
                RunRequest(
                    session_id="parent",
                    agent_name="parent",
                    messages=[Message.text("user", "go")],
                    execution_deadline=ExecutionDeadline.after(600),
                )
            )
        ]
        gate = next(e.payload for e in first if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        approval = ToolApprovalRequest(
            session_id="parent",
            approval_id=gate["approval_id"],
            tool_round_id=gate["tool_round_id"],
            tool_call_id=gate["tool_call_id"],
            decision="approve",
        )
        paused = [e async for e in app.resolve_tool_approval(approval)]
        assert paused[-1].payload.get("interruption_type") == "waiting_on_child_action"
        assert recorder.values == []
        [action] = (
            await store.query_pending_actions(PendingActionQuery(session_id="parent"))
        ).actions
        child = action.delegated_action.child_session_id
        pending = (await store.load_checkpoint(child))["pending_user_input"]
        if expire:
            skip_ahead(900)
        assert (await store.load("parent")).execution_deadline.expired is expire
        answer = UserInputResponse(
            session_id=child,
            input_id=pending["input_id"],
            answer="yes",
            execution_deadline=ExecutionDeadline.after(1200),
        )
        completed = [e async for e in app.resolve_user_input(answer)]
        assert completed[-1].type is EventType.SESSION_COMPLETED
        assert (await store.load("parent")).execution_deadline.expired is expire
        assert recorder.values == ([] if expire else [7])
        assert sum(
            e.type is EventType.TOOL_CALL_STARTED and e.payload.get("tool_call_id") == "later"
            for e in await store.load_events("parent")
        ) == (0 if expire else 1)
        if expire:
            assert (await store.load("parent")).status is SessionStatus.INTERRUPTED
            assert all(
                action.kind is not PendingActionKind.MANUAL_RECOVERY
                for action in (
                    await store.query_pending_actions(PendingActionQuery(session_id="parent"))
                ).actions
            )
    finally:
        await app.aclose()
