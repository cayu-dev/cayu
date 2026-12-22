"""Approval recovery without its task store must not consume a task's paused round."""

from contextlib import aclosing

import pytest
from tests.core.test_sleep_until import _StableScriptedProvider
from tests.core.test_tool_approval_profile_adoption import _approve, _AskFirst, _collect
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRecoveryOutcome, ToolApprovalRecoveryRequest
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore, TaskClaimLost, TaskCreate, TaskStatus


@pytest.mark.anyio
@pytest.mark.parametrize("detached_first", [False, True])
async def test_manual_approval_recovery_needs_attached_task_before_closure(detached_first):
    store, tasks = InMemorySessionStore(), InMemoryTaskStore()
    tool = PureRecordingTool()
    provider = _StableScriptedProvider(
        [
            [
                ModelStreamEvent.tool_call(id="work", name="side_effect", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()],
        ]
    )

    def build(task_store):
        app = CayuApp(session_store=store, task_store=task_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"), tools=[tool], tool_policy=policy
        )
        return app

    policy = _AskFirst()
    app, detached = build(tasks), build(None)
    try:
        sid = "bug-report"
        task = await tasks.create_task(TaskCreate(type="job"))
        paused = await _collect(
            app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=sid,
                    task_id=task.id,
                    messages=[Message.text("user", "do the work")],
                )
            )
        )
        gate = next(e.payload for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        approval = _approve(gate)
        async with aclosing(app.resolve_tool_approval(approval)) as stream:
            async for event in stream:
                if event.type is EventType.TOOL_CALL_STARTED:
                    break
        assert event.type is EventType.TOOL_CALL_STARTED
        before = await store.load_checkpoint(sid)
        assert before["pending_tool_approval"]["task_id"] == task.id
        recovery = ToolApprovalRecoveryRequest(
            session_id=sid,
            approval_id=approval.approval_id,
            tool_round_id=approval.tool_round_id,
            tool_call_id=approval.tool_call_id,
            outcome=ToolApprovalRecoveryOutcome.FAILED,
            message="verified not executed",
        )
        if detached_first:
            with pytest.raises((RuntimeError, TaskClaimLost)) as failed:
                await _collect(detached.recover_tool_approval(recovery))
            assert (await tasks.load_task(task.id)).status is TaskStatus.RUNNING
            checkpoint = await store.load_checkpoint(sid)
            close = await store.load_runtime_publication_receipt(
                sid, "approval-close:" + before["pending_tool_approval"]["approval_id"]
            )
            assert close is None, (str(failed.value), "pending_tool_approval" in checkpoint)
            assert checkpoint["pending_tool_approval"] == before["pending_tool_approval"]
        completed = await _collect(app.recover_tool_approval(recovery))
        assert completed[-1].type is EventType.SESSION_COMPLETED
        assert (await tasks.load_task(task.id)).status is TaskStatus.COMPLETED
    finally:
        await detached.aclose()
        await app.aclose()
