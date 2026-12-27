"""A result that was published leaves the application's backlog, also after its hooks ran."""

import pytest
from tests.core.test_approval_lifecycle_execution_identities import _RecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.evals import ScriptedModelProvider
from cayu.observability.hooks import RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import ToolEffect


class _Fails(_RecordingTool):
    spec = _RecordingTool.spec.model_copy(
        update={"name": "fails", "effect": ToolEffect.IDEMPOTENT, "parallel_safe": False}
    )

    async def run(self, ctx, args):
        raise ConnectionError("no answer")


class _Observes(RuntimeHook):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="observes", behavior_version="1", implementation_version="1"
    )

    def __init__(self):
        self.seen = []

    async def after_tool_call(self, context):
        self.seen.append(context.tool_event.payload["tool_call_id"])


@pytest.mark.anyio
@pytest.mark.parametrize("approval", [True, False], ids=["approved", "without-approval"])
async def test_finished_rounds_leave_no_stage_behind(approval):
    rounds = 3
    turn = [
        ModelStreamEvent.tool_call(id="fails", name="fails", arguments={"value": "a"}),
        ModelStreamEvent.tool_call(
            id="external", name=_RecordingTool.spec.name, arguments={"value": "b"}
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]
    done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
    store, hook = InMemorySessionStore(), _Observes()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(ScriptedModelProvider([turn, done] * rounds), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[_Fails(), _RecordingTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy() if approval else None,
        runtime_hooks=[hook],
    )
    try:
        for index in range(rounds):
            session_id = f"round-{index}"
            request = RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "go")],
            )
            _ = [event async for event in app.run(request)]
            if approval:
                pending = (await store.load_checkpoint(session_id))["pending_tool_approval"]
                decision = ToolApprovalRequest(
                    session_id=session_id,
                    approval_id=pending["approval_id"],
                    tool_round_id=pending["tool_round_id"],
                    tool_call_id=pending["tool_call_id"],
                    decision=ToolApprovalDecision.APPROVE,
                )
                _ = [event async for event in app.resolve_tool_approval(decision)]
            assert (await store.load(session_id)).status is SessionStatus.COMPLETED
            failed = [
                event
                for event in await store.load_events(session_id)
                if event.type is EventType.TOOL_CALL_FAILED
            ]
            assert [event.payload["tool_call_id"] for event in failed] == ["fails"]
            assert hook.seen[-2:] == ["fails", "external"]
            status = app.tool_terminal_publication_status()
            assert (status.staged_count, status.staged_bytes) == (0, 0)
    finally:
        await app.aclose()
