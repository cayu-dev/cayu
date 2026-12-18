"""A parent pausing for a child must honor an accepted operator interruption."""

import asyncio

from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.runtime.operator_interrupt_support import OPERATOR_REASON, OperatorInterrupt

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRequest
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool


class _PauseStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    before_pause = None
    stop_committed = False

    async def transition_status(self, session_id, *, from_statuses, to_status):
        if (
            session_id == "parent"
            and to_status is SessionStatus.INTERRUPTED
            and self.before_pause is not None
            and "foreground_child_wait" in await self.load_checkpoint(session_id)
        ):
            commit, self.before_pause = self.before_pause, None
            await commit()
            self.stop_committed = True
        return await super().transition_status(
            session_id, from_statuses=from_statuses, to_status=to_status
        )


def _app(store):
    provider = _Provider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="delegate", name="subagent", arguments={"agent": "child", "task": "work"}
                ),
                ModelStreamEvent.completed(),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="ask", name="ask_user", arguments={"question": "Continue?"}
                ),
                ModelStreamEvent.completed(),
            ],
        ]
    )
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="parent", model="test"),
        tools=[
            SubagentTool(
                app,
                agents={"child": SubagentSpec(agent_name="child")},
                execution_profile_identity=_identity("delegation"),
            )
        ],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["subagent"]),
    )
    app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])
    return app


def test_parent_pause_keeps_committed_operator_interrupt():
    async def scenario():
        store = _PauseStore()
        worker, api = _app(store), _app(store)
        try:
            initial = [
                event
                async for event in worker.run(
                    RunRequest(
                        session_id="parent",
                        agent_name="parent",
                        messages=[Message.text("user", "go")],
                    )
                )
            ]
            approval = next(e for e in initial if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
            operator = OperatorInterrupt(api, store, session_id="parent")
            store.before_pause = operator.commit
            before = len(await store.load_events("parent"))
            request = ToolApprovalRequest(
                session_id="parent",
                approval_id=approval.payload["approval_id"],
                tool_round_id=approval.payload["tool_round_id"],
                tool_call_id=approval.payload["tool_call_id"],
                decision="approve",
            )
            resumed = [event async for event in worker.resolve_tool_approval(request)]
            await operator.settle()
            assert store.stop_committed
            events = (await store.load_events("parent"))[before:]
            stops = [e for e in events if e.type is EventType.SESSION_INTERRUPTED]
            assert [e.payload["interruption_type"] for e in stops] == ["operator_requested"]
            assert stops[0].payload["reason"] == OPERATOR_REASON
            assert resumed[-1].payload["interruption_type"] == "operator_requested"
            assert await worker.drain_background_interruptions(timeout_s=5)
            checkpoint = await store.load_checkpoint("parent")
            assert "pending_session_interrupt" not in checkpoint
            assert "pending_interruption_cascade" not in checkpoint
        finally:
            await worker.aclose()
            await api.aclose()

    asyncio.run(scenario())
