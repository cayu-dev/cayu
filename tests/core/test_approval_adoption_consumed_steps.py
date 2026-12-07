"""An accepted tighter step bound must settle the approved round normally."""

import asyncio

import pytest
from tests.core.test_run_limit_finish import ReadTool
from tests.core.test_tool_approval_profile_adoption import _AdoptExplicitRequests, _intent

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRequest
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult


class _SelectiveApproval(ToolPolicy):
    async def authorize(self, request):
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL
            if request.tool_call_id == "second"
            else ToolPolicyDecision.ALLOW
        )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("adopted_steps", [1, 2])
def test_adopted_step_limit_stops_after_consumed_round(backend, adopted_steps, tmp_path):
    async def scenario():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "sessions.db")
        )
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
        tool = ReadTool()
        app = CayuApp(
            session_store=store,
            execution_profile_policy=_AdoptExplicitRequests(),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake"),
            tools=[tool],
            tool_policy=_SelectiveApproval(),
        )
        try:
            initial = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="adopt-step-bound",
                        agent_name="assistant",
                        messages=[Message.text("user", "Read twice")],
                        max_steps=5,
                    )
                )
            ]
            approval = next(e for e in initial if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
            checkpoint_at_pause = await store.load_checkpoint("adopt-step-bound")
            private_approval_id = checkpoint_at_pause["pending_tool_approval"]["approval_id"]
            recovered = [
                event
                async for event in app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id="adopt-step-bound",
                        approval_id=approval.payload["approval_id"],
                        tool_round_id=approval.payload["tool_round_id"],
                        tool_call_id=approval.payload["tool_call_id"],
                        decision="approve",
                        max_steps=adopted_steps,
                        profile_adoption=_intent("lower-step-bound"),
                    )
                )
            ]
            assert any(
                e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                and e.payload["decision"] == "adopted"
                for e in recovered
            )
            assert tool.calls == 2
            assert len(provider.requests) == 2
            session = await store.load("adopt-step-bound")
            assert session.status is SessionStatus.INTERRUPTED
            terminal = next(e for e in recovered if e.type is EventType.SESSION_INTERRUPTED)
            assert terminal.payload.get("error") is None, terminal.payload.get("error")
            assert terminal.payload.get("limit") == "model_steps", terminal.payload
            checkpoint = await store.load_checkpoint(session.id)
            assert "pending_tool_approval" not in (checkpoint or {})
            assert (
                await store.load_runtime_publication_receipt(
                    session.id, f"approval-close:{private_approval_id}"
                )
                is not None
            )
        finally:
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
