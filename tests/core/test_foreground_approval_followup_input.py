"""A completed delegated approval does not retain ownership of a later input round."""

import asyncio

import pytest
from tests.core.test_foreground_subagent_recovery import _identity, _Provider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("first_gate", ["approval", "input"])
def test_completed_child_gate_does_not_block_the_next_parent_input(tmp_path, backend, first_gate):
    asyncio.run(_scenario(tmp_path, backend, first_gate))


async def _scenario(tmp_path, backend, first_gate):
    store = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "parent-input.sqlite")
    )
    parent_calls = [
        ModelStreamEvent.tool_call(
            id="delegate", name="subagent", arguments={"agent": "child", "task": "work"}
        )
    ]
    if first_gate == "input":
        parent_calls.insert(
            0,
            ModelStreamEvent.tool_call(
                id="start", name="ask_user", arguments={"question": "Start?"}
            ),
        )
    provider = _Provider(
        [
            [*parent_calls, ModelStreamEvent.completed()],
            [
                ModelStreamEvent.tool_call(
                    id="child-question", name="ask_user", arguments={"question": "Continue?"}
                ),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("child done"), ModelStreamEvent.completed()],
            [
                ModelStreamEvent.tool_call(
                    id="finish", name="ask_user", arguments={"question": "Finish?"}
                ),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("parent done"), ModelStreamEvent.completed()],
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
                execution_profile_identity=_identity("subsequent-parent-input"),
            ),
            UserInputTool(),
        ],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["subagent"])
        if first_gate == "approval"
        else None,
    )
    app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])

    async def drain(stream):
        return [event async for event in stream]

    async def answer(session_id):
        checkpoint = await store.load_checkpoint(session_id)
        return await drain(
            app.resolve_user_input(
                UserInputResponse(
                    session_id=session_id,
                    input_id=checkpoint["pending_user_input"]["input_id"],
                    answer="yes",
                )
            )
        )

    try:
        initial = await drain(
            app.run(
                RunRequest(
                    session_id="parent",
                    agent_name="parent",
                    messages=[Message.text("user", "go")],
                )
            )
        )
        if first_gate == "approval":
            approval = next(e for e in initial if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
            resumed = await drain(
                app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id="parent",
                        approval_id=approval.payload["approval_id"],
                        tool_round_id=approval.payload["tool_round_id"],
                        tool_call_id=approval.payload["tool_call_id"],
                        decision="approve",
                    )
                )
            )
        else:
            resumed = await answer("parent")
        assert any(e.payload.get("interruption_type") == "waiting_on_child_action" for e in resumed)
        [child] = (await store.list_sessions(SessionQuery(parent_session_id="parent"))).sessions
        await answer(child.id)
        assert (await store.load(child.id)).status is SessionStatus.COMPLETED
        assert len(provider.requests) == 4
        checkpoint = await store.load_checkpoint("parent")
        assert checkpoint["pending_user_input"]["tool_call_id"] == "finish"
        final = await answer("parent")
        assert (await store.load("parent")).status is SessionStatus.COMPLETED, [
            (str(e.type), e.payload) for e in final if e.type is EventType.SESSION_INTERRUPTED
        ]
        assert len(provider.requests) == 5
    finally:
        await app.aclose()
        if isinstance(store, SQLiteSessionStore):
            await store.close()
