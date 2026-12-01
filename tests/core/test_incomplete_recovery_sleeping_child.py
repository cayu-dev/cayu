"""A sleeping foreground child is still durable work, not a lost outcome."""

from datetime import UTC, datetime

import pytest
from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.core.test_session_abandonment import _resolve_gate
from tests.core.test_sleep_until import _Clock

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import SessionWakeOutcome, deliver_session_wake
from cayu.tools import SleepUntilTool, UserInputTool
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("parent_gate", ["approval", "input"])
@pytest.mark.parametrize("abandon", [False, True], ids=["control", "abandon"])
async def test_abandonment_preserves_a_gated_parent_waiting_on_a_child_wake(parent_gate, abandon):
    clock = _Clock(datetime.now(UTC))
    sessions = InMemorySessionStore(ownership_clock=clock)
    tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
    calls = [
        ModelStreamEvent.tool_call(
            id="spawn", name="subagent", arguments={"agent": "child", "task": "wait"}
        )
    ]
    if parent_gate == "input":
        calls.insert(
            0,
            ModelStreamEvent.tool_call(
                id="input", name="ask_user", arguments={"question": "Start?"}
            ),
        )
    provider = _Provider(
        [
            [*calls, ModelStreamEvent.completed()],
            [
                ModelStreamEvent.tool_call(
                    id="sleep", name="sleep_until", arguments={"duration_seconds": 30}
                ),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("child woke"), ModelStreamEvent.completed()],
            [ModelStreamEvent.text_delta("parent finished"), ModelStreamEvent.completed()],
        ]
    )
    app = CayuApp(session_store=sessions, task_store=tasks, clock=clock, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="parent", model="test"),
        tools=[
            SubagentTool(
                app,
                agents={"child": SubagentSpec(agent_name="child")},
                execution_profile_identity=_identity("abandon-sleeping-child"),
            ),
            UserInputTool(),
        ],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["subagent"])
        if parent_gate == "approval"
        else None,
    )
    app.register_agent(AgentSpec(name="child", model="test"), tools=[SleepUntilTool()])
    try:
        _ = [
            event
            async for event in app.run(
                RunRequest(
                    session_id="parent", agent_name="parent", messages=[Message.text("user", "go")]
                )
            )
        ]
        await _resolve_gate(app, sessions, "parent")
        [child] = (await sessions.list_sessions(SessionQuery(parent_session_id="parent"))).sessions
        wake = (await sessions.load_checkpoint(child.id))["pending_wake"]["continuation"]
        assert child.status is SessionStatus.INTERRUPTED
        before = await sessions.load_checkpoint("parent")
        assert before["foreground_child_wait"]["child_action_kind"] == "wake"
        assert len(provider.requests) == 2

        if abandon:
            result = await app.abandon_session("parent")
            assert IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT not in result.actions, (
                result
            )
        assert (await sessions.load("parent")).status is SessionStatus.INTERRUPTED
        gate = "pending_tool_approval" if parent_gate == "approval" else "pending_user_input"
        assert (await sessions.load_checkpoint("parent"))[gate] == before[gate]
        clock.advance(30)
        assert (
            await deliver_session_wake(app, session_id=child.id, wake_id=wake["input_id"])
            is SessionWakeOutcome.CONTINUED
        )
        assert (await sessions.load("parent")).status is SessionStatus.COMPLETED
        assert len(provider.requests) == 4
    finally:
        await app.aclose()
