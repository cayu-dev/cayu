"""Manual input recovery must not poison an already-staged tool result."""

import asyncio

import pytest
from tests.core.test_user_input import _ScriptedProvider
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalRecoveryOutcome
from cayu.approvals.user_input import UserInputRecoveryRequest, UserInputResponse
from cayu.events import EventType
from cayu.messages import Message
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import RunRequest
from cayu.tools.user_input import UserInputTool


class _LoseTerminalOnce(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self):
        super().__init__()
        self.failed = False

    async def append_events(self, session_id, events):
        if not self.failed and any(
            event.type is EventType.TOOL_CALL_COMPLETED
            and event.payload.get("tool_call_id") == "work"
            for event in events
        ):
            self.failed = True
            raise OSError("terminal write unavailable")
        return await super().append_events(session_id, events)


@pytest.mark.parametrize("manual_recovery", [False, True])
def test_staged_input_result_remains_resumable_after_manual_recovery(manual_recovery):
    async def scenario():
        store = _LoseTerminalOnce()
        tool = PureRecordingTool()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            _ScriptedProvider(
                [
                    ("work", "side_effect", {}),
                    ("question", "ask_user", {"question": "Go?"}),
                ]
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[UserInputTool(), tool],
        )
        try:
            initial = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="staged-input",
                        agent_name="assistant",
                        messages=[Message.text("user", "do the work")],
                    )
                )
            ]
            input_id = next(
                event.payload["input_id"]
                for event in initial
                if event.type is EventType.SESSION_AWAITING_USER_INPUT
            )
            answer = UserInputResponse(
                session_id="staged-input",
                input_id=input_id,
                answer="yes",
            )
            interrupted = [event async for event in app.resolve_user_input(answer)]
            assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
            assert store.failed and tool.calls == [{}]
            checkpoint = await store.load_checkpoint("staged-input")
            staged = checkpoint["pending_user_input"]["staged_terminals"]
            assert any(item["tool_call_id"] == "work" for item in staged)

            if manual_recovery:
                # The submitted result even agrees with the staged tool output.
                # Refusing an unnecessary recovery is fine; corrupting it is not.
                with pytest.raises(RuntimeError, match="staged terminal result"):
                    _ = [
                        event
                        async for event in app.recover_user_input(
                            UserInputRecoveryRequest(
                                session_id="staged-input",
                                input_id=input_id,
                                answer="yes",
                                tool_call_id="work",
                                outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                                message="recorded",
                            )
                        )
                    ]
                assert await store.load_checkpoint("staged-input") == checkpoint

            resumed = [event async for event in app.resolve_user_input(answer)]
            assert resumed[-1].type is EventType.SESSION_COMPLETED, resumed[-1].payload
            assert tool.calls == [{}]
        finally:
            await app.aclose()

    asyncio.run(scenario())
