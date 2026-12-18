"""Publishing a staged approval result does not require a second tool dispatch."""

import asyncio

from tests.core.test_session_finalization_approval_staged_effect import _SerialSideEffectTool
from tests.runtime.runtime_session_support import (
    _approval_pause_app,
    collect_events,
    collect_tool_approval_events,
)
from tests.runtime.runtime_tool_support import RequireApprovalPolicy

from cayu.approvals.tools import ToolApprovalRequest
from cayu.budgets.run_limits import RunLimits
from cayu.events import EventType
from cayu.messages import Message
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import RunRequest


class _FailFirstPublication(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    failed = False

    async def append_event(self, session_id, event):
        if not self.failed and event.type is EventType.TOOL_CALL_COMPLETED:
            self.failed = True
            raise OSError("temporary terminal append failure")
        return await super().append_event(session_id, event)


def test_approval_retry_does_not_charge_already_staged_tool_again():
    async def scenario():
        store = _FailFirstPublication()
        tool = _SerialSideEffectTool()
        app, provider = _approval_pause_app(store=store, tool=tool, policy=RequireApprovalPolicy())
        session_id = "retry-staged-count"
        try:
            initial = await collect_events(
                app,
                RunRequest(
                    session_id=session_id,
                    agent_name="assistant",
                    messages=[Message.text("user", "use the tool once")],
                    limits=RunLimits(max_tool_calls=1),
                ),
            )
            gate = next(e for e in initial if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
            request = ToolApprovalRequest(
                session_id=session_id,
                approval_id=gate.payload["approval_id"],
                tool_round_id=gate.payload["tool_round_id"],
                tool_call_id=gate.payload["tool_call_id"],
                decision="approve",
            )
            first = await collect_tool_approval_events(app, request)
            assert store.failed and first[-1].type is EventType.SESSION_INTERRUPTED
            checkpoint = await store.load_checkpoint(session_id)
            [stage] = checkpoint["pending_tool_round"]["staged_terminals"]
            assert stage["event"]["payload"]["result"]["content"] == "recorded"
            assert len(tool.calls) == 1

            retry = await collect_tool_approval_events(app, request)
            events = await store.load_events(session_id)
            assert sum(e.type is EventType.TOOL_CALL_STARTED for e in events) == 1
            assert sum(e.id == stage["event"]["id"] for e in events) == 1
            assert len(tool.calls) == 1
            limits = [e.payload for e in retry if e.type is EventType.SESSION_LIMIT_REACHED]
            assert not limits, [limit.get("message") for limit in limits]
            assert retry[-1].type is EventType.SESSION_COMPLETED
            assert len(provider.requests) == 2
        finally:
            await app.aclose()

    asyncio.run(scenario())
