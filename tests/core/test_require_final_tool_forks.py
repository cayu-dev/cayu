"""RequireFinalTool in an outside controller's forks.

A fork's tool capability ceiling usually leaves out the host agent's tools, so
an agent whose turns end through a final tool would otherwise remind and then
interrupt every fork. The policy is enforced only where the fork can call it.
"""

from __future__ import annotations

import asyncio

from tests.core.test_session_fork_overlays import (
    SUBJECT,
    ScriptedProvider,
    _calls,
    _completed,
    _controller_toolset,
    _drain,
    _fork_request,
    _host_app,
    _run_trunk,
    _text,
)

from cayu import EventType, Message, ResumeRequest
from cayu.runtime import RequireFinalTool
from cayu.sessions import InMemorySessionStore
from cayu.tools import ToolCapabilityCeiling

FINAL_TOOL = "post_journal"
CHILD = "final-tool-child"
REMINDER = f"You have not finished this turn. End it by calling one of: {FINAL_TOOL}."


def _run_fork(fork_batches, **fork_request):
    async def scenario():
        store = InMemorySessionStore()
        # The trunk ends its turn through the final tool, as the agent requires.
        provider = ScriptedProvider([_calls(FINAL_TOOL, {}), _completed("closed"), *fork_batches])
        toolset, _server = _controller_toolset()
        app, _journal = _host_app(
            store,
            provider,
            toolset=toolset,
            loop_policies=(RequireFinalTool([FINAL_TOOL]),),
            host_tools=(FINAL_TOOL,) if fork_request else None,
        )
        await _run_trunk(app)
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_fork_request(CHILD, **fork_request)))
        events = await _drain(
            controller.resume(
                ResumeRequest(session_id=CHILD, messages=[Message.text("user", "Investigate.")])
            )
        )
        trunk = await store.load("trunk")
        return events, await store.load(CHILD), await store.load_transcript(CHILD), trunk

    return asyncio.run(scenario())


def test_a_fork_without_the_final_tool_completes_with_its_answer() -> None:
    events, child, transcript, trunk = _run_fork([_completed("The variance is 3%.")])

    assert trunk.status.value == "completed"
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert child.status.value == "completed"
    assert _text(transcript[-1]) == "The variance is 3%."
    assert not [m for m in transcript if m.role == "user" and _text(m) == REMINDER]
    [decision] = [e for e in events if e.type == "custom.loop.before_stop.completed"]
    assert decision.payload["reason"] == "final tool not available"
    assert decision.payload["metadata"]["final_tool_available"] is False


def test_a_fork_that_holds_the_final_tool_must_still_call_it() -> None:
    events, child, transcript, _trunk = _run_fork(
        [_completed("first"), _completed("second"), _completed("third")],
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=(FINAL_TOOL,)),
    )

    assert child.status.value == "interrupted"
    assert len([m for m in transcript if m.role == "user" and _text(m) == REMINDER]) == 2
    selected = [e for e in events if e.type == "custom.loop.before_stop.selected"]
    assert [e.payload["action"] for e in selected] == ["continue", "continue", "interrupt"]
