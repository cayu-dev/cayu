"""One process of ``test_held_tool_calls``: a turn that holds a call, dying at a chosen point."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import aclosing
from pathlib import Path

from tests.core.test_held_tool_call_proposals import SendMail
from tests.core.test_held_tool_calls import MAIL, PerTool, ReadPage, calls, make_app, proposals, say
from tests.core.test_held_tool_calls import results as results_of

from cayu import Message
from cayu.events import EventType
from cayu.runtime import _held_tool_calls
from cayu.runtime._tool_call_proposals import ToolCallProposalProvider
from cayu.sessions import ResumeRequest, SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryRequest,
    IncompleteSessionsRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest, RunRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.policy import ToolPolicyDecision

folder, dies_at = Path(sys.argv[1]), sys.argv[2]


def die(point: str) -> None:
    if dies_at == point:
        os._exit(9)


def die_around_the_proposal() -> None:
    ask, stream = _held_tool_calls.run_tool_call_once, ToolCallProposalProvider.stream
    close = _held_tool_calls._close

    async def dying_ask(*args, **kwargs):
        die("planned")
        outcome = await ask(*args, **kwargs)
        die("waiting")
        return outcome

    async def dying_close(*args, **kwargs):
        die("replacing")
        closed = await close(*args, **kwargs)
        die("replaced")
        return closed

    async def dying_stream(self, request):
        die("asking")
        async for event in stream(self, request):
            yield event

    _held_tool_calls.run_tool_call_once = dying_ask
    _held_tool_calls._close = dying_close
    ToolCallProposalProvider.stream = dying_stream


async def main() -> None:
    store = SQLiteSessionStore(folder / "sessions.db")
    tool = SendMail()
    talk = await store.load("talk")
    repeats = dies_at in {"replacing", "replaced"}
    app, _ = make_app(
        [calls(MAIL, ("read_page", {})), say()] if talk is None or repeats else [say("Recovered.")],
        [tool, ReadPage()],
        store=store,
        policy=PerTool(send_mail=ToolPolicyDecision.HOLD),
    )
    die_around_the_proposal()
    message = [Message.text("user", "Write to a.")]
    if talk is None:
        stream = app.run(RunRequest(agent_name="mailer", session_id="talk", messages=message))
    else:
        if repeats:
            # Its session stopped, so the same call made again replaces it.
            [name] = await proposals(app)
            async for _ in app.interrupt_session(InterruptSessionRequest(session_id=name)):
                pass
        if dies_at == "sweep":
            await app.recover_incomplete_sessions(
                IncompleteSessionsRecoveryRequest(
                    statuses={SessionStatus.RUNNING}, inactive_for_seconds=0
                )
            )
            talk = await store.load("talk")
            assert talk is not None and talk.status is not SessionStatus.RUNNING
        if talk.status is SessionStatus.RUNNING:
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="talk")
            )
        stream = app.resume(ResumeRequest(session_id="talk", messages=message))
    async with aclosing(stream) as events:
        ended = [event async for event in events]
    waiting = await proposals(app)
    outcomes = [await app.read_tool_call_proposal(name) for name in waiting]
    blocked = [
        event
        for event in await store.load_events("talk")
        if event.type == EventType.TOOL_CALL_BLOCKED
    ]
    mail = [part for part in await results_of(app) if part.tool_name == "send_mail"]
    print(
        json.dumps(
            {
                "ended": ended[-1].type,
                "proposals": [outcome.status.value for outcome in outcomes if outcome],
                "named": [name in part.content for name in waiting for part in mail],
                "denied_by": [event.payload.get("denied_by") for event in blocked],
                "ran": len(tool.calls),
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
