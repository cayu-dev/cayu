"""One process of ``test_tool_call_once``: ask for the call, and maybe die at a chosen point."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from cayu import AgentSpec, CayuApp
from cayu.events import EventType
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime._tool_call_proposals import ToolCallProposalProvider
from cayu.sessions import IncompleteSessionRecoveryRequest, SessionStatus
from cayu.sessions._tool_call_proposal_record import HeldToolCall
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import ToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult

folder, effect, dies_at = Path(sys.argv[1]), ToolEffect(sys.argv[2]), sys.argv[3]
held = {"_held": HeldToolCall()} if "held" in sys.argv[4:] else {}
sent = folder / "sent"


def die(point: str) -> None:
    if dies_at == point:
        os._exit(9)


class SendMail(Tool):
    spec = ToolSpec(
        name="send_mail",
        description="Send one email.",
        input_schema={"type": "object", "properties": {"to": {"type": "string"}}},
        effect=effect,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:once:send-mail", behavior_version="1", implementation_version="1"
        ),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        with sent.open("a") as mailbox:
            mailbox.write(f"{ctx.idempotency_key}\n")
        die("effect")
        return ToolResult(content="Sent.", structured={"message_id": "msg-1"})


class Allow(ToolPolicy):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:once:allow", behavior_version="1", implementation_version="1"
    )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        die("policy")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


def die_around_the_steps() -> None:
    stream = ToolCallProposalProvider.stream

    async def dying(self, request):
        die("first_step")
        if any(part.type == "tool_result" for m in request.messages for part in m.content):
            die("result")
        async for event in stream(self, request):
            yield event

    ToolCallProposalProvider.stream = dying


def die_around_the_records() -> None:
    publish = SQLiteSessionStore.replace_initial_transcript_messages
    release = SQLiteSessionStore.release_session_invocation
    transition = SQLiteSessionStore.transition_status_and_checkpoint

    async def dying_publish(self, *args, **kwargs):
        die("setup")
        return await publish(self, *args, **kwargs)

    async def dying_transition(self, *args, **kwargs):
        session = await transition(self, *args, **kwargs)
        if kwargs["to_status"] is SessionStatus.INTERRUPTING:
            die("interrupting")
        return session

    async def dying_release(self, *args, **kwargs):
        die("unreleased")
        return await release(self, *args, **kwargs)

    SQLiteSessionStore.release_session_invocation = dying_release
    SQLiteSessionStore.replace_initial_transcript_messages = dying_publish
    SQLiteSessionStore.transition_status_and_checkpoint = dying_transition


async def main() -> None:
    app = CayuApp(session_store=SQLiteSessionStore(folder / "sessions.db"), enable_logging=False)
    app.register_agent(
        AgentSpec(name="mailer", model="unused", system_prompt="You send mail."),
        tools=[SendMail()],
        tool_policy=Allow(),
    )
    resume = app.resume

    async def dying_resume(request):
        async for event in resume(request):
            yield event
            if event.type == EventType.SESSION_INTERRUPTED:
                die("takeover")

    app.resume = dying_resume  # type: ignore[method-assign]
    die_around_the_steps()
    die_around_the_records()
    if dies_at == "swept":
        # What an application's own recovery does when it starts before anyone asks again.
        await app.recover_incomplete_session(IncompleteSessionRecoveryRequest(session_id="mail-1"))
    outcome = await app.run_tool_call_once(
        "mailer", "send_mail", {"to": "a@example.test"}, session_id="mail-1", **held
    )
    session = await app.session_store.load("mail-1")
    keys = sent.read_text().split() if sent.exists() else []
    print(
        json.dumps(
            {
                "status": outcome.status.value,
                "message_id": (outcome.result.structured or {}).get("message_id")
                if outcome.result
                else None,
                "session": session.status.value,
                "epoch": session.run_epoch,
                "requests": len(keys),
                "keys": len(set(keys)),
            }
        )
    )


asyncio.run(main())
