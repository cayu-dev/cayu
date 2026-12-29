"""What the model is told of a held call, for every way its record can stand.

Each row says what the words may claim: whether the tool ran, and whether making the call again
joins the first request or asks a person anew. The test checks both against what happened.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_held_tool_call_proposals import ARGS, SendMail, _identity
from tests.core.test_held_tool_calls import (
    MAIL,
    PerTool,
    _decide,
    calls,
    make_app,
    proposals,
    results,
    say,
    turn,
)

from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolCallProposalOutcome,
    ToolCallProposalStatus,
)
from cayu.budgets import RunLimits
from cayu.events import Event, EventType
from cayu.observability.hooks import (
    AfterToolCallDecision,
    BeforeToolCallDecision,
    RuntimeHook,
)
from cayu.runtime import _held_tool_calls
from cayu.runtime._held_tool_calls import (
    HeldCall,
    HeldCallRan,
    HeldCallStanding,
    _ran,
    _told,
    read_held_call,
)
from cayu.runtime._tool_call_once import run_tool_call_once
from cayu.runtime._tool_execution import APPROVED_ARGUMENTS_NOTICE
from cayu.tools.base import ToolContext, ToolResult
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult

CHANGED = {"to": "team@example.test"}
APPROVED = "A person approved this call, which waited as {id}"
AGAIN = "It had no effect. If you make it again, a person is asked again."
MAY_HAVE_RUN = (
    f"{APPROVED}. It was started and its result isn't recorded, so it may have run or may still "
    "run. Don't make this call again, and don't say that it was done."
)

# How the call stands: whether the tool ran, whether the same call joins it, and the words.
ROWS = {
    "waiting": (
        False,
        True,
        "Not run yet: this call waits for a person's approval as {id}. It runs once it is "
        "approved. Don't make this call again. Go on without its result, and don't say that it "
        "was done.",
    ),
    "approved, not started": (
        False,
        True,
        f"{APPROVED}. No start of it is recorded, so it hasn't run yet, but it still may. Don't "
        "make this call again. Go on without its result, and don't say that it was done.",
    ),
    # The start is stored before the hooks and the tool, so these two look the same.
    "started, tool not called": (False, True, MAY_HAVE_RUN),
    "broke off in the tool": (True, True, MAY_HAVE_RUN),
    "ran": (
        True,
        False,
        "A person approved this call and it ran, as {id}. Don't make this call again.",
    ),
    "failed in the tool": (
        True,
        False,
        f"{APPROVED}, but it did not succeed. It may still have had an effect, so find out "
        "before you make it again; a person is asked again then.",
    ),
    "a hook made its result an error": (
        True,
        False,
        f"{APPROVED}, but it did not succeed. It may still have had an effect, so find out "
        "before you make it again; a person is asked again then.",
    ),
    "skipped by a limit": (
        False,
        False,
        f"{APPROVED}, but it was skipped before it ran. {AGAIN}",
    ),
    "refused by a hook": (
        False,
        False,
        f"{APPROVED}, but it was refused before it ran. {AGAIN}",
    ),
    "closed while it waited": (
        False,
        False,
        f"Not run: the request to approve this call, {{id}}, was closed. {AGAIN}",
    ),
    "closed after the approval": (
        False,
        False,
        f"Not run: the request to approve this call, {{id}}, was closed. {AGAIN}",
    ),
    "closed after it broke off": (
        True,
        False,
        f"{APPROVED}. It ended without a result on record, so whether it ran isn't known. Don't "
        "make this call again, and don't say that it was done.",
    ),
    "denied": (
        False,
        False,
        "Not run: a person denied this call, which waited as {id}. Make it again only if "
        "something changed; a person is asked again then.",
    ),
    "expired": (
        False,
        False,
        f"Not run: nobody approved this call in time. It waited as {{id}}. {AGAIN}",
    ),
}
# Nobody approved these with other arguments.
UNCHANGED = {"waiting", "closed while it waited", "denied", "expired"}
USED = {"ran"}
NOT_USED = {"skipped by a limit", "refused by a hook", "closed after the approval"}
NOT_USED_NOTICE = (
    "A person changed this call's arguments before approving it, and it didn't run with theirs "
    "or with yours."
)
NEUTRAL_NOTICE = (
    "A person changed this call's arguments before approving it. If it ran, or still runs, it is "
    "with their arguments, not the ones you proposed."
)


class Mail(SendMail):
    def __init__(self, how: str) -> None:
        super().__init__()
        self.how = how

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.calls.append(args)
        if "broke off" in self.how:
            raise RuntimeError("Broke off.")
        return ToolResult(content="Sent.", is_error=self.how == "failed in the tool")


class Hook(RuntimeHook):
    execution_profile_identity = _identity("held-call-answers")

    def __init__(self, how: str) -> None:
        self.how = how

    async def before_tool_call(self, context) -> BeforeToolCallDecision | None:
        if self.how == "refused by a hook":
            return BeforeToolCallDecision(action="block", block_reason="Not now.")
        return None

    async def after_tool_call(self, context) -> AfterToolCallDecision | None:
        if self.how == "a hook made its result an error":
            result = ToolResult(content="Not good.", is_error=True)
            return AfterToolCallDecision(action="modify", modified_result=result)
        return None


class TwoHours(PerTool):
    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        decided = await super().authorize(request)
        decided.approval_expires_in_seconds = 7200
        return decided


@pytest.mark.parametrize(
    ("how", "changed"),
    [
        (how, changed)
        for how in ROWS
        for changed in (False, True)
        if not (changed and how in UNCHANGED)
    ],
)
def test_the_model_is_told_only_what_is_on_record(how, changed, monkeypatch) -> None:
    ran, joins, words = ROWS[how]
    now = [datetime.now(UTC)]
    tool = Mail(how)
    if how == "skipped by a limit":
        # It stands for any limit that ends the round of an approved call.
        def limited(*args, fields, **kwargs):
            limits = RunLimits(max_elapsed_seconds=600, scope="session")
            return run_tool_call_once(*args, fields={**fields, "limits": limits}, **kwargs)

        monkeypatch.setattr(_held_tool_calls, "run_tool_call_once", limited)

    async def scenario() -> None:
        app, _ = make_app(
            [calls(MAIL), say(), calls(MAIL), say()],
            [tool],
            policy=TwoHours(send_mail=ToolPolicyDecision.HOLD),
            clock=lambda: now[0],
            runtime_hooks=[Hook(how)],
        )
        await turn(app)
        [name] = await proposals(app)

        async def approve() -> None:
            waiting = await app.read_tool_call_proposal(name)
            assert waiting is not None
            if how == "skipped by a limit":
                now[0] += timedelta(hours=1)
            stops_at = {
                "approved, not started": EventType.SESSION_RESUMED,
                "closed after the approval": EventType.SESSION_RESUMED,
                "started, tool not called": EventType.TOOL_CALL_STARTED,
            }.get(how)
            request = ToolApprovalRequest(
                session_id=name,
                approval_id=waiting.approval_id,
                tool_round_id=waiting.tool_round_id,
                tool_call_id=waiting.tool_call_id,
                decision=ToolApprovalDecision.APPROVE,
                arguments=CHANGED if changed else None,
            )
            async with aclosing(app.resolve_tool_approval(request)) as stream:
                async for event in stream:
                    if event.type == stops_at:
                        break

        if how == "denied":
            await _decide(app, name, ToolApprovalDecision.DENY)
        elif how == "expired":
            now[0] += timedelta(hours=3)
        elif how not in UNCHANGED:
            await approve()
        if how.startswith("closed"):
            await app.close_session(name, reason="Not needed.")

        call = await read_held_call(app, name)
        assert call is not None
        told = _told(call).reason
        expected = words.format(id=name)
        if changed:
            notice = (
                APPROVED_ARGUMENTS_NOTICE
                if how in USED
                else NOT_USED_NOTICE
                if how in NOT_USED
                else NEUTRAL_NOTICE
            )
            expected = f"{notice}\n\n{expected}"
        assert told == expected
        assert tool.calls == ([CHANGED if changed else ARGS] if ran else [])

        if how == "skipped by a limit":
            now[0] = datetime.now(UTC)
        # The same call again: it joins and is told just this, or a person is asked anew.
        await turn(app, "Again.")
        again = await proposals(app)
        content = (await results(app))[-1].content
        if joins:
            assert again == [name] and expected in content
        else:
            assert len(again) == 2 and name not in content and "waits" in content
        assert len(tool.calls) == ran
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("executed", [False, None])
def test_only_a_failure_that_says_so_means_that_the_tool_was_not_called(executed) -> None:
    """Recovery writes ``executed: false`` for a call that it finds prepared and never invoked."""

    structured = {} if executed is None else {"executed": executed}
    result = {"content": "", "structured": structured, "artifacts": [], "is_error": True}
    events = [
        Event(type=EventType.TOOL_CALL_STARTED, session_id="held", payload={}),
        # A tool's own words don't count as the run's limit.
        Event(
            type=EventType.TOOL_CALL_FAILED,
            session_id="held",
            payload={"reason": "limit_reached", "result": result},
        ),
    ]
    outcome = ToolCallProposalOutcome(
        session_id="held", status=ToolCallProposalStatus.FAILED, decided_at=datetime.now(UTC)
    )
    ran = _ran(HeldCall(HeldCallStanding.SETTLED, outcome), events)
    assert ran is (HeldCallRan.MAYBE if executed is None else HeldCallRan.NEVER)
    told = _told(HeldCall(HeldCallStanding.SETTLED, outcome, ran)).reason
    assert ("skipped before it ran" in told) == (executed is False)
