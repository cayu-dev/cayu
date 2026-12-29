"""The route report of a tool that plans runs, held to what the runtime makes of its calls.

One table: what the policy decides for the call, by what it decides for the run the call plans,
by whether the call can be held. Each cell is compared with a conversation that makes the call,
once with the run planned and once without.
"""

from __future__ import annotations

import asyncio
from itertools import product
from typing import Any

import pytest
from tests.core.test_held_tool_calls import calls, make_app, say, turn

from cayu import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.events import EventType
from cayu.runtime import describe_tool_routes
from cayu.runtime._held_tool_calls import can_be_held
from cayu.runtime._runtime_records import ToolCallRequest
from cayu.runtime._tool_invocation.admission import ToolInvocationAdmission
from cayu.tools import (
    AllowAllToolPolicy,
    EveryCallRule,
    ParameterConstrainedToolPolicy,
    PlannedToolRun,
    RequiredFieldRule,
    ToolPolicyDecision,
    ToolPolicyRouter,
)
from cayu.vaults.redaction import SecretRedactor

DECISIONS = {
    "allow": None,
    "ask": ToolPolicyDecision.REQUIRE_APPROVAL,
    "hold": ToolPolicyDecision.HOLD,
    "deny": ToolPolicyDecision.DENY,
}
# Two more ways for the run to be decided: the tool's own reason to ask, and a rule that
# refuses the run its call plans, though it lets others ask.
RUNS = (*DECISIONS, "reason", "refused")


class _Inner(Tool):
    runs_in_place = True
    spec = ToolSpec(name="inner", effect=ToolEffect.NONE, input_schema={"type": "object"})

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _Outer(Tool):
    spec = ToolSpec(
        name="outer",
        effect=ToolEffect.NONE,
        input_schema={"type": "object"},
        max_terminal_payload_bytes=1024,
    )

    def __init__(self, inner: Tool, *, anywhere: bool, plans: bool) -> None:
        self.runs_tools = (inner,)
        self.runs_in_any_session = anywhere
        self.plans = plans

    async def planned_runs(self, args):
        return [PlannedToolRun("inner", {}, "home")] if self.plans else []

    async def run(self, ctx, args):
        return ToolResult(content="ok")


def _policy(decision: str, gate: str, seconds: float, tool: str):
    if decision in ("allow", "reason"):
        return AllowAllToolPolicy()
    rules = [EveryCallRule()]
    if decision == "refused":
        rules, decision = [RequiredFieldRule("to"), *rules], "ask"
    asks = {} if decision == "deny" else {"approval_gate": gate, "expires_in_seconds": seconds}
    return ParameterConstrainedToolPolicy({tool: rules}, decision=DECISIONS[decision], **asks)


async def _call(outer: str, inner: str, *, anywhere: bool, plans: bool) -> tuple[Any, str, Any]:
    """The report's route, what a conversation made of the call, and its policy result."""

    runs = _Inner()
    if inner == "reason":
        runs.approval_reason = "Runs a command."
    policy = ToolPolicyRouter(
        {"outer": _policy(outer, "o", 60, "outer"), "inner": _policy(inner, "i", 30, "inner")},
        default=AllowAllToolPolicy(),
    )
    tool = _Outer(runs, anywhere=anywhere, plans=plans)
    app, _ = make_app([calls(("outer", {})), say()], [tool], policy=policy)
    [route] = describe_tool_routes(app)[0].tools
    happened = []
    for event in await turn(app):
        if event.type is EventType.TOOL_CALL_COMPLETED:
            happened.append("runs")
        elif event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED:
            happened.append("asks")
        elif event.type is EventType.TOOL_CALL_BLOCKED:
            happened.append("holds" if event.payload["denied_by"] == "held" else "denied")
    assert len(happened) == 1, happened
    [became] = happened

    # The gate and the time limit, from the admission that decided the call.
    registration = app._agent_registry.registrations["mailer"]
    session = await app.session_store.load("talk")
    call = ToolCallRequest(id="again", name="outer", arguments={})
    services: dict[str, Any] = {"session_store": app.session_store, "event_writer": None}
    result = await ToolInvocationAdmission(
        **services, secret_redactor=SecretRedactor(), clock=None
    ).authorize(
        session=session,
        registered_agent=registration,
        registered_environment=None,
        tool_call=call,
        request_metadata={},
        may_hold=can_be_held(session, registration, call),
    )
    assert result.decision is {
        "runs": ToolPolicyDecision.ALLOW,
        "asks": ToolPolicyDecision.REQUIRE_APPROVAL,
        "holds": ToolPolicyDecision.HOLD,
        "denied": ToolPolicyDecision.DENY,
    }.get(became)
    await app.aclose()
    return route, became, result


def _expected(outer: str, inner: str, anywhere: bool) -> tuple[Any, Any, Any]:
    """``always_waits``, ``approval_gates`` and ``held_approval_gates``; ``None``: unknown."""

    if not anywhere:
        # What would be held asks in the conversation.
        outer, inner = ("ask" if name == "hold" else name for name in (outer, inner))
    if outer == "deny":
        return False, (), ()
    if outer == "allow":
        if inner in ("allow", "deny"):
            return False, (), ()
        return False, None, None if inner == "hold" else ()
    if inner in ("deny", "refused"):
        # A call that plans the run asks nobody.
        return True, None, None if outer == "hold" else ()
    if outer == "hold" and inner in ("ask", "reason"):
        # It asks in the conversation, at the run's gate, when it plans the run.
        return True, None, None
    return True, ("o",), ("o",) if outer == "hold" else ()


@pytest.mark.parametrize("anywhere", (True, False), ids=("can_be_held", "never_held"))
@pytest.mark.parametrize(("outer", "inner"), product(DECISIONS, RUNS))
def test_the_report_agrees_with_the_runtime(outer, inner, anywhere) -> None:
    async def scenario() -> None:
        for plans in (True, False):
            route, became, result = await _call(outer, inner, anywhere=anywhere, plans=plans)
            assert (
                route.always_waits,
                route.approval_gates,
                route.held_approval_gates,
            ) == _expected(outer, inner, anywhere)
            waits = became in ("asks", "holds")
            gate = result.metadata.get("cayu:approval_gate")
            window = result.approval_expires_in_seconds
            # What the report knows is what happened.
            for said, happened in (
                (route.approval_gates, (gate,) if waits else ()),
                (route.held_approval_gates, (gate,) if became == "holds" else ()),
                (route.approval_expires_in_seconds, (window,) if waits and window else ()),
            ):
                assert said is None or said == happened, (plans, became, said, happened)
            assert route.always_waits is not True or became != "runs"
            if route.always_waits is False:
                # Then only a run that the tool plans can make the call wait.
                assert not waits or (plans and outer == "allow")

    asyncio.run(scenario())
