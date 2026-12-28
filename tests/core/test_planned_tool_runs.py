"""``Tool.planned_runs``: a person approves a call together with the runs it will make."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.core.test_tool_approval_profile_adoption import _AdoptExplicitRequests, _intent
from tests.core.test_tool_runs import Decide, Probe, Wrap

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import (
    PendingToolApprovalEventView,
    ToolApprovalArgumentsRefused,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.events import Event
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.runtime import describe_tool_routes
from cayu.server import ServerConfig, create_server
from cayu.storage import SQLiteSessionStore
from cayu.tools import (
    PlannedToolRun,
    TaintAwareToolPolicy,
    ToolContext,
    ToolEffect,
    ToolPlace,
    ToolPolicyDecision,
    ToolPolicyResult,
    ToolResult,
    UserInputTool,
)
from cayu.workspaces import LocalWorkspace

PLAN = (PlannedToolRun("probe", {"argv": ["make", "test"]}, "copy"),)
ASK, ALLOW, DENY = (
    ToolPolicyDecision.REQUIRE_APPROVAL,
    ToolPolicyDecision.ALLOW,
    ToolPolicyDecision.DENY,
)


class Planner(Wrap):
    """The outer tool; ``plan`` answers its ``planned_runs``."""

    def __init__(self, plan: Any, body: Any, *inner: Any) -> None:
        super().__init__(body, inner or (Probe(),), ToolEffect.EXTERNAL)
        self.plan = plan

    async def planned_runs(self, args: dict[str, Any]) -> Any:
        answer = self.plan(args) if callable(self.plan) else self.plan
        return await answer if asyncio.iscoroutine(answer) else answer


async def _make(wrap: Wrap, ctx: ToolContext) -> ToolResult:
    """Make the run that ``PLAN`` names."""

    wrap.seen.append(await ctx.tools.run("probe", {"argv": ["make", "test"]}, at=wrap.place))
    return ToolResult(content="ok")


def _asks_in_places(request: Any) -> ToolPolicyDecision:
    return ALLOW if request.place is None else ASK


class Setup:
    def __init__(self, root: Path, tool: Planner, **options: Any) -> None:
        for name in ("home", "place"):
            (root / name).mkdir(exist_ok=True)
        self.tool = tool
        tool.place = ToolPlace("copy", LocalWorkspace(root / "place"), LocalRunner(root / "place"))
        self.policy = options.pop("policy", None) or Decide(_asks_in_places)
        beside, more = options.pop("beside", ()), options.pop("more_tools", ())
        self.app = CayuApp(enable_logging=False, config=options.pop("config", None), **options)
        call = [
            ModelStreamEvent.tool_call(id="c0", name="candidate", arguments={"part": "a"}),
            *beside,
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        self.app.register_provider(ScriptedModelProvider([call, done]), default=True)
        self.app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                workspace=LocalWorkspace(root / "home"),
                runner=LocalRunner(root / "home"),
            ),
            default=True,
        )
        self.app.register_agent(
            AgentSpec(name="a", model="scripted-model"),
            tools=[tool, *more],
            tool_policy=self.policy,
        )

    async def start(self) -> list[Event]:
        request = RunRequest(agent_name="a", session_id="s", messages=[Message.text("user", "go")])
        return [event async for event in self.app.run(request)]

    async def decide(self, events: list[Event], **options: Any) -> list[Event]:
        [asked] = [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
        request = ToolApprovalRequest(
            session_id="s",
            approval_id=asked.payload["approval_id"],
            tool_round_id=asked.payload["tool_round_id"],
            tool_call_id="c0",
            decision=options.pop("decision", ToolApprovalDecision.APPROVE),
            **options,
        )
        return [event async for event in self.app.resolve_tool_approval(request)]


def _terminal(events: list[Event]) -> Event:
    [event] = [
        e
        for e in events
        if e.tool_name == "candidate"
        and e.type
        in {
            EventType.TOOL_CALL_COMPLETED,
            EventType.TOOL_CALL_FAILED,
            EventType.TOOL_CALL_BLOCKED,
        }
    ]
    return event


class PrivateProbe(Probe):
    _publish_arguments = False


class Quotes(Decide):
    """Asks about every planned run and repeats its arguments in what it says."""

    async def authorize(self, request: Any) -> ToolPolicyResult:
        decided = await super().authorize(request)
        if decided.decision is ALLOW:
            return decided
        argv = request.arguments["argv"]
        return ToolPolicyResult(
            decision=decided.decision, reason=f"It wants {argv}.", metadata={"argv": argv}
        )


def _run(root: Path, tool: Planner, then: Callable[..., Any], **options: Any) -> Any:
    async def scenario() -> Any:
        setup = Setup(root, tool, **options)
        return await then(setup, await setup.start())

    return asyncio.run(scenario())


def test_the_call_waits_with_its_plan_and_the_approval_covers_the_run(tmp_path: Path) -> None:
    probe = Probe()
    tool = Planner(PLAN, _make, probe)

    async def then(setup: Setup, events: list[Event]) -> None:
        [asked] = [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
        assert probe.contexts == [] and not setup.tool.seen
        [asked] = [
            event
            for event in await setup.app.session_store.load_events("s")
            if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        ]
        view = PendingToolApprovalEventView.from_event(asked)
        [planned] = view.tool_calls[0].planned_runs
        assert (planned.tool_name, planned.place, planned.key) == ("probe", "copy", "run")
        # The event leaves arguments out, a planned run's as well as the call's.
        assert planned.arguments is None and "make" not in str(asked.payload)
        [action] = (await setup.app.session_store.query_pending_actions()).actions
        [call] = action.approval_calls
        assert [(run.tool_name, run.place, run.needs_approval) for run in call.planned_runs] == [
            ("probe", "copy", True)
        ]
        resumed = await setup.decide(events)
        assert not setup.tool.seen[0].is_error and len(probe.contexts) == 1
        terminal = _terminal(resumed)
        assert terminal.type is EventType.TOOL_CALL_COMPLETED
        assert "approved_runs_not_made" not in terminal.payload

    _run(tmp_path, tool, then)


def test_a_denied_call_makes_no_run(tmp_path: Path) -> None:
    probe = Probe()

    async def then(setup: Setup, events: list[Event]) -> None:
        await setup.decide(events, decision=ToolApprovalDecision.DENY)
        assert probe.contexts == []

    _run(tmp_path, Planner(PLAN, _make, probe), then)


@pytest.mark.parametrize(
    "other",
    [
        {"arguments": {"argv": ["make", "install"]}},
        {"key": "again"},
        {"place": "elsewhere"},
    ],
)
def test_the_approval_covers_exactly_the_planned_run(tmp_path: Path, other: Any) -> None:
    probe = Probe()

    async def make_another(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        place = wrap.place
        if "place" in other:
            place = ToolPlace(other["place"], place.workspace, place.runner)
        wrap.seen.append(
            await ctx.tools.run(
                "probe",
                other.get("arguments", {"argv": ["make", "test"]}),
                at=place,
                key=other.get("key", "run"),
            )
        )
        return ToolResult(content="ok")

    async def then(setup: Setup, events: list[Event]) -> None:
        await setup.decide(events)
        assert setup.tool.seen[0].is_error and probe.contexts == []
        assert "planned_runs" in setup.tool.seen[0].content

    _run(tmp_path, Planner(PLAN, make_another, probe), then)


def test_a_run_never_made_is_named_and_is_no_error(tmp_path: Path) -> None:
    async def nothing(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        return ToolResult(content="ok")

    async def then(setup: Setup, events: list[Event]) -> None:
        terminal = _terminal(await setup.decide(events))
        assert terminal.type is EventType.TOOL_CALL_COMPLETED
        assert terminal.payload["approved_runs_not_made"] == [
            {"key": "run", "place": "copy", "tool": "probe"}
        ]

    _run(tmp_path, Planner(PLAN, nothing), then)


def test_another_run_under_the_planned_key_leaves_the_approved_one_unmade(tmp_path: Path) -> None:
    async def install(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        result = await ctx.tools.run("probe", {"argv": ["make", "install"]}, at=wrap.place)
        assert result.is_error
        return ToolResult(content="ok")

    async def then(setup: Setup, events: list[Event]) -> None:
        terminal = _terminal(await setup.decide(events))
        assert terminal.payload["approved_runs_not_made"] == [
            {"key": "run", "place": "copy", "tool": "probe"}
        ]

    _run(tmp_path, Planner(PLAN, install), then)


@pytest.mark.parametrize("policy", [None, Quotes(_asks_in_places)])
@pytest.mark.parametrize("same", [True, False])
def test_a_new_build_runs_the_approved_plan_and_no_other(
    tmp_path: Path, same: bool, policy: Any
) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        first = Setup(tmp_path, Planner(PLAN, _make), session_store=store, policy=policy)
        events = await first.start()
        await first.app.aclose()
        probe = Probe()
        changed = (PlannedToolRun("probe", {"argv": ["make", "install"]}, "copy"),)
        second = Setup(
            tmp_path,
            Planner(PLAN if same else changed, _make, probe),
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            execution_profile_policy=_AdoptExplicitRequests(),
            policy=policy,
        )
        terminal = _terminal(await second.decide(events, profile_adoption=_intent()))
        assert len(probe.contexts) == same
        assert (terminal.type is EventType.TOOL_CALL_COMPLETED) is same
        assert same or "Make the call again" in terminal.payload["reason"]
        await second.app.aclose()

    asyncio.run(scenario())


def test_another_plan_after_the_approval_asks_again(tmp_path: Path) -> None:
    probe = Probe()
    tool = Planner(PLAN, _make, probe)

    async def then(setup: Setup, events: list[Event]) -> None:
        tool.plan = (PlannedToolRun("probe", {"argv": ["make", "install"]}, "copy"),)
        terminal = _terminal(await setup.decide(events))
        assert terminal.type is EventType.TOOL_CALL_BLOCKED
        assert "Make the call again" in terminal.payload["reason"]
        assert probe.contexts == [] and not tool.seen

    _run(tmp_path, tool, then)


def _raises(args: dict[str, Any]) -> Any:
    raise ValueError("private detail")


async def _slow(args: dict[str, Any]) -> Any:
    await asyncio.sleep(60)


@pytest.mark.parametrize(
    ("plan", "said"),
    [
        (_raises, "raised ValueError"),
        ((PlannedToolRun("unknown", {}, "copy"),), "not in runs_tools"),
        (PLAN * 2, "one key twice"),
        (("probe",), "PlannedToolRun instances"),
        (None, "PlannedToolRun instances"),
        (_slow, "longer than a call may take"),
    ],
)
def test_a_plan_that_cannot_be_used_refuses_the_call_before_anyone_is_asked(
    tmp_path: Path, plan: Any, said: str
) -> None:
    probe = Probe()
    tool = Planner(plan, _make, probe)

    async def then(setup: Setup, events: list[Event]) -> None:
        assert not [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
        terminal = _terminal(events)
        assert terminal.type is EventType.TOOL_CALL_BLOCKED
        assert said in terminal.payload["reason"]
        assert "private detail" not in str([e.payload for e in events])
        assert probe.contexts == [] and not tool.seen

    config = CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=1))
    _run(tmp_path, tool, then, config=config)


def test_a_plan_of_a_tool_that_declares_no_inner_tools_refuses_the_call(tmp_path: Path) -> None:
    tool = Planner(PLAN, _make)
    tool.runs_tools = ()

    async def then(setup: Setup, events: list[Event]) -> None:
        terminal = _terminal(events)
        assert terminal.type is EventType.TOOL_CALL_BLOCKED
        assert "not in runs_tools" in terminal.payload["reason"]

    _run(tmp_path, tool, then)


def test_the_strongest_answer_decides_and_a_denied_run_asks_nobody(tmp_path: Path) -> None:
    policy = Decide(lambda request: ASK if request.place is None else DENY)

    async def then(setup: Setup, events: list[Event]) -> None:
        assert not [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
        assert _terminal(events).type is EventType.TOOL_CALL_BLOCKED
        # The run was only asked about: a policy that counts calls can tell.
        [planned] = [request for request in policy.requests if request.place is not None]
        assert planned.metadata["cayu:dry_run"] is True and planned.workspace_id is None

    _run(tmp_path, Planner(PLAN, _make), then, policy=policy)


def test_the_policy_can_still_deny_an_approved_run(tmp_path: Path) -> None:
    probe = Probe()
    answers = {"place": ASK}
    policy = Decide(lambda request: ALLOW if request.place is None else answers["place"])

    async def then(setup: Setup, events: list[Event]) -> None:
        answers["place"] = DENY
        await setup.decide(events)
        assert setup.tool.seen[0].is_error and probe.contexts == []

    _run(tmp_path, Planner(PLAN, _make, probe), then, policy=policy)


def test_an_inner_tools_own_approval_reason_makes_the_call_wait(tmp_path: Path) -> None:
    probe = Probe()
    probe.approval_reason = lambda args: f"Runs {args['argv'][0]}."

    async def then(setup: Setup, events: list[Event]) -> None:
        [action] = (await setup.app.session_store.query_pending_actions()).actions
        assert action.approval_calls[0].planned_runs[0].reason == "Runs make."
        await setup.decide(events)
        assert len(probe.contexts) == 1

    _run(tmp_path, Planner(PLAN, _make, probe), then, policy=Decide(lambda request: ALLOW))


def test_a_call_that_waits_for_its_plan_is_a_taint_source_for_its_round(tmp_path: Path) -> None:
    """The planned tool is the source, and one decision settles the whole round."""

    probe, sender = Probe(), Probe(name="sender")
    probe.approval_reason = "Runs a command."
    policy = TaintAwareToolPolicy(
        taint_sources={"probe": ["page"]}, protected_tools={"sender": ["page"]}, decision=DENY
    )

    async def then(setup: Setup, events: list[Event]) -> None:
        decided = await setup.decide(events)
        blocked = [e.tool_name for e in decided if e.type is EventType.TOOL_CALL_BLOCKED]
        assert blocked == ["sender"]
        assert len(probe.contexts) == 1 and not sender.contexts

    send = ModelStreamEvent.tool_call(id="c1", name="sender", arguments={"argv": ["send"]})
    options = {"policy": policy, "beside": (send,), "more_tools": (sender,)}
    _run(tmp_path, Planner(PLAN, _make, probe), then, **options)


def test_a_call_with_a_plan_cannot_be_approved_with_other_arguments(tmp_path: Path) -> None:
    async def then(setup: Setup, events: list[Event]) -> None:
        with pytest.raises(ToolApprovalArgumentsRefused, match="its tool planned"):
            await setup.decide(events, arguments={"part": "b"})

    _run(tmp_path, Planner(PLAN, _make), then)


def test_a_plan_with_a_secret_is_refused(tmp_path: Path) -> None:
    from cayu.vaults import SecretRedactor

    async def then(setup: Setup, events: list[Event]) -> None:
        assert not [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
        assert "holds a workload secret" in _terminal(events).payload["reason"]
        assert "obviously-fake-secret" not in str([e.payload for e in events])

    plan = (PlannedToolRun("probe", {"argv": ["login", "obviously-fake-secret"]}, "copy"),)
    redactor = SecretRedactor(["obviously-fake-secret"])
    _run(tmp_path, Planner(plan, _make), then, secret_redactor=redactor)


@pytest.mark.parametrize("answer", [ASK, DENY])
@pytest.mark.parametrize("private", [True, False])
def test_what_a_policy_says_of_a_run_is_as_private_as_the_runs_tool(
    tmp_path: Path, answer: Any, private: bool
) -> None:
    probe = PrivateProbe() if private else Probe()
    policy = Quotes(lambda request: ALLOW if request.place is None else answer)

    async def then(setup: Setup, events: list[Event]) -> None:
        stored = await setup.app.session_store.load_events("s")
        actions = (await setup.app.session_store.query_pending_actions()).actions
        assert len(actions) == (answer is ASK)
        said = str([event.payload for event in stored if event.tool_name == "candidate"])
        assert ("'test'" in said) is not private
        assert ("'test'" in str(actions)) is (answer is ASK and not private)
        # The person still sees which run asks.
        assert answer is DENY or actions[0].approval_calls[0].planned_runs[0].needs_approval

    _run(tmp_path, Planner(PLAN, _make, probe), then, policy=policy)


# Every reader of a session over HTTP; the CLI and the dashboard read the same routes.
READERS = (
    "/pending-actions",
    "/inbox",
    "/sessions",
    "/sessions/s",
    "/sessions/s/summary",
    "/sessions/s/state",
    "/sessions/s/transcript",
    "/sessions/s/interactions",
    "/sessions/s/tool-calls",
    "/sessions/s/model-calls",
    "/sessions/s/timing",
)
PRIVATE = "obviously-fake-file-content"


@pytest.mark.parametrize(
    "then_does", ["wait", "approve", "deny", "plan-changed", "ask", "policy-denies"]
)
@pytest.mark.parametrize("private", [True, False])
def test_a_planned_argument_reaches_no_event_and_no_reader(
    tmp_path: Path, then_does: str, private: bool
) -> None:
    plan = (PlannedToolRun("probe", {"argv": ["write", PRIVATE]}, "copy"),)

    async def write(wrap: Wrap, ctx: ToolContext) -> ToolResult:
        wrap.seen.append(await ctx.tools.run("probe", plan[0].arguments, at=wrap.place))
        return ToolResult(content="ok")

    answers = {"ask": ALLOW, "policy-denies": DENY}
    decide = lambda request: ALLOW if request.place is None else answers.get(then_does, ASK)  # noqa: E731
    question = ModelStreamEvent.tool_call(
        id="c1", name="ask_user", arguments={"question": "Which?"}
    )
    tool = Planner(plan, write, PrivateProbe() if private else Probe())

    async def then(setup: Setup, events: list[Event]) -> None:
        if then_does in ("approve", "deny", "plan-changed"):
            if then_does == "plan-changed":
                tool.plan = (PlannedToolRun("probe", {"argv": ["write", PRIVATE, "2"]}, "copy"),)
            deny = then_does == "deny"
            await setup.decide(
                events, decision=ToolApprovalDecision.DENY if deny else ToolApprovalDecision.APPROVE
            )
            assert len(tool.seen) == (then_does == "approve")
        stored = await setup.app.session_store.load_events("s")
        kinds = {event.type for event in stored}
        assert (EventType.SESSION_AWAITING_USER_INPUT in kinds) is (then_does == "ask")
        assert [event.type for event in stored if PRIVATE in str(event.payload)] == []
        assert PRIVATE not in str(await setup.app.session_store.query_pending_actions())
        transport = httpx.ASGITransport(
            app=create_server(setup.app, config=ServerConfig.local_development())
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            for path in READERS:
                answer = await client.get(f"/api{path}")
                assert answer.status_code == 200, (path, answer.text)
                assert PRIVATE not in answer.text, path
                if path == "/inbox" and then_does == "wait":
                    [item] = answer.json()["items"]
                    [run] = item["approval"]["calls"][0]["planned_runs"]
                    assert (run["tool_name"], run["place"]) == ("probe", "copy")

    _run(
        tmp_path,
        tool,
        then,
        # A policy that repeats the arguments says so only of a tool that keeps them private.
        policy=Quotes(decide) if private else Decide(decide),
        beside=(question,) if then_does == "ask" else (),
        more_tools=(UserInputTool(),),
    )


def test_the_route_report_counts_what_a_planned_run_can_ask(tmp_path: Path) -> None:
    probe = Probe()
    probe.approval_reason = "Runs a command."

    def route(tool: Wrap) -> Any:
        app = CayuApp(enable_logging=False)
        app.register_agent(AgentSpec(name="a", model="scripted-model"), tools=[tool])
        return describe_tool_routes(app)[0].tools[0]

    plain = route(Wrap(_make, (probe,), ToolEffect.EXTERNAL))
    assert plain.always_waits is False and plain.approval_gates == ()
    planning = route(Planner(PLAN, _make, probe))
    assert planning.always_waits is False and planning.approval_gates is None
