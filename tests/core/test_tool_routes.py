from __future__ import annotations

import pytest

from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.approvals import (
    InMemoryToolAuthorizationGrantStore,
    InMemoryToolCallPreauthorizationStore,
    PreauthorizedToolCallPolicy,
    ToolAuthorizationGrantPolicy,
)
from cayu.runtime import (
    BeforeStopDecision,
    LoopPolicy,
    RequireFinalTool,
    RequirePlanDone,
    describe_tool_routes,
)
from cayu.runtime.tool_routes import ToolRoute
from cayu.tools import (
    AllowAllToolPolicy,
    AllowlistRule,
    AllRegisteredToolsExposurePolicy,
    AlwaysRequireApprovalToolPolicy,
    ApprovalFloorToolPolicy,
    DenyPatternRule,
    EnvironmentScopedToolPolicy,
    EveryCallRule,
    GuardedToolPolicy,
    ParameterConstrainedToolPolicy,
    ParameterRule,
    RequiredAllowlistRule,
    RequiredArguments,
    RequiredFieldRule,
    StaticToolExposurePolicy,
    StaticToolPolicy,
    TaintAwareToolPolicy,
    ToolExposurePolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRouter,
)

ASK = ToolPolicyDecision.REQUIRE_APPROVAL


class _Tool(Tool):
    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(
            name=name,
            effect=ToolEffect.NONE,
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
            max_terminal_payload_bytes=1024,
        )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _Untouchable:
    """After ``armed`` is set, any access beyond the object's type fails the test."""

    armed = False

    def __getattribute__(self, name):
        if _Untouchable.armed:
            raise AssertionError(f"application code was read: {name}")
        return object.__getattribute__(self, name)

    def __bool__(self):
        raise AssertionError("application code was called: __bool__")

    def __eq__(self, other):
        raise AssertionError("application code was called: __eq__")

    __hash__ = object.__hash__


class _Policy(_Untouchable, ToolPolicy):
    async def authorize(self, request):
        raise AssertionError


class _AskSubclass(_Untouchable, AlwaysRequireApprovalToolPolicy):
    pass


class _Rule(_Untouchable, ParameterRule):
    parameter = "text"

    def check(self, arguments):
        raise AssertionError


class _Guard(_Untouchable):
    async def check(self, request):
        raise AssertionError


class _Exposure(_Untouchable, ToolExposurePolicy):
    def select(self, request):
        raise AssertionError


class _StaticSubclass(_Untouchable, StaticToolExposurePolicy):
    pass


class _Loop(_Untouchable, LoopPolicy):
    async def before_stop(self, context):
        return BeforeStopDecision.complete("done")


class _FinalSubclass(_Untouchable, RequireFinalTool):
    pass


@pytest.fixture(autouse=True)
def _disarm():
    yield
    _Untouchable.armed = False


def _app(*, app_loops=(), **options) -> CayuApp:
    app = CayuApp(enable_logging=False, loop_policies=app_loops)
    options.setdefault("tools", [_Tool("send"), _Tool("read")])
    app.register_agent(AgentSpec(name="writer", model="m"), **options)
    return app


def _route(name: str = "send", **options) -> ToolRoute:
    app = _app(**options)
    _Untouchable.armed = True
    [agent] = describe_tool_routes(app)
    return next(route for route in agent.tools if route.tool_name == name)


def _static(*names: str) -> StaticToolExposurePolicy:
    return StaticToolExposurePolicy(profile_id="p", tools=names)


@pytest.mark.parametrize(
    ("options", "expected"),
    (
        ({}, "offered"),
        ({"tool_exposure_policy": AllRegisteredToolsExposurePolicy()}, "offered"),
        ({"tool_exposure_policy": _static("send")}, "offered"),
        ({"tool_exposure_policy": _static("read")}, "not_offered"),
        (
            {"tool_exposure_policy": _static("read"), "tool_exposure_mode": "stable_catalogue"},
            "not_offered",
        ),
        (
            {"tool_exposure_policy": _static("send"), "tool_discovery_mode": "search_tools"},
            "offered",
        ),
        (
            {"tool_exposure_policy": _static("read"), "tool_discovery_mode": "search_tools"},
            "unknown",
        ),
        # Discovery without a policy starts from nothing exposed.
        ({"tool_discovery_mode": "search_tools"}, "unknown"),
        ({"tool_exposure_policy": _Exposure()}, "unknown"),
        ({"tool_exposure_policy": _StaticSubclass(profile_id="p", tools=("send",))}, "unknown"),
        # The runtime hides a proposal-only tool whatever the policy says.
        ({"tools": [_Tool("read")], "proposal_tools": [_Tool("send")]}, "not_offered"),
        (
            {
                "tools": [_Tool("read")],
                "proposal_tools": [_Tool("send")],
                "tool_exposure_policy": _Exposure(),
            },
            "not_offered",
        ),
    ),
)
def test_exposure_is_unknown_unless_the_registration_settles_it(options, expected) -> None:
    assert _route(**options).exposure == expected


def test_a_tool_a_targeted_grant_can_reach_is_not_reported_as_hidden() -> None:
    from dataclasses import replace

    from cayu.tools.targeted_projection import TargetedToolMode

    app = _app(tool_exposure_policy=_static("read"))
    registry = app._agent_registry._agents
    registry["writer"] = replace(registry["writer"], targeted_tool_mode=TargetedToolMode.CALL_TOOL)
    [agent] = describe_tool_routes(app)
    assert {route.tool_name: route.exposure for route in agent.tools} == {
        "read": "offered",
        "send": "unknown",
    }


def _asks(gate: str | None = "x", **options) -> AlwaysRequireApprovalToolPolicy:
    return AlwaysRequireApprovalToolPolicy(tools=["send"], approval_gate=gate, **options)


def _rules(*rules, decision=ASK, **options) -> ParameterConstrainedToolPolicy:
    if decision is ASK:
        options.setdefault("approval_gate", "x")
    return ParameterConstrainedToolPolicy({"send": rules}, decision=decision, **options)


def _allowlist() -> AllowlistRule:
    return AllowlistRule("text", values=["a"])


def _grants(then, *controls) -> ToolAuthorizationGrantPolicy:
    return ToolAuthorizationGrantPolicy(
        policy_id="g",
        store=InMemoryToolAuthorizationGrantStore(),
        grantable={"send": "tool_call"},
        mandatory_controls=[
            {"tool_name": "send", **({} if gate is None else {"approval_gate": gate})}
            for gate in controls
        ],
        then=then,
    )


def _preauthorized(then) -> PreauthorizedToolCallPolicy:
    return PreauthorizedToolCallPolicy(
        store=InMemoryToolCallPreauthorizationStore(), tools=["send"], then=then
    )


def _floor(inner) -> ApprovalFloorToolPolicy:
    return ApprovalFloorToolPolicy({"send": "Sends mail."}, inner)


_CASES = (
    (AllowAllToolPolicy(), "allowed", False, (), ()),
    (StaticToolPolicy(deny=["send"]), "denied", False, (), ()),
    (EnvironmentScopedToolPolicy(allow={"send": ["a"]}), "conditional", False, (), ()),
    (_asks(), "approval_required", True, ("x",), ()),
    (_asks(None), "approval_required", True, (None,), ()),
    (AlwaysRequireApprovalToolPolicy(tools=["read"]), "allowed", False, (), ()),
    (_rules(EveryCallRule()), "approval_required", True, ("x",), ()),
    (_rules(_allowlist()), "conditional", False, ("x",), ()),
    # A missing field is denied, never sent to a person.
    (_rules(RequiredFieldRule("text")), "conditional", False, (), ()),
    (_rules(_allowlist(), decision=ToolPolicyDecision.DENY), "conditional", False, (), ()),
    (
        TaintAwareToolPolicy(taint_sources={"read": ["web"]}, protected_tools={"send": ["*"]}),
        "conditional",
        False,
        (None,),
        (),
    ),
    (_floor(None), "approval_required", True, (None,), ()),
    (_floor(_asks()), "approval_required", True, ("x",), ()),
    (_floor(_rules(_allowlist())), "conditional", True, ("x", None), ()),
    (_floor(StaticToolPolicy(deny=["send"])), "denied", False, (), ()),
    (_grants(None), "conditional", False, (None,), (None,)),
    (_grants(_asks()), "conditional", False, ("x",), ("x",)),
    (_grants(_asks(), "x"), "conditional", True, ("x",), ()),
    (_grants(_asks(), None), "approval_required", True, ("x",), ()),
    (_grants(AllowAllToolPolicy(), None), "approval_required", True, (None,), ()),
    (_grants(StaticToolPolicy(deny=["send"]), None), "denied", False, (), ()),
    (_grants(_floor(_rules(_allowlist())), "x"), "conditional", False, ("x", None), (None,)),
    (_preauthorized(None), "conditional", False, (None,), (None,)),
    (_preauthorized(_asks()), "conditional", False, ("x",), ("x",)),
    # A grant policy's own control holds against a preauthorized call on either side.
    (_preauthorized(_grants(_asks(), "x")), "conditional", True, ("x",), ()),
    (_grants(_preauthorized(_asks()), "x"), "conditional", True, ("x",), ()),
    (_floor(_grants(_asks())), "conditional", True, ("x", None), ()),
    (_Policy(), "unknown", None, None, None),
    (_AskSubclass(), "unknown", None, None, None),
    (_floor(_Policy()), "unknown", True, None, None),
    (_rules(_Rule()), "conditional", None, None, None),
    # Rules that read the same argument are read together.
    (_rules(DenyPatternRule("text", patterns=[".*"])), "conditional", False, ("x",), ()),
    (
        _rules(RequiredFieldRule("text"), DenyPatternRule("text", patterns=[".*"])),
        "conditional",
        True,
        ("x",),
        (),
    ),
    (
        _rules(
            RequiredAllowlistRule("text", values=["a"]), DenyPatternRule("text", patterns=["a"])
        ),
        "conditional",
        True,
        ("x",),
        (),
    ),
    # Whether any text gets through isn't found out.
    (
        _rules(RequiredFieldRule("text"), DenyPatternRule("text", patterns=["^(?!https:)"])),
        "conditional",
        None,
        ("x",),
        (),
    ),
    # No text is both, so no call can ask or run; the report says it can't tell.
    (_rules(_allowlist(), RequiredFieldRule("text.to")), "conditional", None, None, None),
)


@pytest.mark.parametrize(("policy", "coverage", "waits", "gates", "remembered"), _CASES)
def test_gates_and_coverage(policy, coverage, waits, gates, remembered) -> None:
    route = _route(tool_policy=policy)
    assert route.policy_coverage == coverage
    assert route.always_waits is waits
    assert route.approval_gates == gates
    assert route.remembered_approval_gates == remembered
    assert (route.approval_expires_in_seconds is None) is (gates is None)


def test_a_held_call_is_told_from_one_that_asks_in_the_conversation() -> None:
    class Holdable(_Tool):
        runs_in_any_session = True

    class OnTheWorkspace(Holdable):
        def __init__(self, name: str) -> None:
            super().__init__(name)
            self.spec = self.spec.model_copy(
                update={
                    "effect": ToolEffect.EXTERNAL,
                    "workspace_mutation": True,
                    "parallel_safe": False,
                }
            )

    def held(tool: _Tool, policy: ToolPolicy):
        _Untouchable.armed = False
        route = _route(tools=[tool, _Tool("read")], tool_policy=policy)
        return route.policy_coverage, route.approval_gates, route.held_approval_gates

    hold = _rules(EveryCallRule(), decision=ToolPolicyDecision.HOLD, approval_gate="x")
    assert held(Holdable("send"), hold) == ("approval_required", ("x",), ("x",))
    assert held(Holdable("send"), _asks()) == ("approval_required", ("x",), ())
    for tool in (_Tool("send"), OnTheWorkspace("send")):
        assert held(tool, hold) == ("approval_required", ("x",), ())
    # The floor asks about the calls that the policy behind it lets through.
    some = _rules(_allowlist(), decision=ToolPolicyDecision.HOLD, approval_gate="x")
    assert held(Holdable("send"), _floor(some)) == ("conditional", ("x", None), ("x",))
    # What a policy of the application's own decides isn't known, unless nothing can be held.
    assert held(Holdable("send"), _Policy()) == ("unknown", None, None)
    assert held(_Tool("send"), _Policy()) == ("unknown", None, ())


@pytest.mark.parametrize(
    "wrap",
    (
        lambda policy: ToolPolicyRouter({"send": policy}, default=_Policy()),
        lambda policy: GuardedToolPolicy(guards=[], then=policy),
        _floor,
        _grants,
        _preauthorized,
        lambda policy: ToolPolicyRouter(
            {"send": GuardedToolPolicy(guards=[], then=_grants(_floor(policy)))},
            default=AllowAllToolPolicy(),
        ),
    ),
)
def test_an_own_policy_stays_unknown_behind_every_wrapper(wrap) -> None:
    route = _route(tool_policy=wrap(_AskSubclass(approval_gate="x")))
    assert (route.approval_gates, route.policy_coverage) == (None, "unknown")
    assert route.deciding_policy == "_AskSubclass"


def test_a_route_past_an_own_policy_is_still_read() -> None:
    router = ToolPolicyRouter({"read": _Policy()}, default=_asks(expires_in_seconds=60))
    route = _route(tool_policy=router)
    assert (route.approval_gates, route.approval_expires_in_seconds) == (("x",), (60.0,))
    assert _route("read", tool_policy=router).approval_gates is None


def test_guards_and_rules_are_named() -> None:
    # A guard of the application's own may deny every call, so none is known to reach the gate.
    for guard, gates in ((_Guard(), None), (RequiredArguments({"send": ["text"]}), ("x",))):
        route = _route(tool_policy=GuardedToolPolicy(guards=[guard], then=_asks()))
        assert route.guarded and route.approval_gates == gates and route.always_waits
        _Untouchable.armed = False
    assert not _route(tool_policy=GuardedToolPolicy(guards=[], then=_asks())).guarded
    route = _route(tool_policy=_rules(RequiredFieldRule("text"), EveryCallRule()))
    assert route.parameter_rules == ("RequiredFieldRule", "EveryCallRule")
    assert route.approval_validity_rules == ("RequiredFieldRule(text)",)
    assert route.deciding_policy == "ParameterConstrainedToolPolicy"


def test_structured_commands_ask_without_a_gate() -> None:
    from tests.core.test_tool_routes_against_policies import PROFILE

    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    policy = StructuredCommandToolPolicy(toolchain_profile=PROFILE)
    app = _app(tools=[_Tool("run_command"), _Tool("read")], tool_policy=policy)
    [agent] = describe_tool_routes(app)
    routes = {route.tool_name: route for route in agent.tools}
    assert routes["run_command"].approval_gates == (None,)
    assert routes["run_command"].approval_expires_in_seconds == (30.0,)
    assert routes["read"].approval_gates == ()


def test_final_tools_come_from_the_application_and_the_agent() -> None:
    app = _app(
        app_loops=[RequireFinalTool(["send"]), _Loop()],
        loop_policies=[
            RequireFinalTool(["read", "send"]),
            _FinalSubclass(["read"]),
            RequirePlanDone(),
        ],
    )
    _Untouchable.armed = True
    [agent] = describe_tool_routes(app)
    assert agent.final_tool_groups == (("send",), ("read", "send"))
    assert agent.other_loop_policies == ("_Loop", "_FinalSubclass", "RequirePlanDone")


def test_the_report_leaves_the_manifest_and_its_fingerprint_alone() -> None:
    plain, narrowed = _app(), _app(tool_exposure_policy=_static("read"))
    before = narrowed.describe()
    describe_tool_routes(narrowed)
    after = narrowed.describe()
    assert after.model_dump_json() == before.model_dump_json()
    assert after.fingerprint == before.fingerprint
    # The manifest says nothing of exposure, so stored manifests keep their fingerprints.
    tools = [tool.model_dump(mode="json") for tool in after.agents[0].tools]
    assert tools == [tool.model_dump(mode="json") for tool in plain.describe().agents[0].tools]
    assert "exposure" not in after.model_dump_json()
