"""The tool-route report says nothing that the runtime's own admission doesn't bear out.

Cayu's wrappers are composed over every policy that decides, and each composition answers many
calls through ``ToolInvocationAdmission.authorize``: the argument check first, then the policy.
Two things must hold, and every known field of the report follows from them:

- each witness, run through that admission, shows what it is a witness of;
- no call shows anything outside the upper bound.

The report may say ``None`` where a possibility has no witness. ``UNREAD`` names the policies of
this file where it does, so that it can't quietly say so everywhere.

Not composed: a policy or guard of an application's own (``test_tool_routes.py``), and two
wrappers of which one names another tool only, since that one then passes everything through.
"""

from __future__ import annotations

import asyncio
import json
import random
from datetime import UTC, datetime
from itertools import product
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tests._session_provenance import fixture_session_invocation

from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.approvals import (
    InMemoryToolAuthorizationGrantStore,
    InMemoryToolCallPreauthorizationStore,
    PreauthorizedToolCallPolicy,
    ToolAuthorizationGrantPolicy,
)
from cayu.approvals.authorization_grants import (
    ToolAuthorizationGrant,
    ToolAuthorizationGrantActor,
    ToolAuthorizationGrantBoundary,
    ToolAuthorizationGrantOrigin,
    ToolAuthorizationGrantScope,
    ToolAuthorizationGrantUnavailable,
    grant_matcher_from_arguments,
    tool_authorization_grant_id,
)
from cayu.approvals.tool_call_preauthorizations import ToolCallPreauthorization
from cayu.environments.docker_toolchains import (
    DockerCodingCommandAuthority,
    DockerCodingToolchainProfile,
)
from cayu.evals import ScriptedModelProvider
from cayu.managed_settings import (
    ManagedSetting,
    ManagedSettingChoice,
    ManagedSettingReading,
    namespaced_settings,
)
from cayu.messages import Message
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.runners.docker_workload import DockerImageIdentity
from cayu.runtime import describe_tool_routes
from cayu.runtime._held_tool_calls import can_be_held
from cayu.runtime._runtime_records import ToolCallRequest
from cayu.runtime._tool_invocation.admission import ToolInvocationAdmission
from cayu.runtime.tool_routes import _claims, _policy_path
from cayu.session_metadata import TASK_METADATA_KEY
from cayu.sessions import RunRequest, Session
from cayu.tools import (
    AllowAllToolPolicy,
    AllowlistRule,
    AlwaysRequireApprovalToolPolicy,
    ApprovalFloorToolPolicy,
    DenyPatternRule,
    EnvironmentScopedToolPolicy,
    EveryCallRule,
    GuardedToolPolicy,
    ParameterConstrainedToolPolicy,
    RequiredAllowlistRule,
    RequiredArguments,
    RequiredFieldRule,
    SettingToolPolicy,
    StaticToolPolicy,
    TaintAwareToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRouter,
)
from cayu.tools.structured_commands import StructuredCommandToolPolicy

ALLOW, ASK, HOLD, DENY = (
    ToolPolicyDecision.ALLOW,
    ToolPolicyDecision.REQUIRE_APPROVAL,
    ToolPolicyDecision.HOLD,
    ToolPolicyDecision.DENY,
)
# The one tool that structured commands decide too, so every wrapper can act on it.
TOOL = "run_command"
NOW = datetime(2026, 1, 1, tzinfo=UTC)
PERSON = ToolAuthorizationGrantActor(subject="person")
SCHEMA = {
    "type": "object",
    "properties": {"selector": {"type": "string"}, "outputMode": {"type": "string"}},
    "required": ["selector"],
}
# Values that the rules here, a structured command or a schema tell apart.
ABSENT = object()
VALUES = {
    "selector": ("test", "push", "other"),
    "outputMode": (ABSENT, "summary", "summary_and_artifact", "other"),
    "args": (ABSENT, ["x"], "x", "y", "other"),
    "workingDirectory": (ABSENT, ".", "src", "other"),
    "timeoutSeconds": (ABSENT, 1),
    "to": (ABSENT, "x", "y", "other"),
}
SETTINGS = namespaced_settings(
    (
        ManagedSetting(
            key="mode",
            type="enum",
            label="Mode",
            choices=tuple(ManagedSettingChoice(value=v, label=v) for v in ("allow", "ask", "deny")),
            applies="live",
        ),
    ),
    prefix="app",
    owner="app",
)


class _Tool(Tool):
    runs_in_any_session = True

    def __init__(self, name: str, schema: dict[str, Any]) -> None:
        self.spec = ToolSpec(
            name=name, effect=ToolEffect.NONE, input_schema=schema, max_terminal_payload_bytes=1024
        )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _NeverHeld(_Tool):
    runs_in_any_session = False


class _Rewriting(_Tool):
    """Shows the policy other arguments than the call has."""

    def _policy_argument_sets(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        return ({**arguments, "mode": "publish"},)


class _Reader:
    value = "allow"

    def managed_settings(self):
        return SETTINGS

    def read_managed_setting(self, key):
        return ManagedSettingReading(key=key, value=self.value, source="cloud")


READER = _Reader()


def _setting(ask: ToolPolicyDecision = ASK, allow: ToolPolicyDecision = ALLOW) -> SettingToolPolicy:
    decisions = {"allow": allow, "ask": ask, "deny": DENY}
    return SettingToolPolicy(READER, "app.mode", decisions)


def _rules(*rules, decision=ASK, **options) -> ParameterConstrainedToolPolicy:
    return ParameterConstrainedToolPolicy({TOOL: rules}, decision=decision, **options)


def _taint(decision: ToolPolicyDecision) -> TaintAwareToolPolicy:
    return TaintAwareToolPolicy(
        taint_sources={"read": ["web"]}, protected_tools={TOOL: ["*"]}, decision=decision
    )


AT_X = {"approval_gate": "x", "expires_in_seconds": 60}
SUMMARY = {"values": ["summary"]}
# Every policy type that decides, in each form that decides differently. ``None``: the wrapper
# in front has no policy behind it.
DECIDING = {
    "none": None,
    "allow_all": AllowAllToolPolicy(),
    "static_allow": StaticToolPolicy(allow=[TOOL]),
    "static_deny": StaticToolPolicy(deny=[TOOL]),
    "environment": EnvironmentScopedToolPolicy(allow={TOOL: ["a"]}),
    "asks": AlwaysRequireApprovalToolPolicy(),
    "asks_at_x": AlwaysRequireApprovalToolPolicy(tools=[TOOL], **AT_X),
    "asks_for_another": AlwaysRequireApprovalToolPolicy(tools=["read"], **AT_X),
    "every_call_at_x": _rules(RequiredFieldRule("outputMode"), EveryCallRule(), **AT_X),
    "every_call_denied": _rules(EveryCallRule(), decision=DENY),
    "allowlist_at_x": _rules(AllowlistRule("outputMode", **SUMMARY), **AT_X),
    "required_allowlist": _rules(RequiredAllowlistRule("outputMode", **SUMMARY)),
    "pattern_at_x": _rules(DenyPatternRule("outputMode", patterns=["artifact"]), **AT_X),
    "every_text_at_x": _rules(DenyPatternRule("selector", patterns=[r"(?s).*"]), **AT_X),
    # Rules on the argument that names the structured command, alone and with another one.
    "selector_required": _rules(RequiredAllowlistRule("selector", values=["test"]), **AT_X),
    "selector_waiting_only": _rules(RequiredAllowlistRule("selector", values=["push"]), **AT_X),
    "selector_allowlist": _rules(AllowlistRule("selector", values=["test", "push"]), **AT_X),
    "selector_unknown_only": _rules(RequiredAllowlistRule("selector", values=["other"]), **AT_X),
    "selector_denied": _rules(RequiredAllowlistRule("selector", values=["push"]), decision=DENY),
    "selector_pattern": _rules(DenyPatternRule("selector", patterns=["push"]), **AT_X),
    "selector_field": _rules(RequiredFieldRule("selector")),
    "selector_none_left": _rules(
        AllowlistRule("selector", values=["test"]),
        DenyPatternRule("selector", patterns=["test"]),
        **AT_X,
    ),
    "selector_and_mode": _rules(
        RequiredAllowlistRule("selector", values=["test"]),
        AllowlistRule("outputMode", **SUMMARY),
        **AT_X,
    ),
    "selector_and_mode_field": _rules(
        DenyPatternRule("selector", patterns=["test"]), RequiredFieldRule("outputMode"), **AT_X
    ),
    "selector_and_unknown_argument": _rules(
        RequiredAllowlistRule("selector", values=["test"]), RequiredFieldRule("to"), **AT_X
    ),
    # Rules on the arguments that a command limits itself.
    "mode_never_given": _rules(RequiredAllowlistRule("outputMode", values=["other"]), **AT_X),
    "mode_any": _rules(
        AllowlistRule("outputMode", values=["summary", "summary_and_artifact"]), **AT_X
    ),
    "args_required": _rules(RequiredFieldRule("args"), EveryCallRule(), **AT_X),
    "args_as_text": _rules(AllowlistRule("args", values=["x"]), **AT_X),
    "directory": _rules(RequiredAllowlistRule("workingDirectory", values=["src"]), **AT_X),
    "timeout": _rules(RequiredFieldRule("timeoutSeconds")),
    "unknown_argument": _rules(AllowlistRule("to", values=["y"]), **AT_X),
    # See ``UNREAD``.
    "passing_text_not_found": _rules(
        RequiredFieldRule("outputMode"),
        DenyPatternRule("outputMode", patterns=["^(?!summary$)"]),
        **AT_X,
    ),
    "inside_a_text": _rules(
        AllowlistRule("outputMode", **SUMMARY), RequiredFieldRule("outputMode.to"), **AT_X
    ),
    "allowlist_denied": _rules(AllowlistRule("outputMode", **SUMMARY), decision=DENY),
    "required_field": _rules(RequiredFieldRule("outputMode")),
    "taint_asks": _taint(ASK),
    "taint_holds": _taint(HOLD),
    "taint_denies": _taint(DENY),
    "every_call_held": _rules(EveryCallRule(), decision=HOLD),
    "allowlist_held_at_x": _rules(
        RequiredFieldRule("outputMode"),
        AllowlistRule("outputMode", **SUMMARY),
        decision=HOLD,
        **AT_X,
    ),
    "setting": _setting(),
    "setting_never_allows": _setting(allow=ASK),
    "setting_never_asks": _setting(ask=DENY),
    "setting_holds": _setting(ask=HOLD),
}
# Where the report finds no witness for a possibility, and why.
UNREAD = {
    "passing_text_not_found": "one text passes, and the report doesn't come upon it",
    "inside_a_text": "one rule reads inside the value that the other needs as text",
    "mode_never_given": "what passes the rule is what every command refuses",
    "selector_and_unknown_argument": "the same, for an argument that no command takes",
}
PAIRS, CHAINS, DRAWN = 12, 60, 60


class _Grants(InMemoryToolAuthorizationGrantStore):
    on = False

    async def list(self, query):
        return await super().list(query) if self.on else ()


class _Preauthorizations(InMemoryToolCallPreauthorizationStore):
    on = False

    async def use(self, **call):
        return await super().use(**call) if self.on else None


def _session() -> Session:
    return Session(
        id="s",
        agent_name="writer",
        provider_name="p",
        model="m",
        environment_name="a",
        invocation=fixture_session_invocation("s"),
        metadata={TASK_METADATA_KEY: "task"},
    )


async def _granted(session: Session, kind: str, calls: list[dict[str, Any]]) -> _Grants:
    """Grants for every call of this kind at every gate the policies ask at."""

    store = _Grants()
    matchers = {}
    for arguments in calls:
        try:
            matcher = grant_matcher_from_arguments(cast("Any", kind), arguments)
        except (ToolAuthorizationGrantUnavailable, ValueError):
            continue
        matchers[matcher.model_dump_json()] = matcher
    for (index, matcher), gate, environment in product(
        enumerate(matchers.values()), ("x", None), ("a", "b")
    ):
        approval_id = f"{index}-{gate}-{environment}"
        grant_id = tool_authorization_grant_id(session_id=session.id, approval_id=approval_id)
        await store.stage(
            ToolAuthorizationGrant(
                grant_id=grant_id,
                policy_id="g",
                tool_name=TOOL,
                approval_gate=gate,
                matcher=matcher,
                scope=ToolAuthorizationGrantScope(kind="session", id=session.id),
                boundary=ToolAuthorizationGrantBoundary(
                    agent_name="writer", environment_name=environment
                ),
                origin=ToolAuthorizationGrantOrigin(
                    session_id=session.id,
                    session_instance_id=session.instance_id,
                    approval_id=approval_id,
                    tool_round_id="earlier",
                    tool_call_id="earlier",
                ),
                resolution_request_digests=("sha256:first",),
                created_at=NOW,
            )
        )
        await store.activate(grant_id, resolved_by=PERSON, activated_at=NOW)
    return store


def _calls(told_apart) -> list[dict[str, Any]]:
    """The calls that differ in the arguments ``told_apart``; the others have one value."""

    values = [
        choices if name in told_apart else ("summary",) if name == "outputMode" else choices[:1]
        for name, choices in VALUES.items()
    ]
    return [
        {name: value for name, value in zip(VALUES, chosen, strict=True) if value is not ABSENT}
        for chosen in product(*values)
    ]


async def _preauthorizations(calls: list[dict[str, Any]]) -> _Preauthorizations:
    store = _Preauthorizations()
    for index, arguments in enumerate(calls):
        await store.issue(
            ToolCallPreauthorization.for_call(
                preauthorization_id=f"p{index}",
                task_id="task",
                tool_name=TOOL,
                arguments=arguments,
                authorized_by=PERSON,
                created_at=NOW,
            )
        )
    return store


def _profile(**test) -> DockerCodingToolchainProfile:
    def command(selector, **options):
        return DockerCodingCommandAuthority(
            selector=selector,
            revision="1",
            description="Run it.",
            exposure="structured_command",
            allow_positional_arguments=True,
            allowed_working_directories=(".", "src"),
            executable="/opt/tools/run",
            **options,
        )

    return DockerCodingToolchainProfile(
        profile_id="p",
        revision="1",
        image_identity=DockerImageIdentity(reference="registry.example/run@sha256:" + "b" * 64),
        platform_architecture="amd64",
        command_authorities=(
            command("push", approval="required", approval_expires_in_seconds=30),
            command("test", **test),
        ),
    )


def _grants(*controls, tool=TOOL, kind="tool_call"):
    def wrap(then, stores):
        store = stores[kind].pop()
        return store, ToolAuthorizationGrantPolicy(
            policy_id="g",
            store=store,
            grantable={tool: kind},
            mandatory_controls=[
                {"tool_name": TOOL, **({} if gate is None else {"approval_gate": gate})}
                for gate in controls
            ],
            then=then,
        )

    return wrap


def _preauthorized(then, stores):
    store = stores["preauthorized"].pop()
    return store, PreauthorizedToolCallPolicy(store=store, tools=[TOOL], then=then)


PROFILE = _profile()
# The same commands, with a stricter ``test``.
OTHERWISE = _profile(max_arguments=0)
GUARDS = [RequiredArguments({TOOL: ["outputMode"]})]
WRAPPERS = {
    "grants": _grants(),
    "grants_control_on_tool": _grants(None),
    "grants_control_on_x": _grants("x"),
    "grants_control_on_y": _grants("y"),
    "grants_another_control_on_x": _grants("x", tool="read"),
    "grants_a_process": _grants(kind="process_command"),
    "preauthorized": _preauthorized,
    "floor": lambda then, stores: (None, ApprovalFloorToolPolicy({TOOL: "Runs."}, then)),
    "structured": lambda then, stores: (
        None,
        StructuredCommandToolPolicy(toolchain_profile=PROFILE, base_policy=then),
    ),
    "structured_otherwise": lambda then, stores: (
        None,
        StructuredCommandToolPolicy(toolchain_profile=OTHERWISE, base_policy=then),
    ),
    # These two need a policy to pass calls to; without one they get "allow all".
    "guarded": lambda then, stores: (
        None,
        GuardedToolPolicy(guards=GUARDS, then=then or AllowAllToolPolicy()),
    ),
    "router": lambda then, stores: (
        None,
        ToolPolicyRouter({TOOL: then or AllowAllToolPolicy()}, default=AllowAllToolPolicy()),
    ),
}


def _told_apart(policy, chain) -> set[str]:
    names = {"outputMode"} if "guarded" in chain else set()
    names |= {"selector"} if any(name.startswith("structured") for name in chain) else set()
    if type(policy) is ParameterConstrainedToolPolicy:
        names |= {rule.parameter.split(".")[0] for rule in policy.rules[TOOL]}
    return names


async def _shown(agent, stores, session, arguments) -> set[tuple[str, Any]]:
    """What the runtime makes of one call in every state of the session, as claims."""

    admission = ToolInvocationAdmission(**ADMISSION)
    claims: set[tuple[str, Any]] = set()
    call = ToolCallRequest(id="call", name=TOOL, arguments=arguments)
    environments, labels, settings = agent.states
    for environment, label, READER.value in product(environments, labels, settings):
        decided = {}
        for matching in product((False, True), repeat=len(stores)):
            for store, on in zip(stores, matching, strict=True):
                store.on = on
            decided[matching] = await admission.authorize(
                session=session,
                registered_agent=agent.registration,
                registered_environment=cast("Any", ENVIRONMENTS[environment]),
                tool_call=call,
                request_metadata={},
                taint_labels=label,
                tool_round_id="round",
                may_hold=can_be_held(session, agent.registration, call),
            )
        for matching, result in decided.items():
            if result.decision is ALLOW:
                claims.add(("runs", None))
            elif result.decision in (ASK, HOLD):
                gate = result.metadata.get("cayu:approval_gate")
                claims.add(("asks", gate))
                claims.add(("holds" if result.decision is HOLD else "requires", gate))
                if result.approval_expires_in_seconds is not None:
                    claims.add(("expires", result.approval_expires_in_seconds))
                # A grant or a preauthorization stands in at this gate when one more that
                # matches turns the same call into an allow.
                if any(
                    decided[(*matching[:at], True, *matching[at + 1 :])].decision is ALLOW
                    for at, on in enumerate(matching)
                    if not on
                ):
                    claims.add(("remembered", gate))
    return claims


ADMISSION: dict[str, Any] = dict.fromkeys(
    ("session_store", "event_writer", "secret_redactor", "clock")
)
ENVIRONMENTS = {
    name: SimpleNamespace(
        spec=SimpleNamespace(name=name), environment=SimpleNamespace(workspace=None)
    )
    for name in ("a", "b")
}


def _registered(policy, schema, tool=_Tool):
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="writer", model="m"),
        tools=[tool(TOOL, schema), _Tool("read", {"type": "object"})],
        tool_policy=policy,
    )
    return app


async def _check(policy, chain, *, schema=SCHEMA, calls=None, tool=_Tool):
    """The report's route, after its witnesses and its upper bound were held to the admission."""

    calls = _calls(_told_apart(policy, chain)) if calls is None else list(calls)
    kind = type(policy)
    states = (
        ("a", "b") if kind is EnvironmentScopedToolPolicy else ("a",),
        (("web",), ()) if kind is TaintAwareToolPolicy else ((),),
        ("allow", "ask", "deny") if kind is SettingToolPolicy else ("allow",),
    )
    # The policies that the report reads don't look at their stores.
    free: dict[str, list[Any]] = {
        "tool_call": [_Grants() for _ in chain],
        "process_command": [_Grants() for _ in chain],
        "preauthorized": [_Preauthorizations() for _ in chain],
    }
    stores = []
    for wrapper in chain:
        store, policy = WRAPPERS[wrapper](policy, free)
        stores += [] if store is None else [(wrapper, store)]
    if policy is None:
        return None, {}
    app = _registered(policy, schema, tool)
    registration = app._agent_registry.registrations["writer"]
    possible, witnessed = _claims(
        registration, registration.tools[TOOL], _policy_path(policy, TOOL)
    )
    calls += list(witnessed.values())
    calls = list({json.dumps(call, sort_keys=True): call for call in calls}.values())
    session = _session()
    for wrapper, store in stores:
        if wrapper == "preauthorized":
            filled = await _preauthorizations(calls)
        else:
            process = wrapper == "grants_a_process"
            filled = await _granted(session, "process_command" if process else "tool_call", calls)
        store.__dict__.update(filled.__dict__)
    agent = SimpleNamespace(registration=registration, states=states)
    held = [store for _, store in stores]
    seen: set[tuple[str, Any]] = set()
    for call in calls:
        shown = await _shown(agent, held, session, call)
        for claim, witness in witnessed.items():
            assert witness != call or claim in shown, ("no witness", claim, witness)
        seen |= shown
    outside = {claim for claim in seen if claim not in possible}
    assert not outside or any(type(gate).__name__ == "_Unread" for _, gate in possible), outside
    [route] = [route for route in describe_tool_routes(app)[0].tools if route.tool_name == TOOL]
    _assert_said(route, seen)
    return route, seen


def _assert_said(route, seen) -> None:
    """The report's known fields are what the calls showed."""

    def of(kind):
        return {value for claim, value in seen if claim == kind}

    for field, kind in (
        ("approval_gates", "asks"),
        ("remembered_approval_gates", "remembered"),
        ("held_approval_gates", "holds"),
        ("approval_expires_in_seconds", "expires"),
    ):
        said = getattr(route, field)
        assert said is None or set(said) == of(kind), (field, said, of(kind))
    if route.always_waits:
        assert not of("runs")
    elif route.always_waits is False:
        assert of("runs") or not of("asks")


def _unknown(route) -> bool:
    return None in (
        route.always_waits,
        route.approval_gates,
        route.remembered_approval_gates,
        route.held_approval_gates,
    )


async def _hold(cases) -> set[str]:
    """Check each case, and name the policies of which the report leaves something open."""

    unknown = set()
    for name, chain, *options in cases:
        try:
            route, _ = await _check(DECIDING.get(name, name), chain, **dict(*options))
        except AssertionError as error:
            raise AssertionError(name, chain, options) from error
        if route is not None and _unknown(route):
            unknown.add(name)
    return unknown


# A command line isn't what ``SCHEMA`` describes, so whether a process grant can answer stays open.
KNOWN = [name for name in WRAPPERS if name not in ("grants_a_process", "structured_otherwise")]


@pytest.mark.parametrize("name", DECIDING)
def test_the_report_holds_and_is_complete_for_these_policies(name) -> None:
    pairs = random.Random(name).sample(list(product(KNOWN, repeat=2)), PAIRS)
    chains = [(), *((wrapper,) for wrapper in KNOWN), *pairs]
    unknown = asyncio.run(_hold((name, chain) for chain in chains))
    assert unknown == {name} & UNREAD.keys()


@pytest.mark.parametrize("name", ("taint_holds", "every_call_held", "allowlist_held_at_x"))
def test_a_tool_that_cannot_be_held_is_reported_as_asking(name) -> None:
    for tool, held in ((_Tool, True), (_NeverHeld, False)):
        for chain in ((), ("floor",), ("grants",), ("grants_control_on_tool",)):
            route, seen = asyncio.run(_check(DECIDING[name], chain, tool=tool))
            assert route.approval_gates and bool(route.held_approval_gates) is held
            assert any(kind == "holds" for kind, _ in seen) is held


def test_the_report_holds_for_longer_chains() -> None:
    every = list(product(DECIDING, product(WRAPPERS, repeat=3)))
    cases = random.Random(0).sample(every, CHAINS)
    # Chains that differed in an earlier form of the report.
    cases += [
        (
            "allowlist_at_x",
            ("grants_control_on_y", "grants_control_on_tool", "grants_control_on_x"),
        ),
        ("allow_all", ("structured", "preauthorized", "structured")),
        ("allow_all", ("structured", "grants_control_on_x", "structured")),
        ("selector_required", ("grants", "structured")),
        ("selector_required", ("structured", "structured_otherwise")),
        ("allowlist_at_x", ("structured", "structured_otherwise")),
    ]
    asyncio.run(_hold(cases))


def _drawn_case(draw: random.Random):
    """A schema, rules, wrappers and calls that nobody wrote down together."""

    texts = ("x", "y", "summary", "test")

    def some(choices):
        return draw.sample(choices, draw.randint(1, len(choices)))

    def text() -> dict[str, Any]:
        return draw.choice(
            (
                {"type": "string"},
                {"type": "string", "enum": some(texts)},
                {"type": "string", "pattern": draw.choice((r"\S", "^x", "^(?!x)", "^$"))},
                {"type": "string", "minLength": draw.choice((0, 1, 2, 7))},
                {"type": ["string", "null"]},
                {"enum": [1, None, *some(texts)]},
                {"anyOf": [{"type": "integer"}, {"type": "string", "enum": some(texts)}]},
                {},
            )
        )

    names = ("selector", "outputMode", "to")
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            **{name: text() for name in names},
            "box": {
                "type": "object",
                "properties": {"to": text()},
                "required": draw.choice(([], ["to"])),
            },
            "argv": {"type": "array", "items": {"type": "string"}, "minItems": draw.choice((0, 2))},
        },
        "required": draw.sample((*names, "box", "argv"), draw.randint(0, 3)),
    }
    # A name with a dot in it is another argument than the one inside the object.
    if draw.random() < 0.3:
        schema["properties"]["box.to"] = text()
        schema["required"].append("box.to")
    # Nothing fills a default in before the policy sees the call.
    for name in draw.sample(names, draw.randint(0, 2)):
        schema["properties"][name]["default"] = draw.choice(texts)
    if draw.random() < 0.5:
        schema["additionalProperties"] = False
    if draw.random() < 0.1:
        # The runtime can't check calls against this one.
        schema["$schema"] = "http://json-schema.org/draft-07/schema#"
    kinds = (
        lambda name: RequiredFieldRule(name),
        lambda name: AllowlistRule(name, values=some(texts)),
        lambda name: RequiredAllowlistRule(name, values=some(texts)),
        lambda name: DenyPatternRule(name, patterns=some((*texts, ".*", r"^\s*$", "(?s).*"))),
    )
    rules = [draw.choice(kinds)(draw.choice((*names, "box.to"))) for _ in range(draw.randint(1, 3))]
    decision = {"decision": DENY} if draw.random() < 0.1 else AT_X
    chain = tuple(draw.choice(list(WRAPPERS)) for _ in range(draw.randint(0, 2)))
    values = (ABSENT, *texts, "", " ", "other", "xxxxxxx", None, 1)
    calls = []
    for _ in range(25):
        chosen = {name: draw.choice(values) for name in names}
        chosen["box"] = draw.choice((ABSENT, {}, *({"to": value} for value in texts)))
        chosen["argv"] = draw.choice((ABSENT, ABSENT, ["x", "y"], []))
        if draw.random() < 0.3:
            chosen = {"argv": ["x", "y"]}
        chosen["box.to"] = draw.choice((ABSENT, *texts))
        chosen["not declared"] = draw.choice((ABSENT, ABSENT, "x"))
        calls.append({name: value for name, value in chosen.items() if value is not ABSENT})
    return _rules(*rules, **decision), chain, {"schema": schema, "calls": calls}


def test_the_report_holds_for_drawn_schemas_rules_and_grants() -> None:
    draw = random.Random(0)
    asyncio.run(_hold(_drawn_case(draw) for _ in range(DRAWN)))


def _text(**limits) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"mode": {"type": "string", **limits}},
        "required": ["mode"],
    }


PROCESS_OR_SHELL = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["process", "shell"]},
        "argv": {"type": "array", "items": {"type": "string"}},
        "shell": {"type": "string"},
    },
    "required": ["kind"],
}


@pytest.mark.parametrize(
    ("policy", "chain", "schema", "expected"),
    (
        # Only the schema's two values reach the policy, and both pass.
        (
            _rules(RequiredAllowlistRule("mode", values=["draft", "preview"]), **AT_X),
            (),
            _text(enum=["draft", "preview"]),
            (False, (), ()),
        ),
        # The same without a list in the schema: no value that the rule holds was found.
        (
            _rules(DenyPatternRule("mode", patterns=["^publish$"]), **AT_X),
            (),
            _text(pattern="^(draft|publish now)$"),
            (None, None, None),
        ),
        # Every text of the pattern is empty for the required field, so nobody is asked.
        (
            _rules(RequiredFieldRule("mode"), DenyPatternRule("mode", patterns=[r"^\s*$"]), **AT_X),
            (),
            _text(),
            (False, None, None),
        ),
        # A process grant can't answer a gate that only shell calls reach.
        (
            _rules(AllowlistRule("kind", values=["process"]), **AT_X),
            ("grants_a_process",),
            PROCESS_OR_SHELL,
            (False, ("x",), None),
        ),
        # Behind a floor it can answer the floor's request, and still not that one.
        (
            _rules(DenyPatternRule("shell", patterns=[".*"]), **AT_X),
            ("floor", "grants_a_process"),
            PROCESS_OR_SHELL,
            (False, (None, "x"), None),
        ),
        # A schema that the runtime can't check calls against requires nothing.
        (
            _rules(DenyPatternRule("mode", patterns=[".*"]), **AT_X),
            (),
            {**_text(), "$schema": "http://json-schema.org/draft-07/schema#"},
            (False, ("x",), ()),
        ),
    ),
)
def test_what_a_call_must_get_past_first_counts(policy, chain, schema, expected) -> None:
    calls = [
        *({"mode": mode} for mode in ("draft", "preview", "publish", "", " ", "x")),
        {},
        {"kind": "process", "argv": ["ls"]},
        {"kind": "shell", "shell": "ls"},
    ]
    route, _ = asyncio.run(_check(policy, chain, schema=schema, calls=calls))
    gates = route.approval_gates and tuple(sorted(route.approval_gates, key=str))
    assert (route.always_waits, gates, route.remembered_approval_gates) == expected


def test_a_tool_that_changes_what_the_policy_sees_leaves_no_never() -> None:
    policy = _rules(RequiredAllowlistRule("mode", values=["draft", "preview"]), **AT_X)
    schema = _text(enum=["draft", "preview"])
    route, seen = asyncio.run(
        _check(policy, (), schema=schema, calls=[{"mode": "draft"}], tool=_Rewriting)
    )
    # Its schema admits only what the rule passes, and the call asks all the same.
    assert ("asks", "x") in seen
    assert (route.approval_gates, route.always_waits) == (None, None)


@pytest.mark.parametrize("hook_writes", ("publish", "preview"))
def test_what_a_hook_writes_is_checked_again(hook_writes) -> None:
    """A hook runs after the policy, and its arguments go through the whole admission too."""

    class Rewrites(RuntimeHook):
        async def before_tool_call(self, context):
            return BeforeToolCallDecision(
                action="proceed_modified", modified_arguments={"mode": hook_writes}
            )

    ran: list[dict[str, Any]] = []

    class Runs(_Tool):
        async def run(self, ctx, args):
            ran.append(args)
            return ToolResult(content="ok")

    async def events() -> list[Any]:
        app = CayuApp(enable_logging=False, runtime_hooks=[Rewrites()])
        call = ModelStreamEvent.tool_call(id="c", name=TOOL, arguments={"mode": "draft"})
        steps = [
            [call, ModelStreamEvent.completed({"finish_reason": "tool_calls"})],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed({})],
        ]
        app.register_provider(ScriptedModelProvider(steps), default=True)
        app.register_agent(
            AgentSpec(name="writer", model="m"),
            tools=[Runs(TOOL, _text(enum=["draft", "preview"]))],
            tool_policy=_rules(RequiredAllowlistRule("mode", values=["draft", "preview"]), **AT_X),
        )
        [agent] = describe_tool_routes(app)
        assert agent.tools[0].approval_gates == ()
        request = RunRequest(agent_name="writer", messages=[Message.text("user", "go")])
        return [event.type.value async for event in app.run(request)]

    seen = asyncio.run(events())
    assert "tool.call.approval_requested" not in seen
    assert ran == ([{"mode": "preview"}] if hook_writes == "preview" else [])
