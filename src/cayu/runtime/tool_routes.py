"""Say, for every registered tool, whether the model may call it and who decides the call.

``describe_tool_routes(app)`` reads the registrations of a built application. It runs no
application code: a policy, guard, rule or loop policy of any other type than Cayu's own is
never called or read, only named, and what it decides is reported as unknown. A subclass of a
Cayu type counts as another type, because it can override what the type does. The report
describes the registrations; it can't vouch for Cayu's own classes against code in the same
process that changes them.

What it says of calls rests on two things only. That something happens needs a witness: the
arguments of one call that went through the argument check, the rules, the command resolution
and the grant matcher the runtime itself uses. That nothing else happens needs an upper bound:
what the policies on the call's path can decide at all (``_AnyCall``). A field is known when
every possibility has its witness, and ``None`` otherwise.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from cayu.runtime._tool_invocation.planned_runs import plans_runs
from cayu.runtime.loop_policies import RequireFinalTool
from cayu.runtime.manifest import (
    PARAMETER_RULE_TYPES,
    _approval_validity_rules,
    _decisive_policy,
    _tool_policy_coverage,
    _type_name,
)
from cayu.tools.base import Tool
from cayu.tools.exposure import AllRegisteredToolsExposurePolicy, StaticToolExposurePolicy
from cayu.tools.policy import (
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
    StaticToolPolicy,
    TaintAwareToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    _matched_taint_labels,
)
from cayu.tools.policy_router import ToolPolicyRouter
from cayu.tools.setting_policy import SettingToolPolicy

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.runtime import _runtime_records as runtime_records


@dataclass(frozen=True)
class ToolRoute:
    """How one agent's registration treats one of its tools."""

    tool_name: str
    exposure: Literal["offered", "not_offered", "unknown"]
    """Whether the model may call the tool. ``offered`` is what the registration allows: a
    session's tool capability ceiling can still narrow it. It means "may call", not "can see":
    with ``tool_exposure_mode="stable_catalogue"`` some providers show the model a tool that is
    ``not_offered``, and the runtime refuses the call. ``unknown`` when an exposure policy of
    the application's own chooses, or when a targeted grant or tool discovery can still reach a
    tool the policy leaves out."""
    policy_coverage: Literal["allowed", "denied", "approval_required", "conditional", "unknown"]
    """What the tool policy decides, as in the application's manifest."""
    always_waits: bool | None
    """Whether every call that isn't denied waits for a person. False for a tool that no call
    asks about, and whenever a remembered approval can stand in for the person. False too when
    a call waits only for a run its tool plans: no policy makes the tool plan it. ``None`` when a
    call may get through and none that does was found."""
    approval_gates: tuple[str | None, ...] | None
    """The approval gates at which calls ask a person; ``None`` inside the tuple is a request
    that names no gate. Empty when no call asks. ``None`` instead of a tuple when not every gate
    the policies name was seen to be reached, which is neither "asks" nor "never asks"."""
    remembered_approval_gates: tuple[str | None, ...] | None
    """The gates among ``approval_gates`` where an authorization grant or a preauthorized call
    can stand in for the person. ``None`` when that isn't known of every one."""
    held_approval_gates: tuple[str | None, ...] | None
    """The gates among ``approval_gates`` where the policy holds calls
    (``ToolPolicyDecision.HOLD``): the person is asked beside the conversation, which goes on.
    Empty when no call is held, as with a tool that can't be, whose calls ask in the
    conversation. A fork's calls and those made with ``call_tool`` always ask there. ``None``
    when it isn't known of every gate."""
    approval_expires_in_seconds: tuple[float, ...] | None
    """The time limits that approvals of the tool can carry. ``None`` when unknown."""
    approval_validity_rules: tuple[str, ...]
    """Rules that deny an invalid call before approval, as in the application's manifest."""
    parameter_rules: tuple[str, ...]
    """The type names of the parameter rules that decide the tool, in order."""
    guarded: bool
    """Whether a guard stands in front, which can deny calls ``policy_coverage`` allows."""
    deciding_policy: str
    """The type name of the policy behind Cayu's wrappers."""


@dataclass(frozen=True)
class AgentToolRoutes:
    """One agent's tools and the tools its turns must end with."""

    agent: str
    tools: tuple[ToolRoute, ...]
    final_tool_groups: tuple[tuple[str, ...], ...]
    """The ``tool_names`` of each ``RequireFinalTool`` registered on the application, then on
    the agent. Any one tool of a group satisfies it. A run can add loop policies in its
    request, which no registration shows; it can't remove these."""
    other_loop_policies: tuple[str, ...]
    """The type names of the other registered loop policies."""


def describe_tool_routes(app: CayuApp) -> tuple[AgentToolRoutes, ...]:
    """Report every agent's tool routes, sorted by agent and tool name.

    Nothing is run and nothing is stored: the report isn't part of the application's manifest
    or its fingerprint.
    """

    return tuple(
        _agent_routes(app, name, registration)
        for name, registration in sorted(app._agent_registry.registrations.items())
    )


def _agent_routes(
    app: CayuApp, name: str, registration: runtime_records.RegisteredAgentState
) -> AgentToolRoutes:
    loops = (*app._loop_policies, *registration.loop_policies)
    return AgentToolRoutes(
        agent=name,
        tools=tuple(
            _tool_route(registration, tool_name, tool)
            for tool_name, tool in sorted(registration.tools.items())
        ),
        final_tool_groups=tuple(
            loop.tool_names for loop in loops if type(loop) is RequireFinalTool
        ),
        other_loop_policies=tuple(
            _type_name(loop) for loop in loops if type(loop) is not RequireFinalTool
        ),
    )


def _tool_route(
    registration: runtime_records.RegisteredAgentState,
    tool_name: str,
    tool: runtime_records.RegisteredTool,
) -> ToolRoute:
    policy = registration.tool_policy
    decisive, _ = _decisive_policy(policy, tool_name)
    path = _policy_path(policy, tool_name)
    possible, witnessed = _claims(registration, tool, path)
    if plans_runs(tool):
        possible, witnessed = _with_planned_runs(registration, tool, possible, witnessed)

    def known(kind: str) -> tuple[Any, ...] | None:
        claims = {claim for claim in possible if claim[0] == kind}
        if not claims <= witnessed.keys():
            return None
        return tuple(sorted((value for _, value in claims), key=lambda v: (v is None, v or 0)))

    gates, expires = known("asks"), known("expires")
    asks, runs = any(kind == "asks" for kind, _ in possible), ("runs", None)
    return ToolRoute(
        tool_name=tool_name,
        exposure=_exposure(registration, tool_name),
        policy_coverage=_tool_policy_coverage(policy, tool_name, tool.schema),
        always_waits=(
            False if not asks or runs in witnessed else None if runs in possible else True
        ),
        approval_gates=gates,
        remembered_approval_gates=None if gates is None else known("remembered"),
        held_approval_gates=known("holds"),
        approval_expires_in_seconds=None if gates is None else expires,
        approval_validity_rules=_approval_validity_rules(policy, tool_name, tool.schema),
        parameter_rules=(
            tuple(_type_name(rule) for rule in decisive.rules.get(tool_name, ()))
            if type(decisive) is ParameterConstrainedToolPolicy
            else ()
        ),
        guarded=any(type(item) is GuardedToolPolicy and bool(item.guards) for item in path),
        deciding_policy=_type_name(decisive),
    )


def _exposure(
    registration: runtime_records.RegisteredAgentState, tool_name: str
) -> Literal["offered", "not_offered", "unknown"]:
    policy = registration.tool_exposure_policy
    if tool_name in registration.proposal_tool_names:
        # The runtime hides a proposal-only tool from the model under every policy.
        return "not_offered"
    if type(policy) is AllRegisteredToolsExposurePolicy:
        return "offered"
    if type(policy) is not StaticToolExposurePolicy:
        return "unknown"
    if tool_name in policy.tools:
        return "offered"
    if registration.targeted_tool_mode is None and registration.tool_discovery_mode is None:
        return "not_offered"
    return "unknown"


class _Unread:
    """The gate of a decision that code Cayu doesn't read makes."""


_UNREAD = _Unread()
_Gate = str | _Unread | None


@dataclass(frozen=True)
class _Outcome:
    """One way a policy can decide a call, with what the policies around it can see of it."""

    decision: ToolPolicyDecision
    gate: _Gate = None
    """The gate the result names. An allow can name one too: a preauthorized call keeps the
    gate it was asked at, so the policies further out still match it."""
    expires_in_seconds: float | None = None
    mandatory: bool = False
    """An ask that no preauthorization answers."""
    answered: frozenset[_Gate] = frozenset()
    """The gates where a grant or a preauthorization already stood in for the person. A policy
    further out can still ask about such a call, at another gate."""

    def claims(self) -> Iterator[_Claim]:
        """What the report says when a call ends like this."""

        if self.decision is ToolPolicyDecision.ALLOW:
            yield "runs", None
            for gate in self.answered:
                yield "remembered", gate
        else:
            yield "asks", self.gate
            holds = self.decision is ToolPolicyDecision.HOLD
            yield "holds" if holds else "requires", self.gate
            if self.expires_in_seconds is not None:
                yield "expires", self.expires_in_seconds


# ``asks`` says that a person decides, ``holds`` or ``requires`` where: beside the conversation or
# in it.
_Claim = tuple[Literal["runs", "asks", "holds", "requires", "remembered", "expires"], Any]

# A denied call has no outcome here: nothing the report says depends on one.
_ALLOW = _Outcome(ToolPolicyDecision.ALLOW)
_ASK = _Outcome(ToolPolicyDecision.REQUIRE_APPROVAL)

# What code that isn't read can come to.
_ANYTHING = {
    _Outcome(decision, _UNREAD)
    for decision in ToolPolicyDecision
    if decision is not ToolPolicyDecision.DENY
}
_ABSENT: Any = object()


@dataclass(frozen=True)
class _AnyCall:
    """Every call at once, for the upper bound: with it a policy gives all it can decide.

    What is held against a call here is only what all calls have in common for certain.
    """

    selector: str | None = None
    """The structured command that all these calls name; ``None``: one that no policy knows."""
    lists: Mapping[str, list[Any]] = field(default_factory=dict)
    """The only values the argument check lets an argument have, ``_ABSENT`` among them."""
    required: frozenset[str] = frozenset()
    """The arguments without which the argument check refuses a call."""


# The arguments the policies see of one call, or all calls.
_Call = dict[str, Any] | _AnyCall


def _policy_path(policy: ToolPolicy, tool_name: str) -> list[ToolPolicy | None]:
    """The policies a call of the tool goes through, outermost first.

    It ends with the policy that decides, or with ``None`` when the last one has no policy
    behind it.
    """

    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    path: list[ToolPolicy | None] = []
    current: ToolPolicy | None = policy
    while True:
        path.append(current)
        if type(current) is ToolPolicyRouter:
            current = current.policy_for(tool_name)
        elif type(current) is ApprovalFloorToolPolicy:
            current = current.inner
        elif (
            type(current) is GuardedToolPolicy
            or type(current) is ToolAuthorizationGrantPolicy
            or type(current) is PreauthorizedToolCallPolicy
        ):
            current = current.then
        elif type(current) is StructuredCommandToolPolicy:
            base = current._base_policy
            current = AllowAllToolPolicy() if base is None else base
        else:
            return path
        if any(current is seen for seen in path):
            # No constructor builds a cycle. The path ends at a wrapper, which reads as unknown.
            return path


def _claims(
    registration: runtime_records.RegisteredAgentState,
    tool: runtime_records.RegisteredTool,
    path: list[ToolPolicy | None],
    planned_by: runtime_records.RegisteredTool | None = None,
) -> tuple[set[_Claim], dict[_Claim, dict[str, Any]]]:
    """What calls of the tool can come to at all, and for what does happen, a call that shows it.

    A run that another tool plans is held with that tool's call, so when that one can be.
    """

    from cayu.runtime._held_tool_calls import why_never_held

    waits = planned_by or tool
    # A proposal waits in a session of its own already.
    holdable = waits.name not in registration.proposal_tool_names and why_never_held(waits) is None

    def follow(call: _Call) -> Iterator[_Claim]:
        outcomes = set(_deciding_outcomes(path[-1], tool.name, call, registration))
        for layer in reversed(path[:-1]):
            outcomes = {
                passed
                for outcome in outcomes
                for passed in _through(layer, outcome, tool.name, call)
            }
        for outcome in outcomes:
            if not holdable and outcome.decision is ToolPolicyDecision.HOLD:
                outcome = replace(outcome, decision=ToolPolicyDecision.REQUIRE_APPROVAL)
            yield from outcome.claims()

    possible = {claim for call in _all_calls(tool, path) for claim in follow(call)}
    witnessed: dict[_Claim, dict[str, Any]] = {}
    for arguments in _likely_calls(tool, path):
        if possible <= witnessed.keys():
            break
        seen = _admitted(tool, arguments)
        if seen is not None:
            for claim in follow(seen):
                witnessed.setdefault(claim, arguments)
    return possible, witnessed


def _with_planned_runs(
    registration: runtime_records.RegisteredAgentState,
    tool: runtime_records.RegisteredTool,
    possible: set[_Claim],
    witnessed: dict[_Claim, dict[str, Any]],
) -> tuple[set[_Claim], dict[_Claim, dict[str, Any]]]:
    """The claims of a call whose tool plans runs, from those of the call alone.

    The call gets the strongest answer of its own and its runs' (``decide_with_plan``). Which
    runs it plans is the tool's own code. So what they can add is possible and never seen, and
    what they can change isn't shown by the call alone. That a call runs stays shown: it does
    when its tool plans nothing.
    """

    if not possible:
        # Every call is denied, and then the runtime doesn't ask for the plan.
        return possible, witnessed
    added: set[_Claim] = set()
    refused = False
    for inner in tool.runs_tools:
        path = _policy_path(registration.tool_policy, inner.name)
        runs, _ = _claims(registration, inner, path, planned_by=tool)
        if inner.name in registration.proposal_tool_names or not runs:
            refused = True
            continue
        refused = refused or _may_refuse(path, inner.name)
        added |= runs
        if inner.tool.approval_reason is not None and ("runs", None) in runs:
            added |= {("asks", None), ("requires", None)}
    kinds = {kind for kind, _ in added}
    hidden: set[str] = set()
    if "asks" in kinds:
        hidden.add("remembered")
    if "requires" in kinds:
        # It is stronger than a hold, whose gate then isn't the call's.
        hidden.add("holds")
    if "expires" in kinds:
        # The shortest time limit of all is the call's.
        hidden.add("expires")

    def stays(claim: _Claim) -> bool:
        kind, gate = claim
        if kind == "runs":
            return True
        if refused or kind in hidden:
            return False
        return kind != "asks" or "holds" not in hidden or ("requires", gate) in witnessed

    shown = {claim: arguments for claim, arguments in witnessed.items() if stays(claim)}
    alone = {kind for kind, _ in possible}

    def changes(claim: _Claim) -> bool:
        # A run's answer replaces only a weaker one. Its time limit counts beside any that waits.
        kind, gate = claim
        if "runs" in alone:
            return kind != "runs"
        stronger = "holds" in alone and kind in ("asks", "requires")
        return kind == "expires" or (stronger and ("requires", gate) in added)

    return possible | {claim for claim in added if changes(claim)}, shown


def _may_refuse(path: list[ToolPolicy | None], tool_name: str) -> bool:
    """Whether the policies can deny a run of the tool that the argument check lets through."""

    if _command_layers(path, tool_name) or any(
        type(layer) is GuardedToolPolicy and layer.guards for layer in path
    ):
        return True
    policy = path[-1]
    if type(policy) is ParameterConstrainedToolPolicy:
        denies = {RequiredFieldRule, RequiredAllowlistRule}
        rules = {type(rule) for rule in policy.rules.get(tool_name, ())}
        return bool(rules) and (
            policy.decision is ToolPolicyDecision.DENY
            or bool(rules & denies)
            or not rules <= set(PARAMETER_RULE_TYPES)
        )
    if type(policy) is TaintAwareToolPolicy:
        return policy.decision is ToolPolicyDecision.DENY and bool(
            policy.protected_labels_for_tool(tool_name)
        )
    if type(policy) is SettingToolPolicy:
        return ToolPolicyDecision.DENY in policy.possible_decisions()
    return policy is not None and type(policy) not in (
        AllowAllToolPolicy,
        AlwaysRequireApprovalToolPolicy,
        StaticToolPolicy,
    )


def _admitted(
    tool: runtime_records.RegisteredTool, arguments: dict[str, Any]
) -> dict[str, Any] | None:
    """What the runtime shows the policies of a call, or ``None`` when it may refuse it first.

    A tool of the application's own that changes either step isn't asked.
    """

    from cayu.runtime._tool_invocation.admission import _registered_tool_argument_error

    kind = type(tool.tool)
    if not kind.__module__.startswith("cayu.") and (
        kind._argument_error is not Tool._argument_error
        or kind._policy_argument_sets is not Tool._policy_argument_sets
    ):
        return None
    if _registered_tool_argument_error(tool, arguments):
        return None
    views = tool.tool._policy_argument_sets(arguments)
    # How the decisions on several views become one isn't followed.
    return views[0] if len(views) == 1 else None


def _command_layers(path: list[ToolPolicy | None], tool_name: str) -> list[Any]:
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    return [
        layer
        for layer in path
        if type(layer) is StructuredCommandToolPolicy and tool_name == "run_command"
    ]


def _all_calls(
    tool: runtime_records.RegisteredTool, path: list[ToolPolicy | None]
) -> Iterator[_AnyCall]:
    """All calls of the tool, those of each structured command apart."""

    from cayu.runtime._tool_invocation.admission import _SELF_VALIDATING_TOOLS

    call, schema = _AnyCall(), _enforced_schema(tool)
    if (
        not isinstance(tool.tool, _SELF_VALIDATING_TOOLS)
        and type(tool.tool)._policy_argument_sets is Tool._policy_argument_sets
        # A reference that doesn't resolve turns the whole check off.
        and "$ref" not in (text := json.dumps(schema))
        and "$dynamicRef" not in text
    ):
        # A dot in a rule's name leads into an object, never to an argument with one in its name.
        required = frozenset(name for name in schema.get("required", ()) if "." not in name)
        lists = {
            name: [*declared["enum"], *(() if name in required else (_ABSENT,))]
            for name, declared in schema.get("properties", {}).items()
            if "." not in name and isinstance(declared, dict) and "enum" in declared
        }
        call = _AnyCall(lists=lists, required=required)
    yield call
    selectors = {name for layer in _command_layers(path, tool.name) for name in layer._authorities}
    for selector in sorted(selectors):
        if selector in call.lists.get("selector", selectors):
            yield replace(call, selector=selector, lists={**call.lists, "selector": [selector]})


def _enforced_schema(tool: runtime_records.RegisteredTool) -> dict[str, Any]:
    """The tool's schema, or an empty one when the runtime can't check calls against it."""

    from cayu.tools.gateway import _argument_validator

    return tool.schema if _argument_validator(json.dumps(tool.schema).encode()) else {}


def _likely_calls(
    tool: runtime_records.RegisteredTool, path: list[ToolPolicy | None]
) -> Iterator[dict[str, Any]]:
    """Calls worth trying as witnesses. A bad guess costs an answer, never makes one wrong."""

    decides, schema = path[-1], _enforced_schema(tool)
    rules = (
        decides.rules.get(tool.name, ()) if type(decides) is ParameterConstrainedToolPolicy else ()
    )
    rules = [rule for rule in rules if type(rule) in PARAMETER_RULE_TYPES]
    for layer in path:
        for guard in layer.guards if type(layer) is GuardedToolPolicy else ():
            if type(guard) is RequiredArguments:
                required = guard._rules.get(tool.name, ())
                rules += [RequiredFieldRule(".".join(name)) for name in required]
    commands = [
        command
        for layer in _command_layers(path, tool.name)
        for command in layer._authorities.values()
    ]
    read: dict[str, list[Any]] = {}
    for rule in rules:
        if type(rule) is not EveryCallRule:
            name = rule.parameter
            values = read.setdefault(name, [*_examples(_declared(schema, name)), "a", _ABSENT])
            values += sorted(getattr(rule, "values", getattr(rule, "patterns", ())))
    if "outputMode" in read and commands:
        read["outputMode"] += ["summary", "summary_and_artifact"]
    if "workingDirectory" in read:
        for command in commands:
            read["workingDirectory"] += command.allowed_working_directories
    plain = _example_object(schema)
    # An explicit command is what a process-command grant can answer.
    starts = [plain, {**plain, "argv": ["a"]}]
    starts += [
        {
            "selector": command.selector,
            "args": [word] * max(command.min_arguments, min(1, command.max_arguments)),
            "workingDirectory": command.allowed_working_directories[0],
            "timeoutSeconds": 1,
            "outputMode": "summary",
        }
        for command in commands
        for word in ("a", *command.allowed_literals, *command.allowed_flags)
    ]
    for start in starts:
        # As it is, then changed until every rule passes it, then that call with one value changed.
        yield start
        for name, values in read.items():
            own = [rule for rule in rules if rule.parameter == name]
            refused = _admitted(tool, start) is None
            calls = [start, *(_put(start, name.split("."), value) for value in values)]
            passing = (
                call
                for call in calls
                if all(rule.check(call) is None for rule in own)
                and (refused or _admitted(tool, call) is not None)
            )
            start = next(passing, start)
        yield start
        for name, values in read.items():
            yield from (_put(start, name.split("."), value) for value in values)


def _declared(schema: Any, name: str) -> Any:
    for part in name.split("."):
        schema = schema.get("properties", {}).get(part) if isinstance(schema, dict) else None
    return schema


def _examples(schema: Any) -> list[Any]:
    """A few values, of those the schema seems to describe when it says something of them."""

    schema = schema if isinstance(schema, dict) else {}
    found = [
        *schema.get("enum", ()),
        *(schema[key] for key in ("const", "default") if key in schema),
    ]
    for key in ("anyOf", "oneOf", "allOf"):
        found += [value for branch in schema.get(key, ()) for value in _examples(branch)]
    kinds = schema.get("type", [] if found else "string")
    for kind in [kinds] if isinstance(kinds, str) else kinds:
        if kind == "string":
            length = schema.get("minLength", 1)
            found += ["a" * length, "0" * length, "a" * (length + 1)]
        elif kind in ("integer", "number"):
            found.append(schema.get("minimum", 1))
        elif kind == "array":
            found.append(_examples(schema.get("items"))[:1] * schema.get("minItems", 1))
        elif kind == "object":
            found.append(_example_object(schema))
        else:
            found.append(True if kind == "boolean" else None)
    return found


def _example_object(schema: dict[str, Any]) -> dict[str, Any]:
    return {name: _examples(_declared(schema, name))[0] for name in schema.get("required", ())}


def _put(arguments: Any, name: list[str], value: Any) -> Any:
    """A copy of the arguments with one value set, or taken out."""

    if not name:
        return value
    first, *rest = name
    others = dict(arguments) if isinstance(arguments, dict) else {}
    value = _put(others.pop(first, None), rest, value)
    return others if value is _ABSENT else {**others, first: value}


def _deciding_outcomes(
    policy: ToolPolicy | None,
    tool_name: str,
    call: _Call,
    registration: runtime_records.RegisteredAgentState,
) -> Iterable[_Outcome]:
    """What the deciding policy can make of the call.

    A call stands for its arguments. What else a policy looks at (the environment, a setting's
    value, taint in the session) counts in every state that the registration provides for.
    """

    if policy is None:
        # Without a policy behind it, a grant or preauthorization policy asks about every call.
        return {_ASK}
    if type(policy) is ParameterConstrainedToolPolicy:
        return _rule_outcomes(policy, tool_name, call)
    if type(policy) is SettingToolPolicy:
        decisions = policy.possible_decisions()
    elif type(policy) is TaintAwareToolPolicy:
        decisions = {ToolPolicyDecision.ALLOW}
        protected = policy.protected_labels_for_tool(tool_name)
        labels = {
            label
            for source in policy.taint_sources.keys() & registration.tools.keys()
            for label in policy.labels_for_source_tool(source)
        }
        # A label can also come from where the registration doesn't show it.
        if protected if isinstance(call, _AnyCall) else _matched_taint_labels(labels, protected):
            decisions.add(policy.decision)
    elif type(policy) is AlwaysRequireApprovalToolPolicy:
        return {_asks_as(policy) if policy.tools is None or tool_name in policy.tools else _ALLOW}
    elif type(policy) in (AllowAllToolPolicy, EnvironmentScopedToolPolicy, StaticToolPolicy):
        denied = _tool_policy_coverage(policy, tool_name, {}) == "denied"
        return () if denied else {_ALLOW}
    else:
        # Code that isn't read can decide anything, at any gate, and shows nothing.
        return _ANYTHING if isinstance(call, _AnyCall) else ()
    return {_Outcome(item) for item in decisions if item is not ToolPolicyDecision.DENY}


def _asks_as(policy: AlwaysRequireApprovalToolPolicy | ParameterConstrainedToolPolicy) -> _Outcome:
    return _Outcome(
        ToolPolicyDecision.REQUIRE_APPROVAL, policy.approval_gate, policy.expires_in_seconds
    )


def _rule_outcomes(
    policy: ParameterConstrainedToolPolicy, tool_name: str, call: _Call
) -> Iterable[_Outcome]:
    rules = policy.rules.get(tool_name, ())
    outcomes = {
        ToolPolicyDecision.ALLOW: {_ALLOW},
        ToolPolicyDecision.REQUIRE_APPROVAL: {_asks_as(policy)},
        ToolPolicyDecision.HOLD: {replace(_asks_as(policy), decision=ToolPolicyDecision.HOLD)},
    }
    if not isinstance(call, _AnyCall):
        if any(type(rule) not in PARAMETER_RULE_TYPES for rule in rules):
            return ()
        return outcomes.get(policy._decide(tool_name, call, rules).decision, ())
    known = [rule for rule in rules if type(rule) in PARAMETER_RULE_TYPES]
    allows = not any(type(rule) is EveryCallRule for rule in known)
    asks = not allows or len(known) < len(rules)
    for name in {rule.parameter for rule in known if type(rule) is not EveryCallRule}:
        own = [rule for rule in known if rule.parameter == name]

        def decisions(values: Iterable[Any], own: list[Any] = own, name: str = name) -> set[Any]:
            calls = [_put({}, name.split("."), value) for value in values]
            return {policy._decide(tool_name, call, own).decision for call in calls}

        # What a required field finds missing is denied, never asked about.
        asks = asks or (
            policy.decision in decisions(call.lists[name])
            if name in call.lists
            else any(type(rule) is not RequiredFieldRule for rule in own)
        )
        passing = call.lists.get(name)
        for rule in own:
            if isinstance(rule, (AllowlistRule, RequiredAllowlistRule)) and passing is None:
                passing = [*rule.values, *(() if name in call.required else (_ABSENT,))]
            elif isinstance(rule, DenyPatternRule) and {".*", "(?s).*"} & {*rule.patterns}:
                # It leaves no text, so only a call without the argument passes.
                passing = [] if name in call.required else [_ABSENT]
        if passing is not None and ToolPolicyDecision.ALLOW not in decisions(passing):
            allows = False
    possible = {ToolPolicyDecision.ALLOW} if allows else set()
    if asks:
        possible.add(policy.decision)
    return {outcome for decision in possible for outcome in outcomes.get(decision, ())}


def _through(
    layer: ToolPolicy | None, outcome: _Outcome, tool_name: str, call: _Call
) -> Iterable[_Outcome]:
    """What a call can become when ``layer`` gets ``outcome`` from the policy behind it."""

    from cayu.approvals.authorization_grant_policy import ToolAuthorizationGrantPolicy
    from cayu.approvals.tool_call_preauthorizations import PreauthorizedToolCallPolicy
    from cayu.tools.structured_commands import StructuredCommandToolPolicy

    allowed = outcome.decision is ToolPolicyDecision.ALLOW
    answer = replace(
        outcome,
        decision=ToolPolicyDecision.ALLOW,
        expires_in_seconds=None,
        mandatory=False,
        answered=outcome.answered | {outcome.gate},
    )
    if type(layer) is GuardedToolPolicy and not isinstance(call, _AnyCall):
        # A guard can only deny, so it matters to one call only. One of the application's own
        # may deny any.
        passed = all(
            type(guard) is RequiredArguments and guard._check(tool_name, call) is None
            for guard in layer.guards
        )
        return (outcome,) if passed else ()
    if type(layer) is ApprovalFloorToolPolicy and allowed and tool_name in layer.tools:
        # The floor's request keeps what the allow named.
        return (replace(outcome, decision=ToolPolicyDecision.REQUIRE_APPROVAL),)
    if type(layer) is StructuredCommandToolPolicy and allowed:
        # Its own result replaces the allow, so the gate that one named is gone.
        passed = replace(outcome, gate=None)
        if tool_name != "run_command":
            return (passed,)
        command = _command(layer._authorities, call)
        if command is None:
            return ()
        if command.approval == "required":
            return (
                replace(
                    passed,
                    decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                    expires_in_seconds=command.approval_expires_in_seconds,
                ),
            )
        return (passed,)
    if type(layer) is ToolAuthorizationGrantPolicy:
        reached: set[_Outcome] = set()
        for controlled in _controlled(layer, tool_name, outcome.gate):
            if controlled:
                # It turns an allow into a request, and leaves a hold one.
                decision = ToolPolicyDecision.REQUIRE_APPROVAL if allowed else outcome.decision
                reached.add(replace(outcome, decision=decision, mandatory=True))
            elif allowed:
                reached.add(outcome)
            else:
                # An inner grant policy's own refusal to remember isn't seen out here.
                reached.add(replace(outcome, mandatory=False))
                if tool_name in layer.grantable and _can_be_granted(layer, tool_name, call):
                    reached.add(replace(answer, gate=None))
        return reached
    if (
        type(layer) is PreauthorizedToolCallPolicy
        and not allowed
        and not outcome.mandatory
        and tool_name in layer.tools
    ):
        return (outcome, answer)
    return (outcome,)


def _command(authorities: Mapping[str, Any], call: _Call) -> Any:
    """The structured command a call is resolved to, or ``None`` when it is denied."""

    from cayu.tools.structured_commands import _resolve_structured_command_request

    if isinstance(call, _AnyCall):
        return None if call.selector is None else authorities.get(call.selector)
    try:
        return _resolve_structured_command_request(authorities, call)[0]
    except ValueError:
        return None


def _can_be_granted(policy: ToolAuthorizationGrantPolicy, tool_name: str, call: _Call) -> bool:
    """Whether a grant of the kind the policy takes can cover the call."""

    from cayu.approvals.authorization_grants import (
        ToolAuthorizationGrantUnavailable,
        grant_matcher_from_arguments,
    )

    if isinstance(call, _AnyCall):
        return True
    try:
        return grant_matcher_from_arguments(policy.grantable[tool_name], call).matches(call)
    except (ToolAuthorizationGrantUnavailable, ValueError):
        return False


def _controlled(
    policy: ToolAuthorizationGrantPolicy, tool_name: str, gate: _Gate
) -> Iterable[bool]:
    """Whether a mandatory control covers the call; both answers when its gate isn't known."""

    from cayu.approvals.authorization_grants import is_mandatory_control

    controls = policy.mandatory_controls
    if not isinstance(gate, _Unread):
        return (is_mandatory_control(controls, tool_name=tool_name, approval_gate=gate),)
    if is_mandatory_control(controls, tool_name=tool_name, approval_gate=None):
        return (True,)
    return (False, True) if any(item.tool_name == tool_name for item in controls) else (False,)


__all__ = ["AgentToolRoutes", "ToolRoute", "describe_tool_routes"]
