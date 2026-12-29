from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import Any, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    field_validator,
    model_validator,
)

from cayu._command_diagnostics import CommandDenialCode
from cayu._validation import (
    copy_durable_json_value,
    copy_durable_metadata,
    require_clean_nonblank,
    require_durable_clean_nonblank,
    require_durable_nonblank,
    require_nonblank,
)
from cayu.agents import AgentSpec
from cayu.runtime.execution_identity import (
    ExecutionProfileBehaviorIdentity,
    copy_execution_profile_behavior_identity,
)
from cayu.sessions.records import Session
from cayu.tools.base import ToolEffect


class ToolPolicyDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    # Creates a durable PendingToolApproval checkpoint and interrupts the session for real
    # pause/resume human-in-the-loop approval. (Not the same as
    # CommandPolicyDecision.REQUIRE_COMMAND_APPROVAL, which only refuses a command inline without pausing.)
    REQUIRE_APPROVAL = "require_approval"
    # Asks a person too, but in a session of its own: this call's result says that it waits,
    # and the conversation goes on. ``cayu guide outside-text`` says what can't be held.
    HOLD = "hold"


ANY_TAINT_LABEL = "*"
TAINT_LABELS_METADATA_KEY = "cayu:taint_labels"
# Set to True in a ToolPolicyRequest's metadata when a call is being re-authorized because a
# before_tool_call hook modified the arguments. Stateful policies (rate limiters, counters, audit
# sinks) can re-check the limit but skip re-incrementing so a hook-modified call counts once.
# Also set when a person's changed arguments or a profile adoption re-check a paused call. The
# runtime owns it: admission drops any caller-supplied value, and run and fork requests refuse it.
TOOL_POLICY_REAUTHORIZATION_METADATA_KEY = "cayu:tool_policy_reauthorization"
# Set to True in a ToolPolicyRequest's metadata only when ``CayuApp.preview_tool_call`` asks
# what a call would be decided, so a stateful policy can skip counting it. The runtime owns it:
# admission drops any caller-supplied value, and run and fork requests refuse it.
TOOL_POLICY_DRY_RUN_METADATA_KEY = "cayu:dry_run"
# Names the approval gate (class of decision) on a REQUIRE_APPROVAL result.
# Re-exported as ``cayu.approvals.TOOL_APPROVAL_GATE_METADATA_KEY``.
APPROVAL_GATE_METADATA_KEY = "cayu:approval_gate"
# Names the policy that decided, on a result's metadata ("taint_aware", "static").
# A declared name, never call content: telemetry labels policy blocks with it.
POLICY_NAME_METADATA_KEY = "policy"
#: The ``policy`` metadata value of a result from ``TaintAwareToolPolicy``.
TAINT_AWARE_POLICY = "taint_aware"
#: The ``policy`` metadata value of an approval ``ApprovalFloorToolPolicy`` asked for.
APPROVAL_FLOOR_POLICY = "approval_floor"


class ToolPolicyRequest(BaseModel):
    """Input passed to a tool policy before a registered tool executes."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    session: Session
    agent: AgentSpec
    tool_name: str
    tool_call_id: str
    #: Runtime-owned identity of the tool round. A provider may reuse a call id
    #: in a later round, so a logical invocation is the round and call id together.
    tool_round_id: str | None = None
    tool_effect: ToolEffect = ToolEffect.EXTERNAL
    arguments: dict[str, Any] = Field(default_factory=dict)
    #: The whole call's arguments, set by the runtime only when ``arguments`` is a
    #: projection a tool made for its policy (one target of a batched call, say).
    call_arguments: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    environment_name: str | None = None
    workspace_id: str | None = None
    #: Whether the application named the workspace (see ``Workspace.workspace_id_explicit``).
    workspace_id_explicit: StrictBool = False
    #: The name of the ``ToolPlace`` when another tool runs this one there; ``None`` for a
    #: model's own call. ``environment_name`` stays the session's, and ``workspace_id`` is
    #: the place's. No remembered answer of a person covers a request with a place.
    place: str | None = Field(default=None, exclude_if=lambda value: value is None)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool_name", "tool_call_id")
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("environment_name", "workspace_id", "tool_round_id", "place")
    @classmethod
    def validate_optional_names(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("arguments", "metadata", mode="before")
    @classmethod
    def copy_json_fields(cls, value: dict[str, Any], info) -> dict[str, Any]:
        return copy_durable_json_value(value, info.field_name)

    @field_validator("call_arguments", mode="before")
    @classmethod
    def copy_call_arguments(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if value is None else copy_durable_json_value(value, "call_arguments")


class ToolPolicyResult(BaseModel):
    """Authorization decision for one tool call.

    ``approval_expires_in_seconds`` is honored only when ``decision`` is
    ``REQUIRE_APPROVAL`` (or ``HOLD``, see below): the runtime converts it to an absolute
    ``expires_at`` on the pending approval checkpoint, after which resolution
    deterministically denies the round. ``None`` means the approval never
    expires. A call decided as ``HOLD`` waits in a session of its own, where this policy is
    asked again: what it returns there bounds that wait.

    ``replay_after_worker_loss`` is accepted only when ``decision`` is
    ``REQUIRE_APPROVAL``. When ``True``, a takeover after worker loss may replay an
    interrupted approved call of an ``IDEMPOTENT`` tool once under its original
    idempotency key if the approval still holds and current policy does not deny it.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    decision: ToolPolicyDecision
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # This closed code grants publication only to runtime-owned constant text.
    command_denial_code: CommandDenialCode | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    approval_expires_in_seconds: float | None = None
    replay_after_worker_loss: StrictBool = Field(
        default=False,
        exclude_if=lambda value: not value,
    )
    # What the runtime found the call's tool will run (``Tool.planned_runs``). A policy can't
    # set it: only the runtime reads and writes it, on a result it made.
    _planned_runs: tuple[Any, ...] = PrivateAttr(default=())

    @model_validator(mode="after")
    def validate_replay_after_worker_loss(self) -> ToolPolicyResult:
        if (
            self.replay_after_worker_loss
            and self.decision is not ToolPolicyDecision.REQUIRE_APPROVAL
        ):
            raise ValueError("replay_after_worker_loss requires decision REQUIRE_APPROVAL.")
        return self

    @field_validator("reason")
    @classmethod
    def validate_optional_reason(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_durable_nonblank(value, info.field_name)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value)

    @field_validator("approval_expires_in_seconds", mode="before")
    @classmethod
    def validate_approval_expires_in_seconds(cls, value: object) -> float | None:
        if value is None:
            return None
        # mode="before" so a bool is seen raw instead of coerced to 1.0/0.0.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("approval_expires_in_seconds must be a number.")
        seconds = float(value)
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError("approval_expires_in_seconds must be a positive finite number.")
        return seconds


class ToolPolicy(ABC):
    """Authorizes registered tool calls before execution."""

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return a stable application declaration, or ``None`` when non-portable."""

        return None

    #: Tools whose calls this policy decides by the application's own rules, named
    #: one by one. ``cayu check`` can't see inside a custom policy, so an external-effect
    #: tool it decides is an error unless the policy names that tool here; a named tool
    #: is reported as information instead. Cayu still enforces whatever the policy
    #: returns. Empty by default, and never inferred.
    application_owned_tools: frozenset[str] = frozenset()

    @abstractmethod
    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        """Return whether this tool call may execute."""


class ToolPolicyGuard(Protocol):
    """A narrowing guard: return ``None`` to continue or a DENY result.

    Custom guards can declare ``execution_profile_identity`` for portable
    recovery. An undeclared guard keeps the composite process-local.
    """

    async def check(self, request: ToolPolicyRequest) -> ToolPolicyResult | None: ...


class RequiredArguments:
    """Deny missing or empty argument paths before the downstream policy runs."""

    def __init__(self, rules: Mapping[str, Iterable[str]]) -> None:
        copied: dict[str, tuple[tuple[str, ...], ...]] = {}
        for name, parameters in rules.items():
            tool_name = require_clean_nonblank(name, "tool_name")
            if isinstance(parameters, str):
                raise TypeError("Required arguments must be an iterable of parameter paths.")
            copied[tool_name] = tuple(_copy_parameter_path(parameter) for parameter in parameters)
        self._rules = MappingProxyType(copied)

    def _execution_profile_material(self) -> dict[str, object]:
        return {
            "rules": {
                name: [".".join(path) for path in paths]
                for name, paths in sorted(self._rules.items())
            }
        }

    async def check(self, request: ToolPolicyRequest) -> ToolPolicyResult | None:
        return self._check(request.tool_name, request.arguments)

    def _check(self, tool_name: str, arguments: dict[str, Any]) -> ToolPolicyResult | None:
        for path in self._rules.get(tool_name, ()):
            value = _get_argument_path(arguments, path)
            if value is _MISSING or _is_empty_parameter_value(value):
                return ToolPolicyResult(
                    decision=ToolPolicyDecision.DENY,
                    reason=f"Required argument '{'.'.join(path)}' must be present and non-empty. "
                    "Correct the call; approval cannot repair invalid arguments.",
                    metadata={
                        "reason": "invalid_arguments",
                        "parameter": ".".join(path),
                        "rule": "RequiredArguments",
                    },
                )
        return None


class GuardedToolPolicy(ToolPolicy):
    """Apply deny-or-continue guards, then one enforcing downstream policy.

    A guard cannot authorize a call. Invalid returns and ordinary exceptions
    deny with fixed content-free text; cancellation still propagates.
    """

    def __init__(self, *, guards: Iterable[ToolPolicyGuard], then: ToolPolicy) -> None:
        if not isinstance(then, ToolPolicy):
            raise TypeError("then must be a ToolPolicy.")
        copied = tuple(guards)
        if any(not callable(getattr(guard, "check", None)) for guard in copied):
            raise TypeError("Every guard must implement async check(request).")
        self._guards = copied
        self._then = then

    @property
    def guards(self) -> tuple[ToolPolicyGuard, ...]:
        return self._guards

    @property
    def then(self) -> ToolPolicy:
        return self._then

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        for guard in self.guards:
            try:
                result = await guard.check(request.model_copy(deep=True))
                if result is None:
                    continue
                if type(result) is not ToolPolicyResult:
                    raise TypeError("Invalid guard result.")
                result = ToolPolicyResult.model_validate(result.model_dump())
                if result.decision != ToolPolicyDecision.DENY:
                    raise ValueError("A guard can only deny or continue.")
                return result
            except Exception:
                return ToolPolicyResult(
                    decision=ToolPolicyDecision.DENY,
                    reason="Tool policy guard failed closed; repair the guard before retrying.",
                )
        return await self.then.authorize(request.model_copy(deep=True))


class AllowAllToolPolicy(ToolPolicy):
    def _execution_profile_material(self) -> dict[str, object]:
        return {}

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


class StaticToolPolicy(ToolPolicy):
    """Simple allow/deny policy for static tool scopes.

    Deny rules win over allow rules. When `allow` is omitted, all tools are
    allowed except explicitly denied tools. When `allow` is provided, only those
    tools are allowed.
    """

    def __init__(
        self,
        *,
        allow: Iterable[str] | None = None,
        deny: Iterable[str] | None = None,
    ) -> None:
        self.allow = _copy_tool_name_set(allow, "allow") if allow is not None else None
        self.deny = _copy_tool_name_set(deny, "deny") if deny is not None else frozenset()

    def _execution_profile_material(self) -> dict[str, object]:
        return {
            "allow": None if self.allow is None else sorted(self.allow),
            "deny": sorted(self.deny),
        }

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name in self.deny:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason=f"Tool denied by policy: {request.tool_name}",
                metadata={POLICY_NAME_METADATA_KEY: "static"},
            )

        if self.allow is not None and request.tool_name not in self.allow:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY,
                reason=f"Tool not allowed by policy: {request.tool_name}",
                metadata={POLICY_NAME_METADATA_KEY: "static"},
            )

        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


class EnvironmentScopedToolPolicy(ToolPolicy):
    """Pre-authorize explicit tools in named execution environments.

    ``allow`` maps tool names to exact environment names (no wildcards).
    Unlisted tools, empty scopes, and missing or unmatched environments deny.
    Only trusted request context is checked, never model-provided arguments.
    Names are public application identifiers, not credentials. Authorization
    does not establish containment or bypass environment execution admission.
    """

    def __init__(self, *, allow: Mapping[str, Iterable[str]]) -> None:
        if not isinstance(allow, Mapping):
            raise TypeError("allow must be a mapping of tool names to environment names.")
        scopes = {}
        for tool_name, environments in allow.items():
            name = require_clean_nonblank(tool_name, "tool_name")
            scopes[name] = _copy_tool_name_set(environments, "environments")
        self._allow: Mapping[str, frozenset[str]] = MappingProxyType(scopes)

    @property
    def allow(self) -> Mapping[str, frozenset[str]]:
        return self._allow

    def _execution_profile_material(self) -> dict[str, object]:
        return {"allow": {name: sorted(scopes) for name, scopes in sorted(self.allow.items())}}

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.environment_name is not None and request.environment_name in self.allow.get(
            request.tool_name, ()
        ):
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        return ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason="Tool is not authorized in this execution environment.",
            metadata={POLICY_NAME_METADATA_KEY: "environment_scoped"},
        )


class AlwaysRequireApprovalToolPolicy(ToolPolicy):
    """Require caller approval for specific tools (or for every tool).

    When ``tools`` is given, only those tool names require approval and the rest
    are allowed; when omitted, every tool call requires approval. Use this to gate
    side-effecting tools (post a PR comment, send an email) behind
    ``resolve_tool_approval`` without hand-writing a policy — instead of abusing a
    deny-everything rule. ``expires_in_seconds`` bounds how long the resulting
    pending approval stays resolvable before it deterministically denies.
    ``approval_gate`` names the class of decision in the result metadata
    (``cayu:approval_gate``), which authorization grants and mandatory controls
    match on. ``replay_after_worker_loss`` opts approved ``IDEMPOTENT`` calls into
    one automatic replay under their original idempotency key after worker loss.
    """

    def __init__(
        self,
        *,
        tools: Iterable[str] | None = None,
        expires_in_seconds: float | None = None,
        approval_gate: str | None = None,
        replay_after_worker_loss: bool = False,
    ) -> None:
        self.tools = _copy_tool_name_set(tools, "tools") if tools is not None else None
        self.approval_gate = (
            None
            if approval_gate is None
            else require_clean_nonblank(approval_gate, "approval_gate")
        )
        validated = ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            approval_expires_in_seconds=expires_in_seconds,
            replay_after_worker_loss=replay_after_worker_loss,
        )
        self.expires_in_seconds = validated.approval_expires_in_seconds
        self.replay_after_worker_loss = validated.replay_after_worker_loss

    def _execution_profile_material(self) -> dict[str, object]:
        material: dict[str, object] = {
            "tools": None if self.tools is None else sorted(self.tools),
            "expires_in_seconds": self.expires_in_seconds,
        }
        # Omitted when unset so existing profiles keep their fingerprints.
        if self.approval_gate is not None:
            material["approval_gate"] = self.approval_gate
        if self.replay_after_worker_loss:
            material["replay_after_worker_loss"] = True
        return material

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if self.tools is None or request.tool_name in self.tools:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                reason=f"Tool requires caller approval by policy: {request.tool_name}",
                metadata=(
                    {}
                    if self.approval_gate is None
                    else {APPROVAL_GATE_METADATA_KEY: self.approval_gate}
                ),
                approval_expires_in_seconds=self.expires_in_seconds,
                replay_after_worker_loss=self.replay_after_worker_loss,
            )
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


class ApprovalFloorToolPolicy(ToolPolicy):
    """Require approval for named tools wherever ``inner`` (default: allow all) allows them.

    ``tools`` maps each tool name to the reason the approver reads: a string, or a function of
    the call's arguments that answers one. Every other decision is ``inner``'s, so a call it
    denies stays denied and one it sends for approval keeps its result and metadata; an approval
    the floor asks for carries ``{"policy": "approval_floor"}`` in its metadata. ``cayu
    check`` reads it: a named tool is ``approval_required`` wherever ``inner`` allows it.
    """

    def __init__(
        self,
        tools: Mapping[str, str | Callable[[Mapping[str, Any]], str]],
        inner: ToolPolicy | None = None,
    ) -> None:
        inner = AllowAllToolPolicy() if inner is None else inner
        if not isinstance(inner, ToolPolicy):
            raise TypeError("inner must be a ToolPolicy.")
        names = _copy_tool_name_set(tools, "tools")
        if not names:
            raise ValueError("tools names at least one tool.")
        self._inner = inner
        self._tools = names
        self._reasons = MappingProxyType({name: tools[name] for name in names})

    @property
    def inner(self) -> ToolPolicy:
        return self._inner

    @property
    def tools(self) -> frozenset[str]:
        return self._tools

    @property
    def reasons(self) -> Mapping[str, str | Callable[[Mapping[str, Any]], str]]:
        """Each named tool's reason, as given."""

        return self._reasons

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        decided = await self._inner.authorize(request)
        reason = self._reasons.get(request.tool_name)
        if reason is None or decided.decision is not ToolPolicyDecision.ALLOW:
            return decided
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            reason=reason if isinstance(reason, str) else reason(request.arguments),
            metadata={**decided.metadata, POLICY_NAME_METADATA_KEY: APPROVAL_FLOOR_POLICY},
        )


class ParameterRule(ABC):
    """Validates one argument path in a tool call.

    A path can be a top-level argument name such as ``"to"`` or a dotted path
    such as ``"request.url"`` for nested JSON objects.
    """

    @property
    @abstractmethod
    def parameter(self) -> str:
        """Human-readable argument path this rule validates."""

    @abstractmethod
    def check(self, arguments: dict[str, Any]) -> str | None:
        """Return a violation reason, or ``None`` when the arguments satisfy the rule."""

    def violation_metadata(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return safe structured details for a rejected argument.

        Custom rules remain source-compatible: rules that do not override this
        hook continue to emit the standard policy, tool, parameter, rule, and
        rule-index metadata.
        """
        return {}

    def is_validity_violation(self, arguments: dict[str, Any]) -> bool:
        """Whether approval cannot repair this violation; custom rules default to authority."""
        return False


class RequiredFieldRule(ParameterRule):
    """Require an argument path to be present and non-empty."""

    def __init__(self, parameter: str) -> None:
        self._path = _copy_parameter_path(parameter)
        self._parameter = ".".join(self._path)

    @property
    def parameter(self) -> str:
        return self._parameter

    def _execution_profile_material(self) -> dict[str, object]:
        return {
            "component": "cayu.tools.policy:RequiredFieldRule",
            "parameter": self.parameter,
        }

    def check(self, arguments: dict[str, Any]) -> str | None:
        violation = self._violation(arguments)
        return None if violation is None else violation[0]

    def violation_metadata(self, arguments: dict[str, Any]) -> dict[str, Any]:
        # Subclasses may redefine ``check``; only this exact rule knows its category.
        if type(self) is not RequiredFieldRule:
            return {}
        violation = self._violation(arguments)
        return {} if violation is None else {"violation": violation[1]}

    def is_validity_violation(self, arguments: dict[str, Any]) -> bool:
        return type(self) is RequiredFieldRule

    def _violation(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        value = _get_argument_path(arguments, self._path)
        if value is _MISSING:
            return f"Required parameter '{self.parameter}' is missing.", "missing"
        if _is_empty_parameter_value(value):
            return f"Required parameter '{self.parameter}' is empty.", "empty"
        return None


class AllowlistRule(ParameterRule):
    """Allow a present argument only when it matches an allowed string.

    A missing argument is intentionally allowed. Use
    :class:`RequiredAllowlistRule` when omission must fail closed.
    """

    def __init__(self, parameter: str, *, values: Iterable[str]) -> None:
        self._path = _copy_parameter_path(parameter)
        self._parameter = ".".join(self._path)
        self.values = _copy_nonempty_string_set(values, "values")
        if not self.values:
            raise ValueError("AllowlistRule values cannot be empty.")

    @property
    def parameter(self) -> str:
        return self._parameter

    def _execution_profile_material(self) -> None:
        # Exact values may contain private, low-entropy identifiers. Publishing
        # their digest would create an offline guessing oracle.
        return None

    def check(self, arguments: dict[str, Any]) -> str | None:
        violation = self._violation(arguments)
        return None if violation is None else violation[0]

    def violation_metadata(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if type(self) is not AllowlistRule:
            return {}
        violation = self._violation(arguments)
        return {} if violation is None else {"violation": violation[1]}

    def is_validity_violation(self, arguments: dict[str, Any]) -> bool:
        value = _get_argument_path(arguments, self._path)
        return value is not _MISSING and type(value) is not str

    def _violation(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        value = _get_argument_path(arguments, self._path)
        if value is _MISSING:
            return None
        if type(value) is not str:
            return (
                f"Parameter '{self.parameter}' must be a string for allowlist validation.",
                "wrong_type",
            )
        if value not in self.values:
            return f"Parameter '{self.parameter}' value is not allowed.", "disallowed_value"
        return None


class RequiredAllowlistRule(ParameterRule):
    """Require a non-empty string argument that matches an explicit allowlist."""

    def __init__(self, parameter: str, *, values: Iterable[str]) -> None:
        self._path = _copy_parameter_path(parameter)
        self._parameter = ".".join(self._path)
        self.values = _copy_nonempty_string_set(values, "values")
        if not self.values:
            raise ValueError("RequiredAllowlistRule values cannot be empty.")

    @property
    def parameter(self) -> str:
        return self._parameter

    def _execution_profile_material(self) -> None:
        return None

    def check(self, arguments: dict[str, Any]) -> str | None:
        violation = self._violation(arguments)
        return None if violation is None else violation[0]

    def violation_metadata(self, arguments: dict[str, Any]) -> dict[str, Any]:
        violation = self._violation(arguments)
        return {} if violation is None else {"violation": violation[1]}

    def is_validity_violation(self, arguments: dict[str, Any]) -> bool:
        violation = self._violation(arguments)
        return violation is not None and violation[1] != "disallowed_value"

    def _violation(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        value = _get_argument_path(arguments, self._path)
        if value is _MISSING:
            return (
                f"Required allowlisted parameter '{self.parameter}' is missing.",
                "missing",
            )
        if _is_empty_parameter_value(value):
            return (
                f"Required allowlisted parameter '{self.parameter}' is empty.",
                "empty",
            )
        if type(value) is not str:
            return (
                f"Required allowlisted parameter '{self.parameter}' must be a string.",
                "wrong_type",
            )
        if value not in self.values:
            return (
                f"Required allowlisted parameter '{self.parameter}' value is not allowed.",
                "disallowed_value",
            )
        return None


class DenyPatternRule(ParameterRule):
    """Reject a string argument when it matches one of the denied regex patterns."""

    def __init__(self, parameter: str, *, patterns: Iterable[str]) -> None:
        self._path = _copy_parameter_path(parameter)
        self._parameter = ".".join(self._path)
        pattern_list = _copy_nonempty_string_list(patterns, "patterns")
        if not pattern_list:
            raise ValueError("DenyPatternRule patterns cannot be empty.")
        self.patterns = tuple(pattern_list)
        self._compiled_patterns = tuple(re.compile(pattern) for pattern in pattern_list)

    @property
    def parameter(self) -> str:
        return self._parameter

    def _execution_profile_material(self) -> None:
        return None

    def check(self, arguments: dict[str, Any]) -> str | None:
        violation = self._violation(arguments)
        return None if violation is None else violation[0]

    def violation_metadata(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if type(self) is not DenyPatternRule:
            return {}
        violation = self._violation(arguments)
        return {} if violation is None else {"violation": violation[1]}

    def is_validity_violation(self, arguments: dict[str, Any]) -> bool:
        value = _get_argument_path(arguments, self._path)
        return value is not _MISSING and type(value) is not str

    def _violation(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        value = _get_argument_path(arguments, self._path)
        if value is _MISSING:
            return None
        if type(value) is not str:
            return (
                f"Parameter '{self.parameter}' must be a string for pattern validation.",
                "wrong_type",
            )
        for pattern in self._compiled_patterns:
            if pattern.search(value):
                return f"Parameter '{self.parameter}' matches a denied pattern.", "denied_pattern"
        return None


class EveryCallRule(ParameterRule):
    """Match every call so the policy's decision applies to the whole tool.

    With ``ParameterConstrainedToolPolicy(..., decision=REQUIRE_APPROVAL)`` each
    call to the tool pauses for human approval; with ``DENY`` it is blocked. Use
    it for tools whose every invocation is consequential, such as sending a
    message or writing an external record.
    """

    @property
    def parameter(self) -> str:
        return "*"

    def _execution_profile_material(self) -> dict[str, object]:
        return {"component": "cayu.tools.policy:EveryCallRule"}

    def check(self, arguments: dict[str, Any]) -> str | None:
        return "Every call to this tool is subject to the policy decision."


class ParameterConstrainedToolPolicy(ToolPolicy):
    """Validate tool-call arguments with per-tool parameter rules.

    Tools not present in ``rules`` are allowed. For constrained tools, the first
    validity violation always denies: approval cannot repair missing, empty or
    wrongly typed arguments. Authority violations return ``decision`` with a
    structured metadata payload. Validity checks take precedence over authority
    violations, even when an authority rule appears first. ``approval_gate`` names
    the class of decision in REQUIRE_APPROVAL metadata (``cayu:approval_gate``), and
    ``expires_in_seconds`` bounds how long the pending approval stays resolvable before
    it denies, both as for ``AlwaysRequireApprovalToolPolicy``.
    """

    def __init__(
        self,
        rules: dict[str, Iterable[ParameterRule]],
        *,
        decision: ToolPolicyDecision = ToolPolicyDecision.DENY,
        execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None,
        approval_gate: str | None = None,
        expires_in_seconds: float | None = None,
    ) -> None:
        if type(rules) is not dict:
            raise TypeError("ParameterConstrainedToolPolicy rules must be a dict.")
        decision = ToolPolicyDecision(decision)
        if decision == ToolPolicyDecision.ALLOW:
            raise ValueError("ParameterConstrainedToolPolicy decision cannot be ALLOW.")
        if expires_in_seconds is not None and decision == ToolPolicyDecision.DENY:
            raise ValueError("expires_in_seconds needs decision REQUIRE_APPROVAL or HOLD.")
        self.decision = decision
        self.expires_in_seconds = ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            approval_expires_in_seconds=expires_in_seconds,
        ).approval_expires_in_seconds
        self.rules: dict[str, tuple[ParameterRule, ...]] = {}
        for tool_name, tool_rules in rules.items():
            name = require_clean_nonblank(tool_name, "tool_name")
            self.rules[name] = _copy_parameter_rules(tool_rules, f"rules[{name!r}]")
        self._execution_profile_identity = copy_execution_profile_behavior_identity(
            execution_profile_identity
        )
        self.approval_gate = (
            None
            if approval_gate is None
            else require_clean_nonblank(approval_gate, "approval_gate")
        )

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        return copy_execution_profile_behavior_identity(self._execution_profile_identity)

    def _execution_profile_material(self) -> dict[str, Any] | None:
        """Return material only when every rule has a safe exact-type extractor."""

        extractors: dict[
            type[object],
            Callable[[Any], dict[str, object] | None],
        ] = {
            RequiredFieldRule: RequiredFieldRule._execution_profile_material,
            EveryCallRule: EveryCallRule._execution_profile_material,
            AllowlistRule: AllowlistRule._execution_profile_material,
            RequiredAllowlistRule: RequiredAllowlistRule._execution_profile_material,
            DenyPatternRule: DenyPatternRule._execution_profile_material,
        }
        rules: dict[str, list[dict[str, Any]]] = {}
        for tool_name, tool_rules in sorted(self.rules.items()):
            material = []
            for rule in tool_rules:
                extractor = extractors.get(type(rule))
                if extractor is None:
                    return None
                rule_material = extractor(rule)
                if rule_material is None:
                    return None
                material.append(rule_material)
            rules[tool_name] = material
        result: dict[str, Any] = {
            "decision": self.decision.value,
            "rules": rules,
        }
        if self.decision != ToolPolicyDecision.DENY and any(self.rules.values()):
            result["validity_denials_version"] = 1
        # Omitted when unset so existing profiles keep their fingerprints.
        if self.approval_gate is not None:
            result["approval_gate"] = self.approval_gate
        if self.expires_in_seconds is not None:
            result["expires_in_seconds"] = self.expires_in_seconds
        return result

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return self._decide(
            request.tool_name, request.arguments, self.rules.get(request.tool_name, ())
        )

    def _decide(
        self, tool_name: str, arguments: dict[str, Any], rules: Iterable[ParameterRule]
    ) -> ToolPolicyResult:
        """What ``rules`` make of the arguments, with this policy's decision for a violation."""

        authority_result: ToolPolicyResult | None = None
        for index, rule in enumerate(rules):
            violation = rule.check(arguments)
            if violation is not None:
                metadata = {
                    POLICY_NAME_METADATA_KEY: "parameter_constrained",
                    "tool_name": tool_name,
                    "parameter": rule.parameter,
                    "rule": type(rule).__name__,
                    "rule_index": index,
                }
                metadata.update(
                    copy_durable_json_value(
                        rule.violation_metadata(arguments),
                        "violation_metadata",
                    )
                )
                invalid = rule.is_validity_violation(arguments)
                if (
                    not invalid
                    and self.decision != ToolPolicyDecision.DENY
                    and self.approval_gate is not None
                ):
                    metadata[APPROVAL_GATE_METADATA_KEY] = self.approval_gate
                result = ToolPolicyResult(
                    decision=ToolPolicyDecision.DENY if invalid else self.decision,
                    reason=(
                        f"{violation} Correct the call; approval cannot repair invalid arguments."
                        if invalid and self.decision != ToolPolicyDecision.DENY
                        else violation
                    ),
                    metadata=metadata,
                    approval_expires_in_seconds=None if invalid else self.expires_in_seconds,
                )
                if invalid or self.decision == ToolPolicyDecision.DENY:
                    return result
                if authority_result is None:
                    authority_result = result
        return authority_result or ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


class TaintAwareToolPolicy(ToolPolicy):
    """Protect sensitive tools after untrusted tool output enters a session.

    This policy does not scan content for prompt-injection strings. Instead,
    apps classify tool boundaries:

    - ``taint_sources`` maps inbound/untrusted tool names to taint labels.
    - ``protected_tools`` maps sensitive outbound tools to labels that should
      deny or require approval once present in the session.

    Cayu's runtime supplies durable prior labels through
    ``request.metadata["cayu:taint_labels"]`` and adds same-round labels while
    planning a batch of tool calls.

    Every call of a source tool adds its labels, a failed one too, since an error can carry
    outside text. A call whose result says ``no_outside_content`` adds none.
    """

    def __init__(
        self,
        *,
        taint_sources: Mapping[str, Iterable[str]],
        protected_tools: Mapping[str, Iterable[str]],
        decision: ToolPolicyDecision = ToolPolicyDecision.REQUIRE_APPROVAL,
    ) -> None:
        if type(taint_sources) is not dict:
            raise TypeError("TaintAwareToolPolicy taint_sources must be a dict.")
        if type(protected_tools) is not dict:
            raise TypeError("TaintAwareToolPolicy protected_tools must be a dict.")
        copied_sources: dict[str, frozenset[str]] = {}
        for tool_name, labels in taint_sources.items():
            copied_sources[require_clean_nonblank(tool_name, "tool_name")] = _copy_taint_labels(
                labels,
                f"taint_sources[{tool_name!r}]",
                allow_any=False,
            )
        copied_protected: dict[str, frozenset[str]] = {}
        for tool_name, labels in protected_tools.items():
            copied_protected[require_clean_nonblank(tool_name, "tool_name")] = _copy_taint_labels(
                labels,
                f"protected_tools[{tool_name!r}]",
                allow_any=True,
            )
        if not copied_sources:
            raise ValueError("TaintAwareToolPolicy taint_sources cannot be empty.")
        if not copied_protected:
            raise ValueError("TaintAwareToolPolicy protected_tools cannot be empty.")
        decision = ToolPolicyDecision(decision)
        if decision == ToolPolicyDecision.ALLOW:
            raise ValueError("TaintAwareToolPolicy decision cannot be ALLOW.")
        self.taint_sources = MappingProxyType(copied_sources)
        self.protected_tools = MappingProxyType(copied_protected)
        self.decision = decision

    def _execution_profile_material(self) -> dict[str, Any]:
        return {
            "taint_sources": {
                name: sorted(labels) for name, labels in sorted(self.taint_sources.items())
            },
            "protected_tools": {
                name: sorted(labels) for name, labels in sorted(self.protected_tools.items())
            },
            "decision": self.decision.value,
        }

    def labels_for_source_tool(self, tool_name: str) -> frozenset[str]:
        """Return labels added when ``tool_name`` produces a terminal result."""
        return self.taint_sources.get(require_clean_nonblank(tool_name, "tool_name"), frozenset())

    def protected_labels_for_tool(self, tool_name: str) -> frozenset[str]:
        """Return taint labels that protect ``tool_name``."""
        return self.protected_tools.get(
            require_clean_nonblank(tool_name, "tool_name"),
            frozenset(),
        )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        active_labels = set(taint_labels_from_metadata(request.metadata))
        protected_labels = self.protected_labels_for_tool(request.tool_name)
        if not protected_labels:
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

        matched_labels = _matched_taint_labels(active_labels, protected_labels)
        if not matched_labels:
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

        return ToolPolicyResult(
            decision=self.decision,
            reason="Tool call is protected after untrusted data entered the session.",
            metadata={
                POLICY_NAME_METADATA_KEY: TAINT_AWARE_POLICY,
                "tool_name": request.tool_name,
                "taint_labels": sorted(active_labels),
                "matched_taint_labels": sorted(matched_labels),
                "protected_taint_labels": sorted(protected_labels),
            },
        )


_POLICY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")


def policy_name_from_metadata(metadata: Mapping[str, Any]) -> str | None:
    """Return the policy's own name from result metadata, if it is shaped like a name.

    Anything else (free text, a value with spaces) is not a name and returns ``None``,
    so call content can't reach a telemetry label through it.
    """

    name = metadata.get(POLICY_NAME_METADATA_KEY)
    if type(name) is str and _POLICY_NAME.fullmatch(name):
        return name
    return None


def taint_labels_from_metadata(metadata: Mapping[str, Any]) -> frozenset[str]:
    labels = metadata.get(TAINT_LABELS_METADATA_KEY)
    if labels is None:
        return frozenset()
    return _copy_taint_labels(labels, TAINT_LABELS_METADATA_KEY, allow_any=False)


def metadata_with_taint_labels(
    metadata: Mapping[str, Any],
    labels: Iterable[str],
) -> dict[str, Any]:
    copied = copy_durable_metadata(dict(metadata))
    copied[TAINT_LABELS_METADATA_KEY] = sorted(
        _copy_taint_labels(labels, "labels", allow_any=False)
    )
    return copied


def _copy_tool_name_set(value: Iterable[str], field_name: str) -> frozenset[str]:
    if isinstance(value, str | bytes):
        raise TypeError(f"{field_name} must be an iterable of tool names.")
    try:
        names = list(value)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an iterable of tool names.") from exc

    copied: set[str] = set()
    for index, name in enumerate(names):
        copied.add(require_clean_nonblank(name, f"{field_name}[{index}]"))
    return frozenset(copied)


def _copy_nonempty_string_list(value: Iterable[str], field_name: str) -> list[str]:
    if isinstance(value, str | bytes):
        raise TypeError(f"{field_name} must be an iterable of strings.")
    try:
        items = list(value)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an iterable of strings.") from exc
    copied: list[str] = []
    for index, item in enumerate(items):
        copied.append(require_nonblank(item, f"{field_name}[{index}]"))
    return copied


def _copy_nonempty_string_set(value: Iterable[str], field_name: str) -> frozenset[str]:
    return frozenset(_copy_nonempty_string_list(value, field_name))


def _copy_taint_labels(
    value: Iterable[str],
    field_name: str,
    *,
    allow_any: bool,
) -> frozenset[str]:
    labels = _copy_nonempty_string_set(value, field_name)
    if not labels:
        raise ValueError(f"{field_name} cannot be empty.")
    if not allow_any and ANY_TAINT_LABEL in labels:
        raise ValueError(f"{field_name} cannot contain {ANY_TAINT_LABEL!r}.")
    return labels


def _matched_taint_labels(
    active_labels: set[str],
    protected_labels: frozenset[str],
) -> set[str]:
    if ANY_TAINT_LABEL in protected_labels:
        return set(active_labels)
    return active_labels.intersection(protected_labels)


def _copy_parameter_rules(
    value: Iterable[ParameterRule],
    field_name: str,
) -> tuple[ParameterRule, ...]:
    if isinstance(value, ParameterRule):
        raise TypeError(f"{field_name} must be an iterable of ParameterRule instances.")
    try:
        rules = list(value)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an iterable of ParameterRule instances.") from exc
    copied: list[ParameterRule] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, ParameterRule):
            raise TypeError(f"{field_name}[{index}] must be a ParameterRule.")
        copied.append(rule)
    if not copied:
        raise ValueError(f"{field_name} cannot be empty.")
    return tuple(copied)


def _copy_parameter_path(parameter: str) -> tuple[str, ...]:
    cleaned = require_clean_nonblank(parameter, "parameter")
    parts = tuple(require_clean_nonblank(part, "parameter") for part in cleaned.split("."))
    if not parts:
        raise ValueError("parameter must contain at least one path part.")
    return parts


class _MissingArgument:
    pass


_MISSING = _MissingArgument()


def _get_argument_path(arguments: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = arguments
    for part in path:
        if type(current) is not dict or part not in current:
            return _MISSING
        current = current[part]
    return current


def _is_empty_parameter_value(value: Any) -> bool:
    if value is None:
        return True
    if type(value) is str:
        return not value.strip()
    if type(value) in {list, dict}:
        return len(value) == 0
    return False
