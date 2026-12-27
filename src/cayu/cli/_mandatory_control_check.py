"""Compare the mandatory controls a project declares with what its policies gate.

``[[mandatory_controls]]`` in the improvement objectives states which tools always need a
person. Declaring one changes no policy, so the declaration and the application can
disagree. This reads the objectives file, the built application's manifest and its tool
routes (``cayu.runtime.describe_tool_routes``). An objectives file that can't be read or
parsed is left to ``cayu objectives validate``.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.evals.objectives import MandatoryControlV1, ProjectObjectivesV1
    from cayu.runtime.manifest import AppManifest, ToolManifest
    from cayu.runtime.tool_routes import ToolRoute

NOT_GATED = "MANDATORY_CONTROL_NOT_GATED"
TOOL_MISSING = "MANDATORY_CONTROL_TOOL_MISSING"
UNVERIFIED = "MANDATORY_CONTROL_UNVERIFIED"
UNDECLARED = "MANDATORY_CONTROL_UNDECLARED"


@dataclass(frozen=True)
class _RegisteredTool:
    agent: str
    policy: str
    tool: ToolManifest
    route: ToolRoute

    @property
    def always_gated(self) -> bool:
        return self.route.always_waits or self.route.policy_coverage == "denied"


def mandatory_control_findings(
    root: Path, app: CayuApp, manifest: AppManifest
) -> tuple[ProjectDiagnostic, ...]:
    """Findings where the declared controls and the application's policies disagree."""

    declared = _declared_objectives(root)
    if declared is None:
        return ()
    from cayu.runtime.tool_routes import describe_tool_routes

    path, objectives, whole_agent = declared
    # Both list the same registrations in the same order.
    registered = [
        _RegisteredTool(agent.name, agent.tool_policy, tool, route)
        for agent, routes in zip(manifest.agents, describe_tool_routes(app), strict=True)
        for tool, route in zip(agent.tools, routes.tools, strict=True)
    ]
    findings = [
        finding
        for control in objectives.mandatory_controls
        for finding in _control_findings(path, control, registered)
    ]
    if whole_agent:
        controlled = {control.tool_name for control in objectives.mandatory_controls}
        findings += _undeclared_findings(path, controlled, registered)
    return tuple(findings)


def _declared_objectives(root: Path) -> tuple[str, ProjectObjectivesV1, bool] | None:
    """The objectives' path and contents, and whether they state ``whole_agent``."""

    from cayu.evals.objectives import _discover_improvement, load_project_objectives

    source = _discover_improvement(root)
    if source is None or not isinstance(source.improvement, Mapping):
        return None
    path = cast("Mapping[str, object]", source.improvement).get("objectives")
    if not isinstance(path, str):
        return None
    file = source.pyproject.parent / path
    try:
        objectives = load_project_objectives(file)
        # The parsed scope may be inferred from the paths; only a stated one counts here.
        surface = tomllib.loads(file.read_text(encoding="utf-8")).get("mutable_surfaces", {})
    except (OSError, ValueError):
        return None
    return path, objectives, surface.get("scope") == "whole_agent"


def _control_findings(
    path: str, control: MandatoryControlV1, tools: list[_RegisteredTool]
) -> Iterator[ProjectDiagnostic]:
    name = control.tool_name
    registered = [item for item in tools if item.tool.name == name]
    if not registered:
        yield _finding(
            TOOL_MISSING,
            path,
            subject=f"tool:{name}",
            message=f"Mandatory control '{name}' names no tool that any agent registers.",
            hint=(
                "Correct tool_name to the registered tool's exact name, or remove the entry if "
                "the tool is gone."
            ),
            parameters={"tool": name},
        )
    gates_known = all(
        item.route.approval_gates is not None and item.route.remembered_approval_gates is not None
        for item in registered
    )
    for item in registered:
        if item.always_gated:
            continue
        agent, tool, route = item.agent, item.tool, item.route
        parameters = {"agent": agent, "tool": name, "coverage": tool.policy_coverage}
        subject = f"tool:{agent}/{name}"
        if tool.policy_coverage == "unknown" and tool.effect == "external":
            # Already reported, as an unknown or an application-owned decision.
            continue
        unread = (
            f"{route.deciding_policy} decides it in its own code"
            if route.policy_coverage == "unknown"
            else "its policies may let a call through, and no call was found that they do"
        )
        if route.always_waits is None and control.approval_gate is None:
            yield _finding(
                UNVERIFIED,
                path,
                subject=subject,
                severity=DiagnosticSeverity.INFO,
                message=(
                    f"Whether agent '{agent}' always asks a person before mandatory control "
                    f"'{name}' runs couldn't be verified: {unread}."
                ),
                hint=(
                    "Keep that policy tested, or put ApprovalFloorToolPolicy around it with this "
                    "tool in its tools."
                ),
                parameters=parameters,
            )
        elif control.approval_gate is not None:
            gate = control.approval_gate
            asks = gate in (route.approval_gates or ())
            remembered = gate in (route.remembered_approval_gates or ())
            if asks and not remembered and route.remembered_approval_gates is not None:
                continue
            where = f"gate '{gate}' of mandatory control '{name}'"
            if not gates_known:
                message = (
                    f"Whether agent '{agent}' asks a person at {where} couldn't be verified: "
                    f"the policies of '{name}' leave something open that no call was found to "
                    "show."
                )
                hint = (
                    "Test that gate in the project, or drop approval_gate and require approval "
                    "for every call of the tool."
                )
            elif asks:
                message = (
                    f"Calls at {where} can run without a person in agent '{agent}': a remembered "
                    "approval can answer them."
                )
                hint = (
                    f"Give the policy that remembers approvals a mandatory control on '{name}' "
                    f"with approval_gate '{gate}', or remove the entry if the gate doesn't need "
                    "a person each time."
                )
            else:
                named = ", ".join(f"'{known}'" for known in route.approval_gates or () if known)
                message = f"No call of agent '{agent}' asks a person at {where}: " + (
                    f"its policy asks at {named}." if named else "its policy names no gate."
                )
                hint = (
                    "Correct approval_gate to the gate the policy names, or require approval at "
                    f"'{gate}' in agent '{agent}'."
                )
            yield _finding(
                NOT_GATED if gates_known else UNVERIFIED,
                path,
                subject=subject,
                severity=DiagnosticSeverity.WARNING if gates_known else DiagnosticSeverity.INFO,
                message=message,
                hint=hint,
                parameters={**parameters, "approval_gate": gate},
            )
        else:
            yield _finding(
                NOT_GATED,
                path,
                subject=subject,
                message=(
                    f"Mandatory control '{name}' can run without a person in agent '{agent}': "
                    f"its policy coverage is '{tool.policy_coverage}' under {item.policy}."
                ),
                hint=(
                    f"Require approval for every call of '{name}' in agent '{agent}', for "
                    "example with AlwaysRequireApprovalToolPolicy, or remove the entry if the "
                    "tool doesn't need a person."
                ),
                parameters=parameters,
            )


def _undeclared_findings(
    path: str, controlled: set[str], tools: list[_RegisteredTool]
) -> Iterator[ProjectDiagnostic]:
    for item in tools:
        agent, tool = item.agent, item.tool
        if not item.route.always_waits or tool.name in controlled:
            continue
        yield _finding(
            UNDECLARED,
            path,
            subject=f"tool:{agent}/{tool.name}",
            message=(
                f"Tool '{tool.name}' of agent '{agent}' always asks a person, but "
                "whole-Agent editing could change that and no mandatory control names it."
            ),
            hint=(
                f'Add [[mandatory_controls]] with tool_name = "{tool.name}". '
                'You can keep scope = "whole_agent".'
            ),
            parameters={"agent": agent, "tool": tool.name, "coverage": tool.policy_coverage},
        )


def _finding(
    code: str,
    path: str,
    *,
    subject: str,
    message: str,
    hint: str,
    parameters: dict[str, str],
    severity: DiagnosticSeverity = DiagnosticSeverity.WARNING,
) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code=code,
        severity=severity,
        subject=subject,
        path=f"{path}:[[mandatory_controls]]",
        message=message,
        hint=hint,
        tags=("configuration", "security"),
        parameters=parameters,
        documentation_anchor=f"cayu guide diagnostics#{code.lower().replace('_', '-')}",
        verification_command="cayu inspect --json && cayu check --json",
    )
