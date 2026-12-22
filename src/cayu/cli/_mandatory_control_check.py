"""Compare the mandatory controls a project declares with what its policies gate.

``[[mandatory_controls]]`` in the improvement objectives states which tools always need a
person. Declaring one changes no policy, so the declaration and the application can
disagree. This reads the objectives file and the built application's manifest. An
objectives file that can't be read or parsed is left to ``cayu objectives validate``.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

if TYPE_CHECKING:
    from cayu.evals.objectives import MandatoryControlV1, ProjectObjectivesV1
    from cayu.runtime.manifest import AppManifest, ToolManifest

NOT_GATED = "MANDATORY_CONTROL_NOT_GATED"
TOOL_MISSING = "MANDATORY_CONTROL_TOOL_MISSING"
UNVERIFIED = "MANDATORY_CONTROL_UNVERIFIED"
UNDECLARED = "MANDATORY_CONTROL_UNDECLARED"


def mandatory_control_findings(root: Path, manifest: AppManifest) -> tuple[ProjectDiagnostic, ...]:
    """Findings where the declared controls and the application's policies disagree."""

    declared = _declared_objectives(root)
    if declared is None:
        return ()
    path, objectives, whole_agent = declared
    findings = [
        finding
        for control in objectives.mandatory_controls
        for finding in _control_findings(path, control, manifest)
    ]
    if whole_agent:
        controlled = {control.tool_name for control in objectives.mandatory_controls}
        findings += _undeclared_findings(path, controlled, manifest)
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


def _always_gated(tool: ToolManifest) -> bool:
    return tool.policy_coverage in {"approval_required", "denied"} or tool._approval_floored


def _control_findings(
    path: str, control: MandatoryControlV1, manifest: AppManifest
) -> Iterator[ProjectDiagnostic]:
    name = control.tool_name
    registered = [
        (agent.name, tool._opaque_policy or agent.tool_policy, tool)
        for agent in manifest.agents
        for tool in agent.tools
        if tool.name == name
    ]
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
    for agent, policy, tool in registered:
        if _always_gated(tool):
            continue
        parameters = {"agent": agent, "tool": name, "coverage": tool.policy_coverage}
        subject = f"tool:{agent}/{name}"
        if tool.policy_coverage == "unknown" and tool.effect == "external":
            # Already reported, as an unknown or an application-owned decision.
            continue
        if tool.policy_coverage == "unknown" and control.approval_gate is None:
            yield _finding(
                UNVERIFIED,
                path,
                subject=subject,
                severity=DiagnosticSeverity.INFO,
                message=(
                    f"Whether agent '{agent}' always asks a person before mandatory control "
                    f"'{name}' runs couldn't be verified: {policy} decides it in its own code."
                ),
                hint=(
                    "Keep that policy tested, or put ApprovalFloorToolPolicy around it with this "
                    "tool in its tools."
                ),
                parameters=parameters,
            )
        elif control.approval_gate is not None:
            yield _finding(
                UNVERIFIED,
                path,
                subject=subject,
                severity=DiagnosticSeverity.INFO,
                message=(
                    f"Whether agent '{agent}' asks a person at gate '{control.approval_gate}' of "
                    f"mandatory control '{name}' couldn't be verified: the application's manifest "
                    "doesn't list approval gates."
                ),
                hint=(
                    "Test that gate in the project, or drop approval_gate and require approval "
                    "for every call of the tool."
                ),
                parameters={**parameters, "approval_gate": control.approval_gate},
            )
        else:
            yield _finding(
                NOT_GATED,
                path,
                subject=subject,
                message=(
                    f"Mandatory control '{name}' can run without a person in agent '{agent}': "
                    f"its policy coverage is '{tool.policy_coverage}' under {policy}."
                ),
                hint=(
                    f"Require approval for every call of '{name}' in agent '{agent}', for "
                    "example with AlwaysRequireApprovalToolPolicy, or remove the entry if the "
                    "tool doesn't need a person."
                ),
                parameters=parameters,
            )


def _undeclared_findings(
    path: str, controlled: set[str], manifest: AppManifest
) -> Iterator[ProjectDiagnostic]:
    for agent in manifest.agents:
        for tool in agent.tools:
            pauses = _always_gated(tool) and tool.policy_coverage != "denied"
            if not pauses or tool.name in controlled:
                continue
            yield _finding(
                UNDECLARED,
                path,
                subject=f"tool:{agent.name}/{tool.name}",
                message=(
                    f"Tool '{tool.name}' of agent '{agent.name}' always asks a person, but "
                    "whole-Agent editing could change that and no mandatory control names it."
                ),
                hint=(
                    f'Add [[mandatory_controls]] with tool_name = "{tool.name}", and set '
                    'scope = "restricted" with the body_paths a change may edit.'
                ),
                parameters={
                    "agent": agent.name,
                    "tool": tool.name,
                    "coverage": tool.policy_coverage,
                },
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
