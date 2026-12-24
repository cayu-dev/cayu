"""Warn when a project's improvement objectives leave the editing scope unstated.

Without `scope`, the meaning of `[mutable_surfaces]` follows from whether paths are
listed, and a reader can only infer it. Stating `scope` keeps what a change may edit the
same for every reader. The objectives file is read as TOML, without validating it:
`cayu objectives validate` reports a declaration's problems, so this check stays quiet
whenever the file can't be found or read.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

CODE = "EDITING_SCOPE_UNSTATED"


def editing_scope_findings(root: Path) -> tuple[ProjectDiagnostic, ...]:
    from cayu.evals.objectives import ProjectImprovementError, _discover_improvement

    try:
        source = _discover_improvement(root)
    except ProjectImprovementError:
        return ()
    if source is None or not isinstance(source.improvement, Mapping):
        return ()
    objectives = cast("Mapping[str, object]", source.improvement).get("objectives")
    if not isinstance(objectives, str):
        return ()
    try:
        document = tomllib.loads((source.pyproject.parent / objectives).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    surface = document.get("mutable_surfaces", {})
    if not isinstance(surface, dict) or "scope" in surface:
        return ()
    listed = bool(surface.get("body_paths"))
    return (
        ProjectDiagnostic(
            code=CODE,
            severity=DiagnosticSeverity.WARNING,
            subject="improvement objectives",
            path=f"{objectives}:[mutable_surfaces].scope",
            message=(
                "The objectives don't state an editing scope, so the scope is inferred: "
                + (
                    "listed body paths are read as restricted editing."
                    if listed
                    else "without body paths, readers take this as a request for the whole Agent."
                )
            ),
            hint=(
                'State it under [mutable_surfaces]: scope = "whole_agent" for the whole '
                'implementation, or scope = "restricted" with the body_paths a change may '
                "edit (none for no file edits)."
            ),
            tags=("configuration",),
            documentation_anchor="cayu guide diagnostics#editing-scope-unstated",
            verification_command="cayu objectives validate",
        ),
    )
