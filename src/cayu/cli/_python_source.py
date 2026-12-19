"""Shared handling for source files that exhaust recursion during AST analysis."""

from __future__ import annotations

from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

_IMPORT_SAFETY_TAGS = ("authoring", "configuration", "deploy", "providers", "security")


class SourceRecursionError(Exception):
    """Raised when a CLI source reader hits ``RecursionError`` on a named file."""

    def __init__(self, path: str, *, lineno: int | None = None) -> None:
        self.path = path
        self.lineno = lineno
        super().__init__(source_recursion_message(path, lineno=lineno))


def source_recursion_message(
    path: str,
    *,
    lineno: int | None = None,
    command: str = "cayu check",
) -> str:
    """Return a truthful refusal sentence when analysis hits RecursionError."""
    location = f"{path} at line {lineno}" if lineno is not None else path
    return (
        f"{command} could not analyze {location}: it ran out of recursion depth "
        "(RecursionError). This usually means a chain or expression is nested very "
        "deeply; split it into smaller statements."
    )


def source_recursion_hint(path: str, *, lineno: int | None = None) -> str:
    """Return the remediation hint when analysis hits RecursionError."""
    location = f"{path}:{lineno}" if lineno is not None else path
    return (
        f"Split any deeply nested expression or chain in {location} "
        "into intermediate variables or smaller statements."
    )


def source_recursion_diagnostic(
    path: str,
    *,
    lineno: int | None = None,
    command: str = "cayu check",
    subject: str = "scaffold",
    tags: tuple[str, ...] = _IMPORT_SAFETY_TAGS,
    documentation_anchor: str = "cayu guide applications#convention",
    verification_command: str = "cayu check --fail-on warning --json",
) -> ProjectDiagnostic:
    """Build the blocking source diagnostic for a file that hit RecursionError."""
    parameters: dict[str, object] = {
        "reason": "ast_too_deep",
        "error_type": "RecursionError",
    }
    if lineno is not None:
        parameters["line"] = lineno
    return ProjectDiagnostic(
        code="SCAFFOLD_MODULE_SOURCE_INVALID",
        severity=DiagnosticSeverity.ERROR,
        subject=subject,
        path=path,
        message=source_recursion_message(path, lineno=lineno, command=command),
        hint=source_recursion_hint(path, lineno=lineno),
        parameters=parameters,
        tags=tags,
        documentation_anchor=documentation_anchor,
        verification_command=verification_command,
    )
