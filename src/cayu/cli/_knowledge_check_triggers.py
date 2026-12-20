"""Notice a registered knowledge check that nothing in the project starts.

A check runs at use, on a scheduled pass or when a source changes. `cayu check` knows the
first from the application it built. The other two are code the project writes, so its
source is read for them, without importing it. A finding says only that the project's
source holds no trigger. Where the source can't settle that (a file that can't be read, a
worker that lives in another package, more files than are read), there is no finding.
"""

from __future__ import annotations

import ast
import itertools
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.cli._check_keys import _MAX_SCANNED_FILES
from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.knowledge.checks import KnowledgeCheck, KnowledgeChecks

# What application code calls to run the registered checks on a schedule or on a change.
_TRIGGERS = frozenset({"knowledge_check_producer", "recheck_knowledge_on_change"})
# The command's last words, as a command line or an argument list, and the route it calls.
_COMMAND = re.compile(r"\bknowledge\s+changed\b")
_LISTED = re.compile(r"""\bknowledge(?:["']\s*,\s*["']|/)changed\b""")
# Files that run commands: scripts, schedules, task runners and web code.
_WEB_SUFFIXES = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts"})
_COMMAND_SUFFIXES = _WEB_SUFFIXES | {".sh", ".bash", ".yml", ".yaml", ".toml"}
# Code here runs nothing in the application: its tests and installed packages.
_SKIPPED_DIRECTORIES = frozenset({"tests", "venv", "node_modules", "__pycache__"})
_COMMAND_NAMES = frozenset({"Makefile", "Dockerfile", "Procfile", "justfile", "crontab"})


def knowledge_check_trigger_findings(root: Path, app: CayuApp) -> tuple[ProjectDiagnostic, ...]:
    """A warning for each registered check the application and its source never start."""

    from cayu.knowledge.checks import _runs_at_use

    registry = app.knowledge_checks
    untriggered = [
        check for check in registry.checks if not (registry.at_use and _runs_at_use(check))
    ]
    if not untriggered or _source_may_trigger(root):
        return ()
    return tuple(_finding(registry, check) for check in untriggered)


def _source_may_trigger(root: Path) -> bool:
    """Whether the project's source starts the checks, or can't rule it out."""

    if _has_worker_elsewhere(root):
        return True
    scanned = 0
    for path in _source_files(root):
        python = path.suffix == ".py"
        scanned += 1
        if scanned > _MAX_SCANNED_FILES:
            return True
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return True
        if not python:
            if _reports_change(_without_comment_lines(path, source)):
                return True
            continue
        if not any(name in source for name in _TRIGGERS) and not (
            "knowledge" in source and "changed" in source
        ):
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return True
        if any(_starts_checks(node) for node in _code_nodes(tree)):
            return True
    return False


def _reports_change(text: str) -> bool:
    """Whether ``text`` holds the command or the route that reports a change. The command
    needs ``cayu`` before it on its line: the bare words may be a log message."""

    if _LISTED.search(text):
        return True
    joined = text.replace("\\\n", " ")
    return any(
        "cayu" in joined[joined.rfind("\n", 0, found.start()) + 1 : found.start()].lower()
        for found in _COMMAND.finditer(joined)
    )


def _without_comment_lines(path: Path, source: str) -> str:
    """``source`` without the lines that are only a comment. One after code stays: the
    scan rather misses a warning than gives a wrong one."""

    mark = "//" if path.suffix in _WEB_SUFFIXES else "#"
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(mark))


def _code_nodes(tree: ast.Module) -> Iterator[ast.AST]:
    """Every node but docstrings and other bare strings, which do nothing."""

    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        yield node
        pending.extend(ast.iter_child_nodes(node))


def _source_files(root: Path) -> Iterator[Path]:
    """The project's Python and command files, without its tests and installed packages."""

    for directory, names, files in os.walk(root):
        names[:] = sorted(name for name in names if not _skipped(name))
        for name in sorted(files):
            path = Path(directory, name)
            if (
                path.suffix == ".py"
                or path.suffix in _COMMAND_SUFFIXES
                or path.name in _COMMAND_NAMES
            ):
                yield path


def _skipped(part: str) -> bool:
    # `.github` holds scheduled workflows.
    return part in _SKIPPED_DIRECTORIES or (part.startswith(".") and part != ".github")


def _starts_checks(node: ast.AST) -> bool:
    """Whether code names a trigger (used, reached as an attribute or looked up by name; an
    import alone counts too, since a module may hand it on), or holds the command or the
    route that reports a change."""

    if isinstance(node, ast.Name):
        return node.id in _TRIGGERS
    if isinstance(node, ast.Attribute):
        return node.attr in _TRIGGERS
    if isinstance(node, ast.alias):
        return node.name in _TRIGGERS
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value in _TRIGGERS or _reports_change(node.value)
    values: list[ast.expr] = []
    if isinstance(node, ast.List | ast.Tuple):
        values = node.elts
    elif isinstance(node, ast.Call):
        values = node.args
    words = [value.value if isinstance(value, ast.Constant) else None for value in values]
    return ("knowledge", "changed") in itertools.pairwise(words)


def _has_worker_elsewhere(root: Path) -> bool:
    """Whether a declared worker isn't a function the project itself defines: one imported
    from another package, also through a project module, or built by a call."""

    from cayu.cli._python_source import SourceRecursionError
    from cayu.cli._worker_process_check import _Sources
    from cayu.cli.project import discover_cayu_project_configuration

    discovered = discover_cayu_project_configuration(discovery_keys=("factory",), start=root)
    workers: Any = None if discovered is None else discovered.config.get("workers")
    if not isinstance(workers, dict):
        return False
    sources = _Sources(root)
    for target in workers.values():
        if not isinstance(target, str):
            return True
        module, _, name = target.partition(":")
        try:
            found = sources.lookup(module.strip(), name.strip())
        except SourceRecursionError:
            return True
        if found is None or not isinstance(found[1], ast.FunctionDef | ast.AsyncFunctionDef):
            return True
    return False


def _finding(registry: KnowledgeChecks, check: KnowledgeCheck) -> ProjectDiagnostic:
    from cayu.knowledge.checks import _runs_at_use

    steps = [] if registry.at_use else ["drop at_use=False from KnowledgeChecks"]
    if not _runs_at_use(check):
        steps.append(
            'give it at_use="budget" or at_use="session", which says who pays for a run at use'
        )
    at_use = " and ".join(steps)
    why = (
        "it isn't turned on at use"
        if registry.at_use
        else "its registry turns checks at use off (at_use=False)"
    )
    return ProjectDiagnostic(
        code="KNOWLEDGE_CHECK_NO_TRIGGER",
        severity=DiagnosticSeverity.WARNING,
        subject=f"knowledge check {check.id}",
        path=f"knowledge_checks.{check.id}",
        message=(
            f"Nothing found in this project runs knowledge check {check.id!r}: {why}, and the "
            "project's source calls neither knowledge_check_producer nor "
            "recheck_knowledge_on_change. Entries it applies to stay unchecked unless "
            "someone reports a change with `cayu knowledge changed`."
        ),
        hint=(
            f"Give it a trigger: {at_use}; run knowledge_check_producer in a "
            "KnowledgeFlagMaintenance worker declared in [tool.cayu.workers]; or call "
            "recheck_knowledge_on_change when its source changes. See `cayu guide "
            "knowledge-upkeep#when-checks-run`."
        ),
        tags=("configuration",),
        parameters={"check_id": check.id},
        documentation_anchor="cayu guide diagnostics#knowledge-check-no-trigger",
        verification_command="cayu check --json",
    )
