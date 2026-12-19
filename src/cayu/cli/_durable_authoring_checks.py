"""Advisory source checks for durable work built around Cayu instead of with it."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from cayu.cli._python_source import source_recursion_diagnostic
from cayu.cli._task_retry_checks import imported_names, module_names
from cayu.cli._task_retry_checks import qualified_name as _qualified
from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

_RUN_FUNCTIONS = frozenset({"run_to_completion", "send_turn", "run_once"})
_RUN_METHODS = frozenset({"run", "resume"})
_RUN_REQUESTS = frozenset({"RunRequest", "ResumeRequest"})
_APP_NAME = re.compile(r"_*(?:\w+_)?app")
_TIMEOUTS = frozenset({"asyncio.timeout", "asyncio.timeout_at"})
_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def durable_authoring_diagnostics(
    root: Path, paths: Iterable[Path]
) -> tuple[ProjectDiagnostic, ...]:
    """Warn about hand-built run timeouts, unpriced budgets and self-approval.

    These are source hints, not proofs. Only names imported from ``asyncio``
    or ``cayu`` are recognized, and names the module rebinds are ignored, so a
    dynamic call is missed rather than reported falsely.
    """
    findings: list[ProjectDiagnostic] = []
    for path in paths:
        if path.is_symlink():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            location = path.relative_to(root).as_posix()
            file_findings: list[ProjectDiagnostic] = []
            imports, bindings = module_names(tree)
            file_findings.extend(
                _self_approval(f"{location}:{line}")
                for line in _self_approving_actors(tree, bindings)
            )
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.With, ast.AsyncWith))
                    and any(
                        isinstance(item.context_expr, ast.Call)
                        and _qualified(item.context_expr.func, imports) in _TIMEOUTS
                        for item in node.items
                    )
                    and any(_is_run_call(call, imports) for call in _calls(node.body))
                ):
                    file_findings.append(_run_timeout(f"{location}:{node.lineno}"))
                if not isinstance(node, ast.Call):
                    continue
                name = _qualified(node.func, imports)
                keywords = {item.arg: item.value for item in node.keywords}
                if name == "asyncio.wait_for":
                    awaited = node.args[0] if node.args else keywords.get("fut")
                    if awaited is not None and any(
                        _is_run_call(call, imports) for call in _calls([awaited])
                    ):
                        file_findings.append(_run_timeout(f"{location}:{node.lineno}"))
                elif name.startswith("cayu.") and _is_true(keywords.get("allow_unpriced")):
                    file_findings.append(_unpriced(f"{location}:{node.lineno}"))
        except (OSError, UnicodeError, SyntaxError):
            continue
        except RecursionError:
            findings.append(source_recursion_diagnostic(path.relative_to(root).as_posix()))
            continue
        findings.extend(file_findings)
    return tuple(findings)


def _calls(nodes: Iterable[ast.AST]) -> Iterator[ast.Call]:
    """Calls made by *nodes* themselves, not by functions or classes they define."""
    pending = list(nodes)
    while pending:
        node = pending.pop()
        if isinstance(node, _NESTED_SCOPES):
            continue
        if isinstance(node, ast.Call):
            yield node
        pending.extend(ast.iter_child_nodes(node))


def _is_run_call(call: ast.Call, imports: dict[str, str]) -> bool:
    name = _qualified(call.func, imports)
    if name.startswith("cayu.") and name.rsplit(".", 1)[-1] in _RUN_FUNCTIONS:
        return True
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in _RUN_METHODS:
        return False
    receiver = call.func.value
    receiver_name = (
        receiver.id
        if isinstance(receiver, ast.Name)
        else receiver.attr
        if isinstance(receiver, ast.Attribute)
        else ""
    )
    if _APP_NAME.fullmatch(receiver_name):
        return True
    return any(
        isinstance(argument, ast.Call)
        and _qualified(argument.func, imports).startswith("cayu.")
        and _qualified(argument.func, imports).rsplit(".", 1)[-1] in _RUN_REQUESTS
        for argument in (*call.args, *(item.value for item in call.keywords))
    )


def _self_approving_actors(tree: ast.Module, bindings: dict[str, int]) -> list[int]:
    """Lines of fixed actors that resolve a request approving a tool call.

    The actor is followed from the request's ``resolved_by``: written inline, a
    name assigned in the same function or at module level, or a module function
    that returns one. An actor used only for denials is never reported. Imports
    count where Python would see them: a function or method sees its own, and
    those of the functions around it and of the module, conditional or not.
    """
    module_imports = _scope_imports(tree.body, bindings)
    functions = {
        node.name: (node, {**module_imports, **_scope_imports(node.body, bindings)})
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    module_values = _assigned_values(tree.body)
    lines: set[int] = set()

    scopes: list[tuple[list[ast.stmt], dict[str, list[ast.expr]], dict[str, str]]] = [
        (tree.body, module_values, module_imports)
    ]
    while scopes:
        scope, values, imports = scopes.pop()
        for node in _nodes(scope):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append(
                    (
                        node.body,
                        {**values, **_assigned_values(node.body)},
                        {**imports, **_scope_imports(node.body, bindings)},
                    )
                )
            elif (
                isinstance(node, ast.Call)
                and _qualified(node.func, imports).startswith("cayu.")
                and _qualified(node.func, imports).endswith(".ToolApprovalRequest")
                and _approves(node, imports)
            ):
                actor = next(
                    (item.value for item in node.keywords if item.arg == "resolved_by"), None
                )
                lines.update(_fixed_actor_lines(actor, values, imports, functions))
    return sorted(lines)


def _scope_imports(scope: list[ast.stmt], bindings: dict[str, int]) -> dict[str, str]:
    """Imports *scope* makes outside the functions it defines, conditional ones too.

    A name the module also binds otherwise is left out. A name this scope imports
    from two places (``try``/``except ImportError``) maps to no path, so it still
    hides an outer import of that name, as Python's scoping does, without guessing.
    """
    imports: dict[str, str] = {}
    conflicting: set[str] = set()
    for node in _nodes(scope):
        for name, target in imported_names([node]).items():
            if imports.setdefault(name, target) != target:
                conflicting.add(name)
    return {
        name: "" if name in conflicting else target
        for name, target in imports.items()
        if name not in bindings
    }


def _nodes(scope: list[ast.stmt]) -> Iterator[ast.AST]:
    """Nodes of *scope*, stopping at (but yielding) the functions it defines."""
    pending: list[ast.AST] = list(scope)
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


def _assigned_values(scope: list[ast.stmt]) -> dict[str, list[ast.expr]]:
    values: dict[str, list[ast.expr]] = {}
    for node in _nodes(scope):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values.setdefault(target.id, []).append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            values.setdefault(node.target.id, []).append(node.value)
    return values


def _approves(request: ast.Call, imports: dict[str, str]) -> bool:
    decision = next((item.value for item in request.keywords if item.arg == "decision"), None)
    if isinstance(decision, ast.Constant):
        return decision.value == "approve"
    return decision is not None and _qualified(decision, imports).endswith(
        ".ToolApprovalDecision.APPROVE"
    )


def _fixed_actor_lines(
    actor: ast.expr | None,
    values: dict[str, list[ast.expr]],
    imports: dict[str, str],
    functions: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, dict[str, str]]],
) -> set[int]:
    """Fixed actors *actor* may be, following names and module helper functions.

    A work list, not recursion, and each helper is followed once, so helpers that
    call themselves or each other, or a long chain of them, end the search.
    """
    lines: set[int] = set()
    visited: set[str] = set()
    pending: list[tuple[ast.expr | None, dict[str, list[ast.expr]], dict[str, str]]] = [
        (actor, values, imports)
    ]
    while pending:
        expression, scope, imports = pending.pop()
        if isinstance(expression, ast.Await):
            expression = expression.value
        if isinstance(expression, ast.Name):
            # One step through a name; a value that is itself a name stops there.
            pending.extend((value, {}, imports) for value in scope.get(expression.id, []))
            continue
        if not isinstance(expression, ast.Call):
            continue
        name = _qualified(expression.func, imports)
        if name.startswith("cayu.") and name.endswith(".ResolutionActor"):
            if _is_fixed_actor(expression, imports):
                lines.add(expression.lineno)
            continue
        if not isinstance(expression.func, ast.Name):
            continue
        if expression.func.id not in functions or expression.func.id in visited:
            continue
        visited.add(expression.func.id)
        function, function_imports = functions[expression.func.id]
        local_values = _assigned_values(function.body)
        pending.extend(
            (node.value, local_values, function_imports)
            for node in _nodes(function.body)
            if isinstance(node, ast.Return)
        )
    return lines


def _is_true(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_fixed_actor(call: ast.Call, imports: dict[str, str]) -> bool:
    """A system actor, or one whose subject is written into the code, not a person's."""
    keywords = {item.arg: item.value for item in call.keywords}
    source = keywords.get("source")
    if isinstance(source, ast.Constant) and source.value == "system":
        return True
    if source is not None and _qualified(source, imports).endswith(".ResolutionActorSource.SYSTEM"):
        return True
    subject = keywords.get("subject", call.args[0] if call.args else None)
    return isinstance(subject, ast.Constant) and isinstance(subject.value, str)


def _run_timeout(path: str) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code="RUN_DEADLINE_ASYNCIO_TIMEOUT",
        severity=DiagnosticSeverity.WARNING,
        subject="session",
        path=path,
        message=(
            "An asyncio timeout wraps an agent run. Cayu's own run limits end the session "
            "at a recorded limit; cancelling the run from outside does not."
        ),
        hint=(
            "Give the run its own limit: RunRequest(execution_deadline=ExecutionDeadline."
            "after(seconds)) or RunLimits(max_elapsed_seconds=...). For a whole task "
            "handler, use run_task_worker(execution_timeout_s=...)."
        ),
        tags=("authoring",),
        documentation_anchor="cayu guide diagnostics#run-deadline-asyncio-timeout",
        verification_command="cayu check --json",
    )


def _unpriced(path: str) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code="BUDGET_UNPRICED_ALLOWED",
        severity=DiagnosticSeverity.WARNING,
        subject="budget",
        path=path,
        message=(
            "This budget limit sets allow_unpriced=True, so calls to a model its price "
            "book does not price are not capped."
        ),
        hint=(
            "Price the model instead: pricing=default_price_book().with_prices("
            "ModelPrice.fixed(...)). For one cap over a job and its helper sessions, "
            'use BudgetLimit(scope="causal", key=...).'
        ),
        tags=("authoring", "configuration"),
        documentation_anchor="cayu guide diagnostics#budget-unpriced-allowed",
        verification_command="cayu check --json",
    )


def _self_approval(path: str) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code="APPROVAL_SELF_RESOLVED",
        severity=DiagnosticSeverity.WARNING,
        subject="approval",
        path=path,
        message=(
            "A system or fixed ResolutionActor built here approves a tool call, so the "
            "application answers its own approval pause instead of a person."
        ),
        hint=(
            "When a person allows the effect before the run, record that with a tool "
            "authorization grant or PreauthorizedToolCallPolicy so the policy allows the "
            "call and no approval pause is created."
        ),
        tags=("authoring", "security"),
        documentation_anchor="cayu guide diagnostics#approval-self-resolved",
        verification_command="cayu check --json",
    )
