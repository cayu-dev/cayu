"""Check, without starting it, that a `cayu worker` command can start where it is deployed.

`cayu worker NAME` starts one process per CPU unless its command, its environment or
`[tool.cayu.worker_processes]` says otherwise, and a worker that passes
``reconcile_abandoned_after_s`` to ``run_task_worker`` refuses to run in more than one.
:func:`worker_command_findings` resolves the process count with the command's own
parser and rules, reads the worker's entrypoint source without importing it, and
reports a worker that would refuse to start. `cayu check --deploy` runs it on the
`[worker]` command of `cayu-cloud.toml`.

:func:`worker_supports_until_idle` reads the same source to tell whether the entrypoint
answers `--until-idle`, the form Cayu Cloud starts only when work is due: `cayu cloud
init` writes the flag for such a worker, and :func:`worker_wake_findings` reports a
command that leaves it out or uses it for an entrypoint that doesn't answer it.
:func:`until_idle_fit` adds what the flag also needs: work the worker creates as tasks
itself must also be created where it arises, or no task is due to start the worker.
"""

from __future__ import annotations

import ast
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from cayu.cli.project import ProjectError
from cayu.cli.worker import (
    WORKER_PROCESSES_ENV,
    WorkerError,
    parse_worker_arguments,
    resolve_worker_project,
    worker_process_plan,
)
from cayu.runtime._process_workers import single_process_worker_requirement
from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

# The run_task_worker option that declares the only worker for its tasks; the worker
# then refuses to run in a multi-process group (require_single_process_worker).
_SINGLE_PROCESS_OPTION = "reconcile_abandoned_after_s"
# What an entrypoint that answers `--until-idle` calls: it asks whether the run was
# requested, then returns the result of a run until idle.
_UNTIL_IDLE_NAMES = frozenset({"worker_until_idle_requested", "run_task_worker_until_idle"})
# The request a task is created from (cayu.tasks.TaskCreate): an entrypoint that builds
# one creates tasks itself when it runs.
_TASK_REQUEST = "TaskCreate"
# The RuntimeHook event of a session pausing for an approval or a question, and the
# hook context's method that creates a task in the store.
_PAUSE_EVENT = "after_session_interrupted"
_CREATE_TASK = "create_task"

UntilIdleFit = Literal["fits", "unsupported", "creates-own-tasks"]


def is_cayu_worker_command(command: str | None) -> bool:
    return _words(command)[:2] == ("cayu", "worker")


def worker_command_findings(
    root: Path,
    command: str,
    environment: Mapping[str, str],
    *,
    path: str = "cayu-cloud.toml:[worker].command",
) -> tuple[ProjectDiagnostic, ...]:
    """What would stop ``command``, a `cayu worker` command, starting in ``environment``.

    ``environment`` is the one the worker runs with, such as `cayu-cloud.toml`'s
    `[env]`, not this shell's. A process count left to one per CPU counts as several,
    since the CPUs of the machine it runs on aren't known here. Only the worker's own
    entrypoint module is read: the entrypoint function and the functions of that
    module it calls by name, or the whole module when the function isn't found there.
    """

    if not is_cayu_worker_command(command):
        return ()
    try:
        args = parse_worker_arguments(_words(command)[2:])
        project = resolve_worker_project(args.name, start=root)
        plan = worker_process_plan(args, project, environment)
    except (ProjectError, WorkerError) as exc:
        return (
            _finding(
                "WORKER_COMMAND_INVALID",
                path=path,
                message=f"`{command}` would refuse to start: {exc}",
                hint="Fix the command or the worker's configuration in pyproject.toml.",
                anchor="worker-command-invalid",
            ),
        )
    if plan.count == 1:
        return ()
    module = _passes_single_process_option(project.root, project.worker_target)
    if module is None:
        return ()
    started = (
        "one process per CPU (the default; the CPUs where it runs aren't known here)"
        if plan.count is None
        else f"{plan.count} processes (from {plan.requested.source})"
    )
    return (
        _finding(
            "WORKER_SINGLE_PROCESS_REQUIRED",
            path=path,
            message=(
                f"Worker {args.name!r} ({project.worker_target}) passes "
                f"{_SINGLE_PROCESS_OPTION} in {module}, but `{command}` would start "
                f"{started}, so it would exit at startup. "
                f"{single_process_worker_requirement(_SINGLE_PROCESS_OPTION)}"
            ),
            hint=_single_process_fix(args.name, plan.requested.source),
            anchor="worker-single-process-required",
        ),
    )


def worker_wake_findings(
    root: Path, command: str, *, path: str = "cayu-cloud.toml:[worker].command"
) -> tuple[ProjectDiagnostic, ...]:
    """Whether Cayu Cloud can start ``command``, a `cayu worker` command, only when
    work is due.

    A command without `--until-idle` for a worker :func:`until_idle_fit` finds fit for
    it is reported as information, since a worker may have to run all the time. A
    command with the flag whose entrypoint, a module of the project, doesn't visibly
    answer it is a warning: each run would fail. An invalid command is left to :func:`worker_command_findings`.
    """

    if not is_cayu_worker_command(command):
        return ()
    try:
        args = parse_worker_arguments(_words(command)[2:])
        project = resolve_worker_project(args.name, start=root)
    except (ProjectError, WorkerError):
        return ()
    target = project.worker_target
    supported = worker_supports_until_idle(project.root, target)
    fits = until_idle_fit(project.root, project.factory_target, target) == "fits"
    if not args.until_idle and fits:
        return (
            _finding(
                "WORKER_RUNS_CONTINUOUSLY",
                severity=DiagnosticSeverity.INFO,
                path=path,
                message=(
                    f"`{command}` runs all the time, though worker {args.name!r} "
                    f"({target}) supports --until-idle, with which Cayu Cloud starts it "
                    "only when work is due."
                ),
                hint=(
                    f"Add --until-idle to the command (`{shlex.join(('cayu', 'worker', args.name))} "
                    "--until-idle`) unless the worker must keep running."
                ),
                anchor="worker-runs-continuously",
            ),
        )
    if (
        args.until_idle
        and not supported
        and _module_source(project.root, target.partition(":")[0].strip()) is not None
    ):
        return (
            _finding(
                "WORKER_UNTIL_IDLE_UNSUPPORTED",
                severity=DiagnosticSeverity.WARNING,
                path=path,
                message=(
                    f"`{command}` asks for a run until idle, but worker {args.name!r} "
                    f"({target}) doesn't use worker_until_idle_requested and "
                    "run_task_worker_until_idle, so each run would fail."
                ),
                hint=(
                    "When worker_until_idle_requested() is true, return the result of "
                    "run_task_worker_until_idle from the entrypoint, or remove --until-idle."
                ),
                anchor="worker-until-idle-unsupported",
            ),
        )
    return ()


def _single_process_fix(name: str, source: str) -> str:
    """The fix that takes effect where the count came from: the flag wins over the
    environment, which wins over pyproject."""

    command = f"Set --processes 1 in the command (`cayu worker {name} --processes 1`)"
    if source == "--processes":
        return f"{command}."
    if source == WORKER_PROCESSES_ENV:
        return f"{command}, or set {WORKER_PROCESSES_ENV} to 1."
    return f"{command}, or set {name} = 1 in [tool.cayu.worker_processes] in pyproject.toml."


def _words(command: str | None) -> tuple[str, ...]:
    try:
        return tuple(shlex.split(command or ""))
    except ValueError:
        return tuple((command or "").split())


def _finding(
    code: str,
    *,
    path: str,
    message: str,
    hint: str,
    anchor: str,
    severity: DiagnosticSeverity = DiagnosticSeverity.ERROR,
) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code=code,
        severity=severity,
        subject="cayu worker",
        path=path,
        message=message,
        hint=hint,
        tags=("deploy",),
        documentation_anchor=f"cayu guide diagnostics#{anchor}",
        verification_command="cayu check --deploy",
    )


def _passes_single_process_option(root: Path, target: str) -> str | None:
    """The project module, relative to ``root``, where ``target`` passes the option."""

    source = _module_source(root, target.partition(":")[0].strip())
    if source is None:
        return None
    nodes, constants = _entrypoint_nodes(source, target)
    if any(_sets_option(node, constants) for node in nodes):
        return source.relative_to(root).as_posix()
    return None


def worker_supports_until_idle(root: Path, target: str) -> bool:
    """Whether the entrypoint ``target`` (``module:function``) answers `--until-idle`.

    It does when the entrypoint, or a function of its module it calls by name, uses
    both ``worker_until_idle_requested`` and ``run_task_worker_until_idle``. Only the
    project's own module is read, without importing it, and an entrypoint that isn't
    defined there (imported or assigned another name) doesn't count, since the other
    functions of the module say nothing about it.
    """

    nodes = _located_entrypoint_nodes(root, target)
    used = {name for node in nodes for name in _used_name(node)}
    return used >= _UNTIL_IDLE_NAMES


def until_idle_fit(root: Path, factory_target: str | None, target: str) -> UntilIdleFit:
    """Whether Cayu Cloud can run the worker ``target`` with `--until-idle`.

    Cloud starts such a worker only when a task in the store is due. ``"unsupported"``:
    the entrypoint doesn't answer the flag (:func:`worker_supports_until_idle`).
    ``"creates-own-tasks"``: the entrypoint, or a function of its module it calls by
    name, builds a ``TaskCreate``, so it creates tasks itself when it runs, such as
    timers for the pauses a sweep finds, and nothing shows that they are also created
    where the work arises: run until idle, it would start only for tasks that already
    exist. A runtime hook that the app factory (``factory_target``) constructs, whose
    ``after_session_interrupted`` creates tasks through its context, creates them when
    a session pauses, so the worker then fits. ``"fits"`` otherwise. Only the project's
    own modules are read, without importing them: the entrypoint's, the factory's and
    those the factory imports the hook from.
    """

    if not worker_supports_until_idle(root, target):
        return "unsupported"
    nodes = _located_entrypoint_nodes(root, target)
    creates_tasks = any(
        isinstance(node, ast.Call) and _TASK_REQUEST in _used_name(node.func) for node in nodes
    )
    if creates_tasks and not _pause_creates_tasks(root, factory_target):
        return "creates-own-tasks"
    return "fits"


def _located_entrypoint_nodes(root: Path, target: str) -> list[ast.AST]:
    """The nodes of the entrypoint and the module functions it calls by name, or none
    when the entrypoint isn't defined in its module."""

    source = _module_source(root, target.partition(":")[0].strip())
    if source is None:
        return []
    nodes, _constants = _entrypoint_nodes(source, target)
    if not nodes or isinstance(nodes[0], ast.Module):
        return []
    return nodes


def _pause_creates_tasks(root: Path, factory_target: str | None) -> bool:
    """Whether the factory's module constructs a runtime hook whose
    ``after_session_interrupted`` creates a task through its context.

    The hook class is looked up in the factory's module and in the project modules it
    imports names from (``from module import Hook``).
    """

    if factory_target is None:
        return False
    factory = _module_source(root, factory_target.partition(":")[0].strip())
    tree = None if factory is None else _parse(factory)
    if tree is None:
        return False
    constructed = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level or node.module is None:
            continue
        wanted = {
            alias.name: alias.asname or alias.name
            for alias in node.names
            if (alias.asname or alias.name) in constructed
        }
        source = _module_source(root, node.module) if wanted else None
        imported = None if source is None else _parse(source)
        for statement in () if imported is None else imported.body:
            if isinstance(statement, ast.ClassDef) and statement.name in wanted:
                classes[wanted[statement.name]] = statement
    return any(name in constructed and _creates_task_on_pause(cls) for name, cls in classes.items())


def _creates_task_on_pause(cls: ast.ClassDef) -> bool:
    for method in cls.body:
        if (
            not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
            or method.name != _PAUSE_EVENT
            or len(method.args.args) < 2
        ):
            continue
        context = method.args.args[1].arg
        return any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == _CREATE_TASK
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == context
            for node in ast.walk(method)
        )
    return False


def _parse(source: Path) -> ast.Module | None:
    try:
        return ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError, ValueError):
        return None


def _used_name(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        return (node.attr,)
    return ()


def _entrypoint_nodes(source: Path, target: str) -> tuple[list[ast.AST], dict[str, ast.expr]]:
    """Every node of the entrypoint function and of the module functions it calls by
    name, or of the whole module when the function isn't defined there, and the
    module's constants."""

    function = target.partition(":")[2].strip()
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError, ValueError):
        return [], {}
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    constants = _module_constants(tree)
    entry = functions.get(function)
    pending: list[ast.AST] = [tree if entry is None else entry]
    visited = {function}
    nodes: list[ast.AST] = []
    while pending:
        for node in ast.walk(pending.pop()):
            nodes.append(node)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in functions
                and node.func.id not in visited
            ):
                visited.add(node.func.id)
                pending.append(functions[node.func.id])
    return nodes, constants


def _sets_option(node: ast.AST, constants: dict[str, ast.expr]) -> bool:
    """A keyword or dictionary entry giving the option a value that can't be ``None``."""

    if isinstance(node, ast.keyword):
        return node.arg == _SINGLE_PROCESS_OPTION and _never_none(node.value, constants)
    if isinstance(node, ast.Dict):
        return any(
            isinstance(key, ast.Constant)
            and key.value == _SINGLE_PROCESS_OPTION
            and _never_none(value, constants)
            for key, value in zip(node.keys, node.values, strict=True)
        )
    return False


def _never_none(
    node: ast.expr, constants: dict[str, ast.expr], seen: frozenset[str] = frozenset()
) -> bool:
    """Whether ``node`` is a value known here that isn't ``None``.

    A literal, arithmetic on such values, ``int(...)`` or ``float(...)``, or a name the
    module assigns once at top level to one of those. Anything else, such as a
    parameter or a setting, may be ``None`` at run time and doesn't count, so the
    check never blocks a worker for a value it can't see.
    """

    if isinstance(node, ast.Constant):
        return node.value is not None
    if isinstance(node, ast.UnaryOp):
        return _never_none(node.operand, constants, seen)
    if isinstance(node, ast.BinOp):
        return _never_none(node.left, constants, seen) and _never_none(node.right, constants, seen)
    if isinstance(node, ast.Call):
        return isinstance(node.func, ast.Name) and node.func.id in {"float", "int"}
    if isinstance(node, ast.Name) and node.id in constants and node.id not in seen:
        return _never_none(constants[node.id], constants, seen | {node.id})
    return False


def _module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    """Names the module binds exactly once, by a top-level assignment, with their values."""

    values: dict[str, ast.expr] = {}
    bound: dict[str, int] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets, value = statement.targets, statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets, value = [statement.target], statement.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                values[target.id] = value
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound[node.id] = bound.get(node.id, 0) + 1
    return {name: value for name, value in values.items() if bound.get(name) == 1}


def _module_source(root: Path, module: str) -> Path | None:
    """The project's own source file for ``module``, without importing it."""

    parts = module.split(".")
    if not all(part.isidentifier() for part in parts):
        return None
    base = root.joinpath(*parts)
    resolved_root = root.resolve()
    for candidate in (base / "__init__.py", base.with_suffix(".py")):
        if candidate.is_file() and candidate.resolve().is_relative_to(resolved_root):
            return candidate
    return None
