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
command that leaves it out, uses it for an entrypoint that doesn't answer it, or uses
it where :func:`until_idle_fit` finds work no task would start the worker for.
:func:`until_idle_fit` adds what the flag also needs: work the worker creates as tasks
itself must also be created where it arises, or no task is due to start the worker.
"""

from __future__ import annotations

import ast
import builtins
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal, TypeGuard

from cayu.cli._python_source import (
    SourceRecursionError,
    source_recursion_hint,
    source_recursion_message,
)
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
# What an entrypoint passes its task handler to, and where: `(app, task_store, handler)`.
_WORKER_LOOPS = frozenset({"run_task_worker", "run_task_worker_until_idle"})
_HANDLER_POSITION = 2
# A worker query that claims tasks of every type.
_ANY_TYPE: frozenset[str | None] = frozenset({"*"})
# The request a task is created from (cayu.tasks.TaskCreate): an entrypoint that builds
# one, outside its task handler, creates tasks itself when it runs.
_TASK_REQUEST = "TaskCreate"
# The RuntimeHook event of a session pausing for an approval or a question, and the
# hook context's method that creates a task in the store.
_PAUSE_EVENT = "after_session_interrupted"
_CREATE_TASK = "create_task"

UntilIdleFit = Literal["fits", "unsupported", "unknown", "creates-own-tasks", "unread-follow-ups"]
_Function = ast.FunctionDef | ast.AsyncFunctionDef
_Comprehension = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp


def is_cayu_worker_command(command: str | None) -> bool:
    return _words(command)[:2] == ("cayu", "worker")


def cayu_worker_arguments(words: Sequence[str]) -> list[str] | None:
    """The arguments after `cayu worker` of a command Cayu Cloud reads as one, or None for any
    other command: `cayu worker ...` or `python -m cayu worker ...`, any path to either
    program, with no shell or other wrapper looked into."""

    program = PurePosixPath(words[0]).name if words else ""
    if program == "cayu" and list(words[1:2]) == ["worker"]:
        return list(words[2:])
    if re.fullmatch(r"python[0-9.]*", program) and list(words[1:4]) == ["-m", "cayu", "worker"]:
        return list(words[4:])
    return None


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
    try:
        module = _passes_single_process_option(project.root, project.worker_target)
    except RecursionError:
        source = _module_source(project.root, project.worker_target.partition(":")[0].strip())
        relative = (
            source.relative_to(project.root).as_posix()
            if source is not None and source.is_relative_to(project.root)
            else path
        )
        return (
            _finding(
                "SCAFFOLD_MODULE_SOURCE_INVALID",
                path=relative,
                message=source_recursion_message(relative),
                hint=source_recursion_hint(relative),
                anchor="scaffold-module-source-invalid",
                parameters={"reason": "ast_too_deep", "error_type": "RecursionError"},
            ),
        )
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
    root: Path,
    command: str,
    *,
    path: str = "cayu-cloud.toml:[worker].command",
    until_idle: bool = False,
    woken_only_by_cloud: bool = False,
) -> tuple[ProjectDiagnostic, ...]:
    """Whether Cayu Cloud can start ``command``, a `cayu worker` command, only when
    work is due.

    A command without `--until-idle` for a worker :func:`until_idle_fit` finds fit for
    it is reported as information, since a worker may have to run all the time. A
    command with the flag is a warning when the entrypoint doesn't answer it (each run
    would fail) or creates tasks itself that no pause creates (that work would wait),
    and information when the check can't read the entrypoint to tell. An invalid
    command is left to :func:`worker_command_findings`. ``until_idle`` is the manifest's
    ``[worker] until_idle = true``: Cloud then runs the worker only when woken, but only the
    flag makes the entrypoint run until idle, so a command without it is a warning, and the
    fixes that keep the worker running name the key as well as the flag, and
    ``woken_only_by_cloud`` when it is declared, since Cloud refuses that key on a worker
    that doesn't run until idle.
    """

    arguments = cayu_worker_arguments(_words(command))
    if arguments is None:
        return ()
    try:
        args = parse_worker_arguments(arguments)
        project = resolve_worker_project(args.name, start=root)
    except (ProjectError, WorkerError):
        return ()
    target = project.worker_target
    try:
        fit = until_idle_fit(project.root, project.factory_target, target)
    except (RecursionError, SourceRecursionError) as exc:
        if isinstance(exc, SourceRecursionError):
            relative = exc.path
        else:
            source = _module_source(project.root, target.partition(":")[0].strip())
            relative = (
                source.relative_to(project.root).as_posix()
                if source is not None and source.is_relative_to(project.root)
                else path
            )
        return (
            _finding(
                "SCAFFOLD_MODULE_SOURCE_INVALID",
                path=relative,
                message=source_recursion_message(relative),
                hint=source_recursion_hint(relative),
                anchor="scaffold-module-source-invalid",
                parameters={"reason": "ast_too_deep", "error_type": "RecursionError"},
            ),
        )
    worker = f"worker {args.name!r} ({target})"
    remove = _keep_running_removals(
        flag=True, until_idle=until_idle, woken_only_by_cloud=woken_only_by_cloud
    )
    if until_idle and not args.until_idle:
        keep_running = _keep_running_removals(
            flag=False, until_idle=True, woken_only_by_cloud=woken_only_by_cloud
        )
        return (_flag_missing(command, args.name, worker, fit, keep_running, path=path),)
    if not args.until_idle:
        if fit != "fits":
            return ()
        return (
            _finding(
                "WORKER_RUNS_CONTINUOUSLY",
                severity=DiagnosticSeverity.INFO,
                path=path,
                message=(
                    f"`{command}` runs all the time, though {worker} supports --until-idle, "
                    "with which Cayu Cloud starts it only when work is due."
                ),
                hint=(
                    f"Add --until-idle to the command (`{shlex.join(('cayu', 'worker', args.name))} "
                    "--until-idle`) unless the worker must keep running."
                ),
                anchor="worker-runs-continuously",
            ),
        )
    if fit == "unsupported":
        return (
            _finding(
                "WORKER_UNTIL_IDLE_UNSUPPORTED",
                severity=DiagnosticSeverity.WARNING,
                path=path,
                message=(
                    f"`{command}` asks for a run until idle, but {worker} doesn't use "
                    "worker_until_idle_requested and run_task_worker_until_idle, so each "
                    "run would fail."
                ),
                hint=(
                    "When worker_until_idle_requested() is true, return the result of "
                    f"run_task_worker_until_idle from the entrypoint, or remove {remove}."
                ),
                anchor="worker-until-idle-unsupported",
            ),
        )
    if fit == "unknown":
        return (
            _finding(
                "WORKER_UNTIL_IDLE_UNVERIFIED",
                severity=DiagnosticSeverity.INFO,
                path=path,
                message=(
                    f"Can't tell whether {worker} supports --until-idle: its entrypoint "
                    "isn't a function defined in the project's source, so the check can't "
                    "read it."
                ),
                hint=(
                    f"Run `{shlex.join(('cayu', 'worker', args.name))} --until-idle` once: "
                    "an entrypoint that doesn't support the flag fails at once and says so."
                ),
                anchor="worker-until-idle-unverified",
            ),
        )
    if fit == "creates-own-tasks":
        return (
            _finding(
                "WORKER_UNTIL_IDLE_STRANDS_WORK",
                severity=DiagnosticSeverity.WARNING,
                path=path,
                message=(
                    f"`{command}` runs {worker} until idle, but its entrypoint creates "
                    "tasks itself when it runs (it builds a TaskCreate outside its task "
                    "handler, or in the handler with a type the worker's query doesn't "
                    "claim), and no runtime "
                    "hook built in the app factory creates tasks of the same type when a "
                    "session pauses. Cayu Cloud starts the worker only when a task is "
                    "due, so the work those tasks are for waits until something else "
                    "starts it."
                ),
                hint=(
                    "Create the tasks where the work arises, as PauseTimers in `cayu guide "
                    "long-running` does from after_session_interrupted, or remove "
                    f"{remove} so the worker keeps running."
                ),
                anchor="worker-until-idle-strands-work",
            ),
        )
    if fit == "unread-follow-ups":
        return (
            _finding(
                "WORKER_UNTIL_IDLE_STRANDS_WORK",
                severity=DiagnosticSeverity.WARNING,
                path=path,
                message=(
                    f"`{command}` runs {worker} until idle, and its task handler creates "
                    "tasks. The check can't tell whether this worker claims them, because it "
                    "can't read their type or the worker's query. A task of a type the "
                    "worker claims is fine. Any other waits until something else starts "
                    "its worker."
                ),
                hint=(
                    "Name the types in a TaskQuery passed to the worker loop, as text or as "
                    "constants of the project, and give each TaskCreate its type the same "
                    f"way. If the worker doesn't claim one of them, remove {remove} so the "
                    "worker keeps running."
                ),
                anchor="worker-until-idle-strands-work",
            ),
        )
    return ()


def _keep_running_removals(*, flag: bool, until_idle: bool, woken_only_by_cloud: bool) -> str:
    """What to remove so a worker keeps running: the flag, `[worker] until_idle` and
    `woken_only_by_cloud`, each only when the worker has it."""

    removals: list[str] = []
    if flag:
        removals.append("--until-idle")
    if until_idle:
        removals.append("[worker] until_idle")
    if woken_only_by_cloud:
        removals.append("woken_only_by_cloud" if until_idle else "[worker] woken_only_by_cloud")
    if len(removals) == 1:
        return removals[0]
    return ", ".join(removals[:-1]) + " and " + removals[-1]


def _flag_missing(
    command: str, name: str, worker: str, fit: UntilIdleFit, removals: str, *, path: str
) -> ProjectDiagnostic:
    """`[worker] until_idle = true` beside a `cayu worker` command without `--until-idle`:
    Cloud runs the worker only when woken, but the entrypoint never runs until idle. The fix
    follows what :func:`until_idle_fit` found the entrypoint can do."""

    with_flag = f"`{shlex.join(('cayu', 'worker', name))} --until-idle`"
    keep_running = f"remove {removals} so the worker keeps running"
    if fit == "fits":
        hint = f"Add --until-idle to the command ({with_flag}), or {keep_running}."
    elif fit == "unsupported":
        hint = (
            f"{keep_running[0].upper()}{keep_running[1:]}. Or, to run it until idle, return "
            "the result of run_task_worker_until_idle from the entrypoint when "
            f"worker_until_idle_requested() is true, and run it as {with_flag}."
        )
    elif fit == "creates-own-tasks":
        hint = (
            f"{keep_running[0].upper()}{keep_running[1:]}: its entrypoint creates tasks "
            "itself, and no pause hook creates them, so a worker run only when woken would "
            "leave that work waiting (see worker-until-idle-strands-work)."
        )
    elif fit == "unread-follow-ups":
        hint = (
            f"If the worker claims every task its handler creates, add --until-idle to the "
            f"command ({with_flag}); otherwise {keep_running}. The check can't read their "
            "type or the worker's query to tell (see worker-until-idle-strands-work)."
        )
    else:
        hint = (
            f"Run {with_flag} once: if the entrypoint supports the flag, add it to the "
            f'command; if it fails with "doesn\'t support --until-idle", {keep_running}.'
        )
    return _finding(
        "WORKER_UNTIL_IDLE_FLAG_MISSING",
        severity=DiagnosticSeverity.WARNING,
        path=path,
        message=(
            f"cayu-cloud.toml declares [worker] until_idle, but `{command}` runs {worker} "
            "without --until-idle, so it never exits when idle or prints the result Cayu "
            "Cloud reads: each run keeps going until a deploy, restart or pause stops it."
        ),
        hint=hint,
        anchor="worker-until-idle-flag-missing",
    )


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
    parameters: Mapping[str, object] | None = None,
) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code=code,
        severity=severity,
        subject="cayu worker",
        path=path,
        message=message,
        hint=hint,
        parameters=parameters or {},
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


def worker_supports_until_idle(root: Path, target: str) -> bool | None:
    """Whether the entrypoint ``target`` (``module:function``) answers `--until-idle`.

    It does when the entrypoint, or a project function it calls by name, uses both
    ``worker_until_idle_requested`` and ``run_task_worker_until_idle``. The project's
    own modules are read without importing them, and an entrypoint bound under another
    name (``run = run_timers``, or imported from another module of the project) is
    followed to its definition. ``None``: the check can't tell, because the entrypoint
    isn't a function defined in the project's source, such as one from a library or
    one a call builds.
    """

    return _until_idle_support(_Sources(root), target)[0]


def until_idle_fit(root: Path, factory_target: str | None, target: str) -> UntilIdleFit:
    """Whether Cayu Cloud can run the worker ``target`` with `--until-idle`.

    Cloud starts such a worker only when a task in the store is due. ``"unsupported"``:
    the entrypoint doesn't answer the flag (:func:`worker_supports_until_idle`);
    ``"unknown"``: the check can't read the entrypoint to tell.
    ``"creates-own-tasks"``: the entrypoint, or a project function it calls by name,
    builds a ``TaskCreate`` outside its task handler, so it creates tasks itself when it runs, such as timers for
    the pauses a sweep finds, and nothing shows that they are also created where the
    work arises: run until idle, it would start only for tasks that already exist. A
    runtime hook that the app factory (``factory_target``) constructs, whose
    ``after_session_interrupted`` creates tasks through its context, creates them when
    a session pauses, so the worker fits once that hook creates every task ``type`` the
    entrypoint does, or creates tasks whose types the check can't read. A task the
    handler creates counts too when the worker's ``query`` doesn't claim its type: the
    run handles such a follow-up, or reports when it is due, only for tasks it claims.
    ``"unread-follow-ups"``: the check can't read the query or a follow-up's type to
    tell. ``"fits"`` otherwise. Only the project's own modules are read,
    without importing them.
    """

    sources = _Sources(root)
    supported, nodes = _until_idle_support(sources, target)
    if supported is None:
        return "unknown"
    if not supported:
        return "unsupported"
    source, entry = nodes[0]
    if not isinstance(entry, _Function):
        return "unknown"
    search = _HandlerSearch(sources, nodes)
    handlers = search.handlers()
    created = {
        _task_type(sources, module, node)
        for module, node in sources.reachable(source, entry, handlers)
        if _builds_task(node)
    }
    unclaimed, unread = search.follow_ups(handlers)
    if not created and not unclaimed and not unread:
        return "fits"
    covered = _pause_task_types(sources, factory_target)
    if covered is None:
        return "fits"
    if not created | unclaimed <= covered:
        return "creates-own-tasks"
    return "fits" if unread <= covered else "unread-follow-ups"


def _until_idle_support(
    sources: _Sources, target: str
) -> tuple[bool | None, list[tuple[_Source, ast.AST]]]:
    module, _, function = target.partition(":")
    found = sources.lookup(module.strip(), function.strip())
    if found is None:
        return None, []
    source, entry = found
    if not isinstance(entry, _Function):
        return None, []
    nodes = sources.reachable(source, entry)
    used = {name for _source, node in nodes for name in _used_name(node)}
    return used >= _UNTIL_IDLE_NAMES, nodes


@dataclass(frozen=True)
class _Source:
    """One parsed module of the project and the names it binds at top level."""

    name: str
    # The package a relative import counts from: the module itself for a package's
    # __init__.py.
    package: tuple[str, ...]
    tree: ast.Module
    constants: dict[str, ast.expr]
    # Each name a top-level `from module import name` binds, with the absolute module
    # and the name there.
    imported: dict[str, tuple[str, str]]
    # Each name a top-level `import module` binds, with the module it stands for.
    modules: dict[str, str]
    # The module's names that more than one statement gives something different, such as an
    # import in each branch of an ``if``: which one counts is known only when it runs.
    unsettled: frozenset[str]
    # The node each node is written in.
    parents: dict[ast.AST, ast.AST]
    # The module's names a function may set, with ``global``.
    reset: frozenset[str]
    # The names whose value the module changes in place: ``query.types = ...``.
    changed: frozenset[str]

    def imports_in(self, function: ast.AST) -> dict[str, tuple[str, str]]:
        """The names the `from` imports inside ``function`` bind there."""

        return _from_imports(self.package, ast.walk(function))

    def bindings(self, name: ast.Name) -> tuple[ast.AST | None, list[ast.AST | None]]:
        """The function, lambda, comprehension or class that binds ``name`` where it is used,
        ``None`` for the module, and what each binding there gives it: a value, an import or
        a definition, or ``None`` for one the check can't read, such as a parameter."""

        inner: ast.AST = name
        in_function = False
        scope = self.parents.get(name)
        while scope is not None:
            if isinstance(scope, _Function | ast.Lambda):
                # A default, an annotation or a decorator is read outside the function.
                within = (
                    inner in scope.body if isinstance(scope, _Function) else inner is scope.body
                )
                in_function = in_function or within
            else:
                # A class's names aren't its methods' names.
                within = isinstance(scope, _Comprehension) or (
                    isinstance(scope, ast.ClassDef) and inner in scope.body and not in_function
                )
            if within:
                found = [value for bound, value in _bound_in(scope) if bound == name.id]
                if found:
                    return scope, found
            inner, scope = scope, self.parents.get(scope)
        return None, [None] if name.id in self.reset else []


class _Sources:
    """The project's modules, read once each, without importing them."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._read: dict[str, _Source | None] = {}

    def module(self, name: str) -> _Source | None:
        if name not in self._read:
            path = _module_source(self._root, name)
            try:
                tree = None if path is None else _parse(path)
            except RecursionError as exc:
                relative = (
                    path.relative_to(self._root).as_posix()
                    if path is not None and path.is_relative_to(self._root)
                    else name
                )
                raise SourceRecursionError(relative) from exc
            parts = tuple(name.split("."))
            package = parts if path is not None and path.name == "__init__.py" else parts[:-1]
            changed = frozenset() if tree is None else frozenset(_changed_names(tree))
            self._read[name] = (
                None
                if tree is None
                else _Source(
                    name=name,
                    package=package,
                    tree=tree,
                    constants={
                        name: value
                        for name, value in _module_constants(tree).items()
                        if name not in changed
                    },
                    imported=_from_imports(package, _module_level(tree)),
                    modules=_module_imports(_module_level(tree)),
                    unsettled=frozenset(_unsettled_names(package, tree)),
                    parents={
                        child: node
                        for node in ast.walk(tree)
                        for child in ast.iter_child_nodes(node)
                    },
                    reset=frozenset(
                        name
                        for node in ast.walk(tree)
                        if isinstance(node, ast.Global)
                        for name in node.names
                    ),
                    changed=changed,
                )
            )
        return self._read[name]

    def lookup(
        self, module: str, name: str, local: Mapping[str, tuple[str, str]] | None = None
    ) -> tuple[_Source, ast.AST] | None:
        """Where ``name``, as ``module`` binds it, is defined: a top-level function,
        class or constant's value, following imports from project modules and
        top-level aliases (``run = run_timers``). ``local``: the imports of the
        function the name is used in, which bind it there first."""

        if local is not None and name in local:
            module, name = local[name]
        seen: set[tuple[str, str]] = set()
        settled = True
        while (module, name) not in seen:
            seen.add((module, name))
            source = self.module(module)
            if source is None:
                return None
            # The last definition is the one Python binds, as after @overload stubs.
            for statement in reversed(source.tree.body):
                if (
                    isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and statement.name == name
                ):
                    return source, statement
            settled = settled and name not in source.unsettled
            value = source.constants.get(name)
            if isinstance(value, ast.Name):
                name = value.id
            elif value is not None:
                return (source, value) if settled else None
            elif name in source.imported:
                module, name = source.imported[name]
            else:
                return None
        return None

    def resolve(self, source: _Source, name: ast.Name) -> tuple[_Source, ast.AST] | None:
        """What ``name`` means where it is used: the definition or the value its one binding
        gives it, in the function it is in or in the module. ``None`` when the check can't
        read it, or it is bound more than once."""

        seen: set[ast.AST] = set()
        while name not in seen:
            seen.add(name)
            _scope, found = source.bindings(name)
            if name.id in source.changed:
                return None
            if not found:
                return self.lookup(source.name, name.id)
            if len(found) != 1:
                return None
            [value] = found
            if isinstance(value, ast.ImportFrom):
                imported = _imported_as(source, name)
                return None if imported is None else self.lookup(*imported)
            if not isinstance(value, ast.Name):
                return None if value is None else (source, value)
            name = value
        return None

    def reachable(
        self,
        source: _Source,
        start: _Function | ast.Lambda,
        without: frozenset[ast.AST] = frozenset(),
        inside: _Function | None = None,
    ) -> list[tuple[_Source, ast.AST]]:
        """Every node of ``start`` and of the project functions it calls by name, each
        with the module it is in, leaving out the ``without`` nodes and all in them.
        ``inside``: the function ``start`` is written in, whose imports it can use."""

        pending: list[tuple[_Source, _Function | ast.Lambda]] = [(source, start)]
        visited = {(source.name, start.lineno, start.col_offset)}
        nodes: list[tuple[_Source, ast.AST]] = []
        while pending:
            current, function = pending.pop()
            local = current.imports_in(
                function if inside is None or function is not start else inside
            )
            for node in _walk(function, without):
                nodes.append((current, node))
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    continue
                found = self.lookup(current.name, node.func.id, local)
                if found is None:
                    continue
                module, called = found
                if not isinstance(called, _Function):
                    continue
                key = (module.name, called.lineno, called.col_offset)
                if key not in visited:
                    visited.add(key)
                    pending.append((module, called))
        return nodes


def _walk(root: ast.AST, without: frozenset[ast.AST]) -> Iterable[ast.AST]:
    pending = [root]
    while pending:
        node = pending.pop()
        if node not in without:
            yield node
            pending.extend(ast.iter_child_nodes(node))


@dataclass
class _Trail:
    """What the handler argument of the worker loop ``call``, in ``function``, leads to: the
    functions it can be, and the names and the project functions it came through."""

    source: _Source
    function: _Function
    call: ast.Call
    found: set[ast.AST] = field(default_factory=set)
    # The module and the function each is written in.
    origin: dict[ast.AST, tuple[_Source, _Function]] = field(default_factory=dict)
    names: set[tuple[_Function, str]] = field(default_factory=set)
    builders: set[_Function] = field(default_factory=set)


class _HandlerSearch:
    """Finds the functions written inside other functions that only a worker loop runs, as
    its task handler: passed by name or as a lambda, through a variable or a parameter, or
    returned by a project function that builds it. One that is also called or passed
    anywhere else can run without a task, so it isn't one of them. Any other handler isn't
    inside code the entrypoint runs, or can't be told from it and so counts as part of it."""

    def __init__(self, sources: _Sources, nodes: list[tuple[_Source, ast.AST]]) -> None:
        self._sources = sources
        self._functions: list[tuple[_Source, _Function]] = [
            (module, node)
            for module, node in nodes
            if isinstance(node, _Function) and node in module.tree.body
        ]
        # The expressions a handler reaches a worker loop through.
        self._followed: set[ast.AST] = set()
        self._trails: list[_Trail] = []

    def handlers(self) -> frozenset[ast.AST]:
        for source, function in self._functions:
            for call in _calls(function):
                if not _is_worker_loop(function, call.func):
                    continue
                handler = _argument(call, _HANDLER_POSITION, "handler")
                if handler is not None:
                    trail = _Trail(source, function, call)
                    self._trails.append(trail)
                    self._follow(trail, source, function, handler)
        only: set[ast.AST] = set()
        elsewhere: set[ast.AST] = set()
        for trail in self._trails:
            (elsewhere if self._used_elsewhere(trail) else only).update(trail.found)
        return frozenset(only - elsewhere)

    def follow_ups(self, handlers: frozenset[ast.AST]) -> tuple[set[str | None], set[str | None]]:
        """The types of the tasks ``handlers`` create that their worker's query doesn't
        claim, and those the check can't match with it (``None``: the type isn't given by
        keyword)."""

        unclaimed: set[str | None] = set()
        unread: set[str | None] = set()
        for trail in self._trails:
            created: set[str | None] = set()
            for handler in trail.found & handlers:
                if not isinstance(handler, _Function | ast.Lambda):
                    continue
                source, function = trail.origin[handler]
                own = _own_type_tasks(source, handler)
                created.update(
                    _task_type(self._sources, module, node)
                    for module, node in self._sources.reachable(source, handler, inside=function)
                    if _builds_task(node) and node not in own
                )
            query = next((k.value for k in trail.call.keywords if k.arg == "query"), None)
            if query is None and any(k.arg is None for k in trail.call.keywords):
                # `**options` may hold one.
                unread |= created
                continue
            claimed = _ANY_TYPE if query is None else self._claimed_types(trail.source, query)
            if claimed is _ANY_TYPE:
                continue
            # Only values the check read can be compared: an expression may be the same type
            # as another, and one written the same way elsewhere may be a different type.
            known = {item for item in claimed or () if _is_literal(item)}
            literal = claimed is not None and len(known) == len(claimed)
            for item in created - known:
                (unclaimed if literal and _is_literal(item) else unread).add(item)
        return unclaimed, unread

    def _claimed_types(
        self,
        source: _Source,
        query: ast.expr,
        seen: frozenset[ast.AST] = frozenset(),
    ) -> frozenset[str | None] | None:
        """The task types a worker's ``query`` claims, as :func:`_type_text` gives them;
        ``_ANY_TYPE`` for one that doesn't filter, ``None`` for one the check can't read."""

        if isinstance(query, ast.Constant) and query.value is None:
            return _ANY_TYPE
        if query in seen:
            return None
        seen |= {query}
        if isinstance(query, ast.Name):
            found = self._sources.resolve(source, query)
            if found is None or not isinstance(found[1], ast.expr):
                return None
            return self._claimed_types(found[0], found[1], seen)
        if not isinstance(query, ast.Call):
            return None
        if "TaskQuery" not in _used_name(query.func):
            built = (
                self._sources.resolve(source, query.func)
                if isinstance(query.func, ast.Name)
                else None
            )
            if built is None or not isinstance(built[1], _Function):
                return None
            returned = [
                node.value
                for node in _walk(built[1], frozenset(_nested_functions(built[1])))
                if isinstance(node, ast.Return) and node.value is not None
            ]
            if len(returned) != 1:
                return None
            return self._claimed_types(built[0], returned[0], seen)
        if query.args or any(item.arg not in {"type", "types"} for item in query.keywords):
            return None
        types: set[str | None] = set()
        for item in query.keywords:
            value: ast.AST = item.value
            module = source
            if item.arg == "type":
                types.add(_type_text(self._sources, source, item.value))
                continue
            if isinstance(value, ast.Name):
                named = self._sources.resolve(source, value)
                # A list could be added to after it is set.
                if named is None or not isinstance(named[1], ast.Tuple):
                    return None
                module, value = named
            if (
                not isinstance(value, (ast.Tuple, ast.List))
                or not value.elts
                or any(isinstance(element, ast.Starred) for element in value.elts)
            ):
                return None
            types.update(_type_text(self._sources, module, element) for element in value.elts)
        return frozenset(types) or _ANY_TYPE

    def _used_elsewhere(self, trail: _Trail) -> bool:
        # A handler that names itself still runs only for its task.
        inside = frozenset(trail.found)
        return any(
            isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Load)
            and node not in self._followed
            for function, name in trail.names
            for node in _walk(function, inside)
        ) or any(
            call not in self._followed
            and isinstance(call.func, ast.Name)
            and (called := self._called(source, function, call.func.id)) is not None
            and called[1] in trail.builders
            for source, function in self._functions
            for call in _calls(function)
        )

    def _follow(self, trail: _Trail, source: _Source, function: _Function, value: ast.expr) -> None:
        self._followed.add(value)
        if isinstance(value, ast.Lambda):
            trail.found.add(value)
            trail.origin[value] = (source, function)
        elif isinstance(value, ast.Await):
            self._follow(trail, source, function, value.value)
        elif isinstance(value, ast.BoolOp):
            for item in value.values:
                self._follow(trail, source, function, item)
        elif isinstance(value, ast.IfExp):
            self._follow(trail, source, function, value.body)
            self._follow(trail, source, function, value.orelse)
        elif isinstance(value, ast.Name) and (function, value.id) not in trail.names:
            trail.names.add((function, value.id))
            self._follow_name(trail, source, function, value.id)
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            built = self._called(source, function, value.func.id)
            if built is None or built[1] in trail.builders:
                return
            trail.builders.add(built[1])
            for node in _walk(built[1], frozenset(_nested_functions(built[1]))):
                if isinstance(node, ast.Return) and node.value is not None:
                    self._follow(trail, built[0], built[1], node.value)

    def _follow_name(self, trail: _Trail, source: _Source, function: _Function, name: str) -> None:
        nested = [node for node in _nested_functions(function) if node.name == name]
        if nested:
            trail.found.update(nested)
            trail.origin.update(dict.fromkeys(nested, (source, function)))
            return
        for value in _assigned(function, name):
            self._follow(trail, source, function, value)
        positional = [item.arg for item in (*function.args.posonlyargs, *function.args.args)]
        if name not in positional and name not in {item.arg for item in function.args.kwonlyargs}:
            return
        position = positional.index(name) if name in positional else None
        for module, caller in self._functions:
            for call in _calls(caller):
                if not isinstance(call.func, ast.Name):
                    continue
                called = self._called(module, caller, call.func.id)
                if called is None or called[1] is not function:
                    continue
                passed = _argument(call, position, name)
                if passed is not None:
                    self._follow(trail, module, caller, passed)

    def _called(
        self, source: _Source, function: _Function, name: str
    ) -> tuple[_Source, _Function] | None:
        found = self._sources.lookup(source.name, name, source.imports_in(function))
        if found is None or not isinstance(found[1], _Function):
            return None
        return found[0], found[1]


def _changed_names(tree: ast.Module) -> Iterable[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute | ast.Subscript) and isinstance(
            node.ctx, ast.Store | ast.Del
        ):
            value = node.value
            while isinstance(value, ast.Attribute | ast.Subscript):
                value = value.value
            if isinstance(value, ast.Name):
                yield value.id


def _unsettled_names(package: tuple[str, ...], tree: ast.Module) -> Iterable[str]:
    given: dict[str, set[object]] = {}
    for name, node in _bound_in(tree):
        what: object = object()
        if isinstance(node, ast.Import):
            what = _module_imports([node]).get(name)
        elif isinstance(node, ast.ImportFrom):
            what = _from_imports(package, [node]).get(name)
        given.setdefault(name, set()).add(what)
    return (name for name, values in given.items() if len(values) > 1)


def _bound_in(scope: ast.AST) -> Iterable[tuple[str, ast.AST | None]]:
    """Each name the module, function, lambda, comprehension or class ``scope`` binds, once for
    each binding, with the value, import or definition it gives, where there is one."""

    pending: list[ast.AST]
    if isinstance(scope, _Comprehension):
        pending = [generator.target for generator in scope.generators]
    elif isinstance(scope, ast.Lambda):
        yield from ((node.arg, None) for node in ast.walk(scope.args) if isinstance(node, ast.arg))
        pending = [scope.body]
    elif isinstance(scope, _Function):
        yield from ((node.arg, None) for node in ast.walk(scope.args) if isinstance(node, ast.arg))
        pending = [*scope.body]
        for node in ast.walk(scope):
            # A function inside it that sets the name.
            if isinstance(node, ast.Nonlocal):
                yield from ((name, None) for name in node.names)
    elif isinstance(scope, ast.ClassDef | ast.Module):
        pending = [*scope.body]
    else:
        return
    while pending:
        node = pending.pop()
        if isinstance(node, _Function | ast.ClassDef):
            yield node.name, node
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, _Comprehension):
            # Its own names stay in it, but `:=` binds in the function around it.
            for inner in ast.walk(node):
                if isinstance(inner, ast.NamedExpr):
                    yield inner.target.id, None
            continue
        value: ast.expr | None = None
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets.extend(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets.append(node.target)
            value = node.value
        named = [target for target in targets if isinstance(target, ast.Name)]
        if value is not None:
            yield from ((target.id, value) for target in named)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            yield node.id, None
        elif isinstance(node, ast.Import | ast.ImportFrom):
            yield from (
                ((alias.asname or alias.name).partition(".")[0], node) for alias in node.names
            )
        elif isinstance(node, ast.Global | ast.Nonlocal):
            yield from ((name, None) for name in node.names)
        elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar) and node.name:
            yield node.name, None
        elif isinstance(node, ast.MatchMapping) and node.rest:
            yield node.rest, None
        pending.extend(child for child in ast.iter_child_nodes(node) if child not in named)


def _own_type_tasks(source: _Source, handler: _Function | ast.Lambda) -> set[ast.AST]:
    """The ``TaskCreate`` calls in a task handler that give the new task the type of the one
    it handles, which the worker claims: ``type=task.type``."""

    given = [item.arg for item in (*handler.args.posonlyargs, *handler.args.args)][1:2]
    if not given:
        return set()
    own: set[ast.AST] = set()
    for node in ast.walk(handler):
        if not _builds_task(node):
            continue
        value = next((item.value for item in node.keywords if item.arg == "type"), None)
        if (
            isinstance(value, ast.Attribute)
            and value.attr == "type"
            and isinstance(value.value, ast.Name)
            and value.value.id == given[0]
            # Not a name a loop or a function inside the handler binds, nor one it sets again.
            and source.bindings(value.value) == (handler, [None])
        ):
            own.add(node)
    return own


def _is_worker_loop(function: _Function, called: ast.expr) -> bool:
    """Whether ``called`` is a worker loop: by its name, or through a variable that
    ``function`` sets to nothing else, as in ``run = run_task_worker_until_idle if
    worker_until_idle_requested() else run_task_worker``."""

    if not _WORKER_LOOPS.isdisjoint(_used_name(called)):
        return True
    if isinstance(called, ast.IfExp):
        return _is_worker_loop(function, called.body) and _is_worker_loop(function, called.orelse)
    if not isinstance(called, ast.Name):
        return False
    values = _assigned(function, called.id)
    # A variable set from another isn't followed further.
    return (
        bool(values)
        and all(not isinstance(value, ast.Name) or value.id in _WORKER_LOOPS for value in values)
        and all(_is_worker_loop(function, value) for value in values)
    )


def _assigned(function: _Function, name: str) -> list[ast.expr]:
    """Every value ``function`` assigns to the variable ``name``."""

    values: list[ast.expr] = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            targets: list[ast.expr] = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if node.value is not None and any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            values.append(node.value)
    return values


def _calls(function: _Function) -> list[ast.Call]:
    return [node for node in ast.walk(function) if isinstance(node, ast.Call)]


def _nested_functions(function: _Function) -> list[_Function]:
    return [
        node for node in ast.walk(function) if isinstance(node, _Function) and node is not function
    ]


def _argument(call: ast.Call, position: int | None, name: str) -> ast.expr | None:
    """What ``call`` passes as the parameter ``name``, unless a ``*`` argument hides it."""

    for item in call.keywords:
        if item.arg == name:
            return item.value
    if position is None or position >= len(call.args):
        return None
    if any(isinstance(item, ast.Starred) for item in call.args[: position + 1]):
        return None
    return call.args[position]


def _module_level(tree: ast.Module) -> list[ast.AST]:
    """The module's nodes outside its functions and classes."""

    nodes: list[ast.AST] = []
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        nodes.append(node)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            pending.extend(ast.iter_child_nodes(node))
    return nodes


def _from_imports(package: tuple[str, ...], nodes: Iterable[ast.AST]) -> dict[str, tuple[str, str]]:
    imported: dict[str, tuple[str, str]] = {}
    for node in nodes:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            if node.level - 1 > len(package):
                continue
            base = package[: len(package) - (node.level - 1)]
            module = ".".join([*base, *(node.module.split(".") if node.module else ())])
        else:
            module = node.module or ""
        for alias in node.names:
            if module and alias.name != "*":
                imported[alias.asname or alias.name] = (module, alias.name)
    return imported


def _module_imports(nodes: Iterable[ast.AST]) -> dict[str, str]:
    """Each name an `import` binds, with the module it stands for: `import a.b` binds `a`."""

    return {
        alias.asname or alias.name.partition(".")[0]: alias.name
        if alias.asname
        else alias.name.partition(".")[0]
        for node in nodes
        if isinstance(node, ast.Import)
        for alias in node.names
    }


def _builds_task(node: ast.AST) -> TypeGuard[ast.Call]:
    return isinstance(node, ast.Call) and _TASK_REQUEST in _used_name(node.func)


def _task_type(sources: _Sources, source: _Source, call: ast.Call) -> str | None:
    """What a ``TaskCreate(...)`` call passes as ``type``: its value when the module or
    a project module it imports from binds it to a literal, otherwise the expression
    as written; ``None`` when it passes none by keyword."""

    value = next((item.value for item in call.keywords if item.arg == "type"), None)
    return None if value is None else _type_text(sources, source, value)


def _is_literal(text: str | None) -> bool:
    return text is not None and text.startswith("=")


def _type_text(sources: _Sources, source: _Source, value: ast.expr) -> str | None:
    """A task type as text to compare: ``=`` and its value where the check can read it,
    otherwise the expression as written and where the names in it come from, since two
    modules can write different things the same way."""

    seen: set[ast.AST] = set()
    while value not in seen:
        seen.add(value)
        found = None
        if isinstance(value, ast.Name):
            found = sources.resolve(source, value)
        elif isinstance(value, ast.Attribute):
            # `from project import types` or `import project.types`, then `types.RENEWAL`.
            module = _module_path(source, value.value)
            if module is not None:
                found = sources.lookup(module, value.attr)
        if found is None or not isinstance(found[1], ast.expr):
            break
        source, value = found[0], found[1]
    if isinstance(value, ast.Constant):
        return f"={value.value!r}"
    origins: set[str] = set()
    for node in ast.walk(value):
        if not isinstance(node, ast.Name):
            continue
        if (module := _imported_module(source, node)) is not None:
            origins.add(module)
            continue
        imported = _imported_as(source, node)
        if imported is None and (bound := source.bindings(node)[1]):
            # A name of the function's own, such as a parameter, says nothing of the module.
            if any(isinstance(item, ast.Import | ast.ImportFrom) for item in bound):
                origins.add(source.name)
            continue
        defined = sources.lookup(*(imported or (source.name, node.id)))
        if defined is not None:
            origins.add(f"{defined[0].name}:{getattr(defined[1], 'lineno', 0)}")
        elif imported is not None:
            origins.add(".".join(imported))
        elif not hasattr(builtins, node.id):
            origins.add(source.name)
    try:
        return " ".join([ast.unparse(value), *sorted(origins)])
    except RecursionError as exc:
        path = _module_source(sources._root, source.name)
        relative = (
            path.relative_to(sources._root).as_posix()
            if path is not None and path.is_relative_to(sources._root)
            else source.name
        )
        raise SourceRecursionError(relative) from exc


def _imported_as(source: _Source, name: ast.Name) -> tuple[str, str] | None:
    """The module and the name there of the `from` import that binds ``name`` where it is
    used."""

    _scope, bound = source.bindings(name)
    if not bound:
        return None if name.id in source.unsettled else source.imported.get(name.id)
    if len(bound) == 1 and isinstance(bound[0], ast.ImportFrom):
        return _from_imports(source.package, [bound[0]]).get(name.id)
    return None


def _imported_module(source: _Source, name: ast.Name) -> str | None:
    """The module ``name`` stands for where an `import` binds it."""

    _scope, bound = source.bindings(name)
    if not bound:
        return None if name.id in source.unsettled else source.modules.get(name.id)
    if len(bound) == 1 and isinstance(bound[0], ast.Import):
        return _module_imports([bound[0]]).get(name.id)
    return None


def _module_path(source: _Source, value: ast.expr) -> str | None:
    """The dotted path ``value`` would have as an imported module, such as ``project.types``.
    ``None`` when this module changes something in it: its names aren't what they were."""

    attributes: list[str] = []
    while isinstance(value, ast.Attribute):
        attributes.append(value.attr)
        value = value.value
    if not isinstance(value, ast.Name) or value.id in source.changed:
        return None
    module = _imported_module(source, value)
    if module is None:
        imported = _imported_as(source, value)
        module = None if imported is None else ".".join(imported)
    return None if module is None else ".".join([module, *reversed(attributes)])


def _pause_task_types(sources: _Sources, factory_target: str | None) -> set[str] | None:
    """The task types created when a session pauses: by the runtime hooks the factory's
    module constructs whose ``after_session_interrupted`` creates a task through its
    context. The hook class may be defined in another module of the project. ``None``
    when such a hook creates tasks whose types the check can't read, such as through
    a method of its own: it may create any type."""

    if factory_target is None:
        return set()
    factory = sources.module(factory_target.partition(":")[0].strip())
    if factory is None:
        return set()
    hooks: list[tuple[_Source, ast.AST]] = []
    for statement in factory.tree.body:
        local = factory.imports_in(statement) if isinstance(statement, _Function) else None
        for node in ast.walk(statement):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                found = sources.lookup(factory.name, node.func.id, local)
                if found is not None:
                    hooks.append(found)
    types: set[str] = set()
    for source, cls in hooks:
        method = _pause_method(cls) if isinstance(cls, ast.ClassDef) else None
        if method is None:
            continue
        created = {
            _task_type(sources, module, node)
            for module, node in sources.reachable(source, method)
            if _builds_task(node)
        }
        if not created or None in created:
            return None
        types |= {item for item in created if item is not None}
    return types


def _pause_method(cls: ast.ClassDef) -> _Function | None:
    """The class's ``after_session_interrupted`` when it creates a task through its
    context."""

    for method in cls.body:
        if (
            not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
            or method.name != _PAUSE_EVENT
            or len(method.args.args) < 2
        ):
            continue
        context = method.args.args[1].arg
        creates = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == _CREATE_TASK
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == context
            for node in ast.walk(method)
        )
        return method if creates else None
    return None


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
