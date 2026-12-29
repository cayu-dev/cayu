"""Run one named project worker with a process-scoped Cayu application."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import os
import signal
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

from cayu.cli._targets import TargetResolutionError, load_target
from cayu.cli._worker_drain import DrainRequest, watch_cloud_drain
from cayu.cli.project import (
    _discover_configured_project,
    build_project_app,
    close_project_app,
    project_context,
)
from cayu.runtime._process_workers import available_cpu_count, supervise_process_workers
from cayu.runtime.orphaned_sessions import (
    DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS,
    run_orphaned_session_reconciliation,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.cli._worker_evals import WorkerEvals
    from cayu.project_control_plane import ProjectControlPlaneContext
    from cayu.server.evals_worker import EvalRunCoordinator
    from cayu.tasks.until_idle import TaskWorkerIdleResult

# A worker that used its whole grace still lets the app seal and report.
_MIN_APP_SHUTDOWN_SECONDS = 0.1
# How long a worker that runs until idle lets its eval runs go on before it serves
# the tasks they may have created.
_EVAL_TASK_SERVICE_SECONDS = 5.0
# How many processes `cayu worker` starts when --processes doesn't say.
WORKER_PROCESSES_ENV = "CAYU_WORKER_PROCESSES"
_AUTO = "auto"
_PROCESSES_TABLE = "worker_processes"
_OFF = "off"


class WorkerError(ValueError):
    """A configured worker cannot be started or stopped safely."""


@dataclass(frozen=True)
class WorkerProject:
    """A worker declared in ``[tool.cayu.workers]`` and the project that declares it."""

    root: Path
    factory_target: str
    worker_target: str
    # [tool.cayu.worker_processes].<name>: a count, "auto", or None when not declared.
    processes: int | str | None = None


@dataclass(frozen=True)
class WorkerProcessRequest:
    """How many processes were asked for (``None``: one per CPU) and where."""

    count: int | None
    source: str

    @property
    def explicit_several(self) -> bool:
        return self.count is not None and self.count > 1


@dataclass(frozen=True)
class WorkerProcessPlan:
    """How many processes `cayu worker NAME` starts, decided before it counts CPUs.

    ``reconciles``: the command or environment declares a single worker
    (``--reconcile-abandoned-after-seconds`` or ``CAYU_RECONCILE_ABANDONED_AFTER_S``).
    """

    requested: WorkerProcessRequest
    reconciles: bool
    until_idle: bool

    @property
    def count(self) -> int | None:
        """1 for a declared single worker or a run until idle, else the request.

        ``None`` means one process per CPU the worker may use, known only where it runs.
        """

        if self.reconciles or self.until_idle:
            return 1
        return self.requested.count


def add_worker_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "worker",
        help="Run a configured Cayu worker entrypoint.",
        description=(
            "Build the configured Cayu application once and run one named async "
            "worker until it completes or receives a cooperative stop request."
        ),
    )
    add_worker_arguments(parser)


class _WorkerArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise WorkerError(f"cayu worker: {message}")

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        raise WorkerError(message or f"cayu worker exited with status {status}.")


def parse_worker_arguments(arguments: Sequence[str]) -> argparse.Namespace:
    """Parse the arguments after `cayu worker` exactly as the command does.

    Raises `WorkerError` instead of exiting, so a tool that only reads a `cayu worker`
    command line, such as a deploy check, sees the same options and errors.
    """

    parser = _WorkerArgumentParser(prog="cayu worker", add_help=False)
    add_worker_arguments(parser)
    return parser.parse_args(list(arguments))


def add_worker_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the `cayu worker` arguments to `parser`."""

    from cayu.runtime.orphaned_sessions import DEFAULT_ORPHANED_SESSION_RECONCILE_INTERVAL_SECONDS

    parser.add_argument("name", help="Worker name from [tool.cayu.workers].")
    parser.add_argument(
        "--processes",
        type=_process_count,
        default=None,
        metavar="N",
        help=(
            "Independent worker processes, each with its own app: a number from 1 to 256, "
            f"or auto for one per CPU this worker may use. Default: {WORKER_PROCESSES_ENV}, "
            "then [tool.cayu.worker_processes].NAME, then auto."
        ),
    )
    parser.add_argument(
        "--shutdown-grace-seconds",
        type=_positive_seconds,
        default=30.0,
        help="Maximum cooperative shutdown time after SIGINT or SIGTERM (default: 30).",
    )
    parser.add_argument(
        "--reconcile-abandoned-after-seconds",
        type=_non_negative_seconds,
        default=None,
        metavar="SECONDS",
        help=(
            "Declare this the only worker for its tasks: run_task_worker settles a task "
            "fenced after another worker's lease expired at least SECONDS ago as cancelled. "
            "Off by default. The worker then runs in one process; it can't be combined "
            "with more than one."
        ),
    )
    parser.add_argument(
        "--restart-abandoned",
        action="store_true",
        help=(
            "With --reconcile-abandoned-after-seconds, requeue a fenced task created with "
            "restartable=True instead of cancelling it. Other tasks are still cancelled."
        ),
    )
    parser.add_argument(
        "--max-abandoned-restarts",
        type=_restart_count,
        default=None,
        metavar="N",
        help=(
            "With --restart-abandoned, cancel a task once it was restarted N times after "
            "worker loss, unless the task sets its own max_restarts (default: 2)."
        ),
    )
    parser.add_argument(
        "--no-cloud-exit-settlement",
        action="store_true",
        help=(
            "On Cayu Cloud, don't settle fenced tasks whose worker run Cloud recorded as "
            "stopped. On by default where Cloud binds CAYU_WORKER_EXITS_URL."
        ),
    )
    parser.add_argument(
        "--orphaned-session-reconcile-interval-seconds",
        type=_reconcile_interval,
        default=DEFAULT_ORPHANED_SESSION_RECONCILE_INTERVAL_SECONDS,
        metavar="SECONDS",
        help=(
            "How often the worker's first process ends the runs a lost worker left holding "
            "sessions running (CayuApp.reconcile_orphaned_sessions), starting when it starts, "
            "as cayu serve does; off turns it off (default: "
            f"{DEFAULT_ORPHANED_SESSION_RECONCILE_INTERVAL_SECONDS:g})."
        ),
    )
    parser.add_argument(
        "--orphaned-session-inactive-after-seconds",
        type=_inactive_seconds,
        default=DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS,
        metavar="SECONDS",
        help=(
            "How long such a session must have been quiet before it is reconciled "
            f"(default: {DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS})."
        ),
    )
    parser.add_argument(
        "--until-idle",
        action="store_true",
        help=(
            "Run the tasks that are due, then exit and print one JSON line with the "
            "number handled and when work is next due. The entrypoint must return "
            "run_task_worker_until_idle's result when worker_until_idle_requested() "
            "is true. Runs in one process; can't be combined with --processes above 1."
        ),
    )


def run_worker(args: argparse.Namespace) -> int:
    from cayu.runtime._process_workers import supervisor_watchdog

    with supervisor_watchdog(args.shutdown_grace_seconds):
        return _run_worker(args)


def _run_worker(args: argparse.Namespace) -> int:
    from cayu.cli._process_logging import configure_process_logging
    from cayu.runtime._process_workers import ProcessWorkerCommand, process_worker_environment
    from cayu.runtime.orphaned_sessions import DEFAULT_ORPHANED_SESSION_RECONCILE_INTERVAL_SECONDS
    from cayu.tasks.abandoned import (
        CLOUD_EXIT_SETTLEMENT_ENV,
        MAX_ABANDONED_RESTARTS_ENV,
        RECONCILE_ABANDONED_AFTER_ENV,
        RESTART_ABANDONED_ENV,
    )

    try:
        project = resolve_worker_project(args.name)
        # Before the project is imported, so what it logs while starting is kept.
        configure_process_logging()
        plan = worker_process_plan(args, project, os.environ)
        requested, until_idle = plan.requested, plan.until_idle
        reconcile_after = getattr(args, "reconcile_abandoned_after_seconds", None)
        # The plan's count, or one process per CPU where several processes are supported.
        if plan.count is not None:
            processes = plan.count
        else:
            processes = min(available_cpu_count(), 256) if os.name == "posix" else 1
        restart_abandoned = getattr(args, "restart_abandoned", False)
        max_restarts = getattr(args, "max_abandoned_restarts", None)
        if reconcile_after is not None:
            # run_task_worker reads it when the worker doesn't pass the option itself.
            os.environ[RECONCILE_ABANDONED_AFTER_ENV] = repr(reconcile_after)
        if restart_abandoned:
            os.environ[RESTART_ABANDONED_ENV] = "1"
        if max_restarts is not None:
            os.environ[MAX_ABANDONED_RESTARTS_ENV] = str(max_restarts)
        if getattr(args, "no_cloud_exit_settlement", False):
            os.environ[CLOUD_EXIT_SETTLEMENT_ENV] = "0"
        reconcile_interval = getattr(
            args,
            "orphaned_session_reconcile_interval_seconds",
            DEFAULT_ORPHANED_SESSION_RECONCILE_INTERVAL_SECONDS,
        )
        inactive_after = getattr(
            args,
            "orphaned_session_inactive_after_seconds",
            DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS,
        )
        if processes > 1:
            print(_processes_notice(args.name, processes, requested), file=sys.stderr, flush=True)
            outcome = asyncio.run(
                supervise_process_workers(
                    [
                        ProcessWorkerCommand(
                            argv=(
                                sys.executable,
                                "-m",
                                "cayu",
                                "worker",
                                args.name,
                                "--processes",
                                "1",
                                "--shutdown-grace-seconds",
                                str(args.shutdown_grace_seconds),
                                "--orphaned-session-reconcile-interval-seconds",
                                _OFF if reconcile_interval is None else repr(reconcile_interval),
                                "--orphaned-session-inactive-after-seconds",
                                str(inactive_after),
                            ),
                            cwd=project.root,
                            environment=process_worker_environment(index, processes),
                        )
                        for index in range(processes)
                    ],
                    shutdown_grace_seconds=args.shutdown_grace_seconds + 1,
                )
            )
            return outcome.exit_code
        with project_context(project.root):
            try:
                target = _load_worker_target(project.worker_target, name=args.name)
                app = build_project_app(project.factory_target, command="Worker")
                evals = _worker_evals(project.root, args.name, app)
            except SystemExit as exc:
                status = exc.code if type(exc.code) is int else 1
                raise WorkerError(
                    f"Worker project startup raised SystemExit with status {status}."
                ) from exc
            try:
                return asyncio.run(
                    _invoke_worker(
                        target,
                        app,
                        name=args.name,
                        shutdown_grace_seconds=args.shutdown_grace_seconds,
                        until_idle=until_idle,
                        # One process of a worker started with several reconciles.
                        orphaned_session_reconcile_interval_seconds=(
                            reconcile_interval
                            if os.environ.get("CAYU_WORKER_INDEX", "0") == "0"
                            else None
                        ),
                        orphaned_session_inactive_after_seconds=inactive_after,
                        evals=None if evals is None else evals.coordinator,
                        eval_apps=() if evals is None else evals.apps,
                        eval_context=None if evals is None else evals.context,
                    )
                )
            except SystemExit as exc:
                status = exc.code if type(exc.code) is int else 1
                raise WorkerError(
                    f"Worker {args.name!r} entrypoint raised SystemExit with status {status}."
                ) from exc
            finally:
                if evals is not None:
                    evals.close()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _worker_evals(root: Path, name: str, app: CayuApp) -> WorkerEvals | None:
    from cayu.cli.project_control_plane import project_eval_worker

    if project_eval_worker(root) != name:
        return None
    try:
        from cayu.cli._worker_evals import worker_evals
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] not in {"fastapi", "starlette", "sse_starlette"}:
            raise
        raise WorkerError(
            f"[tool.cayu.evals].worker runs eval runs on worker {name!r}, which needs "
            'cayu\'s server extra. Install it with: pip install "cayu[server]"'
        ) from exc
    return worker_evals(root, name, app)


def worker_process_plan(
    args: argparse.Namespace, project: WorkerProject, environment: Mapping[str, str]
) -> WorkerProcessPlan:
    """How many processes `cayu worker` with ``args`` starts in ``environment``.

    Raises `WorkerError` for the combinations the command refuses.
    """

    from cayu.tasks.abandoned import RECONCILE_ABANDONED_AFTER_ENV, cloud_exit_settlement_enabled

    requested = _requested_processes(getattr(args, "processes", None), project, environment)
    reconciles = getattr(args, "reconcile_abandoned_after_seconds", None) is not None or bool(
        environment.get(RECONCILE_ABANDONED_AFTER_ENV, "").strip()
    )
    if reconciles and requested.explicit_several:
        raise WorkerError(
            f"--reconcile-abandoned-after-seconds and {RECONCILE_ABANDONED_AFTER_ENV} "
            f"declare a single worker and can't be combined with {requested.source}."
        )
    until_idle = getattr(args, "until_idle", False)
    if until_idle and requested.explicit_several and requested.source == "--processes":
        raise WorkerError("--until-idle can't be combined with --processes.")
    restart_abandoned = getattr(args, "restart_abandoned", False)
    if restart_abandoned and not reconciles:
        raise WorkerError(
            "--restart-abandoned needs --reconcile-abandoned-after-seconds: only a "
            "declared single worker settles fenced tasks itself."
        )
    cloud_exits = not getattr(args, "no_cloud_exit_settlement", False) and (
        cloud_exit_settlement_enabled(None)
    )
    if (
        getattr(args, "max_abandoned_restarts", None) is not None
        and not restart_abandoned
        and not cloud_exits
    ):
        raise WorkerError(
            "--max-abandoned-restarts needs --restart-abandoned, or Cayu Cloud worker-exit "
            "settlement (CAYU_WORKER_EXITS_URL bound)."
        )
    return WorkerProcessPlan(requested=requested, reconciles=reconciles, until_idle=until_idle)


def resolve_worker_project(name: str, *, start: Path | None = None) -> WorkerProject:
    discovered = _discover_configured_project(
        command="cayu worker",
        configuration_example=(
            '[tool.cayu] factory = "module:build_app" and '
            '[tool.cayu.workers] name = "module:run_worker"'
        ),
        explicit_target_example=None,
        discovery_keys=("workers", "factory"),
        start=start,
    )
    workers_value = discovered.config.get("workers")
    if not isinstance(workers_value, dict):
        raise WorkerError(f"{discovered.pyproject}: [tool.cayu].workers must be a table.")
    workers = cast("dict[str, Any]", workers_value)
    target = workers.get(name)
    if target is None:
        available = ", ".join(sorted(workers)) or "none"
        raise WorkerError(f"Unknown worker {name!r}; available workers: {available}.")
    if not isinstance(target, str) or not target.strip():
        raise WorkerError(
            f"{discovered.pyproject}: [tool.cayu.workers].{name} must be a non-empty string."
        )
    return WorkerProject(
        root=discovered.root,
        factory_target=discovered.factory_target,
        worker_target=target.strip(),
        processes=_declared_processes(discovered.pyproject, discovered.config, workers, name),
    )


def _declared_processes(
    pyproject: Path,
    config: dict[str, Any],
    workers: dict[str, Any],
    name: str,
) -> int | str | None:
    """``[tool.cayu.worker_processes].<name>``: a count, ``"auto"``, or ``None``."""

    table = config.get(_PROCESSES_TABLE)
    if table is None:
        return None
    if not isinstance(table, dict):
        raise WorkerError(f"{pyproject}: [tool.cayu.{_PROCESSES_TABLE}] must be a table.")
    entries = cast("dict[str, Any]", table)
    for worker, value in entries.items():
        if worker not in workers:
            raise WorkerError(
                f"{pyproject}: [tool.cayu.{_PROCESSES_TABLE}] names {worker!r}, which "
                "[tool.cayu.workers] doesn't declare."
            )
        if not (
            (type(value) is int and 1 <= value <= 256)
            or (isinstance(value, str) and value.strip().lower() == _AUTO)
        ):
            raise WorkerError(
                f"{pyproject}: [tool.cayu.{_PROCESSES_TABLE}].{worker} must be a number "
                'from 1 to 256 or "auto".'
            )
    value = entries.get(name)
    return value if value is None or type(value) is int else _AUTO


def _requested_processes(
    flag: int | str | None, project: WorkerProject, environment: Mapping[str, str]
) -> WorkerProcessRequest:
    """The process count asked for: --processes, the environment, pyproject, or auto."""

    def request(value: int | str, source: str) -> WorkerProcessRequest:
        return WorkerProcessRequest(None if value == _AUTO else cast("int", value), source)

    if flag is not None:
        return request(flag, "--processes")
    declared = environment.get(WORKER_PROCESSES_ENV, "").strip()
    if declared:
        try:
            value = _process_count(declared)
        except argparse.ArgumentTypeError as exc:
            raise WorkerError(f"{WORKER_PROCESSES_ENV}: {exc}") from None
        return request(value, WORKER_PROCESSES_ENV)
    if project.processes is not None:
        return request(project.processes, f"[tool.cayu.{_PROCESSES_TABLE}]")
    return WorkerProcessRequest(None, "auto")


def _processes_notice(name: str, processes: int, requested: WorkerProcessRequest) -> str:
    reason = "one per CPU" if requested.count is None else f"from {requested.source}"
    return (
        f"Worker {name!r} is starting {processes} processes ({reason}); "
        "--processes 1 runs it in one."
    )


def _load_worker_target(target: str, *, name: str) -> Any:
    try:
        worker = load_target(
            target,
            label=f"Worker {name!r} target",
            normalize_errors=True,
        )
    except TargetResolutionError as exc:
        raise WorkerError(str(exc)) from exc
    if not callable(worker):
        raise WorkerError(f"Worker {name!r} target must be callable.")
    if not inspect.iscoroutinefunction(worker):
        raise WorkerError(
            f"Worker {name!r} target must be declared with async def and accept "
            "exactly (app, stop)."
        )
    try:
        signature = inspect.signature(worker)
    except (TypeError, ValueError) as exc:
        raise WorkerError(f"Worker {name!r} target must accept exactly (app, stop).") from exc
    parameters = tuple(signature.parameters.values())
    positional_kinds = {
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    }
    if (
        len(parameters) != 2
        or any(parameter.kind not in positional_kinds for parameter in parameters)
        or any(parameter.default is not inspect.Parameter.empty for parameter in parameters)
    ):
        raise WorkerError(f"Worker {name!r} target must accept exactly (app, stop).")
    return worker


async def _await_worker_settings(app: CayuApp, stop: asyncio.Event, *, until_idle: bool) -> None:
    """Wait for the release's first usable values before starting independent work."""
    controller = app.managed_settings_controller
    if controller is None:
        return
    if controller.state() != "applied":
        if until_idle:
            raise WorkerError("The worker has no current settings for this release.")
        print("Waiting for this release's managed settings before starting work.", file=sys.stderr)
    while not stop.is_set() and controller.state() != "applied":
        # The controller owns polling and reports. The worker can still drain
        # or receive a stop while the release's schema is being published.
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=controller.poll_interval)
    if stop.is_set():
        return
    snapshot = controller.snapshot
    assert snapshot is not None
    built = controller.build_snapshot
    for setting in app.managed_settings():
        if setting.applies != "restart":
            continue
        previous = None if built is None else built.values.get(setting.key)
        if previous != snapshot.values.get(setting.key):
            raise WorkerError(
                "Managed settings changed after application construction. "
                "Restart the worker to apply the release's startup settings."
            )


async def _invoke_worker(
    target: Any,
    app: CayuApp,
    *,
    name: str,
    shutdown_grace_seconds: float,
    until_idle: bool = False,
    orphaned_session_reconcile_interval_seconds: float | None = None,
    orphaned_session_inactive_after_seconds: int = DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS,
    evals: EvalRunCoordinator | None = None,
    eval_apps: tuple[CayuApp, ...] = (),
    eval_context: ProjectControlPlaneContext | None = None,
) -> int:
    """Run ``target`` until it returns or a signal stops it.

    With ``orphaned_session_reconcile_interval_seconds``, the runs a lost worker left
    holding sessions ``running`` are reconciled beside it, at once and then every
    interval (``run_orphaned_session_reconciliation``): an Agent's web process, which
    reconciles them too, may be asleep while its worker runs. A run until idle finishes
    the pass it started before it exits; otherwise the pass stops with the worker.

    ``evals`` runs the project's eval runs beside it: until no run is left when
    the worker runs until idle, and otherwise until it stops. A drained worker
    finishes the eval run it holds before it exits; a signal releases it.
    ``eval_apps``, the applications the eval targets run on, close with ``app``, and
    ``eval_context`` closes its eval store in this loop, which its connections belong to.
    """

    from cayu.approvals.authorization_grant_hosting import (
        STARTUP_RECONCILIATION_SECONDS,
        reconcile_hosted_tool_authorization_grants,
    )
    from cayu.cli._worker_drain import drain_notice
    from cayu.runtime._process_workers import watch_supervisor
    from cayu.tasks._process_stop import process_stop
    from cayu.tasks.until_idle import _worker_until_idle_requested

    stop = asyncio.Event()
    drain_requested = False
    signal_received = asyncio.Event()
    loop = asyncio.get_running_loop()
    received_signal: int | None = None
    stop_requested_at: float | None = None
    loop_handlers: list[signal.Signals] = []
    previous_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }

    def request_stop(signum: int) -> None:
        nonlocal received_signal, stop_requested_at
        if received_signal is None:
            received_signal = signum
            stop_requested_at = loop.time()
        stop.set()
        signal_received.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, request_stop, signum)
        except (NotImplementedError, RuntimeError):
            signal.signal(
                signum,
                lambda received, _frame: loop.call_soon_threadsafe(request_stop, received),
            )
        else:
            loop_handlers.append(signum)

    def request_drain(request: DrainRequest) -> None:
        # Cayu Cloud kept this worker running past its replacement: stop claiming, as a
        # SIGTERM would, but without the shutdown grace, so held tasks finish in their time.
        nonlocal drain_requested
        if not stop.is_set():
            print(drain_notice(request), file=sys.stderr, flush=True)
        drain_requested = True
        stop.set()
        if evals is not None:
            # The replacement takes new eval runs from now on, whatever the entrypoint holds.
            evals.request_drain()

    worker_task: asyncio.Future[Any] | None = None
    idle_result: TaskWorkerIdleResult | None = None
    signal_wait: asyncio.Task[bool] | None = None
    reconciliation: asyncio.Task[None] | None = None
    reconciliation_stop = asyncio.Event()
    supervisor_watch = asyncio.create_task(watch_supervisor(request_stop))
    drain_watch = asyncio.create_task(watch_cloud_drain(request_drain))
    try:
        # No-ops outside Cayu Cloud; close_project_app stops them.
        applications = {id(target_app): target_app for target_app in (app, *eval_apps)}
        for target_app in applications.values():
            await target_app.start_managed_settings(role="worker")
        for target_app in applications.values():
            await _await_worker_settings(target_app, stop, until_idle=until_idle)
            if stop.is_set():
                return 0 if received_signal is None else 128 + received_signal
        for target_app in applications.values():
            await target_app.start_model_slots()
        # A grant a stopped process left staged authorizes nothing until it is settled.
        await reconcile_hosted_tool_authorization_grants(
            app, timeout_s=STARTUP_RECONCILIATION_SECONDS
        )
        if orphaned_session_reconcile_interval_seconds is not None:
            reconciliation = asyncio.create_task(
                run_orphaned_session_reconciliation(
                    app,
                    reconciliation_stop,
                    interval_seconds=orphaned_session_reconcile_interval_seconds,
                    inactive_for_seconds=orphaned_session_inactive_after_seconds,
                ),
                name=f"cayu-worker-{name}-orphaned-sessions",
            )

        def start_entrypoint() -> asyncio.Future[Any]:
            # The entrypoint's task copies this context when it is created.
            with (
                _worker_until_idle_requested() if until_idle else contextlib.nullcontext(),
                process_stop(signal_received),
            ):
                result = target(app, stop)
                if not inspect.isawaitable(result):
                    raise WorkerError(f"Worker {name!r} target must return an awaitable.")
                return asyncio.ensure_future(result)

        if evals is not None and until_idle:
            worker_task = asyncio.ensure_future(
                _until_idle_with_evals(start_entrypoint, evals, name=name)
            )
        else:
            if evals is not None:
                evals.start()
            worker_task = start_entrypoint()
        if isinstance(worker_task, asyncio.Task):
            worker_task.set_name(f"cayu-worker-{name}")
        signal_wait = asyncio.create_task(
            signal_received.wait(),
            name=f"cayu-worker-{name}-signal",
        )
        done, _pending = await asyncio.wait(
            {worker_task, signal_wait},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if worker_task in done and received_signal is None:
            outcome = await worker_task
            if until_idle:
                result = _idle_result(outcome, name)
                if reconciliation is not None:
                    # Its pass may be all this run does for a session a lost worker
                    # left running. A signal stops it, and the run, instead.
                    reconciliation_stop.set()
                    await asyncio.wait(
                        {reconciliation, signal_wait}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if received_signal is not None:
                        return 128 + received_signal
                idle_result = result
            if evals is None or until_idle:
                return 0
            # A drained worker finishes the eval run it holds; otherwise it releases it.
            finished = asyncio.ensure_future(evals.drain() if drain_requested else evals.stop())
            done, _pending = await asyncio.wait(
                {finished, signal_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if finished in done:
                await finished
                return 0
            # A signal came first: the eval runs are stopped below, within the grace.
            finished.cancel()
        if received_signal is None:
            raise AssertionError("The signal event was set without a process signal.")
        stopping = [asyncio.shield(worker_task)]
        if evals is not None:
            stopping.append(asyncio.ensure_future(evals.stop()))
        try:
            await asyncio.wait_for(
                asyncio.gather(*stopping, return_exceptions=True),
                timeout=shutdown_grace_seconds,
            )
        except TimeoutError:
            worker_task.cancel()
            _exit_after_shutdown_timeout(
                f"Worker {name!r} did not stop within "
                f"{shutdown_grace_seconds:g} seconds after "
                f"{signal.Signals(received_signal).name}."
            )
        return 128 + received_signal
    finally:

        def remaining_grace() -> float:
            # After a stop signal, what is left of its grace, so the whole shutdown
            # stays within the supervisor's bound.
            if stop_requested_at is None:
                return shutdown_grace_seconds
            return max(
                stop_requested_at + shutdown_grace_seconds - loop.time(),
                _MIN_APP_SHUTDOWN_SECONDS,
            )

        if reconciliation is not None and not await _cancelled_within(
            reconciliation, remaining_grace()
        ):
            _exit_after_shutdown_timeout(
                f"Worker {name!r} did not stop reconciling orphaned sessions within "
                f"{shutdown_grace_seconds:g} seconds."
            )
        supervisor_watch.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await supervisor_watch
        drain_watch.cancel()
        # Asking Cloud only ever informs the worker; a failure of it never fails the worker.
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await drain_watch
        if signal_wait is not None and not signal_wait.done():
            signal_wait.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await signal_wait
        if evals is not None:
            # Already stopped on every path but a failed worker target, which
            # releases the eval run it holds the same way.
            with contextlib.suppress(Exception):
                await evals.stop()
        for signum in loop_handlers:
            loop.remove_signal_handler(signum)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        for closing in (*eval_apps, app):
            await close_project_app(closing, timeout_s=remaining_grace())
        if eval_context is not None:
            await eval_context.close()
        # Last, so a host can read the final stdout line.
        if idle_result is not None:
            print(idle_result.model_dump_json(), flush=True)


def _idle_result(outcome: object, name: str) -> TaskWorkerIdleResult:
    from cayu.tasks.until_idle import TaskWorkerIdleResult

    if not isinstance(outcome, TaskWorkerIdleResult):
        raise WorkerError(
            f"Worker {name!r} doesn't support --until-idle: when "
            "worker_until_idle_requested() is true its entrypoint must return "
            "the result of run_task_worker_until_idle."
        )
    return outcome


async def _until_idle_with_evals(
    start_entrypoint: Callable[[], asyncio.Future[Any]],
    evals: EvalRunCoordinator,
    *,
    name: str,
) -> TaskWorkerIdleResult:
    """Run the entrypoint and the eval runs until neither has work left.

    An eval run's workflow may create tasks for this worker, so the entrypoint runs
    again while eval runs go on and once more after them. Eval runs admitted meanwhile,
    as by a task that pass handled, get another pass: the worker is idle once a round
    in which neither took any work. ``handled`` counts both.
    """

    outcome = _idle_result(await start_entrypoint(), name)
    handled = outcome.handled
    while True:
        running = asyncio.ensure_future(evals.run_until_idle())
        tasks_handled = 0
        try:
            while not running.done():
                await asyncio.wait({running}, timeout=_EVAL_TASK_SERVICE_SECONDS)
                outcome = _idle_result(await start_entrypoint(), name)
                tasks_handled += outcome.handled
            took, evals_idle = running.result()
        finally:
            if not running.done():
                running.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await running
        handled += took + tasks_handled
        if not evals_idle or not outcome.idle or (took == 0 and tasks_handled == 0):
            return outcome.model_copy(
                update={"handled": handled, "idle": outcome.idle and evals_idle}
            )


def _process_count(value: str) -> int | str:
    """``auto``, or a whole number of processes from 1 to 256."""

    from cayu.runtime._process_workers import positive_process_count

    if value.strip().lower() == _AUTO:
        return _AUTO
    try:
        return positive_process_count(value)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(
            "process count must be auto or a whole number from 1 to 256."
        ) from None


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("shutdown grace must be a number.") from None
    if not isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("shutdown grace must be finite and positive.")
    return seconds


def _non_negative_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number of seconds.") from None
    if not isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a finite, non-negative number of seconds.")
    return seconds


def _reconcile_interval(value: str) -> float | None:
    if value.strip().lower() == _OFF:
        return None
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number of seconds or off.") from None
    if not isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive, or off.")
    return seconds


def _inactive_seconds(value: str) -> int:
    try:
        seconds = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number of seconds.") from None
    if seconds < 0:
        raise argparse.ArgumentTypeError("must not be negative.")
    return seconds


def _restart_count(value: str) -> int:
    from cayu.tasks.records import TASK_MAX_RESTARTS_LIMIT

    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number.") from None
    if not 0 <= count <= TASK_MAX_RESTARTS_LIMIT:
        raise argparse.ArgumentTypeError(f"must be from 0 to {TASK_MAX_RESTARTS_LIMIT}.")
    return count


async def _cancelled_within(task: asyncio.Task[Any], timeout: float) -> bool:
    """Cancel ``task`` and wait up to ``timeout`` seconds for it; whether it ended."""

    task.cancel()
    await asyncio.wait({task}, timeout=timeout)
    if not task.done():
        return False
    if not task.cancelled():
        # Retrieved so it isn't reported unhandled; the loop logs its own failures.
        task.exception()
    return True


def _exit_after_shutdown_timeout(message: str) -> NoReturn:
    """Exit without waiting for a cancellation-resistant task during loop cleanup."""
    print(f"error: {message}", file=sys.stderr, flush=True)
    os._exit(124)
