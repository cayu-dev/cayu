from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, output_destination
from cayu.cli.project import ProjectError, build_project_app, project_context, resolve_project

if TYPE_CHECKING:
    from cayu.runtime.checks import ProjectDiagnostic
    from cayu.runtime.manifest import AppManifest

# The most fenced tasks `cayu inspect --fenced-tasks` lists.
_FENCED_TASK_LIMIT = 200


def add_inspect_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "inspect",
        help="Describe a booted Cayu project without running it.",
        description=(
            "Describe a booted Cayu project without running it. This proves the "
            "structural manifest only; use `cayu check` for diagnostics."
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Override project discovery with a module:factory target.",
    )
    add_output_options(parser)
    subjects = parser.add_mutually_exclusive_group()
    subjects.add_argument("--agent", help="Return one agent from the manifest.")
    subjects.add_argument("--tool", help="Return agents registering this tool.")
    subjects.add_argument("--environment", help="Return one environment from the manifest.")
    subjects.add_argument(
        "--retry-key",
        help=(
            "Read one task retry key's budget state from the project's task store: "
            "attempts, the budget, and whether it gave up."
        ),
    )
    subjects.add_argument(
        "--fenced-tasks",
        action="store_true",
        help=(
            "List tasks in the project's task store that are fenced after their worker "
            "stopped renewing its lease, and how to settle each."
        ),
    )
    subjects.add_argument(
        "--tool-routes",
        action="store_true",
        help=(
            "List, for each agent, which tools the model may call, which calls ask a person "
            "and at which approval gate, and the tools a turn must end with."
        ),
    )


def run_inspect(args: argparse.Namespace) -> int:
    try:
        with output_destination(args.output):
            return _run_inspect(args)
    except OSError as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 2


def _run_inspect(args: argparse.Namespace) -> int:
    from cayu.cli._check_keys import lent_memory_evidence_key
    from cayu.cli.scaffold_check import UNKNOWN_PRESET_CODE, check_scaffold_capabilities
    from cayu.runtime.manifest import APP_MANIFEST_SCHEMA_VERSION

    try:
        project = resolve_project(args.target, command="cayu inspect")
        # Describing the app and reading its task store derive no memory evidence,
        # so a fresh checkout without a memory evidence key gets a throwaway one.
        with (
            project_context(project.root),
            lent_memory_evidence_key(project.root) as lent_memory_key,
        ):
            app = build_project_app(project.target, command="Inspect")
            notices = _lent_key_notices(lent_memory_key, args.output_format)
            if args.retry_key is not None:
                return _inspect_retry_key(app, args.retry_key, args.output_format, notices)
            if args.fenced_tasks:
                return _inspect_fenced_tasks(app, args.output_format, notices)
            if args.tool_routes:
                return _inspect_tool_routes(app, args.output_format, notices)
            manifest = app.describe(project_root=project.root)
    except Exception as exc:
        if args.output_format == "json":
            print(
                json.dumps(
                    {
                        "schema_version": APP_MANIFEST_SCHEMA_VERSION,
                        "error": {
                            "code": "PROJECT_BOOT_FAILED",
                            "message": _project_error_message(exc),
                        },
                    },
                    sort_keys=True,
                )
            )
        else:
            print(f"error: {_project_error_message(exc)}", file=sys.stderr)
        return 2

    filtered, error = _filter_manifest(manifest, args)
    if error is not None:
        if args.output_format == "json":
            _print_json(
                {"schema_version": APP_MANIFEST_SCHEMA_VERSION, "error": error},
                notices,
                sort_keys=True,
            )
        else:
            print(f"error: {error['message']}", file=sys.stderr)
        return 1

    diagnostics = check_scaffold_capabilities(project.root, manifest)
    # A preset this Cayu doesn't have fails `cayu check`; the application is still
    # described, with the finding beside it.
    unknown_preset = tuple(item for item in diagnostics if item.code == UNKNOWN_PRESET_CODE)
    if diagnostics and not unknown_preset:
        if args.output_format == "json":
            _print_json(
                {
                    "schema_version": APP_MANIFEST_SCHEMA_VERSION,
                    "error": {
                        "code": diagnostics[0].code,
                        "message": "Declared capabilities disagree with the constructed application.",
                    },
                    "diagnostics": [item.model_dump(mode="json") for item in diagnostics],
                    "manifest": filtered.model_dump(mode="json"),
                },
                notices,
                sort_keys=True,
            )
        else:
            for item in diagnostics:
                print(f"{item.code}: {item.path}: {item.message}", file=sys.stderr)
        return 1

    if args.output_format != "json":
        for item in unknown_preset:
            print(f"{item.code}: {item.path}: {item.message} {item.hint}", file=sys.stderr)
    notices = (*unknown_preset, *notices)
    if args.output_format == "json" and notices:
        _print_json(filtered.model_dump(mode="json"), notices, indent=2)
    elif args.output_format == "json":
        print(filtered.model_dump_json(indent=2))
    else:
        print(_render_human(filtered))
    return 0


def _lent_key_notices(lent: bool, output_format: str) -> tuple[ProjectDiagnostic, ...]:
    """Say when the app was built with a lent memory evidence key, so nobody takes it
    for a configured one: on stderr for a person, as a diagnostic in JSON."""

    from cayu.cli._check_keys import lent_memory_key_diagnostic

    if not lent:
        return ()
    notice = lent_memory_key_diagnostic(deploy=False, command="cayu inspect")
    if output_format != "json":
        print(
            f"note: {notice.message} See `{notice.documentation_anchor}`.",
            file=sys.stderr,
        )
    return (notice,)


def _print_json(
    document: dict[str, Any], notices: tuple[ProjectDiagnostic, ...], **options: Any
) -> None:
    if notices:
        document = {
            **document,
            "diagnostics": [
                *document.get("diagnostics", ()),
                *(item.model_dump(mode="json") for item in notices),
            ],
        }
    print(json.dumps(document, **options))


def _inspect_tool_routes(
    app: Any, output_format: str, notices: tuple[ProjectDiagnostic, ...]
) -> int:
    from dataclasses import asdict

    from cayu.runtime.manifest import APP_MANIFEST_SCHEMA_VERSION
    from cayu.runtime.tool_routes import describe_tool_routes

    routes = app.redact_json(json.loads(json.dumps([asdict(a) for a in describe_tool_routes(app)])))
    if output_format == "json":
        _print_json(
            {"schema_version": APP_MANIFEST_SCHEMA_VERSION, "tool_routes": routes},
            notices,
            indent=2,
        )
        return 0

    def gates(route: dict[str, Any], field: str = "approval_gates") -> str:
        if route[field] is None:
            return "can't be read"
        return ", ".join(gate or "(no gate)" for gate in route[field]) or "never"

    def holds(route: dict[str, Any]) -> str:
        # Said only where the policy holds. When neither can be read, that is said once.
        held = route["held_approval_gates"]
        if held == [] or (held is None and route["approval_gates"] is None):
            return ""
        return f", holds beside the conversation at: {gates(route, 'held_approval_gates')}"

    lines: list[str] = []
    for agent in routes:
        lines.append(f"Agent {agent['agent']}")
        lines += [
            f"  {route['tool_name']}: {route['exposure'].replace('_', ' ')}, "
            f"{route['policy_coverage'].replace('_', ' ')}, asks at: {gates(route)}{holds(route)}"
            for route in agent["tools"]
        ]
        lines += [f"  must end with: {' or '.join(group)}" for group in agent["final_tool_groups"]]
        if agent["other_loop_policies"]:
            lines.append(f"  other loop policies: {', '.join(agent['other_loop_policies'])}")
    print("\n".join(lines) or "No agents.")
    return 0


def _inspect_retry_key(
    app: Any, retry_key: str, output_format: str, notices: tuple[ProjectDiagnostic, ...]
) -> int:
    from cayu.runtime.manifest import APP_MANIFEST_SCHEMA_VERSION

    async def load() -> Any:
        try:
            if app.task_store is None or not app.task_store.supports_task_retry_keys:
                raise ProjectError("The project's task store does not support task retry keys.")
            return await app.task_store.load_task_retry_key(retry_key)
        finally:
            await app.aclose()
            # The CLI process owns the stores its project factory opened.
            close = getattr(app.task_store, "close", None)
            if close is not None:
                await close()

    state = asyncio.run(load())
    if state is None:
        error = {
            "code": "SUBJECT_NOT_FOUND",
            "message": f"Retry key not found: {retry_key}.",
            "path": f"retry_keys.{retry_key}",
        }
        if output_format == "json":
            _print_json({"schema_version": APP_MANIFEST_SCHEMA_VERSION, "error": error}, notices)
        else:
            print(f"error: {error['message']}", file=sys.stderr)
        return 1
    if output_format == "json":
        _print_json(
            {"schema_version": APP_MANIFEST_SCHEMA_VERSION, "retry_key": state.inspection()},
            notices,
            indent=2,
            sort_keys=True,
        )
        return 0
    budget = state.budget
    cap = "no attempt cap" if budget.max_attempts is None else f"of {budget.max_attempts}"
    window = (
        "no time cap"
        if budget.max_elapsed_seconds is None
        else f"within {budget.max_elapsed_seconds:g}s of the first"
    )
    lines = [
        f"Retry key {state.retry_key}: {state.status.value}",
        f"Attempts: {state.attempts} {cap}, {window}",
        f"First attempt: {state.first_attempt_at.isoformat()}",
        f"Latest task: {state.latest_task_id} at {state.latest_attempt_at.isoformat()}",
    ]
    if state.given_up_at is not None and state.given_up_reason is not None:
        lines.append(
            f"Gave up: {state.given_up_at.isoformat()} ({state.given_up_reason.value}); "
            f"refused task {state.refused_task_id}"
        )
    print("\n".join(lines))
    return 0


def _inspect_fenced_tasks(
    app: Any, output_format: str, notices: tuple[ProjectDiagnostic, ...]
) -> int:
    from cayu.runtime.manifest import APP_MANIFEST_SCHEMA_VERSION
    from cayu.tasks.abandoned import (
        _execution_checks_for_fenced_tasks,
        abandoned_task_settlement,
        has_cancellation_fence,
        held_after_worker_loss,
    )
    from cayu.tasks.queries import TaskOrder, TaskQuery

    async def load() -> tuple[list[Any], dict[str, str]]:
        try:
            if app.task_store is None:
                raise ProjectError("The project has no task store.")
            listed = await app.task_store.list_tasks(
                TaskQuery(
                    fenced_after_worker_loss=True,
                    limit=_FENCED_TASK_LIMIT,
                    order_by=TaskOrder.UPDATED_AT_ASC,
                )
            )
            # Keep the store's lease clock, but guard against stores ignoring the filter.
            tasks = [task for task in listed if held_after_worker_loss(task)]
            return tasks, await _execution_checks_for_fenced_tasks(app.task_store, tasks)
        finally:
            await app.aclose()
            close = getattr(app.task_store, "close", None)
            if close is not None:
                await close()

    tasks, checks = asyncio.run(load())

    def advice(task: Any) -> str:
        return checks.get(task.id) or abandoned_task_settlement(task)

    complete = len(tasks) < _FENCED_TASK_LIMIT
    if output_format == "json":
        _print_json(
            {
                "schema_version": APP_MANIFEST_SCHEMA_VERSION,
                "fenced_tasks": [
                    {
                        "task_id": task.id,
                        "type": task.type,
                        "status": task.status.value,
                        "status_reason": task.status_reason,
                        "worker_id": task.worker_id,
                        "lease_expires_at": task.lease_expires_at.isoformat(),
                        "error_code": _fence_error_code(task),
                        "session_id": task.session_id,
                        "retry_series": task.retry_series is not None,
                        "settle": advice(task),
                    }
                    for task in tasks
                ],
                "complete": complete,
            },
            notices,
            indent=2,
            sort_keys=True,
        )
        return 0
    if not tasks:
        print("No fenced tasks.")
        return 0
    lines = [
        f"{len(tasks)}{'' if complete else '+'} fenced task(s): each stays "
        "claimed, and no worker runs it again, until it is reconciled."
    ]
    for task in tasks:
        code = _fence_error_code(task) if has_cancellation_fence(task) else "fence not recorded yet"
        lines.append(
            f"- {task.id} ({task.type}): worker {task.worker_id} lease expired "
            f"{task.lease_expires_at.isoformat()}" + (f" [{code}]" if code else "")
        )
        lines.append(f"  To settle: {advice(task)}.")
    print("\n".join(lines))
    return 0


def _fence_error_code(task: Any) -> str | None:
    payload = task.status_payload
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) else None


def _render_human(manifest: AppManifest) -> str:
    agents = ", ".join(item.name for item in manifest.agents) or "none"
    providers = ", ".join(item.name for item in manifest.providers) or "none"
    environments = (
        ", ".join(
            f"{item.name} (deferred)" if item.deferred else item.name
            for item in manifest.environments
        )
        or "none"
    )
    return "\n".join(
        (
            f"Cayu application {manifest.fingerprint[:12]}",
            f"Agents: {agents}",
            f"Providers: {providers}",
            f"Environments: {environments}",
            "Verification: structural inspection only; no live capability was verified.",
        )
    )


def _filter_manifest(
    manifest: AppManifest,
    args: argparse.Namespace,
) -> tuple[AppManifest, dict[str, str] | None]:
    if args.agent is not None:
        agents = tuple(item for item in manifest.agents if item.name == args.agent)
        if not agents:
            return manifest, {
                "code": "SUBJECT_NOT_FOUND",
                "message": f"Agent not found: {args.agent}.",
                "path": f"agents.{args.agent}",
            }
        return manifest.model_copy(
            update={"agents": agents, "providers": (), "environments": ()}
        ), None
    if args.tool is not None:
        agents = tuple(
            agent.model_copy(
                update={"tools": tuple(tool for tool in agent.tools if tool.name == args.tool)}
            )
            for agent in manifest.agents
            if any(tool.name == args.tool for tool in agent.tools)
        )
        if not agents:
            return manifest, {
                "code": "SUBJECT_NOT_FOUND",
                "message": f"Tool not found: {args.tool}.",
                "path": f"tools.{args.tool}",
            }
        return manifest.model_copy(
            update={"agents": agents, "providers": (), "environments": ()}
        ), None
    if args.environment is not None:
        environments = tuple(
            item for item in manifest.environments if item.name == args.environment
        )
        if not environments:
            return manifest, {
                "code": "SUBJECT_NOT_FOUND",
                "message": f"Environment not found: {args.environment}.",
                "path": f"environments.{args.environment}",
            }
        return manifest.model_copy(
            update={"agents": (), "providers": (), "environments": environments}
        ), None
    return manifest, None


def _project_error_message(exc: Exception) -> str:
    if isinstance(exc, ProjectError):
        return str(exc)
    return f"Application factory failed ({type(exc).__name__}): {exc}"
