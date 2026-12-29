"""List and drop kept coding CLI run directories."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, output_destination, print_table, terminal_safe
from cayu.cli.store_targets import (
    SessionStoreBackend,
    SessionStoreTarget,
    SessionStoreTargetError,
    resolve_session_store_target,
)

if TYPE_CHECKING:
    from cayu.external_agents.kept_runs import KeptRunInfo
    from cayu.tasks.store import TaskStore

CLI_SCHEMA_VERSION = "1"
_COMMAND_HELP = "List and drop kept coding CLI run directories."
_LIST_HEADERS = (
    "session_id",
    "age",
    "expires_at",
    "cli_running",
    "controller",
    "session",
    "can_drop",
)


def _add_store_options(parser: argparse.ArgumentParser, *, action: str) -> None:
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--sqlite",
        metavar="PATH",
        help="Path to a SQLite session store database (overrides project/env target).",
    )
    target.add_argument(
        "--postgres",
        metavar="DSN",
        help=(
            "Postgres session store connection string (overrides project/env target). "
            "Prefer CAYU_DATABASE_URL to keep credentials off the command line."
        ),
    )
    target.add_argument(
        "--no-store",
        action="store_true",
        help=f"{action} without checking a session store (for orphaned volumes whose store is gone).",
    )


def add_kept_runs_parser(subparsers: Any) -> None:
    """Register the ``cayu kept-runs`` command group."""

    group = subparsers.add_parser(
        "kept-runs",
        help=_COMMAND_HELP,
        description=(
            "Inspect and drop kept coding CLI run directories on disk (`keep_in`). "
            "Checks the session store by default so open sessions are never dropped by "
            "mistake; pass --no-store only when the session store is gone."
        ),
    )
    commands = group.add_subparsers(dest="kept_runs_command", required=True)

    list_parser = commands.add_parser(
        "list",
        help="List the kept run directories in a keep_in directory.",
        description=(
            "Scan DIR once and report each kept run's session ID, age, deadline, CLI "
            "liveness, controller state, session status, and whether it can be dropped. "
            "Never prints prompts, tool output, log contents, or control nonces."
        ),
    )
    list_parser.add_argument("directory", metavar="DIR", help="Path to the keep_in directory.")
    _add_store_options(list_parser, action="Inspect")
    add_output_options(list_parser, formats=("table", "json"), default="table")

    drop_parser = commands.add_parser(
        "drop",
        help="Remove one kept run directory and its companion state directory.",
        description=(
            "Remove the kept run directory for SESSION_ID in DIR. Refuses while a "
            "controller or CLI keeper/guard holds it, or while the matching session is "
            "still open (use rejoin_external_agent_run or recover_external_agent_run "
            "instead). Pass --no-store only when the session store is gone."
        ),
    )
    drop_parser.add_argument("directory", metavar="DIR", help="Path to the keep_in directory.")
    drop_parser.add_argument("session_id", metavar="SESSION_ID", help="Session ID to drop.")
    _add_store_options(drop_parser, action="Drop")
    add_output_options(drop_parser, formats=("table", "json"), default="table")


def run_kept_runs(args: argparse.Namespace) -> int:
    """Execute ``cayu kept-runs list`` or ``cayu kept-runs drop``."""

    dsn: str | None = getattr(args, "postgres", None)
    try:
        target: SessionStoreTarget | None = None
        if not args.no_store:
            try:
                target = resolve_session_store_target(sqlite=args.sqlite, postgres=args.postgres)
            except SessionStoreTargetError as exc:
                if args.sqlite is None and args.postgres is None:
                    raise SessionStoreTargetError(
                        f"{exc} Or pass --no-store to run without a session store."
                    ) from None
                raise
            dsn = target.postgres_dsn or dsn
        if args.kept_runs_command == "list":
            return asyncio.run(_run_list(args, target))
        if args.kept_runs_command == "drop":
            return asyncio.run(_run_drop(args, target))
        raise ValueError(f"Unknown kept-runs command: {args.kept_runs_command!r}.")
    except Exception as exc:
        code = (
            "KEPT_RUNS_DROP_FAILED"
            if getattr(args, "kept_runs_command", None) == "drop"
            else "KEPT_RUNS_LIST_FAILED"
        )
        _render_error(str(exc), args.output_format, dsn=dsn, code=code)
        return 1


async def _close_store(store: object | None) -> None:
    if store is None:
        return
    closer = getattr(store, "close", None)
    if callable(closer):
        result = closer()
        if asyncio.iscoroutine(result):
            await result


def _open_read_only_task_store(target: SessionStoreTarget) -> TaskStore:
    from cayu.storage import migrations as schema

    if target.backend is SessionStoreBackend.SQLITE:
        if target.sqlite_path is None:
            raise AssertionError("Resolved SQLite target has no path.")
        from cayu.storage import SQLiteTaskStore

        return SQLiteTaskStore(
            target.sqlite_path,
            schema_mode=schema.SchemaMode.VALIDATE,
            read_only=True,
        )
    if target.postgres_dsn is None:
        raise AssertionError("Resolved Postgres target has no DSN.")
    from cayu.storage import PostgresTaskStore

    return PostgresTaskStore(
        target.postgres_dsn,
        schema_mode=schema.SchemaMode.VALIDATE,
        read_only=True,
    )


async def _run_list(args: argparse.Namespace, target: SessionStoreTarget | None) -> int:
    from cayu.cli.session import _open_read_only_store, _redact_sensitive
    from cayu.external_agents.kept_runs import list_kept_runs

    store = None if target is None else _open_read_only_store(target)
    task_store = None if target is None else _open_read_only_task_store(target)
    try:
        runs = await list_kept_runs(args.directory, session_store=store, task_store=task_store)
    finally:
        await _close_store(task_store)
        await _close_store(store)

    sqlite_path = None if target is None else target.sqlite_path
    with output_destination(args.output, database=sqlite_path):
        if args.output_format == "json":
            payload = _redact_sensitive(
                {
                    "schema_version": CLI_SCHEMA_VERSION,
                    "directory": str(Path(args.directory)),
                    "checked_session_store": store is not None,
                    "runs": [_serialize_run(item) for item in runs],
                }
            )
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        elif not runs:
            print("No kept runs found.")
        else:
            rows = _redact_sensitive([_table_row(item) for item in runs])
            print_table(_LIST_HEADERS, rows)
    return 0


async def _run_drop(args: argparse.Namespace, target: SessionStoreTarget | None) -> int:
    from cayu.cli.session import _open_read_only_store, _redact_sensitive
    from cayu.external_agents.kept_runs import drop_kept_run

    store = None if target is None else _open_read_only_store(target)
    task_store = None if target is None else _open_read_only_task_store(target)
    try:
        dropped = await drop_kept_run(
            args.directory,
            args.session_id,
            session_store=store,
            task_store=task_store,
            allow_without_session_store=args.no_store,
        )
    finally:
        await _close_store(task_store)
        await _close_store(store)

    sqlite_path = None if target is None else target.sqlite_path
    with output_destination(args.output, database=sqlite_path):
        if args.output_format == "json":
            payload = _redact_sensitive(
                {
                    "schema_version": CLI_SCHEMA_VERSION,
                    "directory": str(Path(args.directory)),
                    "session_id": args.session_id,
                    "dropped": dropped,
                    "checked_session_store": store is not None,
                }
            )
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        else:
            safe_id = terminal_safe(str(_redact_sensitive(args.session_id)))
            if dropped:
                print(f"Dropped kept run {safe_id}.")
            else:
                print(f"No kept run found for {safe_id}.")
    return 0


def _serialize_run(info: KeptRunInfo) -> dict[str, Any]:
    return {
        "session_id": info.session_id,
        "instance_id": info.instance_id,
        "directory": None if info.directory is None else str(info.directory),
        "state_directory": None if info.state_directory is None else str(info.state_directory),
        "age_seconds": round(info.age_seconds, 3),
        "created_at": info.created_at.isoformat(),
        "expires_at": None if info.expires_at is None else info.expires_at.isoformat(),
        "deadline_passed": info.deadline_passed,
        "same_host": info.same_host,
        "cli_running": info.cli_running,
        "controller_pid": info.controller_pid,
        "controller_alive": info.controller_alive,
        "session_exists": info.session_exists,
        "session_status": None if info.session_status is None else info.session_status.value,
        "session_matches_instance": info.session_matches_instance,
        "corrupt": info.corrupt,
        "can_drop": info.can_drop,
        "drop_refusal": info.drop_refusal,
    }


def _table_row(info: KeptRunInfo) -> dict[str, object]:
    return {
        "session_id": info.session_id,
        "age": _format_age(info.age_seconds),
        "expires_at": None if info.expires_at is None else info.expires_at.isoformat(),
        "cli_running": _format_bool(info.cli_running),
        "controller": _format_controller(info),
        "session": _format_session(info),
        "can_drop": "yes" if info.can_drop else "no",
    }


def _format_age(age_seconds: float) -> str:
    whole = max(0, int(age_seconds))
    if whole < 60:
        return f"{whole}s"
    if whole < 3600:
        return f"{whole // 60}m"
    if whole < 86400:
        return f"{whole // 3600}h"
    return f"{whole // 86400}d"


def _format_bool(value: bool | None) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _format_controller(info: KeptRunInfo) -> str:
    if info.controller_alive is True:
        return "alive" if info.controller_pid is None else f"alive (pid {info.controller_pid})"
    if info.controller_alive is False:
        return "none" if info.controller_pid is None else f"dead (pid {info.controller_pid})"
    return "unknown" if info.controller_pid is None else f"unknown (pid {info.controller_pid})"


def _format_session(info: KeptRunInfo) -> str:
    if info.session_exists is None:
        return "unchecked"
    if info.session_exists is False:
        return "missing"
    status = "unknown" if info.session_status is None else info.session_status.value
    if info.session_matches_instance is False:
        return f"reused ({status})"
    return status


def _render_error(message: str, output_format: str, *, dsn: str | None, code: str) -> None:
    from cayu.cli.session import _redact_sensitive, _safe_error

    if dsn is not None:
        try:
            scrubbed = _safe_error(message, dsn)
        except ValueError:
            scrubbed = message.replace(dsn, "<redacted-dsn>")
    else:
        scrubbed = message
    safe_message = str(_redact_sensitive(scrubbed))
    if output_format == "json":
        print(
            json.dumps(
                {"error": {"code": code, "message": safe_message}},
                ensure_ascii=False,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return
    print(terminal_safe(safe_message, keep_lines=True), file=sys.stderr)
