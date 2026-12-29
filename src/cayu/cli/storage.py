"""`cayu storage` subcommands: schema status / migrate, JSON/JSONL export, and prune.

Migrations are an explicit, operator-run step, never silent on import, so this
CLI is the supported way to migrate a production database; JSONL is the portable
export format.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from glob import escape as glob_escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast
from urllib.parse import unquote, urlsplit, urlunsplit

from cayu._filesystem_lock import cooperative_path_lock
from cayu._version import package_version
from cayu.cli._output import add_output_options, refuse_database_output, terminal_safe
from cayu.cli.store_targets import (
    SessionStoreBackend,
    SessionStoreTargetError,
    resolve_session_store_target,
)
from cayu.storage.targets import prefer_direct_server

if TYPE_CHECKING:
    from cayu.sessions.exports import SessionExportLimits
    from cayu.storage import migrations as schema

_SUBCOMMANDS = (
    ("status", "Show the database schema revision and any pending migrations."),
    ("migrate", "Apply pending forward migrations under the backend lock."),
    ("export", "Export sessions (or tasks) as JSON or JSONL for backup/replay."),
    ("prune", "Dry-run or apply storage retention to sessions, evals, artifacts, workspaces."),
    (
        "verify-events",
        "Rerun full validation over stored events and report rows edited outside Cayu.",
    ),
)
# `reset-aliases` and `check-trace` take their own options; see their parsers.

#: ``cayu storage status`` exit codes. 1 remains a general error and 2 an
#: argparse usage error, so deploy steps can branch on the migration need.
STATUS_EXIT_UP_TO_DATE = 0
STATUS_EXIT_MIGRATION_AVAILABLE = 3
STATUS_EXIT_INCOMPATIBLE = 4

#: Optional direct (unpooled) Postgres URL used by ``migrate`` and ``status``
#: when the target is resolved rather than passed explicitly. Migrations take
#: session-level advisory locks, which a transaction-pooling proxy such as
#: PgBouncer cannot preserve.
DIRECT_DATABASE_URL_ENV = "CAYU_DATABASE_DIRECT_URL"

_RDS_SNAPSHOT_IDENTIFIER = re.compile(r"(?:rds:)?[A-Za-z](?:-?[A-Za-z0-9])*")
_PITR_PROVIDER = re.compile(r"[a-z][a-z0-9-]{0,31}")
_RFC3339_UTC_TIMESTAMP = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?(?:[Zz]|\+00:00)"
)


def add_storage_parser(subparsers: Any) -> None:
    """Register the ``storage`` command group on an argparse subparsers object."""

    from cayu.cli._storage_projection_checks import add_check_trace_parser
    from cayu.cli._storage_watchers import add_watchers_parser

    storage = subparsers.add_parser(
        "storage",
        help="Inspect, migrate, and export Cayu storage.",
        description=(
            "Inspect, migrate, and export Cayu storage. Schema changes are explicit; "
            "start with `cayu storage status`."
        ),
    )
    inner = storage.add_subparsers(dest="storage_command", required=True)
    for name, help_text in _SUBCOMMANDS:
        sub = inner.add_parser(
            name,
            help=help_text,
            description=(
                f"{help_text} Without --sqlite or --postgres, the target resolves from "
                "CAYU_DATABASE_URL, then [tool.cayu.session_store]. "
                "Use `--output FILE` to write data to a destination."
                + (
                    " Exits 0 when up to date, 3 when a forward migration is available, "
                    "and 4 when this build cannot migrate the database with the given inputs."
                    if name == "status"
                    else ""
                )
            ),
        )
        target = sub.add_mutually_exclusive_group()
        target.add_argument(
            "--sqlite",
            metavar="PATH",
            help="Path to a SQLite database file (overrides the resolved target).",
        )
        target.add_argument(
            "--postgres",
            metavar="DSN",
            help=(
                "Postgres connection string (overrides the resolved target). Prefer "
                "CAYU_DATABASE_URL to keep credentials off the command line."
            ),
        )
        if name == "export":
            sub.add_argument(
                "--tasks", action="store_true", help="Export tasks instead of sessions."
            )
            sub.add_argument(
                "--max-session-bytes",
                type=int,
                help="Session export byte ceiling (default: 67108864); raise for large histories.",
            )
            sub.add_argument(
                "--max-record-bytes",
                type=int,
                help="Session component byte ceiling (default: 8388608); does not change stored-value validation.",
            )
            add_output_options(sub, formats=("json", "jsonl"))
        elif name == "prune":
            _add_prune_arguments(sub)
            add_output_options(sub)
        elif name == "verify-events":
            sub.add_argument(
                "--after-sequence",
                type=int,
                default=0,
                metavar="N",
                help="Start after this event sequence (default: 0, the first event).",
            )
            sub.add_argument(
                "--max-events",
                type=_positive_int,
                metavar="N",
                help="Check at most N events, then report where to continue (default: all).",
            )
            add_output_options(sub)
        else:
            if name == "migrate":
                backup = sub.add_mutually_exclusive_group()
                backup.add_argument(
                    "--backup",
                    metavar="PATH",
                    help=(
                        "SQLite backup destination (default: a unique sibling file). "
                        "Not valid for Postgres."
                    ),
                )
                backup.add_argument(
                    "--backup-sha256",
                    metavar="SHA256",
                    help=(
                        "Attest an application-consistent Postgres backup by its "
                        "lowercase SHA-256 digest."
                    ),
                )
                backup.add_argument(
                    "--backup-managed",
                    metavar="REF",
                    help=(
                        "Record a provider-managed Postgres backup: "
                        "rds-snapshot:<snapshot identifier>, "
                        "rds-pitr:<RFC 3339 UTC timestamp>, or "
                        "pitr:<provider>:<RFC 3339 UTC timestamp>, where provider is "
                        "the platform's own name for its point-in-time recovery."
                    ),
                )
                backup.add_argument(
                    "--backup-dir",
                    metavar="DIR",
                    help=(
                        "SQLite: write the uniquely named backup into this directory "
                        "instead of next to the database. Not valid for Postgres."
                    ),
                )
                backup.add_argument(
                    "--waive-backup",
                    action="store_true",
                    help="Explicitly waive retained backup/restore authority.",
                )
                sub.add_argument(
                    "--keep-backups",
                    metavar="N",
                    type=_positive_int,
                    help=(
                        "SQLite: after a successful migration, keep only the newest N "
                        "automatically named backups of this database in the backup "
                        "directory and delete older ones. Not valid for Postgres."
                    ),
                )
                sub.add_argument(
                    "--skip-disk-space-check",
                    action="store_true",
                    help=(
                        "SQLite: start even when the backup and migrated copy may not fit "
                        "in the free disk space. Not valid for Postgres."
                    ),
                )
            if name in {"migrate", "status"}:
                sub.add_argument(
                    "--acknowledge-breaking",
                    metavar="REVISION",
                    action="append",
                    type=int,
                    default=[],
                    help=(
                        "Acknowledge one exact pending breaking revision; repeat for every "
                        "breaking boundary in the planned path."
                    ),
                )
                sub.add_argument(
                    "--reset-empty-recall-state",
                    action="store_true",
                    help=(
                        "Authorize rebuilding the empty prerelease recall checkpoint/delivery "
                        "tables when crossing revision 73."
                    ),
                )
            if name == "migrate":
                sub.add_argument(
                    "--progress",
                    action="store_true",
                    help=(
                        "Write one line to stdout as each revision commits, before the final "
                        "result. With JSON output each line is a revision_committed JSON object."
                    ),
                )
            add_output_options(sub)
    _add_reset_aliases_parser(inner)
    add_check_trace_parser(inner)
    add_watchers_parser(inner)


def _add_reset_aliases_parser(inner: Any) -> None:
    reset = inner.add_parser(
        "reset-aliases",
        help="Drop a local development database's public authority alias data.",
        description=(
            "Drop the public authority alias data (aliases, recorded keys and the active "
            "key) from a local SQLite development database, so it opens without a keyring "
            "again. Sessions, events and tasks stay. Public aliases issued before stop "
            "resolving, and protected reviews bound to the old keys can't be settled. Only "
            "for a SQLite file inside the project's data/ directory; PostgreSQL is refused. "
            "Asks for confirmation unless --yes is given. Stop servers and workers using "
            "the database first."
        ),
    )
    reset.add_argument(
        "--sqlite",
        metavar="PATH",
        help="SQLite database to reset (default: the project's session store).",
    )
    reset.add_argument("--yes", action="store_true", help="Reset without asking for confirmation.")


def run_storage(args: argparse.Namespace) -> int:
    """Dispatch a parsed ``storage`` invocation; return a process exit code."""

    from cayu.cli._storage_projection_checks import run_check_trace
    from cayu.cli._storage_watchers import run_watchers
    from cayu.storage import migrations as schema

    if args.storage_command == "reset-aliases":
        return _reset_aliases(args)
    try:
        if args.storage_command == "check-trace":
            _resolve_storage_target(args)
            return run_check_trace(args, _session_store)
        if args.storage_command == "watchers":
            _resolve_storage_target(args)
            return run_watchers(args)
        if args.storage_command == "prune" and _prune_needs_app(args):
            if args.sqlite is not None or args.postgres is not None:
                raise ValueError(
                    "--target artifacts, workspaces and all use the project's application "
                    "stores; --sqlite and --postgres apply only to sessions and evals."
                )
            args.target_source = "project-application"
        else:
            _resolve_storage_target(args)
        if args.output is not None:
            # Now, since a migration writes its report only after it changed the database.
            refuse_database_output(args.output, args.sqlite)
        if args.storage_command == "status":
            return _status(args)
        if args.storage_command == "migrate":
            return _migrate(args)
        if args.storage_command == "export":
            return _export(args)
        if args.storage_command == "prune":
            return _prune(args)
        if args.storage_command == "verify-events":
            return _verify_events(args)
    except (schema.SchemaError, OSError, RuntimeError, ValueError) as exc:
        message = str(exc)
        if args.postgres is not None:
            message = _sanitize(message, args.postgres)
        _render_error(args, message)
        return 1
    return 1


def _reset_aliases(args: argparse.Namespace) -> int:
    from cayu.cli._local_alias_keys import (
        read_store_keyring,
        require_development_database,
        reset_aliases,
    )
    from cayu.cli.project import ProjectError, discover_cayu_project_configuration

    try:
        target = resolve_session_store_target(sqlite=args.sqlite)
        if target.backend is not SessionStoreBackend.SQLITE or target.sqlite_path is None:
            raise ValueError(
                "reset-aliases only resets a local SQLite development database; the "
                "resolved store is PostgreSQL."
            )
        project = discover_cayu_project_configuration(discovery_keys=("session_store", "factory"))
        path = target.sqlite_path
        checked = require_development_database(
            path, project_root=None if project is None else project.root
        )
        store = read_store_keyring(path)
    except (ProjectError, SessionStoreTargetError, ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if store is None or store.recorded is None:
        print(f"{path} has no public authority alias data; nothing to reset.")
        return 0
    keys = ", ".join(
        f"{key_id!r} (first used at {used or 'an unrecorded time'})"
        for key_id, used in store.recorded.keys
    )
    print(
        f"{path} records alias keys {keys} and {store.alias_count} aliases. Resetting drops "
        "them; sessions and tasks stay, but aliases issued before stop resolving."
    )
    if not args.yes:
        if not sys.stdin.isatty():
            print("error: pass --yes to reset without a terminal to confirm.", file=sys.stderr)
            return 1
        answer = input(f"Type {path.name} to reset it: ").strip()
        if answer != path.name:
            print("Not reset.")
            return 1
    try:
        removed = reset_aliases(checked)
    except (sqlite3.Error, ValueError) as exc:
        print(f"error: could not reset {path}: {exc}", file=sys.stderr)
        return 1
    print(f"Reset {path}: dropped {removed} aliases and the recorded keyring.")
    return 0


def _resolve_storage_target(args: argparse.Namespace) -> None:
    """Fill ``args.sqlite``/``args.postgres`` from the shared session-store resolver.

    Explicit flags win and keep their historical meaning. Otherwise the target
    comes from ``CAYU_DATABASE_URL``, then ``[tool.cayu.session_store]``, so a
    deploy step can keep the credential-bearing DSN in the environment.
    ``migrate`` and ``status`` prefer ``CAYU_DATABASE_DIRECT_URL`` for a resolved
    Postgres target because migration holds session-level advisory locks.
    """

    if args.sqlite is not None or args.postgres is not None:
        args.target_source = "explicit"
        return
    target = resolve_session_store_target()
    if args.storage_command in {"migrate", "status"}:
        target = prefer_direct_server(target, os.environ.get(DIRECT_DATABASE_URL_ENV))
    if target.backend is SessionStoreBackend.SQLITE:
        args.sqlite = str(target.sqlite_path)
    else:
        args.postgres = target.postgres_dsn
    args.target_source = target.source


_RETENTION_DURATION = re.compile(r"([1-9][0-9]{0,8})([smhdw])")
_RETENTION_DURATION_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86_400, "w": 604_800}


def _retention_duration(value: str) -> timedelta:
    match = _RETENTION_DURATION.fullmatch(value.strip())
    if match is None:
        raise argparse.ArgumentTypeError("duration must look like 90s, 30m, 12h, 30d, or 2w.")
    return timedelta(seconds=int(match.group(1)) * _RETENTION_DURATION_SECONDS[match.group(2)])


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("value must be a positive integer.") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer.")
    return parsed


_PRUNE_TARGETS = ("sessions", "evals", "artifacts", "workspaces", "all")
#: Targets that need the project's application factory rather than one store.
_APP_PRUNE_TARGETS = frozenset({"artifacts", "workspaces"})


def _add_prune_arguments(sub: argparse.ArgumentParser) -> None:
    action = sub.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be removed; change nothing.",
    )
    action.add_argument(
        "--apply",
        action="store_true",
        help="Remove the selected data and write a durable audit record.",
    )
    sub.add_argument(
        "--target",
        dest="targets",
        action="append",
        choices=_PRUNE_TARGETS,
        help=(
            "What to prune; repeat or use all (default: sessions). sessions and evals "
            "use the resolved store; artifacts, workspaces and all build the project's "
            "application to use its configured stores."
        ),
    )
    sub.add_argument(
        "--older-than",
        required=True,
        type=_retention_duration,
        metavar="DURATION",
        help="Select items last updated or finished longer ago than this (for example 30d).",
    )
    sub.add_argument(
        "--mode",
        choices=("compact", "delete"),
        default="compact",
        help=(
            "Sessions only: compact removes delta events and large stored tool outputs "
            "and keeps the session; delete removes whole sessions (default: compact). "
            "Other targets always delete."
        ),
    )
    sub.add_argument(
        "--status",
        dest="statuses",
        action="append",
        choices=("completed", "failed"),
        help="Sessions and workspaces: terminal session status to select (default: both).",
    )
    sub.add_argument(
        "--max-items",
        "--max-sessions",
        dest="max_items",
        type=_positive_int,
        help="Act on at most this many items per target in one run (default: 1000).",
    )
    sub.add_argument(
        "--max-bytes",
        type=_positive_int,
        help="Stop a target after its selected items reach this many stored bytes.",
    )
    sub.add_argument(
        "--compact-tool-output-min-bytes",
        type=_positive_int,
        help="Sessions: compact stored tool outputs at least this large (default: 16384).",
    )
    sub.add_argument(
        "--compaction-level",
        choices=("events", "transcript"),
        help=(
            "Sessions with --mode compact: events rewrites stored tool events only; "
            "transcript also replaces large tool results in the transcript with a "
            "marker naming their size and SHA-256 (default: events)."
        ),
    )
    sub.add_argument(
        "--vacuum",
        action="store_true",
        help=(
            "SQLite with --apply: run VACUUM afterwards so the file shrinks. It needs "
            "free disk space about the size of the database and blocks writers while "
            "it runs. PostgreSQL reuses freed space itself; see docs/storage-retention.md "
            "(`cayu guide docs/storage-retention`)."
        ),
    )
    sub.add_argument(
        "--artifact-min-bytes",
        type=_positive_int,
        help="Artifacts: select only artifacts at least this large.",
    )
    sub.add_argument(
        "--artifact-target-total-bytes",
        type=_positive_int,
        help="Artifacts: stop once a store's total size is at or below this.",
    )
    for flag, dest, metavar, help_text in (
        ("--protect-session", "protected_session_ids", "SESSION_ID", "session or its lineage"),
        ("--protect-eval", "protected_eval_ids", "RUN_ID", "eval run (or result revision)"),
        ("--protect-artifact", "protected_artifact_ids", "ARTIFACT_ID", "artifact"),
    ):
        sub.add_argument(
            flag,
            dest=dest,
            action="append",
            default=[],
            metavar=metavar,
            help=f"Never prune this {help_text}; repeat for each reference outside the app.",
        )


def _prune_targets(args: argparse.Namespace) -> frozenset[str]:
    targets = set(getattr(args, "targets", None) or ["sessions"])
    if "all" in targets:
        targets = {"sessions", "evals", "artifacts", "workspaces"}
    return frozenset(targets)


def _prune_needs_app(args: argparse.Namespace) -> bool:
    return bool(_prune_targets(args) & _APP_PRUNE_TARGETS)


def _redact_dsn(dsn: str) -> str:
    """Strip credentials from a DSN so it is safe to print.

    Handles both URL-style (``postgresql://user:pass@host/db``) and libpq
    key/value (``host=... password=...``) forms; the password never reaches
    stdout/stderr or logs.
    """
    parts = urlsplit(dsn)
    if parts.scheme and (parts.username or parts.password or parts.query):
        netloc = parts.hostname or ""
        if parts.port:
            netloc += f":{parts.port}"
        return urlunsplit(parts._replace(netloc=netloc, query=""))
    # libpq key=value form: redact password values including quoted strings and
    # backslash-escaped spaces. A simple \S+ regex leaks quoted passwords.
    return _redact_libpq_passwords(dsn)


def _redact_libpq_passwords(dsn: str) -> str:
    pattern = re.compile(r"(?i)(?<![A-Za-z0-9_])password\s*=")
    redacted: list[str] = []
    cursor = 0
    while True:
        match = pattern.search(dsn, cursor)
        if match is None:
            redacted.append(dsn[cursor:])
            return "".join(redacted)

        redacted.append(dsn[cursor : match.end()])
        value_start = match.end()
        value_end = _libpq_value_end(dsn, value_start)
        redacted.append("***")
        cursor = value_end


def _libpq_value_end(value: str, start: int) -> int:
    while start < len(value) and value[start].isspace():
        start += 1
    if start >= len(value):
        return start
    quote = value[start] if value[start] in {"'", '"'} else None
    index = start + 1 if quote is not None else start
    escaped = False
    while index < len(value):
        char = value[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif quote is not None:
            if char == quote:
                index += 1
                break
        elif char.isspace():
            break
        index += 1
    return index


def _libpq_password_values(dsn: str) -> list[str]:
    pattern = re.compile(r"(?i)(?<![A-Za-z0-9_])password\s*=")
    values: list[str] = []
    cursor = 0
    while True:
        match = pattern.search(dsn, cursor)
        if match is None:
            return values
        value_start = match.end()
        value_end = _libpq_value_end(dsn, value_start)
        raw_value = dsn[value_start:value_end].strip()
        values.append(_unquote_libpq_value(raw_value))
        cursor = value_end


def _unquote_libpq_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    output: list[str] = []
    escaped = False
    for char in value:
        if escaped:
            output.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        else:
            output.append(char)
    if escaped:
        output.append("\\")
    return "".join(output)


def _sanitize(message: str, dsn: str) -> str:
    """Scrub a DSN (and any embedded password) out of an error message."""
    out = message.replace(dsn, _redact_dsn(dsn))
    password = urlsplit(dsn).password
    if password:
        out = out.replace(password, "***")
        decoded_password = unquote(password)
        if decoded_password != password:
            out = out.replace(decoded_password, "***")
    for libpq_password in _libpq_password_values(dsn):
        if libpq_password:
            out = out.replace(libpq_password, "***")
    return out


def _status_payload(
    backend: str,
    target: str,
    state: schema.SchemaState,
    *,
    target_source: str,
    migration: dict[str, object] | None = None,
) -> dict[str, Any]:
    from cayu.storage import migrations as schema

    pending = schema.pending(state.revision)
    payload: dict[str, Any] = {
        "schema_version": "1",
        "backend": backend,
        "target": target,
        "target_source": target_source,
        "database": {
            "revision": state.revision,
            "compatible_from": state.compatible_from,
            "initialized": state.revision != schema.UNINITIALIZED,
        },
        "application": {
            "latest_revision": schema.LATEST_REVISION,
            "min_supported_revision": schema.MIN_SUPPORTED_REVISION,
        },
        "pending_migrations": [item.revision for item in pending],
        "up_to_date": not pending,
    }
    if migration is not None:
        payload["migration"] = migration
        payload["up_to_date"] = migration["need"] == "up_to_date"
    return payload


def _assess_migration(
    state: schema.SchemaState,
    *,
    input_empty: bool,
    acknowledged: list[int],
    resume_state: schema.SchemaState | None = None,
) -> dict[str, object]:
    """Classify what ``cayu storage migrate`` would do, without preflight I/O.

    ``resume_state`` is the recorded input of an interrupted Postgres migration;
    its path, not the partially advanced live revision, decides which breaking
    acknowledgements the resuming invocation must repeat.
    """

    from cayu.storage import migrations as schema

    assessment: dict[str, object] = {
        "need": "up_to_date",
        "exit_code": STATUS_EXIT_UP_TO_DATE,
        "input_revision": state.revision,
        "input_empty": input_empty,
        "target_revision": schema.LATEST_REVISION,
        "breaking_boundary": False,
        "breaking_revisions": [],
        "missing_acknowledgements": [],
        "resuming": resume_state is not None,
        "reason": None,
        "detail": None,
    }
    try:
        planned = schema.validate_migration_input(state)
        plan_state = state if resume_state is None else resume_state
        plan = schema.validate_migration_input(plan_state)
    except schema.SchemaError as exc:
        newer = state.revision > schema.LATEST_REVISION or (
            state.compatible_from > schema.LATEST_REVISION
        )
        assessment.update(
            breaking_boundary=None,
            breaking_revisions=None,
            missing_acknowledgements=None,
        )
        return _incompatible_assessment(
            assessment,
            reason="database_newer_than_build" if newer else "invalid_schema_state",
            detail=str(exc),
        )
    if not planned:
        return assessment
    breaking = (
        []
        if plan_state.revision == schema.UNINITIALIZED
        else [item.revision for item in plan if item.kind is schema.RevisionKind.BREAKING]
    )
    supplied = set(acknowledged)
    assessment.update(
        need="forward_migration",
        exit_code=STATUS_EXIT_MIGRATION_AVAILABLE,
        breaking_boundary=bool(breaking),
        breaking_revisions=breaking,
        missing_acknowledgements=[item for item in breaking if item not in supplied],
    )
    return assessment


def _incompatible_assessment(
    assessment: dict[str, object],
    *,
    reason: str,
    detail: str,
) -> dict[str, object]:
    assessment.update(
        need="incompatible",
        exit_code=STATUS_EXIT_INCOMPATIBLE,
        reason=reason,
        detail=detail,
    )
    return assessment


def _rejected_assessment(
    assessment: dict[str, object],
    exc: Exception,
    *,
    dsn: str | None,
) -> dict[str, object]:
    detail = str(exc) if dsn is None else _sanitize(str(exc), dsn)
    missing = assessment.get("missing_acknowledgements")
    return _incompatible_assessment(
        assessment,
        reason=("breaking_acknowledgement_required" if missing else "migration_preflight_rejected"),
        detail=detail,
    )


def _render_status(
    backend: str,
    target: str,
    state: schema.SchemaState,
    *,
    target_source: str,
    migration: dict[str, object],
    output_format: str,
    output: str | None,
) -> None:
    with _output_stream(output) as stream:
        if output_format == "json":
            payload = _status_payload(
                backend,
                target,
                state,
                target_source=target_source,
                migration=migration,
            )
            print(json.dumps(payload, sort_keys=True), file=stream)
            return
        _print_status(backend, target, state, stream=stream)
        need = migration["need"]
        print(f"  migration need: {need} (exit {migration['exit_code']})", file=stream)
        if migration["breaking_revisions"]:
            revisions = cast("list[int]", migration["breaking_revisions"])
            print(
                "  breaking revisions: " + ", ".join(str(item) for item in revisions),
                file=stream,
            )
        if migration["reason"] is not None:
            print(f"  reason: {migration['reason']}: {migration['detail']}", file=stream)


def _print_status(
    backend: str,
    target: str,
    state: schema.SchemaState,
    *,
    stream: TextIO,
) -> None:
    from cayu.storage import migrations as schema

    if state.revision == schema.UNINITIALIZED:
        print(f"{backend} ({target}): uninitialized — no Cayu schema yet", file=stream)
    else:
        print(
            f"{backend} ({target}): revision {state.revision} "
            f"(compatible_from {state.compatible_from})",
            file=stream,
        )
    print(
        f"  app: latest revision {schema.LATEST_REVISION}, "
        f"min supported {schema.MIN_SUPPORTED_REVISION}",
        file=stream,
    )
    pending = schema.pending(state.revision)
    if pending:
        revs = ", ".join(str(rev.revision) for rev in pending)
        print(
            f"  pending migrations: {revs} (run `cayu storage migrate`)",
            file=stream,
        )
    else:
        print("  pending migrations: none (up to date)", file=stream)


def _status(args: argparse.Namespace) -> int:
    from cayu.runtime.public_authority import public_authority_alias_codec_from_environment
    from cayu.storage import migrations as schema

    if args.sqlite is not None:
        path = Path(args.sqlite)
        state = _read_sqlite_schema_state(path)
        migration = _assess_migration(
            state,
            input_empty=_sqlite_input_empty(path, state),
            acknowledged=args.acknowledge_breaking,
        )
        if migration["need"] == "forward_migration":
            try:
                codec = public_authority_alias_codec_from_environment()
                _preflight_sqlite_migration(path, codec, args)
            except (schema.SchemaError, RuntimeError, ValueError) as exc:
                migration = _rejected_assessment(migration, exc, dsn=None)
        _render_status(
            "sqlite",
            args.sqlite,
            state,
            target_source=args.target_source,
            migration=migration,
            output_format=args.output_format,
            output=args.output,
        )
        return cast("int", migration["exit_code"])

    async def run() -> tuple[schema.SchemaState, dict[str, object]]:
        import psycopg

        from cayu.storage import _postgres_base as postgres_base

        async with await psycopg.AsyncConnection.connect(args.postgres) as conn:
            await conn.set_read_only(True)
            async with conn.cursor() as cur:
                state = await postgres_base.read_schema_state(cur)
                pending = await postgres_base.read_pending_migration_receipt(cur)
                resume_state = None if pending is None else _pending_receipt_input_state(pending[1])
                migration = _assess_migration(
                    state,
                    input_empty=await _postgres_input_empty(cur, state),
                    acknowledged=args.acknowledge_breaking,
                    resume_state=resume_state,
                )
                if migration["need"] != "forward_migration":
                    return state, migration
                if resume_state is not None:
                    # An interrupted migration resumes from its durable receipt
                    # without repeating preflight, but only for the same inputs.
                    if migration["missing_acknowledgements"]:
                        migration = _incompatible_assessment(
                            migration,
                            reason="breaking_acknowledgement_required",
                            detail=(
                                "Resume the interrupted migration with the same "
                                "--acknowledge-breaking revisions it recorded."
                            ),
                        )
                    return state, migration
                try:
                    codec = public_authority_alias_codec_from_environment()
                    await _preflight_postgres_migration(cur, state, codec, args)
                except (schema.SchemaError, RuntimeError, ValueError) as exc:
                    migration = _rejected_assessment(migration, exc, dsn=args.postgres)
                return state, migration

    result = _run_postgres(run, args)
    if result is None:
        return 1
    state, migration = result
    _render_status(
        "postgres",
        _redact_dsn(args.postgres),
        state,
        target_source=args.target_source,
        migration=migration,
        output_format=args.output_format,
        output=args.output,
    )
    return cast("int", migration["exit_code"])


def _pending_receipt_input_state(receipt: dict[str, object]) -> schema.SchemaState:
    from cayu.storage import migrations as schema

    revision = receipt.get("input_revision")
    compatible_from = receipt.get("input_compatible_from")
    if type(revision) is not int or type(compatible_from) is not int:
        raise RuntimeError("Postgres durable migration receipt is invalid.")
    return schema.SchemaState(revision=revision, compatible_from=compatible_from)


def _sqlite_input_empty(path: Path, state: schema.SchemaState) -> bool:
    """Whether a SQLite target has no Cayu schema at all (nothing to back up)."""

    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import migrations as schema

    if state.revision != schema.UNINITIALIZED:
        return False
    if not path.exists():
        return True
    connection = sqlite_connection.connect(path, read_only=True)
    try:
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name LIKE ? ESCAPE '\\' LIMIT 1",
            (_table_prefix_pattern(),),
        ).fetchone()
    finally:
        connection.close()
    return row is None


async def _postgres_input_empty(cur: Any, state: schema.SchemaState) -> bool:
    """Whether a Postgres target has no Cayu relation in its current schema."""

    from cayu.storage import migrations as schema

    if state.revision != schema.UNINITIALIZED:
        return False
    await cur.execute(
        "SELECT EXISTS ("
        "SELECT 1 FROM pg_catalog.pg_class AS c "
        "JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace "
        "WHERE n.nspname = current_schema() AND c.relname LIKE %s)",
        (_table_prefix_pattern(),),
    )
    row = await cur.fetchone()
    return row is not None and not bool(row[0])


def _table_prefix_pattern() -> str:
    from cayu.storage import migrations as schema

    escaped = schema.TABLE_PREFIX.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"{escaped}%"


def _run_postgres(run: Any, args: argparse.Namespace) -> Any:
    """Run a postgres coroutine, converting connection errors to a clean,
    DSN-redacted stderr message (``None`` signals failure). Schema-compatibility
    errors propagate to the top-level handler unchanged."""

    from cayu.storage import migrations as schema

    try:
        return asyncio.run(run())
    except schema.SchemaError:
        raise
    except Exception as exc:
        _render_error(args, _sanitize(str(exc), args.postgres))
        return None


def _migrate(args: argparse.Namespace) -> int:
    if args.sqlite is not None:
        return _migrate_sqlite(args)

    return _migrate_postgres(args)


def _migrate_sqlite(args: argparse.Namespace) -> int:
    path = Path(args.sqlite)
    if str(path) == ":memory:":
        raise ValueError("`cayu storage migrate` requires a file-backed SQLite database.")
    if path.is_symlink():
        raise ValueError("SQLite migration target must not be a symbolic link.")
    if args.backup_sha256 is not None:
        raise ValueError("--backup-sha256 is only valid with --postgres.")
    if args.backup_managed is not None:
        raise ValueError("--backup-managed is only valid for a Postgres target.")
    backup_dir = _backup_dir_arg(args)
    if backup_dir is not None and Path(backup_dir).is_file():
        raise ValueError("--backup-dir must name a directory.")

    path.parent.mkdir(parents=True, exist_ok=True)
    pending_receipt_path, durable_receipt_path = _sqlite_migration_receipt_paths(path)
    sqlite_sidecars = (Path(f"{path}-wal"), Path(f"{path}-shm"))
    reserved_paths = (path, pending_receipt_path, durable_receipt_path, *sqlite_sidecars)
    requested_backup_path = None if args.backup is None else Path(args.backup)
    if requested_backup_path is not None and any(
        requested_backup_path.resolve() == reserved.resolve() for reserved in reserved_paths
    ):
        raise ValueError(
            "SQLite backup path must differ from the migration target, receipt paths, "
            "and database sidecars."
        )
    _preflight_migration_output(
        args.output,
        forbidden=(
            *reserved_paths,
            *((requested_backup_path,) if requested_backup_path is not None else ()),
        ),
    )
    lock_target = path.resolve()
    with cooperative_path_lock(
        lock_target.parent,
        lock_target.name,
        lock_directory_name="cayu-storage-migration-locks-v1",
    ):
        return _migrate_sqlite_locked(
            args,
            path=path,
            pending_receipt_path=pending_receipt_path,
            durable_receipt_path=durable_receipt_path,
        )


def _migrate_sqlite_locked(
    args: argparse.Namespace,
    *,
    path: Path,
    pending_receipt_path: Path,
    durable_receipt_path: Path,
) -> int:
    from cayu.build_provenance import current_runtime_build_provenance
    from cayu.runtime.public_authority import public_authority_alias_codec_from_environment
    from cayu.storage import SQLiteSessionStore, migration_authority
    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import _sqlite_support as sqlite_support
    from cayu.storage import migrations as schema

    if path.is_symlink():
        raise ValueError("SQLite migration target must not be a symbolic link.")
    recovery = _recover_sqlite_migration_receipt(
        path,
        pending_receipt_path=pending_receipt_path,
        durable_receipt_path=durable_receipt_path,
        target_source=args.target_source,
        output_format=args.output_format,
        output=args.output,
    )
    if isinstance(recovery, int):
        return recovery

    codec = public_authority_alias_codec_from_environment()
    runtime_build = current_runtime_build_provenance().model_dump(mode="json")
    input_state = _preflight_sqlite_migration(path, codec, args)
    planned = schema.validate_migration_input(input_state)
    input_empty = _sqlite_input_empty(path, input_state)
    authority = migration_authority.authority_configuration_receipt(codec)
    migration_inputs: dict[str, object] = {
        "reset_empty_recall_state": bool(args.reset_empty_recall_state),
    }
    source_existed = path.exists()
    source_mode = path.stat().st_mode & 0o777 if source_existed else None

    retained_backup = not args.waive_backup
    resuming = recovery is not None
    if source_existed and not _skip_disk_space_check_arg(args):
        _require_sqlite_migration_space(
            path,
            args,
            backup_written=resuming,
            retained_backup=retained_backup,
            migrates=bool(planned) or _sqlite_alias_backfill_pending(path, codec),
        )
    backup_sha256: str | None = None
    if recovery is None:
        backup_path = (
            _sqlite_backup_path(path, args.backup, backup_dir=_backup_dir_arg(args))
            if retained_backup
            else _new_sqlite_path(
                path.parent,
                prefix=f".{path.name}.cayu-waived-snapshot-",
            )
        )
        receipt: dict[str, object] | None = None
        backup_ready = False
        pending_receipt_ready = False
    else:
        receipt = recovery
        backup_path, backup_sha256 = _resume_sqlite_migration_backup(
            receipt,
            args=args,
            path=path,
            input_state=input_state,
            planned=planned,
            authority=authority,
            runtime_build=runtime_build,
            migration_inputs=migration_inputs,
        )
        backup_ready = True
        pending_receipt_ready = True
    staging_path: Path | None = None
    published = False
    try:
        with _sqlite_migration_lock(path, source_existed):
            # Repeat every read-only decision while the writer reservation
            # excludes changes between the snapshot and publication.
            locked_state = _preflight_sqlite_migration(path, codec, args)
            if locked_state != input_state:
                raise RuntimeError(
                    "SQLite migration input changed after preflight; retry from the new revision."
                )
            if receipt is None:
                _write_sqlite_snapshot(path if source_existed else None, backup_path)
                backup_ready = True
                backup: dict[str, object]
                if retained_backup:
                    backup_sha256 = _sha256_file(backup_path)
                    backup = {
                        "mode": "retained",
                        "path": str(backup_path),
                        "sha256": backup_sha256,
                    }
                else:
                    backup = {"mode": "waived", "path": None, "sha256": None}
                operation_sha256 = _migration_operation_sha256(
                    backend="sqlite",
                    target=str(path),
                    input_state=input_state,
                    planned=planned,
                    acknowledged=args.acknowledge_breaking,
                    authority=authority,
                    runtime_build=runtime_build,
                    backup=backup,
                    migration_inputs=migration_inputs,
                )
                latest = schema.revision(schema.LATEST_REVISION)
                receipt = _migration_receipt(
                    backend="sqlite",
                    target=str(path),
                    input_state=input_state,
                    planned=planned,
                    acknowledged=args.acknowledge_breaking,
                    authority=authority,
                    runtime_build=runtime_build,
                    backup=backup,
                    output_state=schema.SchemaState(
                        revision=latest.revision,
                        compatible_from=latest.compatible_from,
                    ),
                    input_empty=input_empty,
                    checks={"integrity_check": "ok", "foreign_key_violations": 0},
                    execution_mode="atomic_publish",
                    migration_inputs=migration_inputs,
                    operation_sha256=operation_sha256,
                )
                if retained_backup:
                    _write_durable_sqlite_receipt(pending_receipt_path, receipt)
                    pending_receipt_ready = True
            elif backup_sha256 is None or not hmac.compare_digest(
                _sha256_file(backup_path), backup_sha256
            ):
                raise RuntimeError(
                    "SQLite retained migration backup changed after receipt recovery."
                )

            staging_path = _new_sqlite_path(
                path.parent,
                prefix=f".{path.name}.cayu-migration-",
            )
            if resuming:
                _write_sqlite_snapshot(path if source_existed else None, staging_path)
                if backup_sha256 is None or not hmac.compare_digest(
                    _sha256_file(staging_path), backup_sha256
                ):
                    raise RuntimeError(
                        "SQLite migration input changed after the retained backup was captured; "
                        "refusing to overwrite same-revision writes."
                    )
            else:
                shutil.copyfile(backup_path, staging_path)
            if source_mode is not None:
                os.chmod(staging_path, source_mode)
            if args.reset_empty_recall_state:
                reset_connection = sqlite_connection.connect(staging_path)
                try:
                    sqlite_support.reset_empty_recall_state(reset_connection)
                finally:
                    reset_connection.close()

            # The complete schema path and alias-key reconciliation run against
            # the snapshot. The live database path is still untouched.
            with _migration_progress(args, "sqlite"):
                store = SQLiteSessionStore(
                    staging_path,
                    schema_mode=schema.SchemaMode.MIGRATE,
                    public_authority_alias_codec=codec,
                )

            async def close_sqlite() -> None:
                await store.close()

            asyncio.run(close_sqlite())
            output_state, checks = _validate_sqlite_migration_result(staging_path)
            if receipt is None:
                raise RuntimeError("SQLite migration receipt was not prepared before staging.")
            expected_output = schema.SchemaState(
                revision=cast("int", receipt["output_revision"]),
                compatible_from=cast("int", receipt["output_compatible_from"]),
            )
            if output_state != expected_output or checks != receipt.get("checks"):
                raise RuntimeError(
                    "SQLite migration staging result does not match its pending receipt."
                )
            _checkpoint_and_sync_sqlite(staging_path)
            if not source_existed and path.exists():
                raise RuntimeError(
                    "SQLite migration target appeared after preflight; refusing to overwrite it."
                )
            if not pending_receipt_ready:
                _write_durable_sqlite_receipt(pending_receipt_path, receipt)
                pending_receipt_ready = True
            os.replace(staging_path, path)
            staging_path = None
            published = True
            _remove_sqlite_sidecars(path)
            _sync_directory(path.parent)
            os.replace(pending_receipt_path, durable_receipt_path)
            _sync_directory(path.parent)

        keep_backups = _keep_backups_arg(args)
        backup_dir = _backup_dir_arg(args)
        removed_backups = (
            ()
            if keep_backups is None
            else _prune_sqlite_backups(
                path,
                directory=path.parent if backup_dir is None else Path(backup_dir),
                keep=keep_backups,
                current=backup_path if retained_backup else None,
            )
        )
        _render_migration(
            "sqlite",
            str(path),
            output_state,
            receipt,
            target_source=args.target_source,
            output_format=args.output_format,
            output=args.output,
            removed_backups=removed_backups,
        )
        _discard_durable_sqlite_receipt(durable_receipt_path)
        return 0
    except Exception as exc:
        if published:
            recovery_path = (
                durable_receipt_path if durable_receipt_path.exists() else pending_receipt_path
            )
            raise RuntimeError(
                "SQLite migration committed but receipt delivery did not complete; "
                f"rerun the same command to recover the durable receipt at {recovery_path}: {exc}"
            ) from exc
        raise
    finally:
        if staging_path is not None:
            _remove_sqlite_file_set(staging_path)
        if not retained_backup or not backup_ready or (not published and not pending_receipt_ready):
            _remove_sqlite_file_set(backup_path)
        if not published and (not retained_backup or not pending_receipt_ready):
            pending_receipt_path.unlink(missing_ok=True)
        # A failure before atomic publication either removes unbound artifacts
        # or retains the authenticated receipt plus backup for literal retry.
        if not published and not source_existed and path.exists() and path.stat().st_size == 0:
            path.unlink()


def _migrate_postgres(args: argparse.Namespace) -> int:
    from cayu.build_provenance import current_runtime_build_provenance
    from cayu.runtime.public_authority import public_authority_alias_codec_from_environment
    from cayu.storage import migration_authority
    from cayu.storage import migrations as schema

    if args.backup is not None:
        raise ValueError("--backup is only valid with --sqlite.")
    if _backup_dir_arg(args) is not None:
        raise ValueError("--backup-dir is only valid with --sqlite.")
    if _keep_backups_arg(args) is not None:
        raise ValueError("--keep-backups is only valid with --sqlite.")
    if _skip_disk_space_check_arg(args):
        raise ValueError("--skip-disk-space-check is only valid with --sqlite.")
    _preflight_migration_output(args.output, forbidden=())
    requested_backup = _requested_postgres_backup_authority(args)
    codec = public_authority_alias_codec_from_environment()
    runtime_build = current_runtime_build_provenance().model_dump(mode="json")
    target = _redact_dsn(args.postgres)
    authority = migration_authority.authority_configuration_receipt(codec)
    migration_inputs: dict[str, object] = {
        "reset_empty_recall_state": bool(args.reset_empty_recall_state),
    }

    async def load_pending() -> tuple[str, dict[str, object]] | None:
        import psycopg

        from cayu.storage import _postgres_base as postgres_base

        async with (
            await psycopg.AsyncConnection.connect(args.postgres) as conn,
            conn.cursor() as cur,
        ):
            return await postgres_base.read_pending_migration_receipt(cur)

    async def preflight() -> tuple[schema.SchemaState, tuple[schema.Revision, ...], bool]:
        import psycopg

        from cayu.storage import _postgres_base as postgres_base

        async with (
            await psycopg.AsyncConnection.connect(args.postgres) as conn,
            conn.cursor() as cur,
        ):
            await conn.set_isolation_level(psycopg.IsolationLevel.READ_COMMITTED)
            state = await postgres_base.read_schema_state(cur)
            planned = await _preflight_postgres_migration(cur, state, codec, args)
            return state, planned, await _postgres_input_empty(cur, state)

    try:
        pending = asyncio.run(load_pending())
        if pending is None:
            input_state, planned, input_empty = asyncio.run(preflight())
            backup = _postgres_backup_authority(requested_backup, input_empty=input_empty)
            operation_sha256 = _migration_operation_sha256(
                backend="postgres",
                target=target,
                input_state=input_state,
                planned=planned,
                acknowledged=args.acknowledge_breaking,
                authority=authority,
                runtime_build=runtime_build,
                backup=backup,
                migration_inputs=migration_inputs,
            )
            latest = schema.revision(schema.LATEST_REVISION)
            receipt = _migration_receipt(
                backend="postgres",
                target=target,
                input_state=input_state,
                planned=planned,
                acknowledged=args.acknowledge_breaking,
                authority=authority,
                runtime_build=runtime_build,
                backup=backup,
                output_state=schema.SchemaState(
                    revision=latest.revision,
                    compatible_from=latest.compatible_from,
                ),
                input_empty=input_empty,
                checks={"schema_validation": "ok", "foreign_keys": "backend_enforced"},
                execution_mode="resumable_revisions",
                migration_inputs=migration_inputs,
                operation_sha256=operation_sha256,
            )
        else:
            operation_sha256, raw_receipt = pending
            receipt = _validate_postgres_migration_receipt(
                raw_receipt,
                target=target,
                operation_sha256=operation_sha256,
            )
            input_state = schema.SchemaState(
                revision=cast("int", receipt["input_revision"]),
                compatible_from=cast("int", receipt["input_compatible_from"]),
            )
            planned = schema.validate_migration_input(input_state)
            if receipt.get("migration_steps") != [revision.revision for revision in planned]:
                raise RuntimeError("Postgres durable migration receipt has a stale migration path.")
            backup = _postgres_backup_authority(
                requested_backup,
                input_empty=receipt.get("input_empty") is True,
            )
            retry_operation_sha256 = _migration_operation_sha256(
                backend="postgres",
                target=target,
                input_state=input_state,
                planned=planned,
                acknowledged=args.acknowledge_breaking,
                authority=authority,
                runtime_build=runtime_build,
                backup=backup,
                migration_inputs=migration_inputs,
            )
            if not hmac.compare_digest(retry_operation_sha256, operation_sha256):
                raise RuntimeError(
                    "Postgres has an undelivered receipt for a different migration "
                    "invocation; rerun the original command to recover it."
                )
    except schema.SchemaError:
        raise
    except Exception as exc:
        _render_error(args, _sanitize(str(exc), args.postgres))
        return 1

    receipt_json = json.dumps(receipt, sort_keys=True, separators=(",", ":"))

    async def run() -> schema.SchemaState:
        from cayu.storage import PostgresSessionStore

        store = PostgresSessionStore(
            args.postgres,
            schema_mode=schema.SchemaMode.MIGRATE,
            public_authority_alias_codec=codec,
            migration_reset_empty_recall_state=args.reset_empty_recall_state,
            migration_expected_input_state=input_state,
            migration_operation_sha256=operation_sha256,
            migration_receipt_json=receipt_json,
        )
        try:
            await store.ensure_schema()
        finally:
            await store.close()
        import psycopg

        from cayu.storage import _postgres_base as postgres_base

        async with (
            await psycopg.AsyncConnection.connect(args.postgres) as conn,
            conn.cursor() as cur,
        ):
            return await postgres_base.read_schema_state(cur)

    with _migration_progress(args, "postgres"):
        state = _run_postgres(run, args)
    if state is None:
        return 1
    expected_output = schema.SchemaState(
        revision=cast("int", receipt["output_revision"]),
        compatible_from=cast("int", receipt["output_compatible_from"]),
    )
    if state != expected_output:
        raise RuntimeError(
            "Postgres migration completed at a state that does not match its durable receipt."
        )
    _render_migration(
        "postgres",
        target,
        state,
        receipt,
        target_source=args.target_source,
        output_format=args.output_format,
        output=args.output,
    )

    async def discard_receipt() -> None:
        import psycopg

        from cayu.storage import _postgres_base as postgres_base

        async with (
            await psycopg.AsyncConnection.connect(args.postgres) as conn,
            conn.cursor() as cur,
        ):
            await conn.set_isolation_level(psycopg.IsolationLevel.READ_COMMITTED)
            await postgres_base.discard_pending_migration_receipt(cur, operation_sha256)
            await conn.commit()

    # A leftover receipt is safe: the next literal invocation validates it
    # against committed revision progress and re-delivers the same evidence.
    with contextlib.suppress(Exception):
        asyncio.run(discard_receipt())
    return 0


def _migration_progress(
    args: argparse.Namespace, backend: str
) -> contextlib.AbstractContextManager[None]:
    """Print one flushed stdout line per committed revision when ``--progress`` is set.

    SQLite migrates a staging copy that replaces the database only after every
    revision passes, so its lines say ``staged``; a Postgres line means the
    database itself has reached that revision.
    """

    from cayu.storage import migrations as schema

    if not getattr(args, "progress", False):
        return contextlib.nullcontext()
    staged = backend == "sqlite"

    def report(event: schema.RevisionCommitted) -> None:
        if args.output_format == "json":
            line = json.dumps(
                _revision_committed_payload(event, backend=backend, staged=staged),
                sort_keys=True,
            )
        else:
            verb = "staged" if staged else "committed"
            line = f"{verb} revision {event.revision} ({event.kind}), {event.remaining} remaining"
        print(line, file=sys.stdout, flush=True)

    return schema.observe_migration_progress(report)


def _revision_committed_payload(
    event: schema.RevisionCommitted, *, backend: str, staged: bool
) -> dict[str, object]:
    return {
        "schema_version": "1",
        "event": "revision_committed",
        "backend": backend,
        "revision": event.revision,
        "kind": str(event.kind),
        "committed_at": event.committed_at.isoformat().replace("+00:00", "Z"),
        "remaining": event.remaining,
        "staged": staged,
    }


def _preflight_sqlite_migration(
    path: Path,
    codec: Any,
    args: argparse.Namespace,
) -> schema.SchemaState:
    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import _sqlite_support as sqlite_support
    from cayu.storage import migration_authority
    from cayu.storage import migrations as schema

    if not path.exists():
        state = schema.SchemaState(
            revision=schema.UNINITIALIZED,
            compatible_from=0,
        )
        planned = schema.validate_migration_input(state)
        _validate_breaking_acknowledgements(state, planned, args.acknowledge_breaking)
        _validate_recall_reset_input(state, planned, args.reset_empty_recall_state)
        return state
    connection = sqlite_connection.connect(path, read_only=True)
    try:
        state = sqlite_support.read_schema_state(connection)
        planned = schema.validate_migration_input(state)
        _validate_breaking_acknowledgements(state, planned, args.acknowledge_breaking)
        _validate_recall_reset_input(state, planned, args.reset_empty_recall_state)
        sqlite_support.preflight_migration(
            connection,
            state,
            allow_empty_recall_reset=args.reset_empty_recall_state,
        )
        migration_authority.preflight_sqlite_public_authority(connection, codec)
        return state
    finally:
        connection.close()


def _validate_breaking_acknowledgements(
    state: schema.SchemaState,
    planned: tuple[schema.Revision, ...],
    acknowledged: list[int],
) -> None:
    from cayu.storage import migrations as schema

    required = (
        ()
        if state.revision == schema.UNINITIALIZED
        else tuple(
            revision.revision
            for revision in planned
            if revision.kind is schema.RevisionKind.BREAKING
        )
    )
    supplied = tuple(sorted(set(acknowledged)))
    if supplied == required:
        return
    missing = tuple(revision for revision in required if revision not in supplied)
    unexpected = tuple(revision for revision in supplied if revision not in required)
    details: list[str] = []
    if missing:
        details.append("missing " + ", ".join(str(revision) for revision in missing))
    if unexpected:
        details.append("unexpected " + ", ".join(str(revision) for revision in unexpected))
    raise schema.SchemaError(
        "Breaking migration acknowledgement does not match the exact pending path ("
        + "; ".join(details)
        + "). Repeat --acknowledge-breaking REVISION for every pending breaking revision."
    )


def _validate_recall_reset_input(
    state: schema.SchemaState,
    planned: tuple[schema.Revision, ...],
    requested: bool,
) -> None:
    from cayu.storage import migrations as schema

    if not requested:
        return
    if not (69 <= state.revision < 73 and any(revision.revision == 73 for revision in planned)):
        raise schema.SchemaError(
            "--reset-empty-recall-state is valid only for initialized revisions 69-72 "
            "that have revision 73 pending."
        )


async def _preflight_postgres_migration(
    cur: Any,
    state: schema.SchemaState,
    codec: Any,
    args: argparse.Namespace,
) -> tuple[schema.Revision, ...]:
    """Run every read-only migration check before the first schema write."""

    from cayu.storage import _postgres_base as postgres_base
    from cayu.storage import migration_authority
    from cayu.storage import migrations as schema

    planned = schema.validate_migration_input(state)
    _validate_breaking_acknowledgements(state, planned, args.acknowledge_breaking)
    _validate_recall_reset_input(state, planned, args.reset_empty_recall_state)
    await postgres_base.preflight_migration(
        cur,
        state,
        allow_empty_recall_reset=args.reset_empty_recall_state,
    )
    await migration_authority.preflight_postgres_public_authority(cur, codec)
    await cur.execute(
        "SELECT has_schema_privilege(current_user, current_schema(), 'USAGE'), "
        "has_schema_privilege(current_user, current_schema(), 'CREATE')"
    )
    privileges = await cur.fetchone()
    if privileges is None or not all(bool(value) for value in privileges):
        raise RuntimeError(
            "Postgres migration requires USAGE and CREATE authority on the current schema."
        )
    return planned


def _requested_postgres_backup_authority(args: argparse.Namespace) -> dict[str, object] | None:
    """Validate the operator's backup authority before connecting to Postgres."""

    if args.backup_managed is not None:
        return {
            "mode": "provider_managed",
            "path": None,
            "sha256": None,
            "reference": _managed_backup_reference(args.backup_managed),
        }
    digest = args.backup_sha256
    if digest is not None:
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("--backup-sha256 must be a lowercase SHA-256 digest.")
        return {"mode": "operator_attested", "path": None, "sha256": digest}
    if args.waive_backup:
        return {"mode": "waived", "path": None, "sha256": None}
    return None


def _postgres_backup_authority(
    requested: dict[str, object] | None,
    *,
    input_empty: bool,
) -> dict[str, object]:
    """Bind the requested backup authority, or none for a database with no Cayu schema."""

    if requested is not None:
        return requested
    if input_empty:
        return {"mode": "not_required", "path": None, "sha256": None}
    raise ValueError(
        "Postgres migration requires --backup-sha256 for an application-consistent "
        "backup, --backup-managed for a provider-managed backup, or the explicit "
        "--waive-backup operator waiver."
    )


def _managed_backup_reference(value: str) -> str:
    """Validate a provider-managed backup reference; return it unchanged."""

    kind, separator, detail = value.partition(":")
    if separator and kind == "rds-snapshot":
        if len(detail) <= 255 and _RDS_SNAPSHOT_IDENTIFIER.fullmatch(detail) is not None:
            return value
        raise ValueError(
            "--backup-managed rds-snapshot: requires an RDS snapshot identifier: a letter "
            "followed by letters, digits, or single hyphens, not ending in a hyphen, at "
            "most 255 characters (automated snapshots may keep their rds: prefix)."
        )
    if separator and kind == "rds-pitr":
        if _is_rfc3339_utc_timestamp(detail):
            return value
        raise ValueError(
            "--backup-managed rds-pitr: requires an RFC 3339 UTC timestamp such as "
            "2026-09-29T12:00:00Z."
        )
    if separator and kind == "pitr":
        provider, provider_separator, timestamp = detail.partition(":")
        if _PITR_PROVIDER.fullmatch(provider) is None:
            raise ValueError(
                "--backup-managed pitr: requires a provider name of lowercase letters, "
                "digits, and hyphens, starting with a letter, at most 32 characters, "
                "such as pitr:cloudsql:2026-09-29T12:00:00Z."
            )
        if provider_separator and _is_rfc3339_utc_timestamp(timestamp):
            return value
        raise ValueError(
            f"--backup-managed pitr:{provider}: requires an RFC 3339 UTC timestamp such "
            "as 2026-09-29T12:00:00Z."
        )
    raise ValueError(
        "--backup-managed must be rds-snapshot:<snapshot identifier>, "
        "rds-pitr:<RFC 3339 UTC timestamp>, or pitr:<provider>:<RFC 3339 UTC timestamp>, "
        "where provider is the platform's own name for its point-in-time recovery."
    )


def _is_rfc3339_utc_timestamp(value: str) -> bool:
    match = _RFC3339_UTC_TIMESTAMP.fullmatch(value)
    if match is None:
        return False
    try:
        datetime(*(int(part) for part in match.groups()[:6]), tzinfo=UTC)
    except ValueError:
        return False
    return True


def _sqlite_migration_receipt_paths(path: Path) -> tuple[Path, Path]:
    return (
        Path(f"{path}.cayu-migration-receipt.pending.json"),
        Path(f"{path}.cayu-migration-receipt.json"),
    )


def _preflight_migration_output(output: str | None, *, forbidden: tuple[Path, ...]) -> None:
    """Validate a deterministic receipt destination without truncating it."""

    if output is None:
        return
    destination = Path(output)
    if any(_paths_alias(destination, path) for path in forbidden):
        raise ValueError(
            "Migration output path must differ from database, backup, and migration sidecar paths."
        )
    if destination.exists():
        descriptor = os.open(destination, os.O_WRONLY)
        os.close(descriptor)
        return
    descriptor, probe = tempfile.mkstemp(
        prefix=f".{destination.name}.cayu-output-probe-",
        dir=destination.parent,
    )
    os.close(descriptor)
    Path(probe).unlink()


def _paths_alias(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.exists() and right.exists() and os.path.samefile(left, right)
    except OSError:
        return False


def _read_sqlite_migration_receipt(path: Path, *, target: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"SQLite durable migration receipt is unreadable: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"SQLite durable migration receipt is invalid: {path}")
    receipt = dict(value)
    recorded_digest = receipt.pop("receipt_sha256", None)
    calculated_digest = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    receipt["receipt_sha256"] = recorded_digest
    recorded_target = receipt.get("target")
    if (
        receipt.get("schema_version") != "cayu.storage.migration-receipt.v1"
        or receipt.get("backend") != "sqlite"
        or not isinstance(recorded_target, str)
        or Path(recorded_target).resolve() != target.resolve()
        or not isinstance(recorded_digest, str)
        or not hmac.compare_digest(recorded_digest, calculated_digest)
        or type(receipt.get("input_revision")) is not int
        or type(receipt.get("input_compatible_from")) is not int
        or type(receipt.get("output_revision")) is not int
        or type(receipt.get("output_compatible_from")) is not int
    ):
        raise RuntimeError(f"SQLite durable migration receipt is invalid: {path}")
    return receipt


def _validate_postgres_migration_receipt(
    value: dict[str, object],
    *,
    target: str,
    operation_sha256: str,
) -> dict[str, object]:
    from cayu.storage import migrations as schema

    receipt = dict(value)
    recorded_digest = receipt.pop("receipt_sha256", None)
    calculated_digest = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    receipt["receipt_sha256"] = recorded_digest
    runtime = receipt.get("runtime")
    runtime_operation = (
        cast("dict[str, object]", runtime).get("operation_sha256")
        if isinstance(runtime, dict)
        else None
    )
    migration_steps = receipt.get("migration_steps")
    latest = schema.revision(schema.LATEST_REVISION)
    if (
        receipt.get("schema_version") != "cayu.storage.migration-receipt.v1"
        or receipt.get("backend") != "postgres"
        or receipt.get("target") != target
        or not isinstance(recorded_digest, str)
        or not hmac.compare_digest(recorded_digest, calculated_digest)
        or re.fullmatch(r"[0-9a-f]{64}", operation_sha256) is None
        or not isinstance(runtime_operation, str)
        or not hmac.compare_digest(runtime_operation, operation_sha256)
        or type(receipt.get("input_revision")) is not int
        or type(receipt.get("input_compatible_from")) is not int
        or receipt.get("output_revision") != latest.revision
        or receipt.get("output_compatible_from") != latest.compatible_from
        or not isinstance(migration_steps, list)
        or any(type(revision) is not int for revision in migration_steps)
    ):
        raise RuntimeError("Postgres durable migration receipt is invalid.")
    return receipt


def _read_sqlite_schema_state(path: Path) -> schema.SchemaState:
    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import _sqlite_support as sqlite_support
    from cayu.storage import migrations as schema

    if not path.exists():
        return schema.SchemaState(revision=schema.UNINITIALIZED, compatible_from=0)
    connection = sqlite_connection.connect(path, read_only=True)
    try:
        return sqlite_support.read_schema_state(connection)
    finally:
        connection.close()


def _recover_sqlite_migration_receipt(
    path: Path,
    *,
    pending_receipt_path: Path,
    durable_receipt_path: Path,
    target_source: str,
    output_format: str,
    output: str | None,
) -> int | dict[str, object] | None:
    from cayu.storage import migrations as schema

    existing = tuple(
        receipt_path
        for receipt_path in (pending_receipt_path, durable_receipt_path)
        if receipt_path.exists()
    )
    if not existing:
        return None
    if len(existing) != 1:
        raise RuntimeError(
            "SQLite migration has conflicting pending and final durable receipts; "
            "inspect both before retrying."
        )
    receipt_path = existing[0]
    receipt = _read_sqlite_migration_receipt(receipt_path, target=path)
    state = _read_sqlite_schema_state(path)
    output_state = schema.SchemaState(
        revision=cast("int", receipt["output_revision"]),
        compatible_from=cast("int", receipt["output_compatible_from"]),
    )
    input_state = schema.SchemaState(
        revision=cast("int", receipt["input_revision"]),
        compatible_from=cast("int", receipt["input_compatible_from"]),
    )
    if state == output_state:
        if receipt_path == pending_receipt_path:
            os.replace(pending_receipt_path, durable_receipt_path)
            _sync_directory(path.parent)
        try:
            _render_migration(
                "sqlite",
                str(path),
                state,
                receipt,
                target_source=target_source,
                output_format=output_format,
                output=output,
            )
        except Exception as exc:
            raise RuntimeError(
                "SQLite migration is already committed; durable receipt delivery failed "
                f"and can be retried from {durable_receipt_path}: {exc}"
            ) from exc
        _discard_durable_sqlite_receipt(durable_receipt_path)
        return 0

    if receipt_path == pending_receipt_path and state == input_state:
        return receipt
    raise RuntimeError(
        "SQLite database state does not match its durable migration receipt; "
        "inspect the database and receipt before retrying."
    )


def _resume_sqlite_migration_backup(
    receipt: dict[str, object],
    *,
    args: argparse.Namespace,
    path: Path,
    input_state: schema.SchemaState,
    planned: tuple[schema.Revision, ...],
    authority: dict[str, object],
    runtime_build: dict[str, object],
    migration_inputs: dict[str, object],
) -> tuple[Path, str]:
    backup_value = receipt.get("backup")
    runtime_value = receipt.get("runtime")
    backup = cast("dict[str, object]", backup_value) if isinstance(backup_value, dict) else None
    runtime = cast("dict[str, object]", runtime_value) if isinstance(runtime_value, dict) else None
    backup_path_value = backup.get("path") if backup is not None else None
    backup_sha256 = backup.get("sha256") if backup is not None else None
    operation_sha256 = runtime.get("operation_sha256") if runtime is not None else None
    if (
        args.waive_backup
        or backup is None
        or backup.get("mode") != "retained"
        or not isinstance(backup_path_value, str)
        or not isinstance(backup_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", backup_sha256) is None
        or not isinstance(operation_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", operation_sha256) is None
        or receipt.get("migration_steps") != [revision.revision for revision in planned]
    ):
        raise RuntimeError("SQLite pending migration receipt is not resumable.")
    backup_path = Path(backup_path_value)
    _preflight_migration_output(args.output, forbidden=(backup_path,))
    backup_dir = _backup_dir_arg(args)
    if (args.backup is not None and Path(args.backup).resolve() != backup_path.resolve()) or (
        backup_dir is not None and Path(backup_dir).resolve() != backup_path.parent.resolve()
    ):
        raise RuntimeError(
            "SQLite pending migration receipt belongs to a different backup destination."
        )
    if (
        backup_path.is_symlink()
        or not backup_path.is_file()
        or not hmac.compare_digest(
            _sha256_file(backup_path),
            backup_sha256,
        )
    ):
        raise RuntimeError("SQLite retained migration backup does not match its receipt.")
    if _read_sqlite_schema_state(backup_path) != input_state:
        raise RuntimeError("SQLite retained migration backup has the wrong schema state.")
    retry_operation_sha256 = _migration_operation_sha256(
        backend="sqlite",
        target=str(path),
        input_state=input_state,
        planned=planned,
        acknowledged=args.acknowledge_breaking,
        authority=authority,
        runtime_build=runtime_build,
        backup=backup,
        migration_inputs=migration_inputs,
    )
    if not hmac.compare_digest(retry_operation_sha256, operation_sha256):
        raise RuntimeError(
            "SQLite pending migration receipt belongs to a different migration invocation."
        )
    return backup_path, backup_sha256


def _write_durable_sqlite_receipt(path: Path, receipt: dict[str, object]) -> None:
    descriptor, raw_temp_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temp_path = Path(raw_temp_path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(receipt, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
        _sync_directory(path.parent)
    finally:
        temp_path.unlink(missing_ok=True)


def _discard_durable_sqlite_receipt(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        _sync_directory(path.parent)
    except OSError:
        # A leftover receipt is intentionally safe: the next invocation verifies
        # it against the live database and re-delivers the same authenticated result.
        pass


def _backup_dir_arg(args: argparse.Namespace) -> str | None:
    # Programmatic namespaces may omit options added after they were written.
    value = getattr(args, "backup_dir", None)
    return value if isinstance(value, str) else None


def _keep_backups_arg(args: argparse.Namespace) -> int | None:
    value = getattr(args, "keep_backups", None)
    return value if isinstance(value, int) else None


def _skip_disk_space_check_arg(args: argparse.Namespace) -> bool:
    return getattr(args, "skip_disk_space_check", False) is True


def _require_sqlite_migration_space(
    path: Path,
    args: argparse.Namespace,
    *,
    backup_written: bool,
    retained_backup: bool,
    migrates: bool,
) -> None:
    """Refuse a SQLite migration whose backup and migrated copy may not fit on disk."""

    from cayu.storage import _disk_space as disk_space

    if args.backup is not None:
        backup_directory = Path(args.backup).parent
    else:
        backup_dir = _backup_dir_arg(args)
        backup_directory = path.parent if backup_dir is None else Path(backup_dir)
    needs = disk_space.sqlite_migration_space_needs(
        path,
        backup_directory=backup_directory if retained_backup and not backup_written else None,
        snapshot_directory=path.parent if not retained_backup and not backup_written else None,
        migrates=migrates,
    )
    shortfalls = disk_space.find_space_shortfalls(needs)
    backup_short = any(
        need.purpose == disk_space.SQLITE_BACKUP_PURPOSE
        for shortfall in shortfalls
        for need in shortfall.needs
    )
    hint = "Free some space"
    if backup_short:
        # Advice about the backup helps only when the backup's file system is short.
        older = _automatic_sqlite_backups(path, directory=backup_directory)
        if older:
            total = sum(candidate.stat().st_size for candidate in older)
            hint += (
                f" ({len(older)} older backup(s) of this database in {backup_directory} "
                f"take {disk_space.format_bytes(total)})"
            )
        option = "--backup" if args.backup is not None else "--backup-dir"
        hint += f", point {option} at another disk"
    hint += ", or pass --skip-disk-space-check to start anyway."
    disk_space.raise_for_shortfalls(shortfalls, operation="SQLite migration", hint=hint)


def _sqlite_alias_backfill_pending(path: Path, codec: Any) -> bool:
    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import migration_authority

    connection = sqlite_connection.connect(path, read_only=True)
    try:
        return migration_authority.sqlite_public_authority_backfill_pending(connection, codec)
    finally:
        connection.close()


def _automatic_sqlite_backups(path: Path, *, directory: Path) -> list[Path]:
    """This database's automatically named backups in ``directory``, if it exists."""

    if not directory.is_dir():
        return []
    prefix = _sqlite_backup_prefix(path, directory)
    return [
        candidate
        for candidate in directory.glob(f"{glob_escape(prefix)}*.sqlite3")
        if candidate.is_file() and not candidate.is_symlink()
    ]


def _sqlite_backup_prefix(path: Path, directory: Path) -> str:
    """The name prefix that identifies ``path``'s automatic backups in ``directory``.

    Next to the database the file name alone identifies it. A shared
    ``--backup-dir`` can hold backups of several databases with the same file
    name, so there the prefix also carries a digest of the database's resolved
    path.
    """

    resolved = path.resolve()
    if directory.resolve() == resolved.parent:
        return f"{path.name}.cayu-backup-"
    owner = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    return f"{path.name}.{owner}.cayu-backup-"


def _sqlite_backup_path(
    path: Path, requested: str | None, *, backup_dir: str | None = None
) -> Path:
    if requested is None:
        parent = path.parent if backup_dir is None else Path(backup_dir)
        parent.mkdir(parents=True, exist_ok=True)
        return _new_sqlite_path(parent, prefix=_sqlite_backup_prefix(path, parent))
    backup_path = Path(requested)
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    if backup_path.resolve() == path.resolve():
        raise ValueError("SQLite backup path must differ from the migration target.")
    try:
        descriptor = os.open(backup_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError(f"SQLite backup already exists: {backup_path}") from None
    os.close(descriptor)
    return backup_path


def _prune_sqlite_backups(
    path: Path, *, directory: Path, keep: int, current: Path | None
) -> tuple[dict[str, object], ...]:
    """Delete all but the newest ``keep`` automatically named backups of ``path``.

    Only files with this database's automatic backup prefix are considered
    (see :func:`_sqlite_backup_prefix`); backups of other databases and a
    backup written to an explicit ``--backup`` path are never touched. The
    backup this migration just wrote always counts as the newest.
    """

    candidates = _automatic_sqlite_backups(path, directory=directory)
    current_resolved = None if current is None else current.resolve()
    candidates.sort(
        key=lambda candidate: (
            candidate.resolve() == current_resolved,
            candidate.stat().st_mtime_ns,
            candidate.name,
        ),
        reverse=True,
    )
    removed: list[dict[str, object]] = []
    for candidate in candidates[keep:]:
        if current_resolved is not None and candidate.resolve() == current_resolved:
            continue
        size = candidate.stat().st_size
        _remove_sqlite_file_set(candidate)
        removed.append({"path": str(candidate), "bytes": size})
    if removed:
        _sync_directory(directory)
    return tuple(removed)


def _new_sqlite_path(parent: Path, *, prefix: str) -> Path:
    descriptor, raw_path = tempfile.mkstemp(prefix=prefix, suffix=".sqlite3", dir=parent)
    os.close(descriptor)
    return Path(raw_path)


@contextlib.contextmanager
def _sqlite_migration_lock(path: Path, source_existed: bool) -> Iterator[None]:
    if not source_existed:
        yield
        return
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        connection.execute("PRAGMA busy_timeout = 5000")
        checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if checkpoint is not None and int(checkpoint[0]) != 0:
            raise RuntimeError(
                "SQLite WAL checkpoint is busy; stop database writers before migrating."
            )
        connection.execute("BEGIN IMMEDIATE")
        yield
    finally:
        if connection.in_transaction:
            connection.rollback()
        connection.close()


def _write_sqlite_snapshot(source: Path | None, destination: Path) -> None:
    from cayu.storage import _sqlite_connection as sqlite_connection

    target = sqlite3.connect(destination)
    try:
        if source is None:
            target.execute("PRAGMA application_id")
            target.commit()
        else:
            origin = sqlite_connection.connect(source, read_only=True)
            try:
                origin.backup(target)
            finally:
                origin.close()
    finally:
        target.close()
    _sync_file(destination)


def _validate_sqlite_migration_result(
    path: Path,
) -> tuple[schema.SchemaState, dict[str, object]]:
    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import _sqlite_support as sqlite_support

    connection = sqlite_connection.connect(path, read_only=True)
    try:
        state = sqlite_support.read_schema_state(connection)
        integrity_rows = tuple(str(row[0]) for row in connection.execute("PRAGMA integrity_check"))
        foreign_key_rows = tuple(connection.execute("PRAGMA foreign_key_check"))
    finally:
        connection.close()
    if integrity_rows != ("ok",):
        raise RuntimeError("SQLite migration staging database failed PRAGMA integrity_check.")
    if foreign_key_rows:
        raise RuntimeError("SQLite migration staging database failed PRAGMA foreign_key_check.")
    return state, {"integrity_check": "ok", "foreign_key_violations": 0}


def _checkpoint_and_sync_sqlite(path: Path) -> None:
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if checkpoint is not None and int(checkpoint[0]) != 0:
            raise RuntimeError("SQLite migration staging WAL checkpoint did not complete.")
    finally:
        connection.close()
    _remove_sqlite_sidecars(path)
    _sync_file(path)


def _remove_sqlite_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def _remove_sqlite_file_set(path: Path) -> None:
    path.unlink(missing_ok=True)
    _remove_sqlite_sidecars(path)


def _sync_file(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _migration_receipt(
    *,
    backend: str,
    target: str,
    input_state: schema.SchemaState,
    planned: tuple[schema.Revision, ...],
    acknowledged: list[int],
    authority: dict[str, object],
    runtime_build: dict[str, object],
    backup: dict[str, object],
    output_state: schema.SchemaState,
    input_empty: bool,
    checks: dict[str, object],
    execution_mode: str,
    migration_inputs: dict[str, object],
    operation_sha256: str | None = None,
) -> dict[str, object]:
    from cayu.storage import migrations as schema

    migration_identity = {
        "backend": backend,
        "latest_revision": schema.LATEST_REVISION,
        "path": [
            {
                "revision": revision.revision,
                "kind": revision.kind.value,
                "compatible_from": revision.compatible_from,
            }
            for revision in planned
        ],
    }
    migration_identity_sha256 = hashlib.sha256(
        json.dumps(migration_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    runtime: dict[str, object] = {
        "package_version": package_version(),
        "build_provenance": runtime_build,
        "migration_identity_sha256": migration_identity_sha256,
    }
    if operation_sha256 is not None:
        runtime["operation_sha256"] = operation_sha256
    receipt: dict[str, object] = {
        "schema_version": "cayu.storage.migration-receipt.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "backend": backend,
        "target": target,
        "input_revision": input_state.revision,
        "input_compatible_from": input_state.compatible_from,
        "input_empty": input_empty,
        "migration_steps": [revision.revision for revision in planned],
        "breaking_revisions": [
            revision.revision
            for revision in planned
            if revision.kind is schema.RevisionKind.BREAKING
        ],
        "acknowledged_breaking_revisions": sorted(set(acknowledged)),
        "migration_inputs": migration_inputs,
        "authority_configuration": authority,
        "backup": backup,
        "runtime": runtime,
        "execution_mode": execution_mode,
        "output_revision": output_state.revision,
        "output_compatible_from": output_state.compatible_from,
        "checks": checks,
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return receipt


def _migration_operation_sha256(
    *,
    backend: str,
    target: str,
    input_state: schema.SchemaState,
    planned: tuple[schema.Revision, ...],
    acknowledged: list[int],
    authority: dict[str, object],
    runtime_build: dict[str, object],
    backup: dict[str, object],
    migration_inputs: dict[str, object],
) -> str:
    """Bind resumable commits to one fully preflighted migration operation."""

    identity = {
        "schema_version": "cayu.storage.migration-operation.v1",
        "backend": backend,
        "target": target,
        "input_revision": input_state.revision,
        "input_compatible_from": input_state.compatible_from,
        "migration_path": [
            {
                "revision": revision.revision,
                "kind": revision.kind.value,
                "compatible_from": revision.compatible_from,
            }
            for revision in planned
        ],
        "acknowledged_breaking_revisions": sorted(set(acknowledged)),
        "migration_inputs": migration_inputs,
        "authority_configuration": authority,
        "backup": backup,
        "runtime": {
            "package_version": package_version(),
            "build_provenance": runtime_build,
        },
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _render_migration(
    backend: str,
    target: str,
    state: schema.SchemaState,
    receipt: dict[str, object],
    *,
    target_source: str,
    output_format: str,
    output: str | None,
    removed_backups: tuple[dict[str, object], ...] = (),
) -> None:
    retained = _retained_backup_summary(receipt) if backend == "sqlite" else None
    with _output_stream(output) as stream:
        if output_format == "json":
            payload = _status_payload(backend, target, state, target_source=target_source)
            payload["migration_receipt"] = receipt
            if backend == "sqlite":
                payload["backup"] = {
                    "path": None if retained is None else retained["path"],
                    "bytes": None if retained is None else retained["bytes"],
                    "removed": list(removed_backups),
                }
            print(json.dumps(payload, sort_keys=True), file=stream)
            return
        _print_status(backend, target, state, stream=stream)
        print(f"  migration receipt: {receipt['receipt_sha256']}", file=stream)
        if retained is not None:
            print(
                f"  backup: {retained['path']} ({retained['bytes']} bytes); delete it once "
                "the migrated database is verified, or pass --keep-backups next time",
                file=stream,
            )
        for removed in removed_backups:
            print(
                f"  removed old backup: {removed['path']} ({removed['bytes']} bytes)",
                file=stream,
            )
        backup = receipt["backup"]
        backup_sha256: object | None = None
        backup_reference: object | None = None
        if isinstance(backup, dict):
            for key, value in backup.items():
                if key == "sha256":
                    backup_sha256 = value
                elif key == "reference":
                    backup_reference = value
        if backup_sha256 is not None:
            print(f"  backup sha256: {backup_sha256}", file=stream)
        if backup_reference is not None:
            print(f"  managed backup: {backup_reference}", file=stream)


def _retained_backup_summary(receipt: dict[str, object]) -> dict[str, object] | None:
    backup_value = receipt.get("backup")
    if not isinstance(backup_value, dict):
        return None
    backup = cast("dict[str, object]", backup_value)
    if backup.get("mode") != "retained":
        return None
    path_value = backup.get("path")
    if not isinstance(path_value, str):
        return None
    backup_path = Path(path_value)
    try:
        size: int | None = backup_path.stat().st_size
    except OSError:
        size = None
    return {"path": str(backup_path), "bytes": size}


@contextlib.contextmanager
def _output_stream(path: str | None) -> Iterator[TextIO]:
    """Yield a writable stream: an opened file for ``path``, else stdout."""
    if path is None:
        yield sys.stdout
        return
    refuse_database_output(path)
    handle = open(path, "w", encoding="utf-8")  # noqa: SIM115 — closed in finally below
    try:
        yield handle
    finally:
        handle.close()


class _JsonArrayStream:
    """Adapt the JSONL exporter to a streaming JSON array without buffering records."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._buffer = ""
        self._first = True
        self._stream.write("[")

    def write(self, data: str, /) -> int:
        self._buffer += data
        while "\n" in self._buffer:
            record, self._buffer = self._buffer.split("\n", 1)
            self._write_record(record)
        return len(data)

    def finish(self) -> None:
        self._write_record(self._buffer)
        self._buffer = ""
        self._stream.write("]\n")

    def _write_record(self, record: str) -> None:
        if not record.strip():
            return
        if not self._first:
            self._stream.write(",")
        self._stream.write(record)
        self._first = False


def _export(args: argparse.Namespace) -> int:
    from cayu.sessions.exports import SessionExportLimits
    from cayu.storage import migrations as schema

    overrides = {
        field: value
        for field, value in (
            ("max_bytes", getattr(args, "max_session_bytes", None)),
            ("max_record_bytes", getattr(args, "max_record_bytes", None)),
        )
        if value is not None
    }
    if args.tasks and overrides:
        raise ValueError("Session byte limits do not apply to --tasks exports.")
    limits = SessionExportLimits(**overrides)

    async def run() -> int:
        if args.tasks:
            store = _task_store(args)
            try:
                await _ensure_store_ready_for_export(store)
                with _output_stream(args.output) as stream:
                    count = await _export_tasks(
                        store, stream=stream, output_format=args.output_format
                    )
            finally:
                await store.close()
            noun = "task(s)"
        else:
            store = _session_store(args)
            try:
                await _ensure_store_ready_for_export(store)
                with _output_stream(args.output) as stream:
                    count = await _export_sessions(
                        store,
                        stream=stream,
                        output_format=args.output_format,
                        limits=limits,
                    )
            finally:
                await store.close()
            noun = "session(s)"
        print(f"exported {count} {noun}", file=sys.stderr)
        return 0

    if args.postgres is None:
        return asyncio.run(run())
    # A Postgres connection/auth failure can embed the DSN password in its
    # message; route it through the same redaction as status/migrate so the
    # secret never reaches stderr. Schema errors carry no DSN and propagate to
    # the top-level handler unchanged.
    try:
        return asyncio.run(run())
    except schema.SchemaError:
        raise
    except Exception as exc:
        _render_error(args, _sanitize(str(exc), args.postgres))
        return 1


#: ``cayu storage verify-events`` exit code when any stored event fails validation.
VERIFY_EVENTS_EXIT_INVALID = 5


def _verify_events(args: argparse.Namespace) -> int:
    """Validate stored events page by page; exit 5 when any row fails."""

    from cayu.storage._stored_event_verification import VERIFY_EVENTS_PAGE_LIMIT

    if args.after_sequence < 0:
        raise ValueError("--after-sequence must be a non-negative integer.")

    async def run() -> dict[str, Any]:
        store = _session_store(args, read_only=True)
        checked = 0
        failures: list[dict[str, Any]] = []
        after = args.after_sequence
        complete = False
        try:
            await _ensure_store_ready_for_export(store)
            while not complete:
                remaining = None if args.max_events is None else args.max_events - checked
                if remaining is not None and remaining <= 0:
                    break
                page = await store.verify_stored_events(
                    after_sequence=after,
                    limit=min(VERIFY_EVENTS_PAGE_LIMIT, remaining or VERIFY_EVENTS_PAGE_LIMIT),
                )
                checked += page.checked
                complete = page.complete
                failures.extend(asdict(failure) for failure in page.failures)
                if page.through_sequence is not None:
                    after = page.through_sequence
                if args.output_format == "table" and checked % 50_000 < page.checked:
                    print(f"checked {checked} event(s) through sequence {after}", file=sys.stderr)
        finally:
            await store.close()
        return {
            "schema_version": "1",
            "checked": checked,
            "through_sequence": after,
            "complete": complete,
            "invalid": len(failures),
            "failures": failures,
        }

    result = asyncio.run(run()) if args.postgres is None else _run_postgres(run, args)
    if result is None:
        return 1
    with _output_stream(args.output) as stream:
        if args.output_format == "json":
            stream.write(json.dumps(result, sort_keys=True) + "\n")
        else:
            state = "all events" if result["complete"] else "up to sequence"
            stream.write(
                f"checked {result['checked']} event(s), {state} {result['through_sequence']}; "
                f"{result['invalid']} failed validation\n"
            )
            for failure in result["failures"]:
                described = " ".join(
                    terminal_safe(str(failure[key]))
                    for key in ("event_type", "session_id", "error_type", "error")
                )
                stream.write(f"  sequence {failure['sequence']}: {described}\n")
            if not result["complete"]:
                stream.write(f"continue with --after-sequence {result['through_sequence']}\n")
    return VERIFY_EVENTS_EXIT_INVALID if result["failures"] else 0


def _prune_policy(args: argparse.Namespace) -> Any:
    from cayu.storage.retention import (
        ArtifactRetentionPolicy,
        EvalRetentionPolicy,
        RetentionMode,
        SessionCompactionLevel,
        SessionRetentionPolicy,
        StorageRetentionPolicy,
        WorkspaceRetentionPolicy,
    )

    targets = _prune_targets(args)
    dry_run = not args.apply
    common: dict[str, Any] = {"older_than": args.older_than, "dry_run": dry_run}
    if args.max_items is not None:
        common["max_items"] = args.max_items
    if args.max_bytes is not None:
        common["max_bytes"] = args.max_bytes
    statuses = {"statuses": frozenset(args.statuses)} if args.statuses else {}
    session_extra: dict[str, Any] = {}
    if args.compact_tool_output_min_bytes is not None:
        session_extra["compact_tool_output_min_bytes"] = args.compact_tool_output_min_bytes
    if args.compaction_level is not None:
        session_extra["compaction_level"] = SessionCompactionLevel(args.compaction_level)
    artifact_extra: dict[str, Any] = {}
    if args.artifact_min_bytes is not None:
        artifact_extra["min_size_bytes"] = args.artifact_min_bytes
    if args.artifact_target_total_bytes is not None:
        artifact_extra["target_total_bytes"] = args.artifact_target_total_bytes
    return StorageRetentionPolicy(
        sessions=(
            SessionRetentionPolicy(
                mode=RetentionMode(args.mode), **common, **statuses, **session_extra
            )
            if "sessions" in targets
            else None
        ),
        evals=EvalRetentionPolicy(**common) if "evals" in targets else None,
        artifacts=(
            ArtifactRetentionPolicy(**common, **artifact_extra) if "artifacts" in targets else None
        ),
        workspaces=(
            WorkspaceRetentionPolicy(**common, **statuses) if "workspaces" in targets else None
        ),
        dry_run=dry_run,
        protected_session_ids=frozenset(args.protected_session_ids),
        protected_eval_ids=frozenset(args.protected_eval_ids),
        protected_artifact_ids=frozenset(args.protected_artifact_ids),
    )


def _eval_store_for(session_store: Any) -> Any:
    """The eval store that shares the session store's target, as the control plane uses."""

    from cayu.storage import migrations as schema
    from cayu.storage.postgres import PostgresSessionStore
    from cayu.storage.sqlite import SQLiteSessionStore

    if isinstance(session_store, SQLiteSessionStore) and str(session_store.path) != ":memory:":
        from cayu.storage.evals_sqlite import SQLiteEvalStore

        return SQLiteEvalStore(session_store.path, schema_mode=schema.SchemaMode.VALIDATE)
    conninfo = getattr(session_store, "_conninfo", None)
    if isinstance(session_store, PostgresSessionStore) and isinstance(conninfo, str):
        from cayu.storage.evals_postgres import PostgresEvalStore

        return PostgresEvalStore(conninfo, schema_mode=schema.SchemaMode.VALIDATE)
    return None


async def _close_quietly(store: Any) -> None:
    close = getattr(store, "close", None)
    if close is not None:
        await close()


def _prune(args: argparse.Namespace) -> int:
    from cayu.runtime.storage_retention import apply_storage_retention
    from cayu.storage import migrations as schema

    if getattr(args, "vacuum", False) and not args.apply:
        raise ValueError("--vacuum requires --apply.")
    if getattr(args, "vacuum", False) and args.postgres is not None:
        raise ValueError(
            "--vacuum is only valid for SQLite. PostgreSQL reuses the space that "
            "pruning frees; see docs/storage-retention.md (`cayu guide docs/storage-retention`) "
            "for VACUUM on PostgreSQL."
        )
    policy = _prune_policy(args)
    targets = _prune_targets(args)

    async def run_with_store() -> int:
        store = _session_store(args)
        eval_store = None
        try:
            await _ensure_store_ready_for_export(store)
            if "evals" in targets:
                eval_store = _eval_store_for(store)
            report = await apply_storage_retention(
                policy, session_store=store, eval_store=eval_store
            )
        finally:
            await _close_quietly(eval_store)
            await store.close()
        vacuum = _vacuum_after_prune(args.sqlite) if getattr(args, "vacuum", False) else None
        _render_prune(args, report, vacuum=vacuum)
        return 1 if report.errors or (vacuum is not None and "error" in vacuum) else 0

    async def run_with_app() -> int:
        from cayu.cli.project import (
            _discover_configured_project,
            build_project_app,
            close_project_app,
            project_context,
        )

        project = _discover_configured_project(
            command="cayu storage prune",
            configuration_example='[tool.cayu] factory = "module:build_app"',
            explicit_target_example=None,
        )
        with project_context(project.root):
            app = build_project_app(project.factory_target, command="Storage prune")
            eval_store = _eval_store_for(app.session_store) if "evals" in targets else None
            sqlite_path = _sqlite_store_path(app.session_store)
            try:
                if getattr(args, "vacuum", False) and sqlite_path is None:
                    raise ValueError(
                        "--vacuum is only valid when the application's session store is "
                        "a file-backed SQLite database."
                    )
                report = await app.apply_storage_retention(policy, eval_store=eval_store)
            finally:
                await _close_quietly(eval_store)
                await close_project_app(app)
        vacuum = _vacuum_after_prune(sqlite_path) if getattr(args, "vacuum", False) else None
        _render_prune(args, report, vacuum=vacuum)
        return 1 if report.errors or (vacuum is not None and "error" in vacuum) else 0

    run = run_with_app if _prune_needs_app(args) else run_with_store
    if args.postgres is None:
        return asyncio.run(run())
    try:
        return asyncio.run(run())
    except schema.SchemaError:
        raise
    except Exception as exc:
        _render_error(args, _sanitize(str(exc), args.postgres))
        return 1


def _sqlite_store_path(store: Any) -> str | None:
    from cayu.storage.sqlite import SQLiteSessionStore

    if isinstance(store, SQLiteSessionStore) and str(store.path) != ":memory:":
        # Resolve inside the project context: a relative store path names a
        # file under the project root, not under the caller's directory.
        return str(Path(store.path).resolve())
    return None


def _vacuum_after_prune(path_value: str | None) -> dict[str, object]:
    """Run VACUUM on the pruned SQLite file; report its size before and after."""

    if path_value is None:  # pragma: no cover - validated before the apply
        raise ValueError("--vacuum requires a file-backed SQLite database.")
    path = Path(path_value)
    try:
        return vacuum_sqlite_database(path)
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        return {"path": str(path), "error": str(exc)}


def vacuum_sqlite_database(path: Path, *, busy_timeout_ms: int = 30_000) -> dict[str, object]:
    """``VACUUM`` a SQLite database file so freed pages return to the file system.

    VACUUM copies the live data into a temporary database in SQLite's temporary
    directory and then rewrites the file through the write-ahead log next to
    it, so it needs free space about the size of the data in each place (twice
    that when they share a file system). It holds the write lock until it
    finishes, so writers wait up to ``busy_timeout_ms``.
    """

    from cayu.storage import _disk_space as disk_space

    if not path.is_file():
        raise RuntimeError(f"SQLite database not found for VACUUM: {path}")
    before = disk_space.sqlite_file_set_bytes(path)
    connection = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=rw",
        uri=True,
        isolation_level=None,
        timeout=busy_timeout_ms / 1000,
    )
    try:
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
        free_pages = int(connection.execute("PRAGMA freelist_count").fetchone()[0])
        disk_space.require_free_space(
            disk_space.sqlite_vacuum_space_needs(path, (page_count - free_pages) * page_size),
            operation="VACUUM",
        )
        connection.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
        connection.execute("VACUUM")
        checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        checkpoint_busy = checkpoint is not None and int(checkpoint[0]) != 0
    finally:
        connection.close()
    after = disk_space.sqlite_file_set_bytes(path)
    result: dict[str, object] = {
        "path": str(path),
        "bytes_before": before,
        "bytes_after": after,
        "reclaimed_bytes": max(0, before - after),
    }
    if checkpoint_busy:
        result["note"] = "a reader kept the write-ahead log open; it shrinks at the next checkpoint"
    return result


def _render_prune(
    args: argparse.Namespace, report: Any, *, vacuum: dict[str, object] | None = None
) -> None:
    with _output_stream(args.output) as stream:
        if args.output_format == "json":
            payload = {
                "schema_version": "1",
                "backend": (
                    "application"
                    if args.sqlite is None and args.postgres is None
                    else "sqlite"
                    if args.sqlite is not None
                    else "postgres"
                ),
                "target_source": getattr(args, "target_source", "explicit"),
                "dry_run": report.dry_run,
                "totals": report.totals(),
                "reports": [item.model_dump(mode="json") for item in report.reports],
                "skipped": report.skipped,
                "errors": report.errors,
            }
            if vacuum is not None:
                payload["vacuum"] = vacuum
            print(json.dumps(payload, sort_keys=True), file=stream)
            return
        action = "would act on" if report.dry_run else "acted on"
        for target_report in report.reports:
            totals = target_report.totals()
            print(
                f"{target_report.store_kind} {target_report.mode.value} "
                f"{'dry run' if target_report.dry_run else 'apply'}: {action} "
                f"{totals['items']} item(s), {totals['bytes']} byte(s); "
                f"{totals['protected']} protected, {totals['deferred']} deferred",
                file=stream,
            )
            for item in target_report.items:
                counts = ", ".join(f"{key}={value}" for key, value in item.counts.items())
                print(f"  {item.item_id}: {item.bytes} byte(s) ({counts})", file=stream)
            for item in target_report.protected:
                reasons = ", ".join(protection.value for protection in item.protections)
                print(f"  kept {item.item_id}: {reasons}", file=stream)
            if target_report.audit_id is not None:
                print(f"  audit: {target_report.audit_id}", file=stream)
        for target, reason in report.skipped.items():
            print(f"{target}: skipped ({reason})", file=stream)
        for target, error in report.errors.items():
            print(f"{target}: failed ({error})", file=stream)
        if vacuum is not None and "error" in vacuum:
            print(f"vacuum: failed ({vacuum['error']})", file=stream)
        elif vacuum is not None:
            print(
                f"vacuum: {vacuum['path']} {vacuum['bytes_before']} -> {vacuum['bytes_after']} "
                f"byte(s), {vacuum['reclaimed_bytes']} reclaimed",
                file=stream,
            )
            if "note" in vacuum:
                print(f"  {vacuum['note']}", file=stream)


async def _export_sessions(
    store: Any, *, stream: TextIO, output_format: str, limits: SessionExportLimits | None = None
) -> int:
    from cayu.storage import jsonl_export

    if output_format == "jsonl":
        return await jsonl_export.export_sessions(store, stream=stream, limits=limits)
    adapter = _JsonArrayStream(stream)
    count = await jsonl_export.export_sessions(store, stream=adapter, limits=limits)
    adapter.finish()
    return count


async def _export_tasks(store: Any, *, stream: TextIO, output_format: str) -> int:
    from cayu.storage import jsonl_export

    if output_format == "jsonl":
        return await jsonl_export.export_tasks(store, stream=stream)
    adapter = _JsonArrayStream(stream)
    count = await jsonl_export.export_tasks(store, stream=adapter)
    adapter.finish()
    return count


def _render_error(args: argparse.Namespace, message: str) -> None:
    if getattr(args, "output_format", None) in {"json", "jsonl"}:
        print(
            json.dumps(
                {
                    "schema_version": "1",
                    "error": {"code": "STORAGE_COMMAND_FAILED", "message": message},
                },
                sort_keys=True,
            )
        )
        return
    print(f"error: {message}", file=sys.stderr)


async def _ensure_store_ready_for_export(store: Any) -> None:
    ensure_schema = getattr(store, "ensure_schema", None)
    if ensure_schema is not None:
        await ensure_schema()


def _session_store(args: argparse.Namespace, *, read_only: bool = False) -> Any:
    from cayu.runtime.public_authority import public_authority_alias_codec_from_environment
    from cayu.storage import migrations as schema

    # Export reads; validate (don't create) so it never mutates the database.
    # ``read_only`` also skips alias-key reconciliation, for pure checks.
    if args.sqlite is not None:
        from cayu.storage import SQLiteSessionStore

        return SQLiteSessionStore(
            args.sqlite,
            schema_mode=schema.SchemaMode.VALIDATE,
            public_authority_alias_codec=public_authority_alias_codec_from_environment(),
            read_only=read_only,
        )
    from cayu.storage import PostgresSessionStore

    return PostgresSessionStore(
        args.postgres,
        schema_mode=schema.SchemaMode.VALIDATE,
        public_authority_alias_codec=public_authority_alias_codec_from_environment(),
        read_only=read_only,
    )


def _task_store(args: argparse.Namespace) -> Any:
    from cayu.storage import migrations as schema

    if args.sqlite is not None:
        from cayu.storage import SQLiteTaskStore

        return SQLiteTaskStore(args.sqlite, schema_mode=schema.SchemaMode.VALIDATE)
    from cayu.storage import PostgresTaskStore

    return PostgresTaskStore(args.postgres, schema_mode=schema.SchemaMode.VALIDATE)
