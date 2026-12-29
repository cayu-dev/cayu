"""What the commands that erase text for good share: their options, the question before, what
they say about old copies, ``--vacuum``, and how they fail.

What is shown goes to stderr and the result to stdout, so ``--json`` output is one document.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from cayu.cli._output import OutputIsDatabase, output_destination, terminal_safe

if TYPE_CHECKING:
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli.store_targets import SessionStoreTarget

AGENT_OLD_COPIES = (
    "Old copies may still be in the agent's database files until the database is "
    "rewritten (SQLite's VACUUM, PostgreSQL's VACUUM FULL), and in its logs and backups."
)


class _Closes(Protocol):
    def close(self) -> None: ...


_Target = TypeVar("_Target", bound=_Closes)


def add_erasure_options(parser: argparse.ArgumentParser, *, what: str) -> None:
    """``--vacuum``, ``--dry-run`` or ``--yes``, and where to erase. ``what`` is what the
    question asks to type."""

    from cayu.cli._control_plane_actions import add_action_target_options
    from cayu.cli._knowledge_flags import _add_local_store_options

    parser.add_argument(
        "--vacuum",
        action="store_true",
        help=(
            "With --sqlite: rewrite the database's file afterwards, so that no old copy of the "
            "text stays in it. Writers wait while it runs, and it needs free space for a copy "
            "of the data. When everything is already erased it only does this."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Show what would go and stay; change nothing."
    )
    mode.add_argument("--yes", action="store_true", help=f"Don't ask for {what}.")
    add_action_target_options(parser)
    _add_local_store_options(parser)


def open_erasure_target(
    args: argparse.Namespace,
) -> CayuApi | SessionStoreTarget:
    """The running agent's API, or the local database that ``args`` names."""

    from cayu.cli._control_plane_actions import open_action_api
    from cayu.cli.store_targets import resolve_session_store_target

    if args.vacuum and args.sqlite is None:
        raise ValueError(
            "--vacuum rewrites a local SQLite file, so it needs --sqlite. Nothing was erased."
        )
    if args.vacuum and args.dry_run:
        raise ValueError("--vacuum rewrites the file, which --dry-run can't show.")
    if args.sqlite is None and args.postgres is None:
        return open_action_api(args)
    if args.server_url is not None or args.application is not None:
        raise ValueError(
            "--sqlite and --postgres name a local store; they can't be combined with "
            "--server-url or --application."
        )
    return resolve_session_store_target(sqlite=args.sqlite, postgres=args.postgres)


def local_old_copies(target: SessionStoreTarget) -> str:
    if target.postgres_dsn is None:
        return (
            "Old copies may still be in the database's file; run this again with --vacuum to "
            "rewrite it. Its backups keep theirs."
        )
    return (
        "Old copies may still be in the database's files until its tables are "
        "rewritten (VACUUM FULL), and in its write-ahead log, replicas and backups."
    )


def vacuum_local_file(
    target: SessionStoreTarget, *, first: Callable[[], None] | None = None
) -> dict[str, Any]:
    """Rewrite the SQLite file, after ``first``. An ``error`` or ``note`` says that old copies
    can remain."""

    from cayu.cli.storage import _vacuum_after_prune

    path = str(target.sqlite_path)
    try:
        if first is not None:
            first()
        return _vacuum_after_prune(path)
    except Exception as exc:
        # Whatever fails here, the text is erased already, so its result is still due.
        return {"path": path, "error": str(exc)}


def with_vacuum(result: dict[str, Any], vacuum: dict[str, Any]) -> dict[str, Any]:
    remains = "error" in vacuum or "note" in vacuum
    return {**result, "vacuum": vacuum, "old_copies_may_remain": remains}


def said_of_old_copies(said: str, result: dict[str, Any], old_copies: str) -> str:
    """``said``, with where old copies of what is erased may still be."""

    vacuum = result.get("vacuum")
    if vacuum is None:
        return f"{said} {old_copies}" if result["old_copies_may_remain"] else said
    trouble = vacuum.get("error") or vacuum.get("note")
    if trouble is None:
        return (
            f"{said} The database's file is rewritten without old copies; its backups keep theirs."
        )
    return (
        f"{said} Old copies may still be in the database's file, which could not be fully "
        f"rewritten: {trouble}. Stop what has the database open and run this again with --vacuum."
    )


def confirm_erasure(
    args: argparse.Namespace, described: list[str], expected: str, *, what: str
) -> None:
    """Show what goes and, without ``--yes``, ask to type ``expected``."""

    for line in described:
        print(terminal_safe(line), file=sys.stderr)
    if args.yes:
        return
    if not sys.stdin.isatty():
        raise ValueError(
            "There is no terminal to ask on; nothing was erased. Read what goes with --dry-run, "
            "then pass --yes."
        )
    print(f"Type {what} to erase: ", end="", file=sys.stderr, flush=True)
    # Exactly: a space at the end of a prefix decides what it matches.
    if sys.stdin.readline().rstrip("\r\n") != expected:
        raise ValueError(f"That isn't {what}; nothing was erased.")


def print_erasure(
    args: argparse.Namespace,
    schema_version: str,
    key: str,
    value: dict[str, Any],
    lines: Callable[[], list[str]],
) -> None:
    if args.output_format == "json":
        payload = {"schema_version": schema_version, key: value}
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        for line in lines():
            print(terminal_safe(line))


def run_erasure(
    args: argparse.Namespace,
    *,
    open_target: Callable[[], _Target],
    run: Callable[[_Target], int],
    schema_version: str,
    unknown: str,
    again: str,
) -> int:
    """Run an erasure and report what fails. ``unknown`` is said when the answer to it was
    lost; ``again`` is the advice when the result couldn't be written."""

    from cayu.cli._cloud_agent_api import CayuApiError
    from cayu.cli._control_plane_actions import _output_aliases_input
    from cayu.cli.session import _safe_error

    target = None
    try:
        if _output_aliases_input(args):
            print("error: output must not refer to an input file.", file=sys.stderr)
            return 1
        with output_destination(args.output, database=args.sqlite):
            try:
                target = open_target()
                return run(target)
            except OSError:
                raise
            except Exception as exc:
                # Drivers and SQLite raise types of their own.
                error: dict[str, Any] = {}
                message = _safe_error(str(exc), args.postgres)
                if isinstance(exc, CayuApiError):
                    error = {"category": exc.category}
                    if exc.category == "outcome_unknown":
                        message = unknown
                    elif exc.detail:
                        message = exc.detail
                if args.output_format == "json":
                    payload = {
                        "schema_version": schema_version,
                        "error": {"message": message, **error},
                    }
                    print(json.dumps(payload, ensure_ascii=False))
                else:
                    print(f"error: {terminal_safe(message)}", file=sys.stderr)
                return 1
    except OutputIsDatabase as exc:
        print(f"error: {terminal_safe(str(exc))}; nothing was erased.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {terminal_safe(str(exc))}; {again}.", file=sys.stderr)
        return 1
    finally:
        if target is not None:
            target.close()
