"""``cayu storage watchers``: the event watchers a database knows, and forgetting one.

Storage retention keeps a session while a known watcher still waits for one of its events.
A watcher that was removed from the application waits for ever, until it is forgotten here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, TextIO

from cayu.cli._output import add_output_options, output_destination, terminal_safe


def add_watchers_parser(inner: Any) -> None:
    watchers = inner.add_parser(
        "watchers",
        help="List event watchers and how far they are, or forget one that is gone.",
        description=(
            "List the event watchers this database knows: the last event each one is done "
            "with, when its state was last updated, what it still has pending, and the queries "
            "it is known by. Versions of the application that differ only in `since`, `until` "
            "or `before_sequence` share one query. "
            "`cayu storage prune` keeps every session with a later event that one of them "
            "matches. Without --sqlite or "
            "--postgres, the target resolves from CAYU_DATABASE_URL, then "
            "[tool.cayu.session_store]."
        ),
    )
    target = watchers.add_mutually_exclusive_group()
    target.add_argument("--sqlite", metavar="PATH", help="Path to a SQLite database file.")
    target.add_argument(
        "--postgres",
        metavar="DSN",
        help="Postgres connection string. Prefer CAYU_DATABASE_URL.",
    )
    watchers.add_argument(
        "--forget",
        metavar="NAME",
        help=(
            "Remove this watcher with its position and dead letters, so nothing is kept for it "
            "any more. Take it out of the application and restart that first: a process that "
            "still runs it adds it again at its next pass and delivers every stored event that "
            "matches once more, from the first. Refused while it delivers an event."
        ),
    )
    watchers.add_argument(
        "--query",
        metavar="ID",
        help=(
            "With --forget, remove only this query of the watcher and keep the rest. It takes two "
            "runs. This one only marks the query and prints the mark: the query still protects "
            "its events, and each process that uses it registers it again at its next pass."
        ),
    )
    watchers.add_argument(
        "--confirm",
        metavar="MARK",
        help=(
            "With --query, remove the query that was marked, and keep what was registered since. "
            "Wait until every version you still use, also one that runs on a schedule, has had "
            "a pass that began after the mark, wasn't stopped and reported no error."
        ),
    )
    add_output_options(watchers)


def run_watchers(args: argparse.Namespace) -> int:
    from cayu.storage.migrations import SchemaError

    if args.query is not None and args.forget is None:
        raise ValueError("--query needs --forget NAME.")
    if args.confirm is not None and args.query is None:
        raise ValueError("--confirm needs --query ID.")
    _refuse_output_over_database(args)
    # Opened first: a path that can't be written changes nothing in the database.
    with output_destination(args.output) as stream:
        try:
            return _run_watchers(args, stream)
        except (SchemaError, OSError, RuntimeError, ValueError):
            raise
        except Exception as exc:  # A database driver's own, for the caller to report.
            raise RuntimeError(str(exc) or type(exc).__name__) from exc


def _refuse_output_over_database(args: argparse.Namespace) -> None:
    from cayu.cli.storage import _paths_alias

    if args.sqlite is None or args.output is None:
        return
    database = Path(args.sqlite).resolve()
    if any(
        _paths_alias(Path(args.output), Path(f"{database}{suffix}"))
        for suffix in ("", "-wal", "-shm", "-journal")
    ):
        raise ValueError("--output must not be the database or one of its files.")


def _run_watchers(args: argparse.Namespace, stream: TextIO) -> int:
    async def read() -> tuple[bool, str | None, list[dict[str, Any]]]:
        store = _watcher_store(args)
        try:
            done, mark = False, None
            if args.query is not None:
                entry = await store.forget_watcher_query(
                    args.forget, args.query, confirm=args.confirm
                )
                done, mark = entry is not None, None if entry is None else entry.forget_mark
            elif args.forget is not None:
                done = await store.forget_watcher(args.forget)
            states = await store.list_watchers()
        finally:
            await store.close()
        return (
            done,
            mark,
            [
                {
                    "name": state.watcher_name,
                    "cursor": state.cursor_sequence,
                    "updated_at": state.updated_at.isoformat(timespec="seconds"),
                    "status": state.delivery_status,
                    "pending_event": state.pending_event_sequence,
                    "last_error": state.last_error,
                    "dead_lettered": state.dead_lettered_count,
                    # Null when none is known: retention then keeps every session with a later event.
                    "queries": None
                    if state.queries is None
                    else [
                        {
                            "id": item.query_id,
                            "registered_at": item.registered_at.isoformat(timespec="seconds"),
                            "forget_mark": item.forget_mark,
                            "forget_asked_at": None
                            if item.forget_asked_at is None
                            else item.forget_asked_at.isoformat(timespec="seconds"),
                            "query": item.query,
                        }
                        for item in state.queries
                    ],
                }
                for state in states
            ],
        )

    done, mark, watchers = asyncio.run(read())
    if args.forget is not None and not done:
        query = "" if args.query is None else f" with a query {args.query!r}"
        marked = "" if args.confirm is None else f" marked {args.confirm!r}"
        raise ValueError(f"No event watcher named {args.forget!r}{query}{marked} is known here.")
    asked = args.query is not None and args.confirm is None
    if args.output_format == "json":
        document: dict[str, Any] = {"watchers": watchers}
        if args.forget is not None:
            key = "forget_asked" if asked else "forgotten"
            document[key] = args.forget
            document[f"{key}_query"] = args.query
            if asked:
                document["confirm"] = mark
        print(json.dumps(document, indent=2, sort_keys=True), file=stream)
        return 0
    if args.forget is not None:
        query = "" if args.query is None else f"query {terminal_safe(args.query)} of "
        named = f"{query}{terminal_safe(args.forget)}"
        print(
            f"Marked {named}. It still protects its events. Once every version you still use "
            "has had a pass that began after this, remove it with the same command and "
            f"--confirm {mark}"
            if asked
            else f"Forgot {named}.",
            file=stream,
        )
    if not watchers:
        print("No event watchers are known.", file=stream)
    for watcher in watchers:
        pending = watcher["pending_event"]
        print(
            f"{terminal_safe(watcher['name'])}  at event {watcher['cursor']}, state updated {watcher['updated_at']}"
            + ("" if pending is None else f"  event {pending} {watcher['status']}")
            + ("  query not known" if watcher["queries"] is None else ""),
            file=stream,
        )
        for item in watcher["queries"] or ():
            filters = terminal_safe(json.dumps(item["query"], sort_keys=True))
            marked = f"  marked {item['forget_mark']}" if item["forget_mark"] else ""
            print(
                f"  query {item['id']} registered {item['registered_at']}{marked}  {filters}",
                file=stream,
            )
    return 0


def _watcher_store(args: argparse.Namespace) -> Any:
    from cayu.storage import migrations as schema

    if args.sqlite is not None:
        from cayu.storage import SQLiteEventWatcherStore

        return SQLiteEventWatcherStore(args.sqlite, schema_mode=schema.SchemaMode.VALIDATE)
    from cayu.storage import PostgresEventWatcherStore

    return PostgresEventWatcherStore(args.postgres, schema_mode=schema.SchemaMode.VALIDATE)
