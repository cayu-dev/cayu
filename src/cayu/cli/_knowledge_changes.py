"""`cayu knowledge changed KIND REFERENCE`: say a source changed and recheck what rests on it.

It runs ``cayu.knowledge.on_change.recheck_knowledge_on_change`` on a local store
(``--sqlite``/``--postgres`` with the application's checks, ``--checks MODULE:ATTR``) or
through a running agent's or Cayu Cloud Agent's ``POST /knowledge/changed``, which uses the
checks the application registered.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from cayu.cli._output import add_output_options, output_destination, print_table, terminal_safe

SCHEMA_VERSION = "1"


def add_knowledge_change_parser(commands: Any) -> None:
    from cayu.cli._cloud_agent_api import add_wake_options
    from cayu.cli._cloud_reference import APPLICATION_HELP
    from cayu.cli._read_targets import _positive_seconds
    from cayu.cli.diagnostics import DEFAULT_AUTHORIZATION_ENV, DEFAULT_SERVER_URL

    parser = commands.add_parser(
        "changed",
        help="Say a source changed, and recheck the knowledge that rests on it now.",
        description=(
            "Recheck the current entries whose basis names KIND and REFERENCE with the "
            "application's registered checks, whatever their freshness: still correct "
            "records a confirmation, wrong raises a flag, can't tell is counted. With "
            "--fingerprint, an entry already confirmed at that fingerprint isn't checked. "
            "No entry is started after --deadline-seconds; when it stops early it prints "
            "resume_after, to pass back as --after. On a local store (--sqlite, --postgres) "
            "--checks names the application's KnowledgeChecks; on an agent (--server-url, "
            "--application) its own checks run, and it needs full access."
        ),
    )
    parser.add_argument("kind", help="The source's kind, as its basis items name it.")
    parser.add_argument("reference", help="The source's reference, as its basis items name it.")
    parser.add_argument("--fingerprint", help="The source's new fingerprint, when it has one.")
    parser.add_argument(
        "--deadline-seconds",
        type=_positive_seconds,
        required=True,
        metavar="SECONDS",
        help="Start no entry after this long.",
    )
    parser.add_argument("--namespace", help="Only entries in this namespace.")
    parser.add_argument("--after", metavar="CURSOR", help="Go on from an earlier resume_after.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--sqlite", metavar="PATH", help="Recheck in this SQLite database.")
    target.add_argument("--postgres", metavar="DSN", help="Recheck in this Postgres database.")
    target.add_argument(
        "--server-url", help=f"Running server mount URL (default: {DEFAULT_SERVER_URL})."
    )
    target.add_argument("--application", help=APPLICATION_HELP)
    parser.add_argument(
        "--checks",
        metavar="MODULE:ATTR",
        help=(
            "With --sqlite or --postgres: the application's KnowledgeChecks, or a function "
            "without arguments that returns them."
        ),
    )
    parser.add_argument("--context", type=Path, help="Cloud context file (with --application).")
    parser.add_argument(
        "--authorization-env",
        default=DEFAULT_AUTHORIZATION_ENV,
        help="Environment variable holding the complete Authorization header.",
    )
    parser.add_argument("--timeout-seconds", type=_positive_seconds, default=30.0)
    add_wake_options(parser)
    add_output_options(parser, formats=("table", "json"), default="table")


def run_knowledge_changed(args: argparse.Namespace) -> int:
    try:
        # Opened first: a path that can't be written costs no recheck.
        with output_destination(args.output, database=args.sqlite):
            return _recheck(args)
    except OSError as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 1


def _recheck(args: argparse.Namespace) -> int:
    from cayu.cli._cloud_agent_api import CayuApiError

    try:
        local = args.sqlite is not None or args.postgres is not None
        if local != (args.checks is not None):
            raise ValueError("--checks goes with --sqlite or --postgres, and they need it.")
        if local:
            source, report = asyncio.run(_run_local(args))
        else:
            source, report = _run_remote(args)
    except (CayuApiError, ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        if args.output_format == "json":
            print(json.dumps({"schema_version": SCHEMA_VERSION, "error": {"message": message}}))
        else:
            print(f"error: {terminal_safe(message)}", file=sys.stderr)
        return 1
    return _print(args, {"schema_version": SCHEMA_VERSION, "source": source, "result": report})


def _body(args: argparse.Namespace) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kind": args.kind,
        "reference": args.reference,
        "deadline_seconds": args.deadline_seconds,
    }
    for name in ("fingerprint", "namespace", "after"):
        value = getattr(args, name)
        if value is not None:
            body[name] = value
    return body


def _run_remote(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    from cayu.cli._cloud_agent_api import CayuApiError
    from cayu.cli._control_plane_actions import action_server_url, open_action_api
    from cayu.cli.session import _redact_sensitive
    from cayu.knowledge.checks import MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS

    # No entry starts after the deadline, and one started just before it runs for at most
    # the longest check timeout a registry allows.
    args.timeout_seconds = max(
        args.timeout_seconds, args.deadline_seconds + MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS
    )
    api = open_action_api(args)
    try:
        try:
            result = api.post("/knowledge/changed", _body(args), resource="knowledge")
        except CayuApiError as exc:
            if exc.category == "unsupported":
                raise CayuApiError(
                    "unsupported",
                    f"{api.description} runs a Cayu without the on-change recheck; deploy it "
                    "with a newer Cayu.",
                ) from None
            raise
    finally:
        api.close()
    if not isinstance(result, dict) or type(result.get("checks_registered")) is not bool:
        raise CayuApiError("not_cayu", "The agent returned an invalid recheck answer.")
    source = (
        {"kind": "cayu_cloud", "application": args.application}
        if args.application is not None
        else {"kind": "server", "url": action_server_url(args)}
    )
    return source, _redact_sensitive(result)


def _load_checks(target: str) -> Any:
    from cayu.cli._targets import load_target
    from cayu.knowledge.checks import KnowledgeChecks

    loaded = load_target(target, label="--checks", normalize_errors=True)
    if callable(loaded) and not isinstance(loaded, KnowledgeChecks):
        loaded = loaded()
    if inspect.isawaitable(loaded):
        raise TypeError("--checks must give KnowledgeChecks, not an awaitable.")
    if not isinstance(loaded, KnowledgeChecks):
        raise TypeError(f"--checks must give KnowledgeChecks, not {type(loaded).__name__}.")
    return loaded


async def _run_local(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    from cayu.knowledge.on_change import recheck_knowledge_on_change
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.storage import migrations as schema

    checks = _load_checks(args.checks)
    scope = KnowledgeAccessScope.privileged()
    knowledge: Any
    notices: Any
    if args.sqlite is not None:
        path = Path(args.sqlite)
        if not path.is_file():
            raise ValueError(f"No SQLite database exists at {path}.")
        from cayu.storage import SQLiteKnowledgeStore
        from cayu.storage.notices_sqlite import SQLiteNoticeStore

        knowledge = SQLiteKnowledgeStore(
            path, schema_mode=schema.SchemaMode.VALIDATE, access_scope=scope
        )
        source: dict[str, Any] = {"kind": "sqlite", "path": str(path)}
        try:
            notices = SQLiteNoticeStore(str(path), schema_mode=schema.SchemaMode.VALIDATE)
        except BaseException:
            await knowledge.close()
            raise
    else:
        from cayu.storage import PostgresKnowledgeStore
        from cayu.storage.notices_postgres import PostgresNoticeStore

        knowledge = PostgresKnowledgeStore(
            args.postgres, schema_mode=schema.SchemaMode.VALIDATE, access_scope=scope
        )
        source = {"kind": "postgres"}
        try:
            notices = PostgresNoticeStore(args.postgres, schema_mode=schema.SchemaMode.VALIDATE)
        except BaseException:
            await knowledge.close()
            raise
    try:
        report = await recheck_knowledge_on_change(
            checks,
            knowledge,
            notices,
            kind=args.kind,
            reference=args.reference,
            fingerprint=args.fingerprint,
            access_scope=scope,
            namespace=args.namespace,
            deadline_seconds=args.deadline_seconds,
            after=args.after,
        )
    finally:
        await notices.close()
        await knowledge.close()
    return source, report.as_dict()


def _print(args: argparse.Namespace, payload: dict[str, Any]) -> int:
    from cayu.cli.session import _redact_sensitive

    if args.output_format == "json":
        print(json.dumps(_redact_sensitive(payload), ensure_ascii=False, sort_keys=True))
        return 0
    result = payload["result"]
    if not result.get("checks_registered"):
        print("No knowledge checks are registered; nothing was rechecked.")
        return 0
    fields = (
        "resting",
        "checked",
        "confirmed",
        "flagged",
        "cannot_tell",
        "already_current",
        "skipped",
        "replaced",
        "not_reached",
    )
    print_table(("field", "value"), [{"field": name, "value": result.get(name)} for name in fields])
    if result.get("resume_after"):
        print(
            "Stopped at the deadline; go on with --after "
            + terminal_safe(str(result["resume_after"]))
        )
    return 0
