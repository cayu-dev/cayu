"""`cayu knowledge outcomes`: report that work was rejected, and read an entry's outcomes.

- ``cayu knowledge outcomes report --session ID --key KEY`` records that the work a session
  did was rejected or corrected, through a running agent or Cayu Cloud Agent;
- ``cayu knowledge outcomes list ENTRY_ID`` lists the outcomes recorded against an entry,
  from a local store (read-only) or the agent.

The application's ``RejectedWorkFlags`` decides how many separate outcomes flag a revision
(``cayu.knowledge.outcomes``).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any
from urllib.parse import quote

from cayu.cli._output import (
    add_output_options,
    output_destination,
    print_table,
    terminal_safe,
)
from cayu.cli._read_targets import ReadTarget, add_read_target_options, run_read_command

SCHEMA_VERSION = "1"


def add_knowledge_outcome_parsers(commands: Any) -> None:
    """Register ``outcomes report`` and ``outcomes list`` under ``cayu knowledge``."""

    from cayu.cli._control_plane_actions import add_action_target_options
    from cayu.cli.knowledge import _revision

    outcomes = commands.add_parser(
        "outcomes",
        help="Report rejected work that relied on knowledge, and list an entry's outcomes.",
        description=(
            "An outcome says the work a session did was rejected or corrected. It counts "
            "against the knowledge revisions the work relied on, and the application's rule "
            "flags a revision once enough separate outcomes rejected work that used it."
        ),
    )
    commands_ = outcomes.add_subparsers(dest="outcomes_command", required=True)

    report = commands_.add_parser(
        "report",
        help="Record that the work a session did was rejected or corrected.",
        description=(
            "Record an outcome on the session that did the work. --key says what makes it "
            "one outcome: reports with the same key count once. By default it counts against "
            "every revision the session was shown; --entry names them instead. Goes through "
            "the running agent and needs full access. Prints the outcome as JSON."
        ),
    )
    report.add_argument("--session", required=True, metavar="SESSION_ID")
    report.add_argument("--key", required=True, help="What makes this one separate outcome.")
    report.add_argument(
        "--kind", default="rejected", help="The application's code for it (default: rejected)."
    )
    report.add_argument(
        "--entry",
        action="append",
        default=[],
        type=_ref,
        metavar="ENTRY_ID@REVISION",
        help="A revision the work relied on; repeat for several.",
    )
    report.add_argument("--evidence", help="What happened, shown on the flag it raises.")
    report.add_argument(
        "--shown",
        action="append",
        choices=("text", "preview", "listed"),
        help=(
            "Without --entry, count revisions the session was shown this way; repeat for "
            "several (default: text and preview, so a revision only listed doesn't count)."
        ),
    )
    add_action_target_options(report, output_format="json")

    listing = commands_.add_parser(
        "list",
        help="List the outcomes recorded against an entry, oldest first.",
        description=(
            "List the retained outcomes on an entry: when, which session, the key and kind, "
            "the revisions it counted against and its evidence."
        ),
    )
    listing.add_argument("entry_id")
    listing.add_argument("--revision", type=_revision, help="Only outcomes on this revision.")
    add_read_target_options(listing)
    add_output_options(listing, formats=("table", "json"), default="table")


def run_knowledge_outcomes(args: argparse.Namespace) -> int:
    if args.outcomes_command == "report":
        try:
            with output_destination(args.output):
                return _report(args)
        except OSError as exc:
            print(f"error: could not write output: {terminal_safe(str(exc))}", file=sys.stderr)
            return 1
    return run_read_command(
        args, _list, error_code="KNOWLEDGE_OUTCOMES_FAILED", schema_version=SCHEMA_VERSION
    )


def _ref(value: str) -> dict[str, Any]:
    from cayu.cli.knowledge import _revision

    entry_id, _, revision = value.rpartition("@")
    if not entry_id.strip():
        raise argparse.ArgumentTypeError("must be ENTRY_ID@REVISION")
    return {"entry_id": entry_id, "revision": _revision(revision)}


def _report(args: argparse.Namespace) -> int:
    from cayu.cli._cloud_agent_api import CayuApiError
    from cayu.cli._control_plane_actions import open_action_api
    from cayu.cli.session import _redact_sensitive

    body: dict[str, Any] = {"session_id": args.session, "key": args.key, "kind": args.kind}
    if args.entry:
        body["refs"] = args.entry
    if args.evidence is not None:
        body["evidence"] = args.evidence
    if args.shown:
        body["shown"] = sorted(set(args.shown))
    api = None
    try:
        api = open_action_api(args)
        result = api.mutate("/knowledge/outcomes", body, resource="knowledge outcome")
        if not isinstance(result, dict) or not isinstance(result.get("outcome"), dict):
            raise CayuApiError("outcome_unknown", "The report returned an unusable receipt.")
        payload = {"schema_version": SCHEMA_VERSION, **_redact_sensitive(result)}
        api.ensure_safe_output(payload)
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    except (CayuApiError, ValueError, TypeError, OSError) as exc:
        if isinstance(exc, CayuApiError) and exc.status_code == 404 and exc.detail == "Not Found":
            message = "The agent runs a Cayu without knowledge outcomes."
        elif isinstance(exc, CayuApiError) and exc.detail:
            message = f"Server refused the report ({exc.category}): {exc.detail}"
        else:
            message = str(exc)
        print(f"error: {terminal_safe(message)}", file=sys.stderr)
        return 1
    finally:
        if api is not None:
            api.close()


async def _list(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu.cli.session import _redact_sensitive

    if target.store is not None:
        body = await _list_local(args, target)
    else:
        body = _list_remote(args, target)
    if args.output_format == "json":
        payload = {"schema_version": SCHEMA_VERSION, **body}
        print(json.dumps(_redact_sensitive(payload), ensure_ascii=False, sort_keys=True))
        return 0
    rows = _redact_sensitive(body["outcomes"])
    if not rows:
        print("No outcomes recorded against this entry.")
        return 0
    print_table(
        ("reported_at", "session_id", "kind", "key", "revisions", "evidence"),
        [
            {
                **row,
                "revisions": ", ".join(
                    str(ref.get("revision"))
                    for ref in row.get("refs") or []
                    if ref.get("entry_id") == args.entry_id
                ),
            }
            for row in rows
        ],
    )
    return 0


async def _list_local(args: argparse.Namespace, target: ReadTarget) -> dict[str, Any]:
    from cayu.cli._task_readers import _session_store
    from cayu.knowledge.outcomes import knowledge_outcomes
    from cayu.knowledge.records import KnowledgeRevisionRef

    assert target.store is not None
    sessions = _session_store(target.store)
    try:
        found = await knowledge_outcomes(sessions, entry_id=args.entry_id)
    finally:
        close = getattr(sessions, "close", None)
        if close is not None:
            await close()
    if args.revision is not None:
        ref = KnowledgeRevisionRef(entry_id=args.entry_id, revision=args.revision)
        found = [outcome for outcome in found if ref in outcome.refs]
    return {
        "entry_id": args.entry_id,
        "outcomes": [outcome.model_dump(mode="json") for outcome in found],
    }


def _list_remote(args: argparse.Namespace, target: ReadTarget) -> dict[str, Any]:
    from cayu.cli._cloud_agent_api import CayuApiError

    api = _api(target)
    try:
        query = None if args.revision is None else {"revision": str(args.revision)}
        body = api.get(
            f"/knowledge/{quote(args.entry_id, safe='')}/outcomes",
            query=query,
            resource="knowledge outcomes",
        )
    finally:
        api.close()
    if not isinstance(body, dict) or not isinstance(body.get("outcomes"), list):
        raise CayuApiError("not_cayu", "The agent returned an invalid knowledge outcome answer.")
    return body


def _api(target: ReadTarget) -> Any:
    if target.server_url is not None:
        from cayu.cli._cloud_agent_api import CayuApi
        from cayu.cli.diagnostics import read_authorization

        return CayuApi(
            target.server_url,
            authorization=read_authorization(target.authorization_env),
            timeout_seconds=target.timeout_seconds,
        )
    assert target.application is not None
    from cayu.cli._cloud_agent_api import open_cloud_agent_api

    return open_cloud_agent_api(
        target.application,
        context=target.context,
        timeout_seconds=target.timeout_seconds,
        wake_timeout_seconds=target.wake_timeout_seconds,
        offers_wake_option=True,
    )
