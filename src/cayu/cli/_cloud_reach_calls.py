"""`cayu cloud reach calls`: the calls one of the Organization's Agents made to another under a
grant.

Cloud records each request or WebSocket its Agent router routed to an Agent with a grant's token
as its bearer, and the Organization reads them at `GET /v1/organization/reach-calls`, newest
first: the calling and called Agents with their names, the grant's kind, id and generation, who
granted it, the method and path (never its query), the status, who answered, whether the router
checked the calling pod and found the grant's caller, how long the call took and when it
started. Never a body, a header, a token or a digest.

`--application` matches either side of a call (or the Agent a case proposal is about), `--grant`
a grant's id. `--since` (24 hours back by default) and `--until` bound the window. A page holds at
most `--limit` calls (Cloud's default 100, at most 500); where more follow, Cloud answers
`next_cursor`, and the command prints the whole command that reads the next page, with the same
filters and the window as instants, so every page reads the same calls (`next_command` with
`--json`). The next command names the context and API key file this one used by their absolute
paths, even where the environment or the persisted context chose them, so it reads the same
Cloud; the variables it can't repeat (an API URL or key given by value, or, with no context,
those that find the saved login) it names, never their values. Reading needs a developer or an admin, or an API key that can read. A Cayu Cloud
older than these records answers 404, which the command says plainly
(`reach_calls_unsupported`).
"""

from __future__ import annotations

import argparse
import os
import shlex
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass_probes import _positive_whole_number
from cayu.cli._cloud_connections import _since
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_settings import _cell, _table
from cayu.cli._output import terminal_safe

PATH = "/v1/organization/reach-calls"

CALLS_UNSUPPORTED = (
    "This Cayu Cloud doesn't record the calls between its Agents: it is older than that, or "
    "its install doesn't keep them."
)
#: How wide a call's path may print; `--json` gives it whole.
_PATH_WIDTH = 40
_GRANT_KINDS = {"general": "grant", "compass": "Compass", "case_proposals": "case proposals"}


def add_calls_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    """Add `calls` to `cayu cloud reach` and return its parser."""

    calls = actions.add_parser(
        "calls",
        help="List the calls the Organization's Agents made to each other under grants.",
        description=(
            "List the calls one of the Organization's Agents made to another under a grant, "
            "newest first: when, the calling and called Agents, the grant, the method and "
            "path, the status, how long it took and whether the Agent router checked the "
            "calling Agent. Never a body, a header, a query or a token. Cayu Cloud keeps each "
            "call as long as its install keeps connections' activity, 30 days by default. "
            "Needs a developer or an admin, or an API key that can read."
        ),
    )
    calls.add_argument(
        "--application",
        help=(
            "Only calls made by or to this Agent, or proposing its cases, by its id or its name."
        ),
    )
    calls.add_argument("--grant", metavar="GRANT_ID", help="Only calls under this grant.")
    calls.add_argument(
        "--since",
        type=_since,
        metavar="DURATION|TIME",
        help=(
            "Only calls since then: a duration back from now (30m, 24h, 7d) or a time with its "
            "offset (2026-11-19T09:00:00Z). Cayu Cloud reads the 24 hours before --until, or "
            "before now, when it is left out."
        ),
    )
    calls.add_argument(
        "--until",
        type=_since,
        metavar="DURATION|TIME",
        help="Only calls before then, given as --since is.",
    )
    calls.add_argument(
        "--limit",
        type=_positive_whole_number,
        metavar="N",
        help="At most N calls a page (Cayu Cloud's default 100, at most 500).",
    )
    calls.add_argument(
        "--cursor",
        help=(
            "Go on after an earlier page, from its next_cursor, with the filters and window it "
            "printed."
        ),
    )
    return calls


def list_calls(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    application_id: str | None,
) -> dict[str, Any]:
    """A page of the Organization's calls under grants, with the command that reads the next."""

    from cayu.cli.cloud import CloudCommandError

    since, until = arguments.since, arguments.until
    if (
        since is not None
        and until is not None
        and datetime.fromisoformat(until) <= datetime.fromisoformat(since)
    ):
        raise CloudCommandError("invalid_input", "--until must be after --since.")
    query = {
        key: str(value)
        for key, value in (
            ("agent", application_id),
            ("grant", arguments.grant),
            ("since", since),
            ("until", until),
            ("limit", arguments.limit),
            ("cursor", arguments.cursor),
        )
        if value is not None
    }
    page = client.request("GET", PATH, query=query)
    items = page.get("items")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud's list of calls between Agents is invalid."
        )
    if not isinstance(page.get("next_cursor"), str):
        return {**page, "next_command": None, "next_command_relies_on": []}
    prefix, relied_on = _next_prefix(arguments)
    return {
        **page,
        "next_command": _next_command(arguments, application_id, page, prefix),
        "next_command_relies_on": relied_on,
    }


def _next_prefix(arguments: argparse.Namespace) -> tuple[list[str], list[str]]:
    """`cayu cloud` and the options that sign the next page in where this one was, whatever
    chose them: the context (given, from `CAYU_CLOUD_CONTEXT`, or the persisted one) and the API
    key file by their absolute paths, never read, and the Organization this command acted in.
    Also the names of the variables it still relies on, never their values: an API URL or key
    given by value, and, where no context is named, those that find the saved login and the
    persisted context."""

    from cayu.cli.cloud import _context_source, _selected_context_path

    words = ["cayu", "cloud"]
    context = _selected_context_path(arguments.context)
    # A persisted context gives way to CAYU_CLOUD_API_URL, which a named one would not.
    if context is not None and (
        _context_source(arguments.context) != "persisted"
        or not os.environ.get("CAYU_CLOUD_API_URL")
    ):
        words += ["--context", str(context.resolve())]
    key_file = arguments.api_key_file or os.environ.get("CAYU_CLOUD_API_KEY_FILE")
    if key_file:
        words += ["--api-key-file", str(Path(key_file).expanduser().resolve())]
    organization = getattr(arguments, "_cloud_organization", None) or getattr(
        arguments, "intended_organization", None
    )
    if organization is not None:
        words += ["--organization", str(organization)]
    found_by = ("CAYU_CLOUD_API_URL", "CAYU_CLOUD_API_KEY")
    if "--context" not in words:
        found_by += ("CAYU_CLOUD_CONFIG", "CAYU_CLOUD_AUTH", "XDG_CONFIG_HOME")
    return words, [name for name in found_by if os.environ.get(name)]


def _next_command(
    arguments: argparse.Namespace,
    application_id: str | None,
    page: Mapping[str, Any],
    prefix: Sequence[str],
) -> str:
    """The command that reads the page after ``page``: ``prefix`` (`cayu cloud` and the options
    that select this command's Cloud and Organization), the same filters and the window as the
    instants Cloud read, since a duration moves with the clock."""

    words = [*prefix, "reach", "calls"]
    for flag, value in (
        ("--application", application_id),
        ("--grant", arguments.grant),
        ("--since", page.get("since")),
        ("--until", page.get("until")),
        ("--limit", arguments.limit),
        ("--cursor", page.get("next_cursor")),
    ):
        if value is not None:
            words.extend([flag, str(value)])
    return shlex.join(words)


def calls_refused(exc: CloudApiError) -> CloudApiError | None:
    """A Cloud without the route, in words; None for Cloud's other answers, which keep their
    code and message: a structured 404, whatever its code, is Cloud's own refusal."""

    if exc.structured or not _route_missing(exc):
        return None
    return _reworded(exc, CALLS_UNSUPPORTED, category="reach_calls_unsupported")


def render_calls(result: Mapping[str, Any]) -> str:
    """The calls as a table, newest first, then the command that reads on where more follow."""

    items = result["items"]
    since, until = result.get("since"), result.get("until")
    window = "" if since is None else f" since {_cell(since)}"
    if until is not None:
        window += f" until {_cell(until)}"
    if not items:
        return f"No calls between Agents{window}."
    lines = _table(
        ("TIME", "CALLER -> AGENT", "GRANT", "REQUEST", "STATUS", "DURATION", "CHECKED"),
        [
            (
                _cell(item.get("at")),
                f"{_agent(item, 'caller')} -> {_agent(item, 'application')}",
                _grant(item),
                f"{_cell(item.get('method'))} {_cell(item.get('path'), limit=_PATH_WIDTH)}",
                _status(item),
                "-" if item.get("duration_ms") is None else f"{_cell(item['duration_ms'])} ms",
                "yes" if item.get("caller_checked") is True else "no",
            )
            for item in items
        ],
    )
    lines.extend(["", f"{len(items)} {'call' if len(items) == 1 else 'calls'}{window}."])
    command = result.get("next_command")
    if isinstance(command, str):
        lines.append(f"More calls follow: {terminal_safe(command)}")
        relied_on = result.get("next_command_relies_on")
        if relied_on:
            lines.append(
                f"It relies on {' and '.join(map(terminal_safe, relied_on))} being set as now."
            )
    return "\n".join(lines)


def _agent(item: Mapping[str, Any], side: str) -> str:
    """An Agent by its name where Cloud gave one, else its id."""

    agent_id = item.get("caller_application_id" if side == "caller" else "application_id")
    name = item.get("caller_name" if side == "caller" else "application_name")
    return _cell(name if isinstance(name, str) and name else agent_id, limit=30)


def _grant(item: Mapping[str, Any]) -> str:
    kind = item.get("grant_kind")
    shown = _GRANT_KINDS.get(kind) if isinstance(kind, str) else None
    # Whole, as --grant takes it.
    return f"{_cell(item.get('grant_id'))} ({shown or _cell(kind)})"


def _status(item: Mapping[str, Any]) -> str:
    """The status, or that the caller left first; who answered where it was the router."""

    status = item.get("status")
    shown = "left" if status is None else _cell(status)
    return f"{shown} (router)" if item.get("answered_by") == "router" else shown
