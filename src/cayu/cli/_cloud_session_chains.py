"""`cayu cloud sessions chains|chain-check --application NAME`: the event-chain hashes Cayu
Cloud keeps for an Agent's sessions, and checking the Agent against them.

Cayu Cloud reads each session's latest event-chain hash from the Agent (the hash `cayu session
verify-chain` recomputes) and keeps it where the Agent's own credentials can't write. `chains` lists what Cloud recorded
(`GET /v1/applications/{id}/session-chains`, page by page): each session, sequence and hash and
when Cloud read it, and where Cloud's reading of the Agent stands. `chain-check` asks Cloud to
have the Agent recompute each recorded point
(`GET /v1/applications/{id}/session-chains/check?session_id=S&sequence=N`) and names every
session where a point no longer matches. Every point is checked, not only each session's latest:
a point Cloud read after a rewrite matches the rewritten chain, and the points read before it
are the ones that show the rewrite.

`chain-check` exits 0 when every point matches, 5 when a session doesn't (as `cayu session
verify-chain` does), and 1 when there was nothing to check because the Agent's Cayu keeps no
chain. Both need an Organization admin.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
from typing import Any, cast
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument, render_failure
from cayu.cli._output import terminal_safe

SCHEMA_VERSION = 1
#: `chain-check`'s exit status when a session no longer matches: `cayu session verify-chain`'s.
CHAIN_BROKEN_EXIT = 5
#: Its exit status when nothing could be checked.
NOTHING_CHECKED_EXIT = 1
#: What Cloud reports for a point that still matches.
MATCHES = "matches"
#: What each outcome says, for the table.
_OUTCOMES = {
    "differs": "hash differs: rewritten and recomputed",
    "broken": "the chain breaks",
    "event_missing": "the recorded event is gone",
    "uncovered": "the chain no longer reaches back to it",
    "session_missing": "the session is gone",
    "no_chain": "the Agent's Cayu keeps no chain",
}


def add_sessions_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sessions = commands.add_parser(
        "sessions",
        help="Read the event-chain hashes Cayu Cloud keeps for an Agent's sessions.",
        description=(
            "Read the event-chain hashes Cayu Cloud keeps for an Agent's sessions, outside "
            "the Agent's database, and check the Agent against them."
        ),
    )
    actions = sessions.add_subparsers(dest="sessions_command", required=True)
    chains = actions.add_parser(
        "chains",
        description=(
            "List the event-chain hashes Cloud recorded for the Agent's sessions, in the order "
            "it recorded them, and where its reading of the Agent stands. Needs an "
            "Organization admin."
        ),
    )
    check = actions.add_parser(
        "chain-check",
        description=(
            "Have the Agent recompute each event-chain hash Cloud recorded and name every "
            "session where one no longer matches. Exits 5 when a session doesn't match and 1 "
            "when the Agent's Cayu keeps no chain. Wakes the Agent. Needs an Organization admin."
        ),
    )
    for parser, render in ((chains, render_chains), (check, render_check)):
        parser.add_argument("--application", required=True, help=APPLICATION_HELP)
        parser.add_argument("--session", help="Only this session's recorded hashes.")
        add_output_argument(parser, render, failure=render_failure)


def sessions_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    if arguments.sessions_command == "chains":
        points, pull = read_recorded(client, application_id, session_id=arguments.session)
        return {
            "operation": "sessions.chains",
            "result": {
                "schema_version": SCHEMA_VERSION,
                "application_id": application_id,
                "pull": pull,
                "items": points,
            },
        }
    return check_chains(client, application_id, session_id=arguments.session)


def _path(application_id: str) -> str:
    return f"/v1/applications/{quote(application_id, safe='')}/session-chains"


def _pages(
    client: CloudApiClient, application_id: str, session_id: str | None
) -> Iterator[Mapping[str, Any]]:
    after: int | None = None
    while True:
        query: dict[str, str] = {}
        if after is not None:
            query["after"] = str(after)
        if session_id is not None:
            query["session_id"] = session_id
        try:
            answer = client.request("GET", _path(application_id), query=query or None)
        except CloudApiError as exc:
            # The Agent was just resolved, so a 404 without one of Cloud's codes, or a 405,
            # means the route itself is missing.
            if exc.status_code == 405 or (exc.status_code == 404 and exc.code is None):
                raise CloudApiError(
                    "session_chains_unsupported",
                    "This Cayu Cloud doesn't keep Agents' session chain hashes yet.",
                    status_code=exc.status_code,
                ) from None
            raise
        yield answer
        following = answer.get("next_after")
        if following is None:
            return
        if type(following) is not int or (after is not None and following <= after):
            raise CloudApiError("api_response_invalid", "Cloud's page of chain hashes is invalid.")
        after = following


def read_recorded(
    client: CloudApiClient, application_id: str, *, session_id: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Every point Cloud recorded for the Agent (or one session), and its reading's state."""

    points: list[dict[str, Any]] = []
    pull: dict[str, Any] | None = None
    for answer in _pages(client, application_id, session_id):
        items = answer.get("items")
        if not isinstance(items, list):
            raise CloudApiError("api_response_invalid", "Cloud's page of chain hashes is invalid.")
        points.extend(_point(item) for item in items)
        state = answer.get("pull")
        pull = _pull(state) if isinstance(state, Mapping) else None
    return points, pull


def check_chains(
    client: CloudApiClient, application_id: str, *, session_id: str | None = None
) -> dict[str, Any]:
    points, pull = read_recorded(client, application_id, session_id=session_id)
    sessions: dict[str, dict[str, Any]] = {}
    seen: set[tuple[str, int]] = set()
    for point in points:
        key = (point["session_id"], point["sequence"])
        if key in seen:
            continue
        seen.add(key)
        found = client.request(
            "GET",
            f"{_path(application_id)}/check",
            query={"session_id": key[0], "sequence": str(key[1])},
        )
        outcome = found.get("outcome")
        if not isinstance(outcome, str):
            raise CloudApiError("api_response_invalid", "Cloud's chain check is invalid.")
        session = sessions.setdefault(key[0], {"session_id": key[0], "points": 0, "unmatched": []})
        session["points"] += 1
        if outcome != MATCHES:
            agent = found.get("agent") if isinstance(found.get("agent"), Mapping) else None
            session["unmatched"].append(
                {
                    "sequence": key[1],
                    "outcome": outcome,
                    "recorded_hash": point["chain_hash"],
                    "agent_hash": None if agent is None else agent.get("chain_hash"),
                    "broken": None if agent is None else agent.get("broken"),
                }
            )
    unmatched = [session for session in sessions.values() if session["unmatched"]]
    no_chain = not points and pull is not None and pull.get("state") == "no_chain"
    result: dict[str, Any] = {
        "operation": "sessions.chain-check",
        "result": {
            "schema_version": SCHEMA_VERSION,
            "application_id": application_id,
            "pull": pull,
            "checked_points": len(seen),
            "checked_sessions": len(sessions),
            "no_chain": no_chain,
            "unmatched": unmatched,
        },
    }
    if unmatched:
        result["_exit_status"] = CHAIN_BROKEN_EXIT
    elif no_chain:
        result["_exit_status"] = NOTHING_CHECKED_EXIT
    return result


def _point(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise CloudApiError("api_response_invalid", "Cloud's chain hash is invalid.")
    value = cast("Mapping[str, Any]", value)
    session_id, sequence, chain_hash = (
        value.get("session_id"),
        value.get("sequence"),
        value.get("chain_hash"),
    )
    if (
        not isinstance(session_id, str)
        or type(sequence) is not int
        or not isinstance(chain_hash, str)
    ):
        raise CloudApiError("api_response_invalid", "Cloud's chain hash is invalid.")
    recorded_at = value.get("recorded_at")
    return {
        "session_id": session_id,
        "sequence": sequence,
        "chain_hash": chain_hash,
        "recorded_at": recorded_at if isinstance(recorded_at, str) else None,
    }


def _pull(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.get(key) if isinstance(value.get(key), str | bool) else None
        for key in ("state", "has_more", "error", "attempted_at", "read_at")
    }


def _pull_text(pull: Mapping[str, Any] | None) -> str:
    if pull is None:
        return "Cloud hasn't read this Agent's chain yet."
    if pull.get("state") == "no_chain":
        return "The Agent's Cayu keeps no event chain, so Cloud records nothing for it."
    parts = [f"Cloud last read the Agent's chain at {pull.get('read_at') or 'never'}"]
    if pull.get("has_more"):
        parts.append("with more still to read")
    if pull.get("error"):
        parts.append(f"and its latest try failed ({terminal_safe(str(pull['error']))})")
    return " ".join(parts) + "."


def render_chains(output: Mapping[str, Any]) -> str:
    result = output["result"]
    lines = [f"Event-chain hashes Cayu Cloud keeps for {terminal_safe(result['application_id'])}"]
    lines.append(f"  {_pull_text(result['pull'])}")
    for item in result["items"]:
        lines.append(
            f"  {terminal_safe(item['session_id'])}  #{item['sequence']}  "
            f"{terminal_safe(item['chain_hash'][:16])}…  {item['recorded_at'] or '-'}"
        )
    if not result["items"]:
        lines.append("  None recorded.")
    return "\n".join(lines)


def render_check(output: Mapping[str, Any]) -> str:
    result = output["result"]
    application = terminal_safe(result["application_id"])
    if result["no_chain"]:
        return (
            f"Nothing to check for {application}: its Cayu keeps no event chain. Deploy it on a "
            "Cayu that does, and Cloud records its sessions' hashes from then on."
        )
    head = (
        f"Checked {result['checked_points']} recorded points in "
        f"{result['checked_sessions']} sessions of {application}"
    )
    if not result["unmatched"]:
        return f"{head}: every one matches."
    lines = [f"{head}. These sessions no longer match what Cloud recorded:"]
    for session in result["unmatched"]:
        lines.append(f"  {terminal_safe(session['session_id'])}")
        for point in session["unmatched"]:
            reason = _OUTCOMES.get(point["outcome"], terminal_safe(str(point["outcome"])))
            lines.append(f"    at #{point['sequence']}: {reason}")
    return "\n".join(lines)
