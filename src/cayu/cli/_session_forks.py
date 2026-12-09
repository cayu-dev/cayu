"""``cayu session forks``: a source session's direct forks, side by side."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cayu.budgets.pricing import PriceBook
    from cayu.cli._session_reader import SessionReader

TABLE_HEADERS = (
    "session_id",
    "status",
    "agent",
    "model",
    "fork_point",
    "workspace_lineage",
    "model_calls",
    "input_tokens",
    "output_tokens",
    "cost",
    "workspace_delta",
    "paths",
    "verification",
)


# `cayu.sessions.fork_comparison.MAX_COMPARED_FORKS`, written out so building the parser
# does not import the comparison; a test keeps them equal.
HELP_MAX_COMPARED_FORKS = 200


def add_session_forks_parser(
    commands: Any, add_target_options, add_output_options, add_price_book_option, limit_type
) -> None:
    parser = commands.add_parser(
        "forks",
        help="Compare the forks of one source session.",
        description=(
            "Show each direct fork of SOURCE_SESSION_ID side by side, oldest first: its "
            "status, fork point, workspace lineage, its own usage and cost since the fork, "
            "the workspace paths its tool calls were recorded changing, and the verifier "
            "decisions of its verified tasks."
        ),
    )
    parser.add_argument("source_session_id")
    add_target_options(parser)
    parser.add_argument(
        "--limit",
        type=limit_type,
        default=50,
        help=f"The most forks to show (at most {HELP_MAX_COMPARED_FORKS}).",
    )
    add_price_book_option(parser)
    add_output_options(parser)


async def session_forks_payload(
    args: argparse.Namespace, reader: SessionReader, pricing: PriceBook
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The JSON payload and the table rows for one comparison, from any target."""

    from cayu.cli._session_reader import aggregate_usage_cli_payload
    from cayu.sessions.fork_comparison import MAX_COMPARED_FORKS

    if args.limit > MAX_COMPARED_FORKS:
        raise ValueError(f"--limit must be at most {MAX_COMPARED_FORKS}.")
    comparison = await reader.fork_comparison(
        args.source_session_id, pricing=pricing, limit=args.limit
    )
    forks = []
    for row in comparison.forks:
        item = row.model_dump(mode="json")
        item["activity"]["usage"] = aggregate_usage_cli_payload(row.activity.usage)
        forks.append(item)
    payload = {
        **comparison.model_dump(mode="json", exclude={"forks"}),
        "forks": forks,
    }
    return payload, [_table_row(item) for item in forks]


def _table_row(item: dict[str, Any]) -> dict[str, Any]:
    activity, delta = item["activity"], item["workspace_delta"]
    lineage = item["workspace_lineage"]
    cost = ", ".join(f"{amount} {currency}" for currency, amount in activity["cost"].items())
    if activity["unpriced_model_calls"]:
        cost = f"{cost} + unpriced" if cost else "unknown"
    status = item["status"]
    if item["failure_code"]:
        status = f"{status} ({item['failure_code']})"
    return {
        "session_id": item["session_id"],
        "status": status,
        "agent": item["agent_name"],
        "model": item["model"],
        "fork_point": "end" if item["transcript_cursor"] is None else item["transcript_cursor"],
        "workspace_lineage": "-" if lineage is None else lineage["status"],
        "model_calls": activity["model_calls"],
        "input_tokens": activity["usage"]["input_tokens"],
        "output_tokens": activity["usage"]["output_tokens"],
        "cost": cost or "0",
        "workspace_delta": delta["status"],
        "paths": f"{delta['total_paths']}{'+' if delta['status'] == 'incomplete' else ''}",
        "verification": _verification_cell(item["verification"]),
    }


def _verification_cell(verification: dict[str, Any]) -> str:
    if verification["status"] != "recorded":
        return verification["status"]
    counts: dict[str, int] = {}
    for decision in verification["decisions"]:
        counts[decision["verdict"]] = counts.get(decision["verdict"], 0) + 1
    cell = ", ".join(f"{count} {verdict}" for verdict, count in sorted(counts.items()))
    return f"{cell} +" if verification["truncated"] else cell
