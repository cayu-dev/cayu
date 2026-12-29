"""`cayu task group`: list task groups and inspect what a group still waits for."""

from __future__ import annotations

import argparse
import json
import shlex
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, print_table, terminal_safe
from cayu.cli._read_targets import add_read_target_options
from cayu.tasks.groups import TaskGroupQuiescenceStatus

if TYPE_CHECKING:
    from cayu.cli._task_readers import TaskReader

CLI_SCHEMA_VERSION = "1"
_MAX_GROUP_PAGE = 100


def _group_page_limit(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if not 1 <= number <= _MAX_GROUP_PAGE:
        raise argparse.ArgumentTypeError(f"must be between 1 and {_MAX_GROUP_PAGE}")
    return number


def add_group_parser(commands: Any) -> None:
    """Register the ``cayu task group`` command group."""
    group = commands.add_parser(
        "group",
        help="List task groups and inspect what an unsettled group waits for.",
        description=(
            "Inspect durable task groups from a local store (--sqlite, --postgres, or the "
            "project's store), a running server (--server-url), or a Cayu Cloud Agent "
            "(--application). Start with `cayu task group list` or "
            "`cayu task group show GROUP_ID`."
        ),
    )
    actions = group.add_subparsers(dest="group_command", required=True)

    listing = actions.add_parser(
        "list",
        help="List task groups, defaulting to groups needing attention.",
        description=(
            "List task groups in group-id order. By default, lists only groups needing "
            "attention (`draining` and `attention_required`). Pass --all for every group "
            "or --status to pick specific quiescence statuses."
        ),
    )
    listing.add_argument(
        "--all",
        action="store_true",
        help="List all task groups regardless of quiescence status.",
    )
    listing.add_argument(
        "--status",
        action="append",
        dest="statuses",
        default=[],
        choices=tuple(item.value for item in TaskGroupQuiescenceStatus),
        help="Only groups in this quiescence status. Repeat for several.",
    )
    listing.add_argument(
        "--after",
        metavar="GROUP_ID",
        help="List groups strictly after this group id (keyset pagination).",
    )
    listing.add_argument(
        "--limit",
        type=_group_page_limit,
        default=_MAX_GROUP_PAGE,
        help=f"Groups per page, 1-{_MAX_GROUP_PAGE} (default: {_MAX_GROUP_PAGE}).",
    )
    add_read_target_options(listing)
    add_output_options(listing, formats=("table", "json"), default="table")

    show = actions.add_parser(
        "show",
        help="Show one task group, its decision, quiescence barrier, and open executions.",
        description=(
            "Show one task group: its decision, quiescence status and deadline, finalizer "
            "state, every open execution obligation with what is missing, any unsettled "
            "members, and next steps."
        ),
    )
    show.add_argument("group_id")
    add_read_target_options(show)
    add_output_options(show, formats=("table", "json"), default="table")


async def run_group(args: argparse.Namespace, reader: TaskReader) -> int:
    """Execute ``cayu task group list`` or ``cayu task group show``."""
    from cayu.cli.session import _redact_sensitive

    if args.group_command == "list":
        statuses = tuple(dict.fromkeys(args.statuses)) if args.statuses else None
        attention = not args.all and statuses is None
        page = await reader.list_task_groups(
            attention=attention,
            quiescence_statuses=statuses,
            after_group_id=args.after,
            limit=args.limit,
        )
        payload = _redact_sensitive(
            {
                "schema_version": CLI_SCHEMA_VERSION,
                "source": reader.source,
                "groups": page["groups"],
                "next_after_group_id": page.get("next_after_group_id"),
            }
        )
        if args.output_format == "json":
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
            return 0
        if not payload["groups"]:
            print("No task groups need attention." if attention else "No task groups.")
            return 0
        print_table(
            (
                "group_id",
                "status",
                "policy",
                "quiescence",
                "deadline",
                "unsettled",
                "open_execs",
                "finalizer",
            ),
            [_list_row(item) for item in payload["groups"]],
        )
        if payload["next_after_group_id"] is not None:
            print(
                f"More groups may follow; add --after {shlex.quote(payload['next_after_group_id'])}."
            )
        return 0

    group = await reader.load_task_group(args.group_id)
    if group is None:
        raise ValueError(f"Task group not found: {args.group_id}")
    payload = _redact_sensitive(
        {
            "schema_version": CLI_SCHEMA_VERSION,
            "source": reader.source,
            "group": group,
        }
    )
    if args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    _print_group_detail(payload["group"])
    return 0


def _policy_text(policy: dict[str, Any]) -> str:
    kind = str(policy.get("kind") or "")
    k = policy.get("k")
    return f"{kind}({k})" if k is not None else kind


def _finalizer_text(finalizer: dict[str, Any]) -> str:
    status = str(finalizer.get("status") or "absent")
    task_id = finalizer.get("task_id")
    task_status = finalizer.get("task_status")
    if not task_id:
        return status
    detail = f"{status}, task {task_status}" if task_status else status
    return f"{task_id} ({detail})"


def _list_row(group: dict[str, Any]) -> dict[str, Any]:
    quiescence = group["quiescence"]
    q_status = str(quiescence["status"])
    if quiescence.get("deadline_passed"):
        q_status = f"{q_status} (past deadline)"
    return {
        "group_id": group["group_id"],
        "status": group["status"],
        "policy": _policy_text(group["policy"]),
        "quiescence": q_status,
        "deadline": quiescence.get("deadline"),
        "unsettled": len(quiescence.get("unsettled_task_ids") or ()),
        "open_execs": quiescence.get("open_execution_count", 0),
        "finalizer": _finalizer_text(group["finalizer"]),
    }


def _print_group_detail(group: dict[str, Any]) -> None:
    quiescence = group["quiescence"]
    decision = group.get("decision")
    q_status = str(quiescence["status"])
    if quiescence.get("deadline_passed"):
        q_status = f"{q_status} (past deadline)"
    summary_rows: list[dict[str, Any]] = [
        {"field": "group_id", "value": group["group_id"]},
        {"field": "graph_id", "value": group["graph_id"]},
        {"field": "status", "value": group["status"]},
        {"field": "policy", "value": _policy_text(group["policy"])},
        {"field": "quiescence", "value": q_status},
        {"field": "deadline", "value": quiescence.get("deadline")},
        {"field": "finalizer", "value": _finalizer_text(group["finalizer"])},
        {
            "field": "unsettled_tasks",
            "value": ", ".join(quiescence.get("unsettled_task_ids") or ()) or None,
        },
        {"field": "last_sequence", "value": group["last_sequence"]},
    ]
    if decision is not None:
        summary_rows.insert(
            4,
            {
                "field": "decided_at",
                "value": decision["decided_at"],
            },
        )
        if decision.get("reason"):
            summary_rows.insert(5, {"field": "decision_reason", "value": decision["reason"]})
    print_table(
        ("field", "value"),
        [row for row in summary_rows if row["value"] is not None],
    )

    members = group.get("members") or []
    if members:
        print("\nMembers")
        print_table(
            ("task_id", "status", "worker_id", "loser", "unsettled"),
            [
                {
                    "task_id": member["task_id"],
                    "status": member["status"],
                    "worker_id": member.get("worker_id"),
                    "loser": "yes" if member.get("is_loser") else "no",
                    "unsettled": "yes" if member.get("is_unsettled") else "no",
                }
                for member in members
            ],
        )

    open_executions = group.get("open_executions") or []
    if open_executions:
        print("\nOpen executions")
        print_table(
            ("task_id", "task_status", "worker_id", "claim_gen", "started_at", "kind", "missing"),
            [
                {
                    "task_id": item["task_id"],
                    "task_status": item.get("task_status"),
                    "worker_id": item.get("worker_id"),
                    "claim_gen": item["claim_generation"],
                    "started_at": item["started_at"],
                    "kind": item["kind"],
                    "missing": ", ".join(item.get("missing") or ()),
                }
                for item in open_executions
            ],
        )

    unsettled_members = group.get("unsettled_members") or []
    if unsettled_members:
        print("\nUnsettled members")
        print_table(
            ("task_id", "task_status", "descendant", "kind", "missing"),
            [
                {
                    "task_id": item["task_id"],
                    "task_status": item.get("task_status"),
                    "descendant": item.get("descendant_task_id"),
                    "kind": item["kind"],
                    "missing": ", ".join(item.get("missing") or ()),
                }
                for item in unsettled_members
            ],
        )

    next_steps = group.get("next_steps") or []
    if next_steps:
        print("\nNext steps")
        for step in next_steps:
            print(f"- {terminal_safe(str(step))}")
