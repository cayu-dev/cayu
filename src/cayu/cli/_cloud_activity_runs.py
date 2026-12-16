"""`cayu cloud activity runs --application NAME`: an Agent's runs with their cost, and totals.

Cayu Cloud keeps a summary of each run it read from the Agent (see `_cloud_activity`) and
lists them at `GET /v1/applications/{id}/activity/runs`, for anyone who may see the Agent:
the Agent's root runs, newest start first, each summarized over the runs it started, with
its cost per currency and `cost_complete` (false when a model call had no price). Forks and
eval trials are left out. With `session_id` Cloud lists every run of that session instead,
child runs included, and with `show` only the waiting, failed or stepped-in runs; it takes
one or the other. It pages by `limit` and `next_cursor`.

The command follows `next_cursor` until the end, until a run started before `--since`, or
until `--limit` runs are listed. Cloud has no time range, so `--since` and `--until` are
applied here: the newest-first order lets `--since` stop reading, while `--until` reads
through the newer runs it leaves out. Totals are by the UTC day each run started and
overall, per currency, summed as decimals. A run whose cost is incomplete still adds what
was priced, and the count of such runs is given beside every total, which is then a lower
bound. A listed run that another listed run started (with `--session`) is in that run's
cost already, so it is counted once.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument, render_failure
from cayu.cli._cloud_service_logs import log_time
from cayu.cli._cloud_settings import _cell, _table
from cayu.cli._output import terminal_safe

SCHEMA_VERSION = 1
#: What Cloud's `show` query narrows the list to; `person` is a run a person stepped in on.
SHOW = ("all", "waiting", "failed", "person")
_MISSING = "This Cayu Cloud doesn't list an Agent's runs yet."
_NO_COST = "This Cayu Cloud lists runs without their cost; a newer Cloud reports it."


def add_runs_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    runs = actions.add_parser(
        "runs",
        help="List an Agent's runs with their model cost, and totals by day.",
        description=(
            "List the Agent's runs Cloud has read, newest first, with each run's model cost "
            "summed over the runs it started, and total them by the UTC day each run started "
            "and overall, per currency. A run with a model call Cloud couldn't price has an "
            "incomplete cost: the totals add what was priced and say how many runs are "
            "incomplete, so such a total is a lower bound. Reads every page unless --limit "
            "stops it. Forks and eval trials are left out, except under --session."
        ),
    )
    runs.add_argument("--application", required=True, help=APPLICATION_HELP)
    narrow = runs.add_mutually_exclusive_group()
    narrow.add_argument(
        "--session",
        help=(
            "Only this session's runs, child runs included. A run another listed run "
            "started is in that run's cost, and the totals count it once."
        ),
    )
    narrow.add_argument(
        "--show",
        choices=SHOW,
        help="Only runs waiting, failed, or that a person stepped in on (Cloud's filter).",
    )
    runs.add_argument(
        "--since",
        type=log_time,
        help=(
            "Only runs started at or after this time: 15m, 1h, 2d or ISO 8601. Applied by "
            "the CLI; reading stops at the first older run."
        ),
    )
    runs.add_argument(
        "--until",
        type=log_time,
        help=(
            "Only runs started before this time: 15m, 1h, 2d or ISO 8601. Applied by the "
            "CLI, which still reads the newer runs to get past them."
        ),
    )
    runs.add_argument(
        "--limit",
        type=_positive,
        help="List at most this many runs, then print the cursor to go on from.",
    )
    runs.add_argument("--cursor", help="Go on after an earlier listing, from its next_cursor.")
    add_output_argument(runs, render_runs, failure=render_failure)
    runs.add_argument(
        "--total",
        dest="_cloud_render",
        action="store_const",
        const=render_totals,
        help="Print only the totals, not each run (--json keeps both).",
    )


def runs_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    return {
        "operation": "activity.runs",
        "result": list_runs(
            client,
            application_id,
            session_id=arguments.session,
            show=arguments.show,
            since=arguments.since,
            until=arguments.until,
            limit=arguments.limit,
            cursor=arguments.cursor,
        ),
    }


def list_runs(
    client: CloudApiClient,
    application_id: str,
    *,
    session_id: str | None = None,
    show: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int | None = None,
    cursor: str | None = None,
) -> dict[str, Any]:
    """The Agent's runs, page after page, with their totals (see the module docstring).

    ``next_cursor`` is set only when ``limit`` stopped the reading with more to read. Raises
    ``CloudApiError("activity_runs_unsupported")`` from a Cloud without the route and
    ``CloudApiError("activity_runs_cost_unsupported")`` from one that lists runs without
    their cost.
    """

    path = f"/v1/applications/{quote(application_id, safe='')}/activity/runs"
    base = {"session_id": session_id, "show": show}
    query = {key: value for key, value in base.items() if value is not None}
    items: list[dict[str, Any]] = []
    answer: Mapping[str, Any] = {}
    pages = 0
    # Pages are the size Cloud gives when none is asked for. A page with more runs than
    # --limit leaves is read again, cut after the last one wanted, so the cursor goes on
    # from there: a size Cloud has just answered with more runs than that. The count left
    # is checked on every answer, since the list can change between reads.
    size: int | None = None
    # A cursor seen before means the list doesn't advance; a valid list is read to its end.
    seen: set[str] = set() if cursor is None else {cursor}
    while True:
        sent = cursor
        answer = _page(
            client, path, query if size is None else {**query, "limit": str(size)}, cursor
        )
        pages += 1
        page, cursor = answer["items"], answer["next_cursor"]
        older = False
        kept: list[tuple[int, dict[str, Any]]] = []
        for index, item in enumerate(page):
            started = _started(item)
            if since is not None and started < since:
                older = True
                break
            if until is None or started < until:
                kept.append((index, item))
        if limit is not None and len(kept) > limit - len(items):
            cut = kept[limit - len(items) - 1][0] + 1
            if size is not None and cut >= size:
                raise CloudApiError("api_response_invalid", "Cloud ignored the run page limit.")
            size = cut
            cursor = sent
            continue
        # The size cut one page; the next is the size Cloud gives again.
        size = None
        items.extend(item for _, item in kept)
        if older or cursor is None:
            cursor = None
            break
        if cursor in seen:
            raise CloudApiError("api_response_invalid", "Cloud's pages of runs repeat a cursor.")
        seen.add(cursor)
        if limit is not None and len(items) >= limit:
            break
    return {
        "schema_version": SCHEMA_VERSION,
        "application_id": application_id,
        "session_id": session_id,
        "show": show,
        "since": None if since is None else since.isoformat(),
        "until": None if until is None else until.isoformat(),
        "availability": answer.get("availability"),
        "last_synced_at": answer.get("last_synced_at"),
        "pages": pages,
        "complete": cursor is None,
        "next_cursor": cursor,
        "items": items,
        "totals": totals(items),
    }


def _page(
    client: CloudApiClient, path: str, query: dict[str, str], cursor: str | None
) -> Mapping[str, Any]:
    try:
        answer = client.request(
            "GET", path, query=query if cursor is None else {**query, "cursor": cursor}
        )
    except CloudApiError as exc:
        # The Agent was just resolved, so a 404 without one of Cloud's codes, or a 405,
        # means the route itself is missing.
        if exc.status_code == 405 or (exc.status_code == 404 and exc.code is None):
            raise CloudApiError(
                "activity_runs_unsupported", _MISSING, status_code=exc.status_code
            ) from None
        raise _invalid_here(exc) or exc from None
    items, cursor = answer.get("items"), answer.get("next_cursor")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise CloudApiError("api_response_invalid", "Cloud's list of runs is invalid.")
    if cursor is not None and (not isinstance(cursor, str) or not cursor):
        raise CloudApiError("api_response_invalid", "Cloud's next run cursor is invalid.")
    for item in items:
        if "cost" not in item or "cost_complete" not in item:
            raise CloudApiError("activity_runs_cost_unsupported", _NO_COST)
        _amounts(item)
        if not isinstance(item["cost_complete"], bool):
            raise CloudApiError("api_response_invalid", "Cloud's run cost is invalid.")
    return {**answer, "items": items, "next_cursor": cursor}


def totals(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The runs' cost by the UTC day each started and overall, each run counted once."""

    listed = list(items)
    ids = {(item.get("generation"), item.get("run_id")) for item in listed}
    days: dict[str, list[Mapping[str, Any]]] = {}
    within = 0
    for item in listed:
        if _started_by_another(item, ids):
            within += 1
            continue
        days.setdefault(_started(item).date().isoformat(), []).append(item)
    overall = _summed([item for day in days.values() for item in day])
    return {
        **overall,
        "runs_within_another": within,
        "by_day": [{"day": day, **_summed(days[day])} for day in sorted(days)],
    }


def _started_by_another(item: Mapping[str, Any], ids: set[tuple[Any, Any]]) -> bool:
    own = item.get("run_id")
    return any(
        isinstance(other, str) and other != own and (item.get("generation"), other) in ids
        for other in (item.get("root_run_id"), item.get("parent_run_id"))
    )


def _summed(items: list[Mapping[str, Any]]) -> dict[str, Any]:
    summed: dict[str, Decimal] = {}
    for item in items:
        for currency, amount in _amounts(item):
            summed[currency] = summed.get(currency, Decimal(0)) + amount
    incomplete = sum(1 for item in items if item["cost_complete"] is not True)
    return {
        "runs": len(items),
        "runs_cost_incomplete": incomplete,
        "cost_complete": incomplete == 0,
        "cost": [
            {"currency": currency, "amount": format(amount, "f")}
            for currency, amount in sorted(summed.items())
        ],
    }


def _amounts(item: Mapping[str, Any]) -> list[tuple[str, Decimal]]:
    cost = item.get("cost")
    if not isinstance(cost, list):
        raise CloudApiError("api_response_invalid", "Cloud's run cost is invalid.")
    found = []
    for entry in cost:
        amount = entry.get("amount") if isinstance(entry, dict) else None
        currency = entry.get("currency") if isinstance(entry, dict) else None
        try:
            value = Decimal(amount) if isinstance(amount, str) else None
        except InvalidOperation:
            value = None
        if value is None or not value.is_finite() or value < 0 or not isinstance(currency, str):
            raise CloudApiError("api_response_invalid", "Cloud's run cost is invalid.")
        found.append((currency, value))
    return found


def _started(item: Mapping[str, Any]) -> datetime:
    value = item.get("started_at")
    try:
        moment = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        moment = None
    if moment is None or moment.tzinfo is None:
        raise CloudApiError("api_response_invalid", "Cloud's run start time is invalid.")
    return moment.astimezone(UTC)


def render_runs(output: Mapping[str, Any]) -> str:
    return _render(output["result"], each=True)


def render_totals(output: Mapping[str, Any]) -> str:
    return _render(output["result"], each=False)


def _render(result: Mapping[str, Any], *, each: bool) -> str:
    items, total = result["items"], result["totals"]
    application = _cell(result["application_id"])
    lines: list[str] = []
    if result["availability"] not in (None, "ready"):
        lines += [
            f"Cloud's reader for {application} is {_cell(result['availability'])}: runs it "
            "hasn't read yet aren't listed (`cayu cloud activity status`).",
            "",
        ]
    if not items:
        more = "" if result["complete"] else " so far"
        lines.append(f"No runs{more} for {application}.")
        return "\n".join([*lines, *_next(result)])
    if each:
        lines += _table(
            ("STARTED", "SESSION", "AGENT", "STATUS", "STEPS", "TOOLS", "COST"),
            [
                (
                    _started(item).strftime("%Y-%m-%d %H:%M:%SZ"),
                    _cell(item.get("session_id")),
                    _cell(item.get("agent_name")),
                    _cell(item.get("status")),
                    _cell(item.get("model_steps")),
                    _cell(item.get("tool_calls")),
                    _cost(item["cost"], complete=item["cost_complete"]),
                )
                for item in items
            ],
        )
        lines.append("")
    lines.append("By UTC day the run started:")
    lines += _table(
        ("DAY", "RUNS", "INCOMPLETE", "COST"),
        [
            (
                day["day"],
                str(day["runs"]),
                str(day["runs_cost_incomplete"]),
                _cost(day["cost"], complete=day["cost_complete"]),
            )
            for day in total["by_day"]
        ],
    )
    label = "Total" if result["complete"] else "Total so far"
    line = f"{label}: {total['runs']} runs, {_cost(total['cost'], complete=total['cost_complete'])}"
    if total["runs_cost_incomplete"]:
        line += f" ({total['runs_cost_incomplete']} runs without a complete cost)"
    lines += ["", line]
    if total["runs_within_another"]:
        lines.append(
            f"{total['runs_within_another']} listed runs were started by another listed run, "
            "whose cost includes theirs; the totals count them once."
        )
    return "\n".join([*lines, *_next(result)])


def _cost(cost: list[Mapping[str, str]], *, complete: bool) -> str:
    text = ", ".join(f"{entry['amount']} {_cell(entry['currency'])}" for entry in cost) or "0"
    return text if complete else f"at least {text}"


def _next(result: Mapping[str, Any]) -> list[str]:
    cursor = result["next_cursor"]
    return [] if cursor is None else ["", f"More: --cursor {terminal_safe(cursor)}"]


def _positive(value: str) -> int:
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1")
    return int(value)
