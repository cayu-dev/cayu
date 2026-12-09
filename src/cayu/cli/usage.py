"""Event-window usage and session-start counts from a running local or Cloud agent."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cayu.cli._output import add_output_options, print_table, terminal_safe
from cayu.cli._read_targets import ReadTarget, _positive_seconds, run_read_command


def add_usage_parser(subparsers: Any) -> None:
    from cayu.cli._cloud_reference import APPLICATION_HELP

    parser = subparsers.add_parser(
        "usage",
        help="Inspect event-window usage and session starts.",
        description="Read the same usage and session-start data as the Developer dashboard. Choose rollup for activity or counts for starts.",
    )
    commands = parser.add_subparsers(dest="usage_command", required=True)
    for name, description in (
        (
            "rollup",
            "Sum activity in an event-time window, including older sessions' recent work. Add --bucket hour, day or week for a counter series; use counts to inspect session starts.",
        ),
        (
            "counts",
            "Count session starts and their current failures, excluding eval trials and forks by default. Add --bucket for a start histogram; use rollup for event-window activity.",
        ),
    ):
        command = commands.add_parser(
            name, help=description.split(".", 1)[0] + ".", description=description
        )
        target = command.add_mutually_exclusive_group(required=True)
        target.add_argument("--server-url", help="Running local or deployed Cayu server mount URL.")
        target.add_argument("--application", help=APPLICATION_HELP)
        command.set_defaults(sqlite=None, postgres=None)
        command.add_argument(
            "--authorization-env",
            default="CAYU_API_AUTHORIZATION",
            help="Environment variable containing the server Authorization header.",
        )
        command.add_argument(
            "--context", type=Path, help="Private Cloud context file for --application."
        )
        command.add_argument("--timeout-seconds", type=_positive_seconds, default=30.0)
        from cayu.cli._cloud_agent_api import add_wake_options

        add_wake_options(command)
        command.add_argument(
            "--since", type=_instant, required=True, help="Inclusive start, ISO8601 with timezone."
        )
        command.add_argument(
            "--until", type=_instant, required=True, help="Exclusive end, ISO8601 with timezone."
        )
        command.add_argument(
            "--bucket", choices=("hour", "day", "week"), help="Optional bounded counter series."
        )
        command.add_argument(
            "--timezone", default="UTC", help="IANA zone for calendar buckets (default UTC)."
        )
        for option in ("agent", "environment", "provider", "model"):
            command.add_argument(f"--{option}", help=f"Exact current session {option} filter.")
        command.add_argument(
            "--parent-session", metavar="SESSION_ID", help="Only direct children of this session."
        )
        command.add_argument(
            "--causal-budget",
            metavar="ID",
            help="Only sessions charged to this causal budget (a run and the sessions it spawned).",
        )
        command.add_argument(
            "--label",
            action="append",
            metavar="KEY=VALUE",
            help="Exact current label filter; repeat for several labels.",
        )
        command.add_argument(
            "--label-selector",
            action="append",
            metavar="EXPR",
            help="Label selector such as 'team in (a,b)', 'team notin (a)', 'team' or '!team'; repeat to require each.",
        )
        if name == "rollup":
            command.add_argument(
                "--price-book",
                type=Path,
                help="Price-book JSON for headline, provider, model and session costs, instead of Cayu's bundled one. Series contain counters only.",
            )
            command.add_argument(
                "--top-sessions",
                type=_top_limit,
                help="Include up to 100 sessions (tokens by default).",
            )
            command.add_argument(
                "--session-order",
                choices=("tokens", "cost"),
                default="tokens",
                help="Rank all bounded candidates by cost, with an explicit token fallback when costs cannot be compared; requires --top-sessions.",
            )
            command.add_argument(
                "--recompute",
                action="store_true",
                help="Check the server's stored usage and tool totals against a recompute from events for this window; exits 1 on any difference.",
            )
        else:
            command.add_argument("--include-eval", action="store_true")
            command.add_argument("--include-forks", action="store_true")
        add_output_options(command, formats=("json", "table"), default="table")


def _instant(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if result.tzinfo is None or result.utcoffset() is None:
            raise ValueError
        return result.astimezone(UTC)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an ISO8601 timestamp with timezone") from None


def _top_limit(value: str) -> int:
    try:
        number = int(value)
        if not 1 <= number <= 100:
            raise ValueError
        return number
    except ValueError:
        raise argparse.ArgumentTypeError("must be between 1 and 100") from None


def run_usage(args: argparse.Namespace) -> int:
    # Check before the shared output context opens/truncates its destination.
    if args.output is not None:
        output = Path(args.output)
        for source in (args.context, getattr(args, "price_book", None)):
            if source is not None and (
                output.resolve() == source.resolve()
                or (output.exists() and source.exists() and output.samefile(source))
            ):
                print("error: output must not refer to an input file.", file=sys.stderr)
                return 1
    return run_read_command(
        args, _run_usage, error_code="USAGE_INSPECTION_FAILED", schema_version="1"
    )


async def _run_usage(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu._time_buckets import TimeSeriesSpec, time_buckets
    from cayu.cli._cloud_agent_api import CayuApi, open_cloud_agent_api
    from cayu.cli.diagnostics import read_authorization
    from cayu.sessions._label_filter_syntax import parse_label_filters, parse_label_selectors

    cost_order = args.usage_command == "rollup" and args.session_order == "cost"
    if cost_order and args.top_sessions is None:
        raise ValueError("--session-order cost requires --top-sessions.")
    if args.since >= args.until:
        raise ValueError("--since must be before --until.")
    series = (
        None if args.bucket is None else TimeSeriesSpec(unit=args.bucket, timezone=args.timezone)
    )
    if series is not None:
        time_buckets(args.since, args.until, series)
    # Parsed with the server's own rules, so bad input fails before any request.
    labels = parse_label_filters(args.label)
    label_selectors = parse_label_selectors(args.label_selector)
    relations = {
        key: value
        for key, value in (
            ("parent_session_id", args.parent_session),
            ("causal_budget_id", args.causal_budget),
        )
        if value is not None
    }
    related = bool(relations or labels or label_selectors)
    if target.server_url is not None:
        api = CayuApi(
            target.server_url,
            authorization=read_authorization(target.authorization_env),
            timeout_seconds=target.timeout_seconds,
        )
    else:
        assert target.application is not None
        api = open_cloud_agent_api(
            target.application,
            context=target.context,
            timeout_seconds=target.timeout_seconds,
            wake_timeout_seconds=target.wake_timeout_seconds,
            offers_wake_option=True,
        )
    filters = {
        key: value
        for key, value in (
            ("agent_name", args.agent),
            ("environment_name", args.environment),
            ("provider_name", args.provider),
            ("model", args.model),
        )
        if value is not None
    }
    try:
        surfaces = []
        if series is not None or (args.usage_command == "counts" and filters):
            surfaces.append(
                "usage_series" if args.usage_command == "rollup" else "session_overview_series"
            )
        if args.usage_command == "counts" and related:
            # An older server ignores unknown count filters rather than rejecting them.
            surfaces.append("session_overview_count_filters")
        if cost_order:
            surfaces.append("usage_cost_details")
        if surfaces:
            contract = api.get("/contract", resource="server capabilities")
            for surface in surfaces:
                capability = contract
                for key in ("capabilities", "surfaces", surface, "read", "enabled"):
                    capability = capability.get(key) if isinstance(capability, dict) else None
                if capability is not True:
                    raise ValueError(
                        f"The server does not advertise {surface} support for the requested options."
                    )
        if args.usage_command == "rollup":
            session_filter: dict[str, Any] = {**filters, **relations}
            if labels:
                session_filter["labels"] = labels
            if label_selectors:
                session_filter["label_selectors"] = [
                    selector.model_dump(mode="json") for selector in label_selectors
                ]
            body: dict[str, Any] = {
                "start_at": args.since.isoformat(),
                "end_at": args.until.isoformat(),
                "session_filter": session_filter,
            }
            if series is not None:
                body["series"] = series.model_dump()
            if args.top_sessions is not None:
                body["session_group_limit"] = args.top_sessions
            if cost_order:
                body["session_order"] = args.session_order
            if args.price_book is not None:
                with args.price_book.open("rb") as stream:
                    raw = stream.read(2 * 1024 * 1024 + 1)
                if len(raw) > 2 * 1024 * 1024:
                    raise ValueError("Price book exceeds the 2 MiB request limit.")
                body["pricing"] = json.loads(raw)
            else:
                from cayu.budgets.pricing import default_price_book

                body["pricing"] = default_price_book().model_dump(mode="json")
            if args.recompute:
                if cost_order:
                    raise ValueError("--recompute does not rank sessions by cost.")
                report = api.post("/usage/rollup/recompute", body, resource="usage recompute check")
                if not isinstance(report, dict) or not isinstance(report.get("matches"), bool):
                    raise ValueError("The server returned an invalid recompute report.")
                if args.output_format == "json":
                    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
                else:
                    _render_recompute(report)
                return 0 if report["matches"] else 1
            result = api.post("/usage/rollup", body, resource="usage rollup")
        else:
            query: dict[str, str | list[str]] = {
                "since": args.since.isoformat(),
                "until": args.until.isoformat(),
                **filters,
                **relations,
                "include_eval": str(args.include_eval).lower(),
                "include_forks": str(args.include_forks).lower(),
            }
            # The server parses the same text, so it is sent unchanged.
            if args.label:
                query["label"] = list(args.label)
            if args.label_selector:
                query["label_selector"] = list(args.label_selector)
            if series is not None:
                query.update(bucket_unit=series.unit, timezone=series.timezone)
            result = api.get(
                "/sessions/overview/counts", query=query, resource="session-start counts"
            )
        if not isinstance(result, dict):
            raise ValueError("The server returned an invalid usage response.")
        if series is not None and not isinstance(result.get("series"), dict):
            raise ValueError("The server did not return the requested usage series.")
        if cost_order:
            from cayu.budgets.usage_costs import UsageSessionRanking

            ranking = UsageSessionRanking.model_validate(result.get("session_ranking"))
            if ranking.requested_order != "cost":
                raise ValueError("The server did not return the requested session ranking.")
        if args.output_format == "json":
            print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        else:
            _render_table(result, starts=args.usage_command == "counts")
        return 0
    finally:
        api.close()


def _render_table(result: dict[str, Any], *, starts: bool) -> None:
    if starts:
        _print_values(
            ("Metric", "Count"),
            [
                ["Sessions started", result["total_count"]],
                ["Currently failed", result["failed"]],
                ["Running now", result["running_now"]],
            ],
        )
    else:
        totals = result["totals"]
        _print_values(
            ("Metric", "Count"),
            [
                ["Sessions with activity", totals["session_count"]],
                ["Model steps", totals["model_steps"]],
                ["Tool calls", totals["tool_calls"]],
                ["Tokens", totals["usage"]["total_tokens"]],
            ],
        )
        cost = result.get("cost")
        if cost is not None:
            amounts = ", ".join(
                f"{row['total_cost']} {row['currency']}" for row in cost["currencies"]
            )
            print(
                terminal_safe(
                    f"Estimated cost (priced work): {amounts or 'unavailable'}; unpriced steps: {cost['unpriced_model_steps']}; unevaluated steps: {cost['unevaluated_model_steps']}"
                )
            )
        _render_cost_details(result)
    series = result.get("series")
    if series is not None:
        print(
            "Session-start buckets"
            if starts
            else "Event-activity buckets (sessions may occur in several buckets)"
        )
        headers = (
            ("Start (UTC)", "End (UTC)", "Starts", "Failed")
            if starts
            else ("Start (UTC)", "End (UTC)", "Active sessions", "Tokens")
        )
        rows = [
            [
                b["start_at"],
                b["end_at"],
                b["total_count"] if starts else b["totals"]["session_count"],
                b["failed"] if starts else b["totals"]["usage"]["total_tokens"],
            ]
            for b in series["buckets"]
        ]
        _print_values(headers, rows)


def _render_recompute(report: dict[str, Any]) -> None:
    _print_values(
        ("Check", "Result"),
        [
            ["Usage rollup", "matches" if report["rollup_matches"] else "differs"],
            ["Tool usage", "matches" if report["tool_usage_matches"] else "differs"],
            ["Differences", report["difference_count"]],
        ],
    )
    if report["differences"]:
        _print_values(
            ("Path", "Stored", "Recomputed"),
            [
                [row["path"], json.dumps(row["stored"]), json.dumps(row["recomputed"])]
                for row in report["differences"]
            ],
        )


def _cost_label(cost: dict[str, Any]) -> str:
    amounts = ", ".join(f"{row['total_cost']} {row['currency']}" for row in cost["currencies"])
    partial = cost["accuracy"]["kind"] != "exact" or bool(cost["unpriced_reasons"])
    if not amounts:
        return "Unavailable" if partial else "0 (no priced work)"
    return f"{amounts} (partial)" if partial else amounts


def _render_cost_details(result: dict[str, Any]) -> None:
    for dimension in ("provider", "model"):
        breakdown = result.get(f"{dimension}_cost_breakdown")
        if breakdown is None:
            continue
        print(f"Cost by {dimension}")
        _print_values(
            ("Provider", "Model", "Estimated cost"),
            [
                [
                    group.get("provider_name") or "Unknown",
                    group.get("model") or "—",
                    _cost_label(group["cost"]),
                ]
                for group in breakdown["groups"]
            ],
        )
        if breakdown.get("remainder") is not None:
            print(
                terminal_safe(
                    f"Other {dimension} groups: {_cost_label(breakdown['remainder']['cost'])}"
                )
            )
    ranking = result.get("session_ranking")
    if ranking is None:
        return
    print(f"Top sessions by {ranking['effective_order']}")
    if ranking.get("unavailable_reason") is not None:
        print(
            terminal_safe(
                f"Cost ranking unavailable: {ranking['unavailable_reason'].replace('_', ' ')}."
            )
        )
    costs = {
        group["session_id"]: group["cost"]
        for group in (result.get("session_cost_breakdown") or {}).get("groups", [])
    }
    _print_values(
        ("Session", "Specialist", "Tokens", "Estimated cost"),
        [
            [
                group.get("title") or "Untitled session",
                group.get("agent_name") or "Unknown",
                group["totals"]["usage"]["total_tokens"],
                _cost_label(costs[group["session_id"]])
                if group["session_id"] in costs
                else "Unavailable",
            ]
            for group in result["session_breakdown"]["groups"]
        ],
    )


def _print_values(headers: tuple[str, ...], rows: list[list[object]]) -> None:
    print_table(headers, [dict(zip(headers, row, strict=True)) for row in rows])
