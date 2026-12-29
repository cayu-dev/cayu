"""``cayu budget``: calls that count in full because their charge isn't known, and saying it.

The commands work on a local store (``--sqlite``, ``--postgres`` or the project's own), a
running server (``--server-url``) or an Agent on Cayu Cloud (``--application``).
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, get_args

from cayu.cli._budget_amounts import (
    AMOUNT_COMMANDS,
    add_budget_amount_parsers,
    run_budget_amount_command,
)
from cayu.cli._output import add_output_options, print_table, terminal_safe
from cayu.cli._read_targets import ReadTarget, add_read_target_options, run_read_command

if TYPE_CHECKING:
    from cayu.cli._budget_sources import BudgetSource

SCHEMA_VERSION = "1"


def add_budget_parser(subparsers: Any) -> None:
    from cayu.budgets import BudgetScope

    parser = subparsers.add_parser(
        "budget",
        help="Manage self-hosted budget amounts and settle late provider charges.",
        description=(
            "List, set, and clear self-hosted BudgetPolicy amounts on the project's application, "
            "or inspect and settle calls under a budget that settles at the provider's charge."
        ),
    )
    commands = parser.add_subparsers(dest="budget_command", required=True)
    add_budget_amount_parsers(commands)
    listing = commands.add_parser(
        "pending",
        help="List the calls under a budget that count in full.",
        description=(
            "List the calls under one budget key that count in full because nobody has said "
            "what they were charged, the oldest first. Settle one with `cayu budget settle`."
        ),
    )
    listing.add_argument("--provider", metavar="NAME", help="Only calls to this provider.")
    listing.add_argument(
        "--all",
        dest="include_settled",
        action="store_true",
        help="Also the calls whose charge came later or was set by hand.",
    )
    listing.add_argument("--limit", type=int, default=100, help="Rows in a page (default: 100).")
    listing.add_argument("--cursor", help="The `next_cursor` of the page before.")
    settle = commands.add_parser(
        "settle",
        help="Say what one call was charged.",
        description=(
            "Say what one provider request was charged, for each limit of the budget key that "
            "covers it. It prints what the call holds and asks before it writes, unless --yes "
            "is given. The first amount stays: when the provider or a person gave one before, "
            "nothing changes, the command prints that one and exits 1."
        ),
    )
    settle.add_argument("request_id", help="The provider's request ID, from `budget pending`.")
    settle.add_argument("--provider", metavar="NAME", required=True, help="The call's provider.")
    amount = settle.add_mutually_exclusive_group(required=True)
    amount.add_argument("--amount", type=_amount, help="What the provider charged for the call.")
    amount.add_argument(
        "--in-full", action="store_true", help="Leave it at what it holds now, for good."
    )
    settle.add_argument(
        "--currency",
        type=str.upper,
        help="The currency of --amount. Needed when limits of the key differ in theirs.",
    )
    settle.add_argument("--reason", required=True, help="Why, recorded with who settled it.")
    settle.add_argument("--yes", action="store_true", help="Write without asking first.")
    ask = commands.add_parser(
        "ask",
        help="Ask the provider now what a call was charged.",
        description=(
            "Ask the provider of one pending call what it charged, through the server that has "
            "the provider. Cayu asks by itself only when a new call would be refused."
        ),
    )
    ask.add_argument("request_id", help="The provider's request ID, from `budget pending`.")
    ask.add_argument("--provider", metavar="NAME", required=True, help="The call's provider.")
    for command in (listing, settle, ask):
        command.add_argument(
            "--scope", choices=get_args(BudgetScope), required=True, help="The budget's scope."
        )
        command.add_argument("--key", help="The budget's key, for the scopes agent and causal.")
        add_read_target_options(command)
        add_output_options(command, formats=("table", "json"), default="table")


def _amount(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        amount = Decimal("NaN")
    if not amount.is_finite() or amount < 0:
        raise argparse.ArgumentTypeError("must be an amount of at least 0, such as 0.0125")
    return amount


def run_budget(args: argparse.Namespace) -> int:
    if args.budget_command in AMOUNT_COMMANDS:
        return run_budget_amount_command(args)
    run = {"pending": _pending, "settle": _settle, "ask": _ask_provider}[args.budget_command]
    return run_read_command(args, run, error_code="BUDGET_FAILED", schema_version=SCHEMA_VERSION)


async def _pending(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu.cli._budget_sources import open_budget_source

    source = open_budget_source(target, read_only=True)
    try:
        calls, following = await source.page(
            scope=args.scope,
            key=args.key,
            provider=args.provider,
            include_settled=args.include_settled,
            cursor=args.cursor,
            limit=args.limit,
        )
    finally:
        await source.close()
    if args.output_format == "json":
        _print_json({"calls": calls, "next_cursor": following})
        return 0
    if calls:
        _print_calls(calls)
    else:
        print("No calls.")
    if following is not None:
        print(f"More: --cursor {terminal_safe(following)}")
    return 0


async def _settle(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu.cli._budget_sources import open_budget_source

    if args.currency is not None and args.amount is None:
        raise ValueError("--currency goes with --amount.")
    source = open_budget_source(target, read_only=False)
    try:
        calls = await _calls(source, args)
        if args.amount is not None:
            currencies = sorted({call["currency"] for call in calls})
            if args.currency is None and len(currencies) > 1:
                raise ValueError(f"Give the --currency of --amount: {' or '.join(currencies)}.")
            if args.currency is not None:
                calls = [call for call in calls if call["currency"] == args.currency]
                if not calls:
                    raise ValueError(f"The call is held in {' and '.join(currencies)}.")
        still_open = [call for call in calls if call["open"]]
        if still_open and not args.yes:
            _ask(still_open, args)
        # A limit whose amount is known answers with the one that stands.
        results = [
            (call, await source.settle(call, amount=args.amount, reason=args.reason))
            for call in calls
        ]
    finally:
        await source.close()
    if args.output_format == "json":
        names = {"request_id", "session_id", "limit_id", "window", "currency"}
        _print_json(
            {
                "calls": [
                    {name: value for name, value in call.items() if name in names} | result
                    for call, result in results
                ]
            }
        )
    else:
        for call, result in results:
            print(terminal_safe(_said(call, result)))
    return 0 if all(result["changed"] for _, result in results) else 1


async def _ask_provider(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu.cli._budget_sources import open_budget_source

    source = open_budget_source(target, read_only=True)
    try:
        calls = [await source.ask(call) for call in await _calls(source, args)]
    finally:
        await source.close()
    if args.output_format == "json":
        _print_json({"calls": calls})
    else:
        _print_calls(calls)
    return 0


async def _calls(source: BudgetSource, args: argparse.Namespace) -> list[dict[str, Any]]:
    """The named request under each limit of the budget key that covers it."""

    calls: list[dict[str, Any]] = []
    cursor = None
    while True:
        page, cursor = await source.page(
            scope=args.scope,
            key=args.key,
            provider=args.provider,
            request_id=args.request_id,
            include_settled=True,
            cursor=cursor,
        )
        # The id as it was given: a server shows one that holds a secret redacted.
        calls += [call | {"request_id": args.request_id} for call in page]
        if cursor is None:
            break
    if not calls:
        raise ValueError(
            f"No call to {args.provider} with request {args.request_id} is kept under this "
            "budget. List them with `cayu budget pending`."
        )
    return calls


def _ask(calls: list[dict[str, Any]], args: argparse.Namespace) -> None:
    """Show what is held and what would be written on standard error, and ask."""

    for call in calls:
        amount = call["held"] if args.amount is None else args.amount
        print(
            terminal_safe(
                f"{call['provider']} request {call['request_id']} in session "
                f"{call['session_id']} holds {call['held']} {call['currency']} of the "
                f"{call['window']} limit. It would count at {amount} {call['currency']}, "
                "for good."
            ),
            file=sys.stderr,
        )
    if not sys.stdin.isatty():
        raise ValueError("Pass --yes to settle without a terminal to confirm. Nothing changed.")
    print("Settle it? [y/N] ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().lower() not in ("y", "yes"):
        raise ValueError("Nothing changed.")


def _said(call: dict[str, Any], result: dict[str, Any]) -> str:
    amount = f"{result['amount']} {call['currency']}"
    limit = f"the {call['window']} limit"
    if result["changed"]:
        return f"The call now counts at {amount} under {limit}."
    who = result["settled_by"] if result["outcome"] == "by_hand" else call["provider"]
    return f"Nothing changed: {who} already said {amount}, and that stands under {limit}."


def _print_calls(calls: list[dict[str, Any]]) -> None:
    headers = {
        "called_at": "Called",
        "provider": "Provider",
        "request_id": "Request",
        "session_id": "Session",
        "window": "Window",
        "held": "Held",
        "charged": "Charged",
        "counted": "Counts now",
        "currency": "Currency",
        "outcome": "Outcome",
    }
    print_table(
        tuple(headers.values()),
        [{title: row[name] for name, title in headers.items()} for row in calls],
    )


def _print_json(value: dict[str, Any]) -> None:
    print(json.dumps({"schema_version": SCHEMA_VERSION, **value}, sort_keys=True))
