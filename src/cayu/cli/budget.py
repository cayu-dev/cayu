"""``cayu budget``: calls that count in full because their charge isn't known, and saying it.

Both commands open the budget ledger in a local store: ``--sqlite``, ``--postgres`` or the
project's own.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, get_args

from cayu.cli._output import add_output_options, print_table, terminal_safe
from cayu.cli._read_targets import ReadTarget, run_read_command

if TYPE_CHECKING:
    from cayu.budgets import (
        BudgetLedger,
        LateRequestCharge,
        LateRequestChargeCursor,
        RequestChargeSettlement,
    )
    from cayu.storage import PostgresBudgetLedger, SQLiteBudgetLedger

SCHEMA_VERSION = "1"


def add_budget_parser(subparsers: Any) -> None:
    from cayu.budgets import BudgetScope

    parser = subparsers.add_parser(
        "budget",
        help="See calls whose charge isn't known yet, and settle one by hand.",
        description=(
            "Under a budget that settles at the provider's charge, a call whose charge isn't "
            "known counts at its whole reservation. List those calls, and say what one was "
            "charged when the provider can't."
        ),
    )
    commands = parser.add_subparsers(dest="budget_command", required=True)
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
    settle.add_argument("--reason", required=True, help="Why, recorded with your user name.")
    settle.add_argument("--yes", action="store_true", help="Write without asking first.")
    for command in (listing, settle):
        command.add_argument(
            "--scope", choices=get_args(BudgetScope), required=True, help="The budget's scope."
        )
        command.add_argument("--key", help="The budget's key, for the scopes agent and causal.")
        target = command.add_mutually_exclusive_group()
        target.add_argument("--sqlite", metavar="PATH", help="Use this SQLite database.")
        target.add_argument("--postgres", metavar="DSN", help="Use this Postgres database.")
        command.set_defaults(server_url=None, application=None, context=None)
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
    run = _pending if args.budget_command == "pending" else _settle
    return run_read_command(args, run, error_code="BUDGET_FAILED", schema_version=SCHEMA_VERSION)


def _open_ledger(
    target: ReadTarget, *, read_only: bool
) -> SQLiteBudgetLedger | PostgresBudgetLedger:
    from cayu.cli.store_targets import SessionStoreBackend
    from cayu.storage.migrations import SchemaMode

    store = target.store
    assert store is not None
    if store.backend is SessionStoreBackend.SQLITE:
        from cayu.storage import SQLiteBudgetLedger

        assert store.sqlite_path is not None
        if not store.sqlite_path.is_file():
            raise ValueError(f"No SQLite database exists at {store.sqlite_path}.")
        return SQLiteBudgetLedger(
            store.sqlite_path, schema_mode=SchemaMode.VALIDATE, read_only=read_only
        )
    from cayu.storage import PostgresBudgetLedger  # It needs the optional driver.

    return PostgresBudgetLedger(store.postgres_dsn, schema_mode=SchemaMode.VALIDATE)


async def _pending(args: argparse.Namespace, target: ReadTarget) -> int:
    ledger = _open_ledger(target, read_only=True)
    try:
        page = await ledger.list_late_request_charges(
            scope=args.scope,
            key=args.key,
            provider_name=args.provider,
            include_settled=args.include_settled,
            after=None if args.cursor is None else _cursor(args.cursor),
            limit=args.limit,
        )
    finally:
        await ledger.close()
    following = None
    if page.next_cursor is not None:
        following = base64.urlsafe_b64encode(page.next_cursor.model_dump_json().encode()).decode()
    if args.output_format == "json":
        calls = [_call(entry) for entry in page.entries]
        _print_json({"calls": calls, "next_cursor": following})
        return 0
    if page.entries:
        _print_calls(page.entries)
    else:
        print("No calls.")
    if following is not None:
        print(f"More: --cursor {following}")
    return 0


async def _settle(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu.cli._knowledge_flags import _local_person

    if args.currency is not None and args.amount is None:
        raise ValueError("--currency goes with --amount.")
    by = _local_person()
    ledger = _open_ledger(target, read_only=False)
    try:
        calls = await _calls(ledger, args)
        if not calls:
            raise ValueError(
                f"No call to {args.provider} with request {args.request_id} is kept under this "
                "budget. List them with `cayu budget pending`."
            )
        if args.amount is not None:
            currencies = sorted({call.record.currency for call in calls})
            if args.currency is None and len(currencies) > 1:
                raise ValueError(f"Give the --currency of --amount: {' or '.join(currencies)}.")
            if args.currency is not None:
                calls = [call for call in calls if call.record.currency == args.currency]
                if not calls:
                    raise ValueError(f"The call is held in {' and '.join(currencies)}.")
        still_open = [call for call in calls if call.open]
        if still_open and not args.yes:
            _ask(still_open, args)
        # A limit whose amount is known answers with the one that stands.
        results = [
            (
                call,
                await ledger.settle_request_charge(
                    reservation_id=call.record.reservation_id,
                    request_id=call.request_id,
                    amount=args.amount,
                    settled_by=by,
                    reason=args.reason,
                ),
            )
            for call in calls
        ]
    finally:
        await ledger.close()
    if args.output_format == "json":
        names = {"request_id", "session_id", "limit_id", "window", "currency"}
        _print_json(
            {
                "calls": [
                    {name: value for name, value in _call(call).items() if name in names}
                    | result.model_dump(mode="json")
                    for call, result in results
                ]
            }
        )
    else:
        for call, result in results:
            print(terminal_safe(_said(call, result)))
    return 0 if all(result.changed for _, result in results) else 1


async def _calls(ledger: BudgetLedger, args: argparse.Namespace) -> list[LateRequestCharge]:
    calls: list[LateRequestCharge] = []
    after = None
    while True:
        page = await ledger.list_late_request_charges(
            scope=args.scope,
            key=args.key,
            provider_name=args.provider,
            request_id=args.request_id,
            include_settled=True,
            after=after,
        )
        calls += page.entries
        after = page.next_cursor
        if after is None:
            return calls


def _ask(calls: list[LateRequestCharge], args: argparse.Namespace) -> None:
    """Show what is held and what would be written on standard error, and ask."""

    for call in calls:
        amount = call.held if args.amount is None else args.amount
        print(
            terminal_safe(
                f"{call.provider_name} request {call.request_id} in session "
                f"{call.record.session_id} holds {call.held} {call.record.currency} of the "
                f"{_window(call)} limit. It would count at {amount} {call.record.currency}, "
                "for good."
            ),
            file=sys.stderr,
        )
    if not sys.stdin.isatty():
        raise ValueError("Pass --yes to settle without a terminal to confirm. Nothing changed.")
    print("Settle it? [y/N] ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().lower() not in ("y", "yes"):
        raise ValueError("Nothing changed.")


def _said(call: LateRequestCharge, result: RequestChargeSettlement) -> str:
    amount = f"{result.amount} {call.record.currency}"
    limit = f"the {_window(call)} limit"
    if result.changed:
        return f"The call now counts at {amount} under {limit}."
    who = result.settled_by if result.outcome == "by_hand" else call.provider_name
    return f"Nothing changed: {who} already said {amount}, and that stands under {limit}."


def _window(call: LateRequestCharge) -> str:
    return call.record.window.storage_key


def _cursor(value: str) -> LateRequestChargeCursor:
    from cayu.budgets import LateRequestChargeCursor

    try:
        return LateRequestChargeCursor.model_validate_json(base64.urlsafe_b64decode(value))
    except ValueError:
        raise ValueError("--cursor must be the next_cursor of an earlier page.") from None


def _call(entry: LateRequestCharge) -> dict[str, Any]:
    record = entry.record
    return {
        "request_id": entry.request_id,
        "provider": entry.provider_name,
        "model": record.model,
        "session_id": record.session_id,
        "agent": record.agent_name,
        "called_at": record.created_at.isoformat(),
        "limit_id": record.budget_limit_id,
        "window": _window(entry),
        "currency": record.currency,
        "held": str(entry.held),
        "charged": None if entry.charged is None else str(entry.charged),
        "counted": str(entry.counted),
        "outcome": entry.outcome or "pending",
        "settled_by": entry.settled_by,
        "reason": entry.reason,
    }


def _print_calls(entries: tuple[LateRequestCharge, ...]) -> None:
    headers = {
        "called_at": "Called",
        "provider": "Provider",
        "request_id": "Request",
        "session_id": "Session",
        "window": "Window",
        "held": "Held",
        "counted": "Counts now",
        "currency": "Currency",
        "outcome": "Charge",
    }
    rows = [_call(entry) for entry in entries]
    print_table(
        tuple(headers.values()),
        [{title: row[name] for name, title in headers.items()} for row in rows],
    )


def _print_json(value: dict[str, Any]) -> None:
    print(json.dumps({"schema_version": SCHEMA_VERSION, **value}, sort_keys=True))
