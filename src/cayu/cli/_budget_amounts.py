"""``cayu budget list|set|clear``: read and change self-hosted budget amounts on a project app."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import re
import sys
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

from cayu._validation import require_durable_clean_nonblank
from cayu.cli._output import add_output_options, output_destination, print_table, terminal_safe
from cayu.cli.project import (
    build_project_app,
    build_project_service,
    close_project_app,
    project_context,
    resolve_project,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.budgets.amounts import BudgetAmountState

SCHEMA_VERSION = "1"
AMOUNT_COMMANDS = frozenset({"list", "set", "clear"})
_DSN_URL_PATTERN = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)


def add_budget_amount_parsers(commands: Any) -> None:
    listing = commands.add_parser(
        "list",
        help="List settable budget limits and their current amounts.",
        description=(
            "List every settable BudgetPolicy limit of the project's application, with its "
            "current amount, code default, revision, and who last changed it."
        ),
    )
    setter = commands.add_parser(
        "set",
        help="Set a new amount for one budget limit while work runs.",
        description=(
            "Set a new amount for one reserving BudgetPolicy limit of the project's application. "
            "The change holds for the next call of every worker sharing the ledger. Without "
            "--expected-revision, shows the current amount and asks in an interactive terminal; "
            "without a terminal, --expected-revision is required."
        ),
    )
    setter.add_argument(
        "name", metavar="NAME", help="The budget limit name (for example app-month)."
    )
    setter.add_argument(
        "amount",
        metavar="AMOUNT",
        type=_positive_amount,
        help="The new budget amount, strictly greater than 0.",
    )
    clearer = commands.add_parser(
        "clear",
        help="Clear a stored budget amount so the limit uses its code default.",
        description=(
            "Clear a stored override for one reserving BudgetPolicy limit of the project's "
            "application so it falls back to the amount configured in code. Without "
            "--expected-revision, shows the current amount and asks in an interactive terminal; "
            "without a terminal, --expected-revision is required."
        ),
    )
    clearer.add_argument(
        "name", metavar="NAME", help="The budget limit name (for example app-month)."
    )

    for command in (setter, clearer):
        command.add_argument(
            "--expected-revision",
            type=_non_negative_int,
            default=None,
            metavar="REV",
            help=(
                "Expected current revision of the budget amount (0 when unset). "
                "Required when stdin is not a terminal."
            ),
        )
        command.add_argument(
            "--as",
            dest="as_subject",
            metavar="SUBJECT",
            help="Who the change is recorded as (default: local:<your user name>).",
        )
    for command in (listing, setter, clearer):
        command.add_argument(
            "--target",
            metavar="MODULE:FACTORY",
            help="Override project discovery with a module:factory target.",
        )
        add_output_options(command, formats=("table", "json"), default="table")


def run_budget_amount_command(args: argparse.Namespace) -> int:
    try:
        with output_destination(args.output):
            return asyncio.run(_run(args))
    except OSError as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 1


async def _run(args: argparse.Namespace) -> int:
    from cayu.budgets.amounts import BudgetAmountConflict
    from cayu.storage.targets import configured_database_url

    dsns: list[str] = []
    env_dsn = configured_database_url()
    if env_dsn:
        dsns.append(env_dsn)
    try:
        return await _execute(args, dsns)
    except BudgetAmountConflict as exc:
        _error(args, _sanitize_error(str(exc), dsns), current=exc.current)
        return 1
    except Exception as exc:
        # Driver, SQLite, project, validation, and runtime failures all return structured errors.
        raw = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        message = _sanitize_error(str(raw) or type(exc).__name__, dsns)
        _error(args, message)
        return 1


async def _execute(args: argparse.Namespace, dsns: list[str]) -> int:
    command = args.budget_command
    actor: str | None = None
    if command != "list":
        raw_actor = _local_subject() if args.as_subject is None else args.as_subject
        actor = require_durable_clean_nonblank(raw_actor, "set_by")
    project = resolve_project(args.target, command=f"cayu budget {command}")
    with project_context(project.root):
        service = (
            None
            if project.service_target is None
            else build_project_service(project.service_target, mode="production", command="Budget")
        )
        app = (
            build_project_app(project.target, command="Budget")
            if service is None
            else service.cayu_app
        )
        _collect_app_dsns(app, dsns)
        try:
            if command == "list":
                return await _list(app, args)
            from cayu.budgets.base import InMemoryBudgetLedger

            if isinstance(app.budget_ledger, InMemoryBudgetLedger):
                raise ValueError(
                    "CLI budget changes require a shared ledger. Use SQLite or PostgreSQL, "
                    "or change the amount in the running application."
                )
            assert actor is not None
            if command == "set":
                return await _set(app, args, actor)
            return await _clear(app, args, actor)
        finally:
            await close_project_app(app)


def _collect_app_dsns(app: CayuApp, dsns: list[str]) -> None:
    for store in (app.budget_ledger, app.session_store):
        for attr in ("_dsn", "dsn"):
            value = getattr(store, attr, None)
            if isinstance(value, str) and value:
                dsns.append(value)


def _sanitize_error(message: str, dsns: Iterable[str]) -> str:
    from cayu.cli.storage import _redact_dsn, _redact_libpq_passwords, _sanitize

    out = message
    for dsn in dsns:
        if dsn:
            out = _sanitize(out, dsn)
    out = _DSN_URL_PATTERN.sub(lambda match: _redact_dsn(match.group(0)), out)
    return _redact_libpq_passwords(out)


async def _list(app: CayuApp, args: argparse.Namespace) -> int:
    app._require_self_hosted_budget_amounts()
    names = app._settable_budget_limit_names()
    states = [await app.read_budget_amount(name) for name in names]
    if args.output_format == "json":
        print(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "budget_application": app.budget_application,
                    "limits": [state.model_dump(mode="json") for state in states],
                },
                sort_keys=True,
            )
        )
        return 0
    if not states:
        print("No settable budget limits.")
        return 0
    _print_states(states)
    return 0


async def _set(app: CayuApp, args: argparse.Namespace, actor: str) -> int:
    expected_revision = args.expected_revision
    if expected_revision is None:
        current = await app.read_budget_amount(args.name)
        expected_revision = _confirm_change(
            current,
            action=f"set to {args.amount} {current.currency}",
            prompt="Change it? [y/N] ",
        )
    updated = await app.set_budget_amount(
        args.name,
        args.amount,
        expected_revision=expected_revision,
        set_by=actor,
    )
    if args.output_format == "json":
        print(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "budget_application": app.budget_application,
                    "limit": updated.model_dump(mode="json"),
                },
                sort_keys=True,
            )
        )
        return 0
    print(
        terminal_safe(
            f"Budget {updated.name} is now {updated.amount} {updated.currency} "
            f"(revision {updated.revision}, set by {updated.set_by})."
        )
    )
    return 0


async def _clear(app: CayuApp, args: argparse.Namespace, actor: str) -> int:
    expected_revision = args.expected_revision
    if expected_revision is None:
        current = await app.read_budget_amount(args.name)
        expected_revision = _confirm_change(
            current,
            action=f"clear back to code default {current.code_amount} {current.currency}",
            prompt="Clear it? [y/N] ",
        )
    updated = await app.clear_budget_amount(
        args.name,
        expected_revision=expected_revision,
        set_by=actor,
    )
    if args.output_format == "json":
        print(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "budget_application": app.budget_application,
                    "limit": updated.model_dump(mode="json"),
                },
                sort_keys=True,
            )
        )
        return 0
    print(
        terminal_safe(
            f"Budget {updated.name} cleared; now {updated.amount} {updated.currency} "
            f"from code (revision {updated.revision}, cleared by {updated.set_by})."
        )
    )
    return 0


def _confirm_change(current: BudgetAmountState, *, action: str, prompt: str) -> int:
    summary = (
        f"Budget {current.name} is currently {current.amount} {current.currency} "
        f"(from {current.source}, code default {current.code_amount} {current.currency}, "
        f"revision {current.revision})."
    )
    if not sys.stdin.isatty():
        raise ValueError(
            f"{summary} Pass --expected-revision {current.revision} without a terminal "
            "to confirm. Nothing changed."
        )
    print(terminal_safe(f"{summary} Would {action}."), file=sys.stderr)
    print(prompt, end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().lower() not in {"y", "yes"}:
        raise ValueError("Nothing changed.")
    return current.revision


def _local_subject() -> str:
    try:
        return f"local:{getpass.getuser()}"
    except (KeyError, OSError):
        raise ValueError("Can't tell your user name; name yourself with --as.") from None


def _positive_amount(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        amount = Decimal("NaN")
    if not amount.is_finite() or amount <= 0:
        raise argparse.ArgumentTypeError("must be a finite amount greater than 0, such as 25")
    return amount


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from None
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _print_states(states: list[BudgetAmountState]) -> None:
    headers = (
        "Limit",
        "Amount",
        "Code amount",
        "Currency",
        "Source",
        "Revision",
        "Set by",
        "Set at",
    )
    rows = [
        {
            "Limit": state.name,
            "Amount": str(state.amount),
            "Code amount": str(state.code_amount),
            "Currency": state.currency,
            "Source": state.source,
            "Revision": str(state.revision),
            "Set by": "-" if state.set_by is None else state.set_by,
            "Set at": "-" if state.set_at is None else state.set_at.isoformat(),
        }
        for state in states
    ]
    print_table(headers, rows)


def _error(
    args: argparse.Namespace,
    message: str,
    *,
    current: BudgetAmountState | None = None,
) -> None:
    if getattr(args, "output_format", None) == "json":
        error_payload: dict[str, Any] = {"message": message}
        if current is not None:
            error_payload["current"] = current.model_dump(mode="json")
        print(
            json.dumps(
                {"schema_version": SCHEMA_VERSION, "error": error_payload},
                sort_keys=True,
            )
        )
    print(f"error: {terminal_safe(message)}", file=sys.stderr)
