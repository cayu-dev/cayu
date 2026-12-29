"""`cayu inbox`: review and decide what an agent is waiting on a person for.

The commands work the same against the project's own application in this process and
against a Cloud Agent (``--application``), through ``cayu.cli._inbox_client``. Arguments
show only through the application's human-review policy (``docs/human-review.md``), and
approving, denying, recovering or dismissing settles the item through the inbox's settle
route.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import html
import json
import re
import secrets
import shlex
import shutil
import sys
import textwrap
import unicodedata
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from cayu._notice_details import NoticeField, notice_role, sorted_by_field
from cayu.cli._agent_commands import organization_words
from cayu.cli._cloud_actor import (
    actor_headers,
    add_acting_agent_argument,
    add_actor_filter_arguments,
)
from cayu.cli._inbox_client import (
    _KINDS,
    CLOUD_SESSION_HELP,
    DECISION_OUTCOMES,
    DENY_ANSWER_HELP,
    REASON_MAX_CHARS,
    CloudInbox,
    InboxClient,
    InboxClientError,
    InboxCounts,
    LocalInbox,
    add_recovery_evidence_arguments,
    check_reason,
    notice_detail,
    recovery_evidence,
)
from cayu.cli._knowledge_merges import merged_note_rows
from cayu.cli._output import add_output_options, output_destination
from cayu.cli.project import (
    ProjectError,
    build_project_app,
    build_project_service,
    close_project_app,
    project_context,
    resolve_project,
)

if TYPE_CHECKING:
    from pydantic import BaseModel

CLI_SCHEMA_VERSION = "1"
#: The purpose `ToolArgumentReview` accepts unless it is configured otherwise.
_DEFAULT_PURPOSE = "approvals"
#: The longest Idempotency-Key Cayu Cloud's inbox settle route takes.
_IDEMPOTENCY_KEY_MAX_CHARS = 128
#: The commands that decide an item, and so say who decides it.
_DECIDING = frozenset({"approve", "deny", "answer", "recover", "dismiss", "acknowledge"})
_CELL_MAX_CHARS = 60
# An answer is one model call, seconds long, and each read on Cloud goes to the Agent.
_ANSWER_POLL_SECONDS = 1.0
_DISMISSABLE = frozenset({"recovery", "approval", "question"})
#: The Runtime's bound on one inbox page, and the page --cursor alone reads.
_MAX_PAGE_LIMIT = 200
_DEFAULT_PAGE_LIMIT = 50
#: How many of Cloud's decision records `cayu inbox decisions` lists at most, and by default.
_MAX_DECISIONS = 1000
_DEFAULT_DECISIONS = 50
#: The most choices `cayu inbox answer --option` numbers.
_MAX_OPTIONS = 1000
#: Decisions that continue the session in this process when the inbox is local.
_CONTINUING = frozenset({"approve", "deny", "answer", "recover"})


def add_inbox_parser(subparsers: Any) -> None:
    """Register ``cayu inbox``."""

    inbox = subparsers.add_parser(
        "inbox",
        help="Review and decide what an agent is waiting on a person for.",
        description=(
            "List an agent's inbox (tool approvals, questions, recovery items, the "
            "application's notices and knowledge proposals), show one item with the arguments "
            "the application's human-review policy lets you see, approve or deny tool "
            "approvals, answer questions, recover tool calls whose outcome is unknown, "
            "acknowledge notices, and dismiss items whose session "
            "won't continue. Without --application it opens the project's application and its store in this process; with "
            "--application NAME it reads that Cayu Cloud Agent with your `cayu cloud login`."
        ),
    )
    commands = inbox.add_subparsers(dest="inbox_command", required=True)

    listing = commands.add_parser(
        "list",
        help="List what is waiting, oldest first.",
        description=(
            "List what is waiting, oldest first, reading the inbox page by page until every "
            "item is listed. Use an item's id with `cayu inbox show`. With --limit it lists one "
            "page in the inbox's own order (approvals, questions and recovery items, then "
            "notices, then knowledge proposals) and prints where the next one starts; pass that "
            "to --cursor, with the same filters, until there is none. It also says how many items of each "
            "kind wait (counts in --json). With --session it reads that session's pending "
            "actions directly. On a Cloud Agent, items asked before the Agent's current "
            "Release are listed in their own section (asked_before_release in --json): they "
            "can still be read and settled."
        ),
    )
    listing.add_argument("--kind", choices=_KINDS, help="Only items of this kind.")
    listing.add_argument("--agent", help="Only this agent's items (exact name).")
    listing.add_argument("--session", help="Only this session's items (public session id).")
    listing.add_argument(
        "--role",
        help="Only the notices the application raised for this role (exact name).",
    )
    listing.add_argument(
        "--sort",
        metavar="FIELD",
        help=(
            "Order the notices by this field of theirs, such as an amount or a due date. "
            "Amounts come first, by currency, then numbers, dates and texts; items without "
            "the field come last. It needs the whole listing, so no --limit or --cursor."
        ),
    )
    listing.add_argument(
        "--descending", action="store_true", help="With --sort, the largest or latest first."
    )
    listing.add_argument(
        "--limit",
        type=_limit(_MAX_PAGE_LIMIT),
        help=f"List one page of at most this many items (1 to {_MAX_PAGE_LIMIT}).",
    )
    listing.add_argument(
        "--cursor",
        help=(
            "Go on from a page: the next_cursor an earlier page printed. It lists one page "
            f"(of --limit items, {_DEFAULT_PAGE_LIMIT} without it)."
        ),
    )
    _add_target_options(listing)

    show = commands.add_parser(
        "show",
        help="Show one item and the arguments you may see.",
        description=(
            "Show one item's state. For a pending approval or question it also shows the "
            "application's human-review view for you: the arguments its policy shows, the "
            "calls the decision covers, and guidance. Nothing is shown that the policy "
            "withholds; without a policy the inbox shows no arguments."
        ),
    )
    _add_item_options(show)
    show.add_argument(
        "--full",
        action="store_true",
        help="Also read each value the review shows only in part, whole.",
    )
    _add_review_options(show)
    _add_target_options(show)

    for decision, verb, what in (
        ("approve", "Approve", "runs the call with the arguments the agent proposed"),
        ("deny", "Deny", "refuses the call; the agent is told it was denied"),
    ):
        command = commands.add_parser(
            decision,
            help=f"{verb} a pending tool approval.",
            description=(
                f"{verb} a pending tool approval: it {what}. When the application has a "
                "human-review policy, the decision is bound to the review you are issued "
                "now, so run `cayu inbox show` first. Approving needs a review that shows "
                "the call; a withheld review can only be denied. Locally the session then "
                "continues in this process until it pauses or ends."
            ),
        )
        _add_item_options(command)
        command.add_argument(
            "--reason",
            help=f"Why, recorded with the decision (at most {REASON_MAX_CHARS} characters)."
            + (f" {DENY_ANSWER_HELP}" if decision == "deny" else ""),
        )
        command.add_argument(
            "--adopt-profile",
            action="store_true",
            help=(
                "The Agent's execution profile changed while the approval waited (the "
                "settle was refused with profile_changed): settle it with the current "
                "profile adopted, if the application's ExecutionProfilePolicy allows it. "
                "Needs --reason, recorded with the adoption."
            ),
        )
        _add_continuation_options(command)
        if decision == "approve":
            command.add_argument(
                "--knowledge-seen",
                metavar="DIGEST",
                help=(
                    "Approve only what you were shown: the knowledge digest `cayu inbox show` "
                    "printed. Refused with knowledge_changed, and the call keeps waiting, "
                    "when what it rests on has changed since."
                ),
            )
            _add_grant_options(command)
        _add_review_options(command)
        _add_target_options(command)
        add_acting_agent_argument(command)

    ask = commands.add_parser(
        "ask",
        help="Ask the agent about an approval or question before you decide it.",
        description=(
            "Ask the agent about an approval or question it is waiting on, and print its "
            "answer. The question goes to a side conversation that starts from the paused "
            "session and has no tools: it can explain and can't act, and the item stays as it "
            "is until you decide it. Ask again to go on with the conversation. Without "
            "QUESTION it prints what was said so far, which also works once the item is "
            "settled. An answer is one turn on the paused session's budget."
        ),
    )
    _add_item_options(ask)
    ask.add_argument(
        "question",
        metavar="QUESTION",
        nargs="?",
        help="What to ask. With --session, the only positional argument.",
    )
    _add_target_options(ask)

    answer = commands.add_parser(
        "answer",
        help="Answer a pending question.",
        description=(
            "Answer a question the agent asked (ask_user), or one a notice asks: with TEXT, "
            "or with --option N, "
            "one of the question's choices as `cayu inbox show` numbers them. The answer "
            "goes through the same settle and human-review flow as the dashboards and is "
            "recorded with you as its decider. Locally the session then continues in this "
            "process until it pauses or ends. A notice's question continues no session; it "
            "takes only the answer, and only one of its choices when it has any."
        ),
    )
    _add_item_options(answer)
    answer.add_argument(
        "text",
        metavar="TEXT",
        nargs="?",
        help="The answer. With --session, the only positional argument.",
    )
    answer.add_argument(
        "--option",
        type=_limit(_MAX_OPTIONS),
        metavar="N",
        help="Answer with the question's choice number N (from 1), instead of TEXT.",
    )
    answer.add_argument(
        "--reason",
        help=f"Why, recorded with the answer (at most {REASON_MAX_CHARS} characters).",
    )
    _add_continuation_options(answer)
    _add_review_options(answer)
    _add_target_options(answer)
    add_acting_agent_argument(answer)

    recover = commands.add_parser(
        "recover",
        help="Recover a tool call whose outcome is unknown, continuing its session.",
        description=(
            "Recover a recovery item: a tool call that started and recorded no outcome. "
            "`cayu inbox show` says what the item takes. For an external call whose tool has "
            "a reconciler, Cayu asks the external system: with no evidence it looks the call "
            "up, and with --structured it checks the effect you name (the fields "
            "`cayu inbox show` lists). The call's result is the reconciler's answer, not your "
            "text. For a call with no effect record, say what happened with --outcome and "
            "--message. A person's word alone never settles an external call, so an external "
            "call with no reconciler can only be dismissed. Locally the session then "
            f"continues in this process until it pauses or ends. {CLOUD_SESSION_HELP}"
        ),
    )
    _add_item_options(recover)
    recover.add_argument(
        "--reason",
        required=True,
        help=f"Why, recorded with the recovery (at most {REASON_MAX_CHARS} characters).",
    )
    add_recovery_evidence_arguments(recover)
    _add_continuation_options(recover, claim=False)
    _add_target_options(recover)
    add_acting_agent_argument(recover)

    dismiss = commands.add_parser(
        "dismiss",
        help="Dismiss an item whose session won't continue, ending that session.",
        description=(
            "Dismiss an item when its session will never continue, such as one from a run "
            "that ended long ago or one stranded by a changed release. A recovery item (a "
            "tool call that started with no recorded outcome) abandons its session: the "
            "call's outcome stays unknown and it never runs again. An approval or a question "
            "closes its session, as `cayu session close` does: nothing is approved, denied "
            "or answered. Either way the session fails with your reason recorded, keeps its "
            "history, and can't be resumed. A session that is still active, whose tasks or "
            "child sessions are running, or that waits on something else is refused. "
            f"{CLOUD_SESSION_HELP}"
        ),
    )
    _add_item_options(dismiss)
    dismiss.add_argument(
        "--reason",
        required=True,
        help=f"Why, recorded with the abandonment (at most {REASON_MAX_CHARS} characters).",
    )
    _add_target_options(dismiss)
    add_acting_agent_argument(dismiss)

    acknowledge = commands.add_parser(
        "acknowledge",
        help="Acknowledge a notice the application raised.",
        description=(
            "Acknowledge a notice: say you saw it, which takes it out of the inbox. The "
            "application still resolves it once the condition clears; if it raises the same "
            "notice after that, it comes back as a new item. Your acknowledgement and reason "
            "are recorded with it."
        ),
    )
    _add_item_options(acknowledge)
    acknowledge.add_argument(
        "--reason",
        help=f"Why, recorded with the acknowledgement (at most {REASON_MAX_CHARS} characters).",
    )
    acknowledge.add_argument(
        "--idempotency-key",
        metavar="KEY",
        help=(
            "With --application: send the acknowledgement under this key (1 to "
            f"{_IDEMPOTENCY_KEY_MAX_CHARS} characters), so sending it again with the same key "
            "acts once. Without one a fresh key is chosen."
        ),
    )
    _add_target_options(acknowledge)
    add_acting_agent_argument(acknowledge)

    from cayu.cli._notice_erasure import add_notice_delete_parser

    add_notice_delete_parser(commands)

    decisions = commands.add_parser(
        "decisions",
        help="List the decisions Cayu Cloud carried to an Agent and what it answered.",
        description=(
            "List Cayu Cloud's records of the decisions it carried to a Cloud Agent's inbox, "
            "newest first: who decided what on which item and session, and what the Agent "
            "answered (settled, replayed, refused with its code, or failed when Cloud couldn't "
            "tell, as after a decision_outcome_unknown). Use it to see what happened to a batch "
            "of decisions without reading every item again, including items whose id changed "
            "with a new Release (choose them by --session). Cloud-only: it needs --application."
        ),
    )
    decisions.add_argument(
        "--since",
        type=_record_time,
        help="Asked at or after this time: a span back from now (90m, 12h, 2d) or ISO 8601.",
    )
    decisions.add_argument(
        "--until",
        type=_record_time,
        help="Asked before this time: a span back from now or an ISO 8601 time.",
    )
    decisions.add_argument(
        "--outcome",
        action="append",
        choices=DECISION_OUTCOMES,
        help="Only this outcome; repeat it for several.",
    )
    decisions.add_argument("--item", metavar="ITEM_ID", help="Only decisions on this item.")
    decisions.add_argument(
        "--session", metavar="SESSION_ID", help="Only decisions on this session's items."
    )
    add_actor_filter_arguments(decisions)
    decisions.add_argument(
        "--limit",
        type=_limit(_MAX_DECISIONS),
        default=_DEFAULT_DECISIONS,
        help=f"List at most this many (1 to {_MAX_DECISIONS}, default {_DEFAULT_DECISIONS}).",
    )
    decisions.add_argument(
        "--cursor", help="Go on from a listing: the next_cursor it printed, with the same filters."
    )
    where = decisions.add_argument_group("where the inbox is")
    where.add_argument(
        "--application",
        metavar="NAME",
        required=True,
        help="The Cayu Cloud Agent's name or slug, read with your `cayu cloud login`.",
    )
    where.add_argument(
        "--context",
        type=Path,
        help="Private Cayu Cloud context JSON (default: the selected one).",
    )
    where.add_argument(
        "--timeout-seconds",
        type=_positive_seconds,
        default=60.0,
        help="How long one Cayu Cloud request may take (default 60).",
    )
    add_output_options(decisions, formats=("json", "table"), default="table")


def _add_item_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "item_id",
        metavar="ITEM_ID",
        nargs="?",
        help="The item's id, from `cayu inbox list`. Or name its session with --session.",
    )
    parser.add_argument(
        "--session",
        metavar="SESSION_ID",
        help=(
            "Instead of ITEM_ID: the session waiting (public session id), read directly. "
            "Refused when the session waits on more than one item; name the item then."
        ),
    )


def _add_continuation_options(parser: argparse.ArgumentParser, *, claim: bool = True) -> None:
    parser.add_argument(
        "--wait-seconds",
        type=_wait_seconds,
        default=3600.0,
        help=(
            "Locally, how long to wait for the work the decision continues in this process "
            "before stopping it; a stopped session can be resumed (default 3600)."
        ),
    )
    if not claim:
        return
    parser.add_argument(
        "--claim-task",
        action="store_true",
        help=(
            "The session belongs to a task whose worker let it go while it waits: let the "
            "runtime claim the task's continuation, as the dashboard's option does. A task "
            "another worker holds is refused."
        ),
    )


_GRANT_OPTIONS = ("scope", "expires_in_seconds", "sample_rate_bps", "justification", "pin")


def _add_grant_options(parser: argparse.ArgumentParser) -> None:
    from cayu.approvals.authorization_grants import TOOL_AUTHORIZATION_GRANT_MAX_LIFETIME_SECONDS

    remember = parser.add_argument_group(
        "remembering the approval",
        "A tool authorization grant: later calls of the same kind run without asking. The "
        "application must host its grants, its policy must offer this call, and its grant "
        "authority must let you. See `cayu grants`.",
    )
    remember.add_argument(
        "--remember",
        action="store_true",
        help="Approve the call and remember the approval as a grant.",
    )
    remember.add_argument(
        "--scope",
        choices=("session", "workspace"),
        help=(
            "Where the grant applies: this session (default), or every session in the "
            "same workspace, when the application named that workspace."
        ),
    )
    remember.add_argument(
        "--expires-in-seconds",
        type=_whole_number(1, TOOL_AUTHORIZATION_GRANT_MAX_LIFETIME_SECONDS),
        metavar="SECONDS",
        help="How long the grant lasts (default: until it is revoked).",
    )
    remember.add_argument(
        "--sample-rate-bps",
        type=_whole_number(0, 10_000),
        metavar="BPS",
        help=(
            "How many of every 10000 granted calls still go to a person, chosen by the "
            "call's identity (default: the application's rate)."
        ),
    )
    remember.add_argument(
        "--justification",
        help="Why the approval is remembered, recorded on the grant.",
    )
    remember.add_argument(
        "--pin",
        action="append",
        metavar="PATH",
        help=(
            "For a grant that covers any call to the tool: an argument path that must keep "
            "the value it has on this call. Repeat it for several."
        ),
    )


def _grant_request(args: argparse.Namespace) -> dict[str, Any] | None:
    """The grant `cayu inbox approve --remember` asks for, or None without --remember."""

    given = [
        "--" + name.replace("_", "-")
        for name in _GRANT_OPTIONS
        if getattr(args, name, None) is not None
    ]
    if not getattr(args, "remember", False):
        if given:
            raise ValueError(f"{', '.join(given)} applies with --remember.")
        return None
    if args.as_subject is not None:
        raise ValueError(
            "--remember can't be combined with --as: a person's own inbox serves no grants. "
            "Name who you are with --reviewer instead."
        )
    if args.claim_task or args.adopt_profile:
        raise ValueError(
            "--remember can't be combined with --claim-task or --adopt-profile: a grant is "
            "made from an approval of the session's own, under its current profile."
        )
    grant: dict[str, Any] = {"scope": args.scope or "session"}
    if args.expires_in_seconds is not None:
        grant["expires_in_seconds"] = args.expires_in_seconds
    if args.sample_rate_bps is not None:
        grant["sampled_review_rate_bps"] = args.sample_rate_bps
    if args.justification is not None:
        grant["justification"] = args.justification
    if args.pin:
        grant["pinned_argument_paths"] = list(args.pin)
    return grant


def _add_review_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--purpose",
        help=(
            "The human-review purpose to ask for (default: the application's own, or "
            f'"{_DEFAULT_PURPOSE}" for a Cloud Agent).'
        ),
    )


def _add_target_options(parser: argparse.ArgumentParser) -> None:
    where = parser.add_argument_group("where the inbox is")
    target = where.add_mutually_exclusive_group()
    target.add_argument(
        "--application",
        metavar="NAME",
        help="A Cayu Cloud Agent's name or slug, read with your `cayu cloud login`.",
    )
    target.add_argument(
        "--target",
        metavar="MODULE:FACTORY",
        help="Override project discovery with a module:factory target (local only).",
    )
    where.add_argument(
        "--context",
        type=Path,
        help="Private Cayu Cloud context JSON (with --application; default: the selected one).",
    )
    where.add_argument(
        "--timeout-seconds",
        type=_positive_seconds,
        default=60.0,
        help="How long one Cayu Cloud request may take (default 60).",
    )
    where.add_argument(
        "--reviewer",
        metavar="SUBJECT",
        help=(
            "Who local decisions are recorded as, and who the human-review policy sees "
            "(default: local:<your user name>). A Cloud Agent records your login."
        ),
    )
    where.add_argument(
        "--as",
        dest="as_subject",
        metavar="SUBJECT",
        help=(
            "Locally, read and decide as this person through the application's resource "
            "access policy (`app.access(SUBJECT).inbox`): only the approvals and questions "
            "of sessions they may continue, recorded as decided by them."
        ),
    )
    add_output_options(parser, formats=("json", "table"), default="table")


def run_inbox(args: argparse.Namespace) -> int:
    if args.inbox_command == "delete-notices":
        from cayu.cli._notice_erasure import run_notice_delete

        return run_notice_delete(args)
    try:
        with output_destination(args.output):
            return asyncio.run(_run(args))
    except OSError as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 1


async def _run(args: argparse.Namespace) -> int:
    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_auth import CloudAuthError
    from cayu.cli.cloud import CloudCommandError

    try:
        if args.inbox_command == "decisions":
            async with _inbox(args) as inbox:
                return await _decisions(args, inbox)
        reason = getattr(args, "reason", None)
        if reason is not None:
            check_reason(reason)
        if args.application is not None and args.reviewer is not None:
            raise ValueError("--reviewer applies to the local inbox; a Cloud Agent records you.")
        idempotency_key = getattr(args, "idempotency_key", None)
        if idempotency_key is not None:
            if args.application is None:
                raise ValueError(
                    "--idempotency-key applies to a Cayu Cloud Agent (--application); "
                    "the local inbox takes no key."
                )
            if not 1 <= len(idempotency_key) <= _IDEMPOTENCY_KEY_MAX_CHARS:
                raise ValueError(
                    f"--idempotency-key must be 1 to {_IDEMPOTENCY_KEY_MAX_CHARS} characters."
                )
            if (
                not idempotency_key.isascii()
                or not idempotency_key.isprintable()
                or idempotency_key != idempotency_key.strip()
            ):
                raise ValueError(
                    "--idempotency-key must be printable ASCII without surrounding whitespace."
                )
        if getattr(args, "acting_agent", None) is not None and args.application is None:
            raise ValueError(
                "--acting-agent applies to a Cayu Cloud Agent (--application); the local inbox "
                "records only its reviewer."
            )
        if args.as_subject is not None and (
            args.application is not None or args.reviewer is not None
        ):
            raise ValueError(
                "--as reads the local application as that person; it can't be combined with "
                "--application or --reviewer."
            )
        if args.inbox_command == "answer":
            _answer_arguments(args)
        if args.inbox_command == "ask":
            _ask_arguments(args)
        if args.inbox_command == "recover":
            args.recover_evidence = recovery_evidence(args)
        if args.inbox_command != "list" and (args.item_id is None) == (args.session is None):
            raise ValueError("Name the item with ITEM_ID or its session with --session.")
        if getattr(args, "adopt_profile", False) and reason is None:
            raise ValueError("--adopt-profile needs --reason, recorded with the adoption.")
        if args.inbox_command == "list":
            if args.as_subject is not None and (args.role is not None or args.sort is not None):
                raise ValueError(
                    "--role and --sort select and order notices, and a person's own inbox (--as) "
                    "holds only approvals and questions. List notices without --as."
                )
            if args.role is not None:
                notice_role(args.role)
            if args.sort is None and args.descending:
                raise ValueError("--descending applies with --sort.")
            if args.sort is not None and (args.limit is not None or args.cursor is not None):
                raise ValueError(
                    "--sort orders the whole listing, so it can't go with --limit or --cursor."
                )
        if args.inbox_command == "approve":
            # Before the application is opened: a wrong combination changes nothing.
            _grant_request(args)
        async with _inbox(args) as inbox:
            if args.inbox_command == "list":
                return await _list(args, inbox)
            if args.inbox_command == "show":
                return await _show(args, inbox)
            if args.inbox_command == "ask":
                return await _ask(args, inbox)
            return await _decide(args, inbox)
    except InboxClientError as exc:
        message = str(exc)
        waiting = exc.item or {}
        if exc.code in {"evidence_rejected", "outcome_still_unknown"} and isinstance(
            waiting.get("item"), dict
        ):
            message += f" It waits again as {_plain(waiting.get('id'))}."
        if exc.code == "profile_changed":
            message += (
                " Settle it again with --adopt-profile --reason TEXT to adopt the Agent's "
                "current execution profile."
            )
        _render_error(args, exc.code, message, item=exc.item)
    except (CloudApiError, CloudAuthError, CloudCommandError) as exc:
        _render_error(args, exc.category, str(exc))
    except ProjectError as exc:
        _render_error(args, "project_unavailable", str(exc))
    except ValueError as exc:
        _render_error(args, "invalid_input", str(exc))
    return 1


@asynccontextmanager
async def _inbox(
    args: argparse.Namespace, *, command: str = "cayu inbox"
) -> AsyncIterator[InboxClient]:
    if args.application is not None:
        from cayu.cli.cloud import cloud_client, resolve_application_id

        client = cloud_client(context=args.context, timeout_seconds=args.timeout_seconds)
        application_id = await asyncio.to_thread(resolve_application_id, client, args.application)
        given = getattr(args, "idempotency_key", None)
        options: dict[str, Any] = {} if given is None else {"idempotency_key": lambda: given}
        # Only a decision says who makes it: a read, and `cayu grants`, name nobody.
        if getattr(args, "inbox_command", None) in _DECIDING:
            options["actor"] = actor_headers(args.acting_agent)
        yield CloudInbox(client, application_id, where=_where(args), **options)
        return
    project = resolve_project(args.target, command=command)
    with project_context(project.root):
        # A project's public service gives the sessions it started their continuation
        # policies, so its sessions are continued as `cayu serve` continues them.
        service = (
            None
            if project.service_target is None
            else build_project_service(project.service_target, mode="production", command="Inbox")
        )
        app = (
            build_project_app(project.target, command="Inbox")
            if service is None
            else service.cayu_app
        )
        command_name = getattr(args, "inbox_command", None)
        deciding = command_name in _CONTINUING
        asking = command_name == "ask" and args.question is not None
        local: LocalInbox | None = None
        try:
            as_subject = args.as_subject
            reviewer = as_subject or args.reviewer or _local_reviewer()
            if deciding or asking:
                # A decision or a question runs the agent here, so start what a server starts first;
                # closing the app stops it.
                await app.start_model_slots()
                # A demonstration session continues here as under `cayu serve --dev`.
                from cayu.cli.serve import register_demo_provider

                register_demo_provider(app)
            local = LocalInbox(
                app,
                reviewer=reviewer,
                continuation_loop_policies=None
                if service is None
                else service._continuation_loop_policies,
                wait_seconds=args.wait_seconds if deciding else None,
                scoped=as_subject is not None,
            )
            yield local
        finally:
            if local is not None:
                await local.aclose()
            # Closing waits for the work a decision continued in this process, such as a
            # parent the approved child resumes, before stopping what is left.
            if deciding:
                remaining = None if local is None else local.remaining_wait_seconds()
                # Shutdown gets what the continuation wait left, and a moment at least.
                timeout = args.wait_seconds if remaining is None else max(remaining, 0.05)
                await close_project_app(app, timeout_s=timeout)
            else:
                await close_project_app(app)


async def _list(args: argparse.Namespace, inbox: InboxClient) -> int:
    # A cursor goes on from a page, so it lists one page too.
    limit = _DEFAULT_PAGE_LIMIT if args.limit is None and args.cursor is not None else args.limit
    listing = await inbox.list_items(
        kind=args.kind,
        session_id=args.session,
        agent_name=args.agent,
        role=args.role,
        limit=limit,
        cursor=args.cursor,
    )
    if args.sort is not None:
        listing = replace(
            listing,
            items=sorted_by_field(
                listing.items, args.sort, fields=_notice_fields, descending=args.descending
            ),
        )
        if listing.items and not any(
            field.name == args.sort for item in listing.items for field in _notice_fields(item)
        ):
            note = f"No listed item has the field {args.sort!r}, so nothing was sorted."
            listing = replace(listing, notes=[*listing.notes, note])
    if limit is None:
        # A whole listing counts what it listed: every kind, or the one --kind names.
        counts = (
            InboxCounts.of(listing.items, kinds=None if args.kind is None else (args.kind,))
            if listing.complete
            else InboxCounts(None, "listing_incomplete")
        )
    else:
        # One page can't say how many wait; the inbox counts them without listing them.
        try:
            counts = await inbox.counts(
                session_id=args.session, agent_name=args.agent, role=args.role
            )
        except InboxClientError as exc:
            counts = InboxCounts(None, exc.code)
    if args.output_format == "json":
        _print_json(
            {
                "where": inbox.where,
                "items": listing.items,
                "complete": listing.complete,
                "notes": listing.notes,
                "next_cursor": listing.next_cursor,
                "counts": counts.counts,
                "counts_unavailable_reason": counts.unavailable_reason,
            }
        )
        return 0
    current = [item for item in listing.items if item.get("asked_before_release") is not True]
    earlier = [item for item in listing.items if item.get("asked_before_release") is True]
    if not listing.items:
        print("Nothing is waiting.")
    elif current:
        _print_items(current)
    if earlier:
        if current:
            print()
        print(
            f"Asked before the Agent's current Release ({len(earlier)}). They may still "
            "resume: show and settle them by id, or dismiss the ones that won't."
        )
        _print_items(earlier)
    if counts.counts is not None:
        waiting = ", ".join(f"{kind} {number}" for kind, number in counts.counts.items())
        print(f"\nWaiting: {waiting}.")
    for note in listing.notes:
        print(f"note: {_plain(note)}", file=sys.stderr)
    if listing.next_cursor is not None:
        print(
            f"note: more items follow; list them with --cursor {_plain(listing.next_cursor)}",
            file=sys.stderr,
        )
    elif not listing.complete:
        print("note: this listing may not hold every item.", file=sys.stderr)
    return 0


async def _decisions(args: argparse.Namespace, inbox: InboxClient) -> int:
    assert isinstance(inbox, CloudInbox)
    filters: dict[str, str | list[str]] = {
        name: value
        for name, value in (
            ("since", None if args.since is None else args.since.isoformat()),
            ("until", None if args.until is None else args.until.isoformat()),
            ("outcome", args.outcome),
            ("item_id", args.item),
            ("session_id", args.session),
            ("actor_type", args.actor_type),
            ("acting_agent", args.acting_agent),
        )
        if value is not None
    }
    records = await inbox.decisions(filters=filters, limit=args.limit, cursor=args.cursor)
    if args.output_format == "json":
        _print_json(
            {
                "where": inbox.where,
                "items": records.items,
                "next_cursor": records.next_cursor,
                "filters": records.filters,
            }
        )
        return 0
    if not records.items:
        print("Cayu Cloud has no decision records that match.")
    else:
        _print_table(
            ("requested", "decision", "outcome", "code", "kind", "item", "session", "by"),
            [
                {
                    "requested": row.get("requested_at"),
                    "decision": row.get("decision"),
                    "outcome": row.get("outcome"),
                    "code": row.get("outcome_code"),
                    "kind": row.get("item_kind"),
                    "item": row.get("item_id"),
                    "session": row.get("session_id"),
                    "by": (
                        f"{row.get('decided_by')} via {row['acting_agent']}"
                        if row.get("acting_agent")
                        else row.get("decided_by")
                    ),
                }
                for row in records.items
            ],
        )
    if records.next_cursor is not None:
        print(
            "note: more decisions follow; list them with the same filters and "
            f"--cursor {_plain(records.next_cursor)}",
            file=sys.stderr,
        )
    return 0


def _notice_fields(item: dict[str, Any]) -> list[NoticeField]:
    return [NoticeField.model_validate(field) for field in notice_detail(item, "fields") or ()]


def _field_texts(item: dict[str, Any]) -> list[str]:
    """A notice's fields as ``name: value``, each on one line, so a value can't pass for
    another field."""

    return [
        _plain(
            f"{field['name']}: {field['value']}"
            + (f" {field['currency']}" if field.get("currency") else "")
        ).replace("\n", " ")
        for field in (item.get("notice") or {}).get("fields") or ()
    ]


def _print_items(items: list[dict[str, Any]]) -> None:
    rows = [
        {
            "kind": item.get("kind"),
            "agent": item.get("agent_name"),
            "session": item.get("session_id"),
            "what": _summary(item),
            "created": item.get("created_at"),
            "id": item.get("id"),
        }
        for item in items
    ]
    _print_table(("kind", "agent", "session", "what", "created", "id"), rows)


async def _resolve_item_id(
    args: argparse.Namespace, inbox: InboxClient, kinds: frozenset[str] | None = None
) -> str:
    """ITEM_ID, or the one item of ``--session`` (of ``kinds``) waiting, read directly."""

    if args.item_id is not None:
        return str(args.item_id)
    listing = await inbox.list_items(kind=None, session_id=args.session, agent_name=None)
    items = [
        item
        for item in listing.items
        if item.get("session_id") == args.session and (kinds is None or item.get("kind") in kinds)
    ]
    if len(items) == 1 and listing.complete:
        args.item_id = str(items[0]["id"])
        return args.item_id
    if len(items) == 1:
        # Another item of the session may be among those that couldn't be read.
        raise InboxClientError(
            "listing_incomplete",
            f"Session {_plain(args.session)}'s items couldn't all be read, so "
            f"{_plain(items[0].get('id'))} may not be its only one; name the item. "
            + " ".join(_plain(note) for note in listing.notes),
        )
    what = "item" if kinds is None else " or ".join(sorted(kinds)) + " item"
    if not items:
        unread = "" if listing.complete else " " + " ".join(listing.notes)
        raise InboxClientError(
            "no_pending_item",
            f"Session {_plain(args.session)} isn't waiting on an {what} in the inbox.{unread}",
        )
    ids = ", ".join(f"{_plain(item.get('id'))} ({_plain(item.get('kind'))})" for item in items)
    raise InboxClientError(
        "several_pending_items",
        f"Session {_plain(args.session)} waits on {len(items)} items; name one: {ids}",
    )


async def _show(args: argparse.Namespace, inbox: InboxClient) -> int:
    state = await inbox.item(await _resolve_item_id(args, inbox))
    item = state.get("item") if state.get("status") == "pending" else None
    review: dict[str, Any] | None = None
    review_error: InboxClientError | None = None
    long_text: dict[str, dict[str, Any]] = {}
    if isinstance(item, dict) and _has_review(item, inbox):
        try:
            review = await inbox.review(
                args.item_id, str(item["session_id"]), purpose=_purpose(args, inbox)
            )
        except InboxClientError as exc:
            review_error = exc
        if review is not None and not _review_matches(review, item):
            review, review_error = None, _review_mismatch()
        if review is not None and (await inbox.item(args.item_id)).get("status") != "pending":
            # Settled while the review was read: the session's review may be another one's.
            review, review_error = None, _review_mismatch()
        if review is not None and args.full and review.get("reference") is not None:
            for long_field in review.get("long_fields") or ():
                key = str(long_field.get("key"))
                long_text[key] = await inbox.long_field(
                    args.item_id,
                    str(item["session_id"]),
                    reference=review["reference"],
                    key=key,
                )
    if args.output_format == "json":
        _print_json(
            {
                "where": inbox.where,
                "item": state,
                "review": None if review is None else _public_review(review),
                "review_error": None
                if review_error is None
                else {"code": review_error.code, "message": str(review_error)},
                "long_fields": {key: _public_long_field(value) for key, value in long_text.items()},
            }
        )
        return 0
    _print_state(state, review)
    if isinstance(item, dict) and (
        item.get("kind") in {"approval", "recovery"}
        or review is not None
        or review_error is not None
    ):
        print()
        _print_arguments(item, review, review_error, long_text)
    if isinstance(item, dict) and item.get("kind") == "recovery":
        print()
        if args.application is not None:
            print(CLOUD_SESSION_HELP)
        print(_recovery_hint(args, item))
    return 0


async def _ask(args: argparse.Namespace, inbox: InboxClient) -> int:
    item_id = await _resolve_item_id(args, inbox, frozenset({"approval", "question"}))
    told = (
        await inbox.conversation(item_id)
        if args.question is None
        else await inbox.ask(item_id, args.question)
    )
    # A person waits here for the answer; Ctrl-C stops waiting, not the agent.
    while told.get("answering") is True:
        await asyncio.sleep(_ANSWER_POLL_SECONDS)
        told = await inbox.conversation(item_id)
    failed = told.get("failed") is True
    if args.output_format == "json":
        _print_json({"where": inbox.where, "conversation": told})
        return 1 if failed else 0
    messages = [one for one in told.get("messages") or () if isinstance(one, dict)]
    if args.question is not None:
        # Only the answer: the person just typed the question.
        messages = [] if failed else messages[-1:]
    elif not messages:
        print("You haven't asked the agent about this item.")
    for index, message in enumerate(messages):
        if index:
            print()
        who = "Agent" if message.get("sender") == "agent" else "You"
        # Later lines are indented, so an answer can't print one that looks like the person's.
        said = f"{who}: {_plain(message.get('text'))}".split("\n")
        print("\n    ".join(part for line in said for part in _wrapped(line, 4, sys.stdout)))
    if failed:
        print("error: the agent didn't answer; ask again.", file=sys.stderr)
        return 1
    return 0


_RECOVERY_READ_ONLY = "Ask someone with full access to recover this call or end the session."


def _recovery_hint(args: argparse.Namespace, item: dict[str, Any]) -> str:
    """What recovering a recovery item takes, and the command that does it."""

    if item.get("decisions") == []:
        return _RECOVERY_READ_ONLY
    where = _where(args)
    command = f"cayu inbox recover {_plain(item.get('id'))} --reason TEXT"
    recovery = item.get("recovery")
    if not isinstance(recovery, dict):
        return (
            "It can't be recovered here: nothing can check what the call did. Dismiss it with "
            f"`cayu inbox dismiss {_plain(item.get('id'))} --reason TEXT{where}`."
        )
    answer = " --answer TEXT" if recovery.get("answer_required") is True else ""
    if recovery.get("evidence") == "outcome":
        return (
            "It has no effect record: say what happened with "
            f"`{command} --outcome completed|failed --message TEXT{answer}{where}`, and "
            "optionally its structured result with --structured."
        )
    schema = recovery.get("evidence_schema")
    properties = schema.get("properties") if isinstance(schema, dict) else None
    fields = ", ".join(_plain(name) for name in properties) if isinstance(properties, dict) else ""
    pointer = "--structured JSON naming the effect" + (f" ({fields})" if fields else "")
    if recovery.get("evidence") == "lookup":
        return (
            f"The tool's reconciler can look the call up: `{command}{answer}{where}`. Or "
            f"name the effect with {pointer}."
        )
    return (
        f"The tool's reconciler checks the effect you name with {pointer}: "
        f"`{command} --structured JSON{answer}{where}`."
    )


async def _decide(args: argparse.Namespace, inbox: InboxClient) -> int:
    decision = args.inbox_command
    kinds = {
        "dismiss": _DISMISSABLE,
        "recover": frozenset({"recovery"}),
        "answer": frozenset({"question"}),
        "acknowledge": frozenset({"notice"}),
    }.get(decision, frozenset({"approval"}))
    state = await inbox.item(await _resolve_item_id(args, inbox, kinds))
    item = state.get("item")
    if state.get("status") != "pending" or not isinstance(item, dict):
        raise InboxClientError(
            "not_pending",
            f"This item is {state.get('status')}, so there is nothing to {decision}.",
            item=state,
        )
    if decision == "dismiss" and item.get("kind") not in _DISMISSABLE:
        raise InboxClientError(
            "not_dismissable",
            "`cayu inbox dismiss` dismisses recovery items, approvals and questions; "
            f"this item is a {item.get('kind')}.",
        )
    asks = item.get("kind") == "notice" and item.get("question") is not None
    if decision == "answer" and item.get("kind") != "question" and not asks:
        raise InboxClientError(
            "not_a_question",
            f"`cayu inbox answer` answers questions; this item is a {item.get('kind')}.",
        )
    if decision == "recover" and item.get("kind") != "recovery":
        raise InboxClientError(
            "not_a_recovery_item",
            f"`cayu inbox recover` recovers recovery items; this item is a {item.get('kind')}.",
        )
    if decision == "recover":
        _check_recovery(args, item, state)
    if decision == "acknowledge" and item.get("kind") != "notice":
        raise InboxClientError(
            "not_a_notice",
            f"`cayu inbox acknowledge` acknowledges notices; this item is a {item.get('kind')}.",
        )
    if decision in {"approve", "deny"} and item.get("kind") != "approval":
        raise InboxClientError(
            "not_an_approval",
            f"`cayu inbox {decision}` settles tool approvals; this item is a {item.get('kind')}.",
        )
    if asks and decision == "acknowledge":
        raise InboxClientError(
            "asks_a_question",
            "This notice asks a question: answer it with `cayu inbox answer`.",
            item=state,
        )
    body: dict[str, Any] = {"decision": decision}
    review: dict[str, Any] | None = None
    if decision == "answer":
        body["answer"] = _chosen_answer(args, item)
    if args.reason is not None:
        body["reason"] = args.reason
    if decision == "recover":
        body.update(args.recover_evidence)
    if getattr(args, "knowledge_seen", None) is not None:
        body["knowledge_seen"] = args.knowledge_seen
    if getattr(args, "claim_task", False):
        body["task_continuation"] = "claim"
    if getattr(args, "adopt_profile", False):
        body["profile_adoption"] = {
            "idempotency_key": secrets.token_urlsafe(24),
            "reason": args.reason,
        }
    # A recovery's evidence is checked by the tool's reconciler, not shown in a review; the
    # CLI sends no review_reference with it (see docs/inbox.md).
    if decision in _CONTINUING - {"recover"} and _has_review(item, inbox):
        review = await _decision_review(args, inbox, item, decision)
        if review is not None:
            body["review_reference"] = review["reference"]
    # An answer to a notice continues no session.
    continuing = decision in _CONTINUING and not asks
    grant = _grant_request(args) if decision == "approve" else None
    answer = (
        await inbox.settle(args.item_id, body)
        if grant is None
        else await inbox.settle_with_grant(args.item_id, item, body, grant)
    )
    settled: dict[str, Any] = answer["item"] if isinstance(answer.get("item"), dict) else {}
    recorded = settled.get("settlement")
    if settled.get("status") != "settled" or not isinstance(recorded, dict):
        # Success means the item is settled. An answer that leaves it pending (or says
        # nothing about it) decided nothing, so it isn't reported as done.
        raise InboxClientError(
            "not_settled",
            f"The {'Agent' if inbox.where == 'cloud' else 'application'} answered without "
            f"settling this item; it is {settled.get('status') or 'unknown'}. Nothing was "
            f"recorded as {decision}. Read it with `cayu inbox show` and try again.",
            item=settled or None,
        )
    if inbox.where == "local" and continuing and args.output_format != "json":
        print(
            f"Recorded. Session {_plain(item.get('session_id'))} continues in this process...",
            file=sys.stderr,
        )
    session_status = await inbox.after_settle(item.get("session_id")) if continuing else None
    if args.output_format == "json":
        _print_json(
            {
                "where": inbox.where,
                "decision": decision,
                "replayed": answer.get("replayed") is True,
                "item": settled,
                "session_status": session_status,
                # Every call this settled; null when that isn't known.
                **(
                    {"calls": _known_calls(item, review)[0] or None}
                    if _settles_calls(item, decision)
                    else {}
                ),
                **({} if grant is None else {"grant": answer.get("grant")}),
            }
        )
        return 0
    settlement = settled.get("settlement") or {}
    who = (settlement.get("decided_by") or {}).get("subject")
    done = {
        "approve": "Approved",
        "deny": "Denied",
        "answer": "Answered",
        "recover": "Recovered",
        "dismiss": "Dismissed",
        "acknowledge": "Acknowledged",
    }[decision]
    again = " (already recorded)" if answer.get("replayed") is True else ""
    _print_own(f"{done} {args.item_id}{again}" + (f" as {_plain(who)}." if who else "."))
    if (
        _settles_calls(item, decision)
        and (calls := _settled_calls(item, review, decision)) is not None
    ):
        print("\n".join(_listed_lines(calls, indent=0)))
    if grant is not None:
        _print_own(_remembered(answer.get("grant")))
    if session_status is not None:
        _print_own(f"Session {_plain(item.get('session_id'))} is {session_status}.")
    return 0


def _check_recovery(args: argparse.Namespace, item: dict[str, Any], state: dict[str, Any]) -> None:
    """Refuse, before sending, evidence the item says it doesn't take."""

    if item.get("decisions") == []:
        raise InboxClientError("not_recoverable", _RECOVERY_READ_ONLY, item=state)
    recovery = item.get("recovery")
    if "recover" not in (item.get("decisions") or ()) or not isinstance(recovery, dict):
        raise InboxClientError(
            "not_recoverable",
            "Nothing can check what this call did: it is an external call whose tool has no "
            "reconciler here, or its session can't continue"
            + ("" if args.application is None else ", or the Agent's Cayu can't recover yet")
            + (
                ". Dismiss it with "
                if args.application is None
                else ". Ask an Organization admin or developer to dismiss it using "
                "their own login for the same Cloud and Organization "
                "(replace --context if shown): "
            )
            + f"`cayu inbox dismiss {_plain(item.get('id'))} --reason TEXT{_where(args)}`, or "
            "register a reconciler for later calls.",
            item=state,
        )
    evidence = args.recover_evidence
    takes = recovery.get("evidence")
    if takes == "outcome" and "outcome" not in evidence:
        raise ValueError(
            "This call has no effect record: say what happened with --outcome and --message."
        )
    if takes in {"lookup", "structured"} and "outcome" in evidence:
        raise ValueError(
            "This call is checked by its tool's reconciler: name the effect with --structured, "
            "not --outcome and --message."
        )
    if takes == "structured" and "structured" not in evidence:
        raise ValueError(
            "This call's reconciler can't look it up: name the effect with --structured."
        )
    if (recovery.get("answer_required") is True) != ("answer" in evidence):
        raise ValueError(
            "This call was in a question's round: give the question's answer with --answer."
            if recovery.get("answer_required") is True
            else "--answer applies to a call in a question's round."
        )


def _where(args: argparse.Namespace) -> str:
    """The options that select this inbox again, quoted for a shell."""

    options = (
        (("--application", args.application), ("--context", args.context))
        if args.application is not None
        else (("--target", args.target), ("--reviewer", args.reviewer))
    )
    where = "".join(
        f" {flag} {shlex.quote(_plain(value))}" for flag, value in options if value is not None
    )
    if args.application is None:
        return where
    return where + "".join(f" {shlex.quote(word)}" for word in organization_words())


async def _decision_review(
    args: argparse.Namespace, inbox: InboxClient, item: dict[str, Any], decision: str
) -> dict[str, Any] | None:
    """The review whose reference the decision is bound to, or None to settle without one."""

    try:
        review = await inbox.review(
            args.item_id, str(item["session_id"]), purpose=_purpose(args, inbox)
        )
    except InboxClientError as exc:
        # A Cloud or an Agent that serves no reviews, for an item that doesn't say its
        # application has a policy: send the decision without a reference and let the
        # application answer.
        if (
            exc.code in {"review_unsupported", "review_not_served"}
            and item.get("arguments_unavailable_reason") != "quarantined"
        ):
            return None
        # A question's item doesn't say whether a Cloud Agent has a review policy, and
        # without one its review route refuses (Cloud's `403 review_refused`, the same
        # refusal as a policy that refuses this person). Send the answer without a
        # reference: the settle route itself refuses it when the Agent does require a review.
        if (
            exc.code in {"forbidden", "http_403", "review_refused"}
            and item.get("kind") == "question"
            and item.get("arguments_unavailable_reason") != "quarantined"
        ):
            return None
        raise
    if not _review_matches(review, item):
        raise _review_mismatch()
    reference = review.get("reference")
    if not isinstance(reference, dict):
        raise InboxClientError(
            "review_unavailable",
            f"No current review can authorize this decision: {review.get('guidance')}",
        )
    if decision == "approve" and review.get("status") != "permitted":
        raise InboxClientError(
            "review_withheld",
            "The review withholds this call's content, so it can't be approved: "
            f"{review.get('guidance')} You can deny it.",
        )
    if decision == "answer" and review.get("status") != "permitted":
        raise InboxClientError(
            "review_withheld",
            "The review withholds this question, so it can't be answered here: "
            f"{review.get('guidance')} "
            + (
                "You can dismiss it."
                if args.application is None
                else "Ask an Organization admin or developer to dismiss it if the session should end."
            ),
        )
    return review


def _ask_arguments(args: argparse.Namespace) -> None:
    """Sort out ITEM_ID and QUESTION: with --session, the one positional is the question."""

    if args.session is not None and args.item_id is not None and args.question is None:
        args.item_id, args.question = None, args.item_id
    if args.question is not None and not args.question.strip():
        raise ValueError("The question must not be blank.")
    if args.as_subject is not None:
        raise ValueError("--as can't ask the agent: a person's own inbox has no conversation.")


def _answer_arguments(args: argparse.Namespace) -> None:
    """Sort out ITEM_ID and TEXT: with --session, the one positional is the answer."""

    if args.session is not None and args.item_id is not None and args.text is None:
        args.item_id, args.text = None, args.item_id
    if (args.text is None) == (args.option is None):
        raise ValueError("Answer with TEXT or with --option N, not both.")
    if args.text is not None and not args.text.strip():
        raise ValueError("The answer must not be blank.")


def _chosen_answer(args: argparse.Namespace, item: dict[str, Any]) -> str:
    if args.option is None:
        return str(args.text)
    options = [str(option) for option in item.get("options") or ()]
    if not options:
        raise InboxClientError(
            "no_options", "This question has no choices to number; answer it with TEXT."
        )
    if args.option > len(options):
        raise InboxClientError(
            "no_such_option",
            f"This question has {len(options)} choices; --option takes 1 to {len(options)}.",
        )
    return options[args.option - 1]


def _has_review(item: dict[str, Any], inbox: InboxClient) -> bool:
    """Whether the item's application may show it through a human-review policy."""

    if item.get("kind") not in {"approval", "question"} or not item.get("session_id"):
        return False
    # A question's item doesn't say whether there is a policy; the local application does.
    if inbox.reviews_configured is False:
        return False
    return item.get("arguments_unavailable_reason") != "no_review_policy"


def _review_matches(review: dict[str, Any], item: dict[str, Any]) -> bool:
    expected = "tool_approval" if item.get("kind") == "approval" else "user_input"
    return review.get("kind") in {None, expected}


def _review_mismatch() -> InboxClientError:
    return InboxClientError(
        "review_mismatch",
        "The session's current review is for another interaction. List the inbox again.",
    )


def _purpose(args: argparse.Namespace, inbox: InboxClient) -> str:
    if args.purpose is not None:
        return args.purpose
    return inbox.purpose or _DEFAULT_PURPOSE


def _public_review(review: dict[str, Any]) -> dict[str, Any]:
    """The review as printed: its own fields and no other, without a name the model made up.

    Its opaque reference stays inside the CLI.
    """

    from cayu.approvals.review import HumanReviewField, HumanReviewLongField, HumanReviewView

    shown = _only(review, HumanReviewView)
    shown.pop("reference", None)
    for key, model in (("fields", HumanReviewField), ("long_fields", HumanReviewLongField)):
        if key in shown:
            shown[key] = [_only(one, model) for one in shown[key] or ()]
    if shown.get("summary") is not None:
        shown["summary"] = _only(shown["summary"], HumanReviewField)
    if "calls" in shown:
        # A review's call has an id and always a name in this JSON (``CLI_SCHEMA_VERSION``).
        shown["calls"] = [
            {
                **({"tool_call_id": call["tool_call_id"]} if "tool_call_id" in call else {}),
                "tool_name": _inbox_call(call)["tool_name"] or _UNNAMED_CALL,
                "on_grant": call.get("on_grant"),
                **({"planned_runs": call["planned_runs"]} if call.get("planned_runs") else {}),
            }
            for call in shown["calls"] or ()
        ]
    return shown


def _public_long_field(value: dict[str, Any]) -> dict[str, Any]:
    from cayu.approvals.review import HumanReviewLongFieldView

    return _only(value, HumanReviewLongFieldView)


def _only(value: dict[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    return {name: value[name] for name in model.model_fields if name in value}


def _link_text(link: str | None) -> str | None:
    """A notice's link as printed: a bare path has no host here, so it says whose path it is."""

    if link is None or not link.startswith("/"):
        return link
    return f"{link} (a path on the application's own site)"


def _print_state(state: dict[str, Any], review: dict[str, Any] | None = None) -> None:
    item = state.get("item") or state.get("past_item")
    item = item if isinstance(item, dict) else {}
    rows: list[tuple[str, object]] = [
        ("item", state.get("id")),
        ("kind", state.get("kind")),
        ("status", state.get("status")),
        ("agent", state.get("agent_name")),
        ("session", state.get("session_id")),
    ]
    settlement = state.get("settlement")
    pending = state.get("status") == "pending"
    settled_decision = settlement.get("decision") if isinstance(settlement, dict) else None
    if item:
        notice = item.get("notice") or {}
        rows += [
            ("title", item.get("title")),
            ("severity", notice.get("severity")),
            ("for role", notice.get("role")),
            ("about", notice.get("agent")),
            ("link", _link_text(notice.get("link"))),
            ("answer by", notice.get("answer_by")),
            ("fields", "\n".join(_field_texts(item)) or None),
            ("tool", item.get("tool_name")),
            ("command", _command_summary_text(item.get("command_summary"))),
            *_approval_rows(item, review, pending=pending, decision=settled_decision),
            ("detail", item.get("detail")),
            *(
                ("merges", "\n".join(row))
                for row in merged_note_rows((item.get("knowledge") or {}).get("merges") or ())
            ),
            ("question", item.get("question")),
            ("options", _numbered(item.get("options") or ())),
            ("created", item.get("created_at")),
            ("decisions", ", ".join(item.get("decisions") or ()) or None),
        ]
        deadline = item.get("execution_deadline")
        if isinstance(deadline, dict):
            rows.append(("deadline", deadline.get("expires_at")))
        relied = state.get("knowledge_relied_on")
        rows.append(("relies on", _relied_on_text(relied)))
        if isinstance(relied, dict):
            rows.append(("knowledge digest", relied.get("digest")))
    if isinstance(settlement, dict):
        decided_by = settlement.get("decided_by") or {}
        evidence = settlement.get("evidence")
        rows += [
            ("decision", settlement.get("decision")),
            ("answer", settlement.get("answer")),
            ("decided by", decided_by.get("subject")),
            ("decided at", settlement.get("decided_at")),
            ("reason", settlement.get("reason")),
            (
                "evidence",
                f"receipt {evidence.get('receipt_id')} ({evidence.get('receipt_schema')}, "
                f"{evidence.get('outcome')}, vouched by {evidence.get('source')})"
                if isinstance(evidence, dict)
                else None,
            ),
        ]
    rows.append(("previous", state.get("previous_id")))
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        if value is None:
            continue
        if name in _LISTING_ROWS:
            lines = _listed_lines(value, indent=width + 2)
        else:
            lines = _own_lines(value, indent=width + 2)
        print(f"{name.ljust(width)}  " + ("\n" + " " * (width + 2)).join(lines))


# A row holds text that an Agent, its model, its application or a person wrote, unless it is
# named here: these are lists whose line breaks are the CLI's own.
_LISTING_ROWS = frozenset(
    {"fields", "options", "taint from", "decides", "settled", "calls", "relies on"}
)
_ONE_WORD = re.compile(r"[!-~]+")


def _wrapped(line: str, indent: int, stream: TextIO) -> list[str]:
    """One line of text in pieces that fit the terminal; whole when ``stream`` isn't one.

    The terminal would start the rest of a long line at the left edge, where it can pass for
    a line of the CLI's own. A word of visible ASCII is never cut, whatever its length: it may
    be an id or a digest that a person copies into a command, and a line of the CLI's own has
    a blank, so its rest can't pass for one.
    """

    if not stream.isatty():
        return [line]
    room = max(20, shutil.get_terminal_size().columns - indent - 2)
    pieces = [""]
    for word in re.findall(r"\S+|\s", line.expandtabs(1)):
        # Anything else is cut where it must be, for a character can look like a blank.
        whole = _columns(word) <= room or _ONE_WORD.fullmatch(word)
        for part in [word] if whole else textwrap.wrap(word, room // 2, break_on_hyphens=False):
            if pieces[-1] and _columns(pieces[-1] + part) > room:
                pieces.append("")
            pieces[-1] += part
    return pieces


def _own_lines(value: object, *, indent: int, stream: TextIO | None = None) -> list[str]:
    """Written text, with every line after its first marked, so that none can pass for a row
    or a call of its own."""

    lines = [
        part
        for line in _plain(value).split("\n")
        for part in _wrapped(line, indent, stream or sys.stdout)
    ]
    return [lines[0], *(f"| {line}" for line in lines[1:])]


def _listed_lines(value: object, *, indent: int) -> list[str]:
    """A list of the CLI's own, one entry a line, with the rest of a long entry marked."""

    return [
        line if index == 0 else f"| {line}"
        for entry in _plain(value).split("\n")
        for index, line in enumerate(_wrapped(entry, indent, sys.stdout))
    ]


def _print_own(text: str, *, first: str = "", rest: str = "    ") -> None:
    """Print a line that ends in written text, with its later lines indented and marked."""

    print(first + ("\n" + rest).join(_own_lines(text, indent=len(rest))))


def _command_summary_text(summary: Any) -> str | None:
    """A recovery item's commands: ``sleep, git (push)``, and whether names are withheld."""

    if not isinstance(summary, dict):
        return None
    programs = ", ".join(summary.get("programs") or ())
    effect_class = summary.get("effect_class")
    text = f"{programs} ({effect_class})" if programs else str(effect_class)
    if summary.get("programs_withheld") is True:
        text += ", more withheld" if programs else ", programs withheld"
    return text


def _relied_on_text(relied: Any) -> str | None:
    """What a waiting approval rests on, one revision a line, and whether the list may be
    incomplete; ``None`` when the inbox gave none."""

    if not isinstance(relied, dict):
        return None
    lines = []
    for revision in relied.get("revisions") or ():
        doubt = []
        if revision.get("state") == "replaced":
            doubt.append(f"replaced by revision {revision.get('current_revision')}")
        elif revision.get("state") in {"retired", "not_found"}:
            doubt.append(str(revision.get("state")).replace("_", " "))
        elif revision.get("state") == "store_unavailable":
            doubt.append("its store can't be read here")
        if revision.get("flags"):
            doubt.append("flagged: " + ", ".join(revision["flags"]))
        lines.append(
            f"{revision.get('entry_id')}@{revision.get('revision')}"
            + (f"  ({'; '.join(doubt)})" if doubt else "")
        )
    complete = relied.get("complete") is True
    withheld = relied.get("withheld") is True
    if withheld:
        lines.append("some knowledge isn't shown to you, and may be in doubt")
    if not lines:
        # Only a complete record shows the call used no kept knowledge.
        lines.append("no kept knowledge" if complete else "no revisions recorded")
    if not complete:
        gaps = [gap for gap in relied.get("incomplete_because") or () if gap != "withheld"]
        if gaps or not withheld:
            lines.append("may be incomplete" + (f": {', '.join(gaps)}" if gaps else ""))
    return "\n".join(line.replace("\n", " ") for line in lines)


def _numbered(options: Any) -> str | None:
    """A question's choices, one per line, numbered as `cayu inbox answer --option` takes them."""

    # A choice of several lines marks its later ones, so it can't add a choice.
    lines = [
        f"{number}. {_plain(option)}".replace("\n", "\n   | ")
        for number, option in enumerate(options, start=1)
    ]
    return "\n".join(lines) or None


def _print_arguments(
    item: dict[str, Any],
    review: dict[str, Any] | None,
    review_error: InboxClientError | None,
    long_text: dict[str, dict[str, Any]],
) -> None:
    if review is None:
        if item.get("arguments_unavailable_reason") == "no_review_policy":
            print(
                "Arguments are not shown: the application has no human-review policy. "
                "Configure one, such as ToolArgumentReview, to show selected arguments."
            )
        elif review_error is not None:
            _print_own(f"Arguments are not shown: {review_error}")
        else:
            print("Arguments are not shown.")
        return
    _print_own(f"Review ({review.get('status')}): {_plain(review.get('guidance'))}")
    fields = review.get("fields") or ()
    if fields:
        print("Arguments the policy shows:")
        for display in fields:
            text = f"{_plain(display.get('label'))}: {_review_text(display.get('text'))}"
            _print_own(text, first="  ")
    elif review.get("status") == "permitted":
        print("The policy shows no arguments for this call.")
    calls = review.get("calls") or ()
    if calls:
        question = item.get("kind") == "question" or review.get("kind") == "user_input"
        print("Calls this decision covers:")
        for call in map(_inbox_call, calls):
            on_grant = _plain(call["on_grant"])
            if on_grant == "refused":
                on_grant = (
                    "refused (would be refused under current policy)"
                    if question
                    else "refused (deny so the agent can ask again)"
                )
            text = f"{_plain(call['tool_name'] or _UNNAMED_CALL)}: {on_grant}"
            _print_own(text, first="  ")
            for run in call.get("planned_runs", ()):
                text = f"runs {_plain(run.get('tool_name'))} in {_plain(run.get('place'))}"
                _print_own(text, first="    ", rest="      ")
    for long_field in review.get("long_fields") or ():
        key = str(long_field.get("key"))
        read = long_text.get(key)
        label = _plain(long_field.get("label"))
        if read is None:
            _print_own(
                f"{label} is shown only in part ({long_field.get('characters')} characters); "
                "run with --full to read it whole."
            )
        elif read.get("status") == "permitted":
            _print_own(f"{label}, whole:")
            _print_own(_review_text(read.get("text")), first="    | ")
        else:
            _print_own(f"{label} can't be read whole ({read.get('status')}).")


def _approval_marks(item: dict[str, Any]) -> str:
    """An approval's external effect and matched taint labels, each marked: `[external]`,
    `[taint: untrusted_web]`."""

    approval = item.get("approval")
    if not isinstance(approval, dict):
        return ""
    marks = []
    if approval.get("tool_effect") == "external":
        marks.append("[external]")
    if approval.get("matched_taint_labels"):
        marks.append(f"[taint: {', '.join(map(str, approval['matched_taint_labels']))}]")
    return " ".join(marks)


def _approval_rows(
    item: dict[str, Any],
    review: dict[str, Any] | None = None,
    *,
    pending: bool = True,
    decision: str | None = None,
) -> list[tuple[str, object]]:
    label = "decides" if pending else "settled" if decision else "calls"
    approval = item.get("approval")
    if not isinstance(approval, dict):
        return (
            [(label, _decided_calls(item, review, pending=pending, decision=decision))]
            if _decides_calls(item)
            else []
        )
    sources = [
        f"{source.get('tool_name')} ({source.get('event_id') or 'earlier in this round'}): "
        + ", ".join(map(str, source.get("taint_labels") or ()))
        for source in approval.get("taint_sources") or ()
    ]
    return [
        ("effect", approval.get("tool_effect")),
        ("asked by", approval.get("policy")),
        ("taint", ", ".join(map(str, approval.get("matched_taint_labels") or ())) or None),
        ("taint from", "\n".join(source.replace("\n", " ") for source in sources) or None),
        (label, _decided_calls(item, review, pending=pending, decision=decision)),
    ]


_CALLS_UNKNOWN = "which other calls this decides isn't known; approving may run more than this one"
_ANSWER_CALLS_UNKNOWN = "which other calls go on isn't known; answering may run some"
_SETTLED_CALLS_UNKNOWN = "which other calls this settled isn't known; the session shows what ran"
_UNNAMED_CALL = "an unnamed call"
_ON_GRANT = {
    "eligible": "runs if approved",
    "denied": "denied by the policy, doesn't run",
    "withheld": "can't run, since nothing allows it",
    "refused": "approval would be refused; deny so the agent can ask again",
    "unchecked": "checked when opened",
}
_ON_ANSWER = {
    **_ON_GRANT,
    "eligible": "goes on when answered",
    "refused": "would be refused under current policy",
}
_ON_SETTLED = {
    "eligible": "settled",
    "denied": "denied by the policy, doesn't run",
    "withheld": "can't run, since nothing allows it",
    "refused": "refused under current policy",
    "unchecked": "settled",
}
_ON_SETTLED_BY_DECISION = {
    "approve": {**_ON_SETTLED, "eligible": "approved", "unchecked": "approved"},
    "deny": {
        **_ON_SETTLED,
        "eligible": "denied, doesn't run",
        "refused": "denied, doesn't run",
        "unchecked": "denied, doesn't run",
    },
    "answer": {**_ON_SETTLED, "eligible": "answered", "unchecked": "answered"},
}


def _decides_calls(item: dict[str, Any]) -> bool:
    """Whether settling the item lets calls of its step go on: an approval or a question."""

    return item.get("kind") in {"approval", "question"}


def _settles_calls(item: dict[str, Any], decision: str) -> bool:
    return _decides_calls(item) and decision in {"approve", "deny", "answer"}


def _inbox_call(call: dict[str, Any]) -> dict[str, Any]:
    """A listed call as the inbox gives it, also when a review lists it: a review has call ids,
    and names a call nothing answers to, which the model may have made up."""

    on_grant = call.get("on_grant")
    return {
        "tool_name": None if on_grant == "withheld" else call.get("tool_name"),
        "on_grant": on_grant,
        "reason": call.get("reason"),
        **({"planned_runs": call["planned_runs"]} if call.get("planned_runs") else {}),
    }


def _known_calls(
    item: dict[str, Any], review: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], int]:
    """The calls a decision or an answer settles, and how many: 0 when that isn't known.

    The item lists them, the list's review line counts them and the whole review lists
    them again. A source that names or counts none couldn't be read, and two that disagree
    prove nothing, so neither is ever taken for a single call.
    """

    listed: list[dict[str, Any]] = []
    counts: list[int] = []
    asked = {"calls": item.get("question_calls")}
    for source in (item.get("approval"), asked, review, item.get("review")):
        calls = source.get("calls") if isinstance(source, dict) else None
        if isinstance(calls, list):
            listed = listed or [_inbox_call(call) for call in calls]
            calls = len(calls)
        if isinstance(calls, int) and calls > 0:
            counts.append(calls)
    if not counts or min(counts) != max(counts):
        return [], 0
    return listed, counts[0]


def _decided_calls(
    item: dict[str, Any],
    review: dict[str, Any] | None = None,
    *,
    pending: bool = True,
    decision: str | None = None,
) -> str | None:
    """Every call one decision settles, when it is more than the one the item names."""

    calls, count = _known_calls(item, review)
    if count == 1 and (
        not calls or (calls[0].get("on_grant") == "eligible" and "planned_runs" not in calls[0])
    ):
        return None
    question = item.get("kind") == "question"
    if not calls:
        if not pending:
            return _SETTLED_CALLS_UNKNOWN
        return _ANSWER_CALLS_UNKNOWN if question else _CALLS_UNKNOWN
    # The count and the numbers are ours, so a reason can't add a call.
    if pending:
        lines = [
            "1 call"
            if count == 1
            else f"{count} calls with one {'answer' if question else 'decision'}"
        ]
        if count > 1 and isinstance(item.get("approval"), dict):
            lines[0] += "; effect and taint above are the asking call's only"
        outcomes = _ON_ANSWER if question else _ON_GRANT
    else:
        lines = ["1 call" if count == 1 else f"{count} calls"]
        outcomes = _ON_SETTLED_BY_DECISION.get(decision or "", _ON_SETTLED)
    for number, call in enumerate(calls, start=1):
        name = _plain(call.get("tool_name") or _UNNAMED_CALL).replace("\n", " ")
        on_grant = _plain(call.get("on_grant")).replace("\n", " ")
        lines.append(f"{number}. {name}: {outcomes.get(on_grant, on_grant)}")
        if call.get("reason"):
            first, *rest = _own_lines(call["reason"], indent=24)
            lines += [f"   | {first}", *(f"   {line}" for line in rest)]
        if pending or decision != "deny":
            for run in call.get("planned_runs", ()):
                tool, place = (
                    _plain(run.get(part)).replace("\n", " ") for part in ("tool_name", "place")
                )
                lines.append(f"   runs {tool} in {place}")
                if run.get("reason"):
                    first, *rest = _own_lines(run["reason"], indent=24)
                    lines += [f"   | {first}", *(f"   {line}" for line in rest)]
    return "\n".join(lines)


def _settled_calls(
    item: dict[str, Any],
    review: dict[str, Any] | None,
    decision: str | None = None,
) -> str | None:
    """What ``approve``, ``deny`` and ``answer`` say they settled, unless it is only the call
    the item names."""

    decided = _decided_calls(item, review, pending=False, decision=decision)
    if decided is None:
        return None
    if decided == _SETTLED_CALLS_UNKNOWN:
        return "Which other calls this settled isn't known; the session shows what ran."
    count = _known_calls(item, review)[1]
    return f"This settled {count} call{'s' if count > 1 else ''}:\n{decided.partition(chr(10))[2]}"


def _about(item: dict[str, Any]) -> str | None:
    """What an approval is about, as the reviewer's own review says it in one line."""

    review = item.get("review")
    if not isinstance(review, dict) or not review.get("text"):
        return None
    return str(review["text"])


def _calls_decided(item: dict[str, Any]) -> str:
    """How many calls a decision or an answer settles, when that isn't only the one named."""

    if not _decides_calls(item):
        return ""
    count = _known_calls(item)[1]
    return "" if count == 1 else f"1 of {count or '?'} calls: "


def _summary(item: dict[str, Any]) -> str:
    kind = item.get("kind")
    if kind in {"approval", "recovery"} and item.get("tool_name"):
        marks = _approval_marks(item)
        tool = f"{item['tool_name']} {marks}" if marks else item["tool_name"]
        # The count goes first, where labels and a long line can't push it out of the cell.
        about = _about(item) or item.get("detail") or item.get("title") or ""
        text = f"{_calls_decided(item)}{tool}: {about}"
    elif kind == "question" and item.get("question"):
        text = f"{_calls_decided(item)}{item['question']}"
    elif kind == "notice":
        role = (item.get("notice") or {}).get("role")
        # The values go first, where a long title can't push them out of the cell.
        about = ", ".join(([f"for {role}"] if role else []) + _field_texts(item))
        text = f"[{about}] {item.get('title')}" if about else str(item.get("title") or "")
    else:
        text = f"{_calls_decided(item)}{item.get('title') or ''}"
    text = _plain(text).replace("\n", " ").replace("\t", " ").strip(" :")
    return text if len(text) <= _CELL_MAX_CHARS else text[: _CELL_MAX_CHARS - 3] + "..."


def _local_reviewer() -> str:
    try:
        return f"local:{getpass.getuser()}"
    except (KeyError, OSError):
        raise ValueError("Can't tell your user name; name yourself with --reviewer.") from None


def _review_text(value: object) -> str:
    """A review field: HTML-escaped text from the policy, shown as plain text."""

    return _plain(html.unescape(value) if isinstance(value, str) else value)


def _plain(value: object) -> str:
    """Untrusted text made safe for a terminal: control and format characters are spaces.

    Tabs and line breaks stay. Everything else in Unicode's Cc and Cf categories (escape
    sequences, 8-bit CSI, bidi overrides) could change what the terminal shows, and so could
    its own line and paragraph separators.
    """

    if value is None:
        return "-"
    return "".join(
        " "
        if character not in "\t\n" and unicodedata.category(character) in {"Cc", "Cf", "Zl", "Zp"}
        else character
        for character in str(value)
    )


def _print_table(headers: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    rendered = [[_plain(row.get(header)).replace("\n", " ") for header in headers] for row in rows]
    widths = [
        max(len(header), *(len(row[index]) for row in rendered))
        for index, header in enumerate(headers)
    ]
    for row in ([header.upper() for header in headers], *rendered):
        for line in _table_lines([v.ljust(widths[i]) for i, v in enumerate(row)]):
            print(line)


def _table_lines(cells: list[str]) -> list[str]:
    """One row of a table. A row wider than the terminal goes on in marked lines, so that no
    cell's text starts at the left edge, where it can pass for a row."""

    whole = "  ".join(cells).rstrip()
    if len(_wrapped(whole, 0, sys.stdout)) == 1:
        return [whole]
    lines, room = [""], shutil.get_terminal_size().columns
    for padded in cells:
        cell = padded.rstrip()
        for part in _wrapped(cell, 2, sys.stdout):
            joined = f"{lines[-1]}  {part}" if lines[-1] else part
            if lines[-1] and _columns(joined) > room:
                lines.append(f"| {part}")
            else:
                lines[-1] = joined
        lines[-1] = lines[-1] + " " * (len(padded) - len(cell))
    return [line.rstrip() for line in lines]


def _columns(text: str) -> int:
    # Outside ASCII a character takes up to two columns.
    return len(text) if text.isascii() else 2 * len(text)


def _print_json(payload: dict[str, Any]) -> None:
    print(
        json.dumps(
            {"schema_version": CLI_SCHEMA_VERSION, **payload}, ensure_ascii=False, sort_keys=True
        )
    )


def _render_error(
    args: argparse.Namespace, code: str, message: str, *, item: dict[str, Any] | None = None
) -> None:
    if getattr(args, "output_format", "table") == "json":
        _print_json({"error": {"code": code, "message": message}, "item": item})
        return
    # A message can quote what a person or an application wrote, such as a recorded answer.
    lines = _own_lines(f"error: {message}", indent=4, stream=sys.stderr)
    print("\n    ".join(lines), file=sys.stderr)
    settlement = (item or {}).get("settlement")
    if isinstance(settlement, dict) and settlement.get("decision") == "expire":
        print(f"It expired at {_plain(settlement.get('decided_at'))}.", file=sys.stderr)
    elif isinstance(settlement, dict):
        who = (settlement.get("decided_by") or {}).get("subject") or "someone"
        settled = (
            f"It was settled: {settlement.get('decision')} by {who} at "
            f"{settlement.get('decided_at')}."
        )
        print("\n    ".join(_own_lines(settled, indent=4, stream=sys.stderr)), file=sys.stderr)


def _remembered(view: Any) -> str:
    """What `cayu inbox approve --remember` says about the grant it made."""

    grant = view.get("grant") if isinstance(view, dict) else None
    if not isinstance(grant, dict):
        return (
            "The approval was recorded, but its grant couldn't be read back. "
            "List the application's grants with `cayu grants list`."
        )
    scope = grant.get("scope")
    where = (
        f"{_plain(scope.get('kind'))} {_plain(scope.get('id'))}"
        if isinstance(scope, dict)
        else "an unknown scope"
    )
    expires = grant.get("expires_at")
    return (
        f"Remembered as grant {_plain(grant.get('grant_id'))} "
        f"({_plain(view.get('effective_status'))}): {_plain(grant.get('tool_name'))} in {where}, "
        + (f"until {_plain(expires)}." if expires else "until it is revoked.")
    )


def _whole_number(minimum: int, maximum: int, *, noun: str = "value") -> Callable[[str], int]:
    """An option's whole number from ``minimum`` to ``maximum``."""

    def number(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"the {noun} must be a whole number.") from None
        if not minimum <= parsed <= maximum:
            raise argparse.ArgumentTypeError(f"the {noun} must be {minimum} to {maximum}.")
        return parsed

    return number


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("seconds must be a number.") from None
    if not 0 < seconds <= 3600:
        raise argparse.ArgumentTypeError("seconds must be more than 0 and at most 3600.")
    return seconds


def _record_time(value: str) -> datetime:
    """A time as `cayu cloud service logs` takes it: a span back from now or ISO 8601."""

    from cayu.cli._cloud_service_logs import log_time

    return log_time(value)


def _limit(maximum: int) -> Callable[[str], int]:
    """An option's limit: a whole number from 1 to ``maximum``."""

    return _whole_number(1, maximum, noun="limit")


def _wait_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("seconds must be a number.") from None
    if not 0 < seconds <= 86_400:
        raise argparse.ArgumentTypeError("seconds must be more than 0 and at most 86400.")
    return seconds
