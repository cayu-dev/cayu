"""`cayu cloud inbox`: what Agents are waiting on a person for, across an Organization's Agents.

Each command calls Cayu Cloud's inbox routes with the `cayu cloud login` (or a selected
context's API key) and prints one JSON document. `list` and `count` read what waits from Cloud's
own records (`GET /v1/inbox/rows` and `/v1/inbox/count`), which wakes no Agent and says nothing of
what an Agent's item asks. `list --from-agents` reads the Agents instead (`GET /v1/inbox`), and
`list --application` one Agent's own inbox, or with `--from-records` what Cloud holds of it.
`mark-read` and `mark-unread` keep which rows the
person has opened (`POST /v1/inbox/seen`), as the portal's Inbox shows them. A decision is carried to the
Agent as the signed-in person (`POST /v1/applications/{id}/inbox/{item_id}/settle`), and
`decisions` lists Cloud's records of the decisions it carried and what each Agent answered.

`recover` sends the evidence `cayu inbox recover` takes (`add_recovery_evidence_arguments`). Cloud
waits 15 seconds for the Agent's check; when it stops waiting first it answers
`decision_outcome_unknown`, and `show` reads whether the check settled the item.

Held mail and a sender an Agent proposed are rows of Cloud's own, which `show`, `approve` and
`deny` read and decide by the Agent's email routes (`_cloud_email_inbox`).

Deciding needs a person: an Organization API key can list but not decide. Decisions take
`--idempotency-key` (`_cloud_writes`), and a refused one carries the item's current state when
the Agent gave it.

`cayu inbox --application NAME` (`cayu.cli.inbox`) works with one Agent's inbox in more depth:
it reads an item's protected review and decides with it, which an Agent with a human-review
policy needs, and it pages an inbox of any size. These commands send no review.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_actor import (
    add_acting_agent_argument,
    add_actor_filter_arguments,
    deciding_headers,
)
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_compass_probes import _positive_whole_number
from cayu.cli._cloud_email_inbox import (
    add_release_arguments,
    mail_item_command,
    mail_kind,
    refuse_release_options,
)
from cayu.cli._cloud_service_logs import log_time
from cayu.cli._cloud_writes import (
    CloudWriteError,
    add_idempotency_key_argument,
    send_write,
    write_key,
)
from cayu.cli._inbox_client import (
    ACTOR_FILTERS_UNSUPPORTED,
    CLOUD_CANT_RECOVER,
    CLOUD_SESSION_HELP,
    DECISION_FILTERS_UNSUPPORTED,
    DECISION_OUTCOMES,
    DENY_ANSWER_HELP,
    add_recovery_evidence_arguments,
    check_reason,
    cloud_predates_recover,
    ignores_actor_filters,
    recovery_evidence,
)

#: The decisions an item takes, each a command of its own.
DECISIONS = ("approve", "deny", "answer", "recover", "dismiss", "keep", "drop", "acknowledge")
#: What marks items as opened by the person, or not.
MARKS = ("mark-read", "mark-unread")
_APPLICATION_HELP = "The Agent's name, slug or id."
_RECOVER_HELP = (
    " The item's `recovery`, which `show` prints, says what it takes: nothing for a lookup, "
    "--structured naming the effect, or --outcome and --message for a call with no effect "
    "record, as with `cayu inbox recover`. A check that outlasts Cayu Cloud's wait is answered "
    "decision_outcome_unknown; read the item with `show` to see how it settled."
)

_MAIL_HELP = {
    "approve": (
        " Approving held mail releases it to the Agent, and approving a proposed sender lets "
        "them write to it; Cayu Cloud does both itself, for a signed-in Organization admin."
    ),
    "deny": (
        " Denying held mail deletes it for good, and denying a proposed sender refuses them; "
        "Cayu Cloud does both itself, for a signed-in Organization admin."
    ),
}


def add_inbox_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `inbox` to `cayu cloud`."""

    inbox = commands.add_parser(
        "inbox",
        help="What your Agents are waiting on a person for, and deciding it.",
        description=(
            "What waits on a person across your Organization: the approvals, questions, recovery "
            "items and knowledge proposals of the Agents you may see, connection requests, and "
            "what Console, Compass and Compound ask. Decide an Agent's item "
            "as yourself, and read the decisions Cayu Cloud carried and what each Agent "
            "answered. To review an approval's arguments and decide with that review, which "
            "an Agent with a human-review policy needs, use `cayu inbox --application NAME`. "
            "Every command prints one JSON document."
        ),
    )
    actions = inbox.add_subparsers(dest="inbox_command", required=True)

    listing = actions.add_parser(
        "list",
        help="Everything waiting on you or for your information, without waking an Agent.",
        description=(
            "Everything Cayu Cloud's Inbox lists for you, oldest first, from Cloud's own records, "
            "so no Agent is woken. An Agent's row says that it waits and since when; `show` its "
            "`item_id` for what it asks. A row with `fyi` true only informs you and has nothing "
            "to decide. `unlisted` names the Agents whose knowledge proposals or notices Cloud "
            "doesn't hold whole: --from-agents or --application lists those. Mail held for an "
            "admin and senders an Agent proposed are listed here only (kinds held_mail and "
            "mail_sender); `mail` says who wrote, or who was proposed."
        ),
    )
    listing.add_argument(
        "--application",
        help=(
            f"{_APPLICATION_HELP} Lists that Agent's own inbox, read even while it sleeps "
            "(which wakes it). With --from-records, --unread or --fyi, only its rows in Cayu "
            "Cloud's own records, which wakes nothing."
        ),
    )
    listing.set_defaults(_cloud_preflight=_preflight_list)
    where = listing.add_mutually_exclusive_group()
    where.add_argument(
        "--from-records",
        action="store_true",
        help=(
            "Read Cayu Cloud's own records, as a list without --application always does. With "
            "--application, it lists that Agent's held mail and proposed senders too."
        ),
    )
    where.add_argument(
        "--from-agents",
        action="store_true",
        help=(
            "Read each active Agent you may see instead: what its items ask, its knowledge "
            "proposals and its notices, with `agents` saying why any wasn't read. A sleeping "
            "Agent is read, and woken, only when one of its sessions waits for a person."
        ),
    )
    where.add_argument(
        "--unread",
        action="store_true",
        help="Only what you haven't opened, in the portal or by `mark-read`.",
    )
    where.add_argument(
        "--fyi",
        action="store_true",
        help=(
            "Only what you have nothing to decide on here, such as a budget that crossed a "
            "threshold."
        ),
    )
    actions.add_parser(
        "count",
        help="How many items wait on your decision, without waking an Agent.",
        description=(
            "How many items of `cayu cloud inbox list` wait on your decision (`waiting`), and how "
            "many of them you haven't opened (`unseen`), from Cayu Cloud's own records. What only "
            "informs you isn't counted."
        ),
    )
    for name, what in (
        ("mark-read", "Mark items as opened by you."),
        ("mark-unread", "Mark items as not opened by you."),
    ):
        mark = actions.add_parser(
            name,
            help=what,
            description=(
                f"{what} The marks are yours alone and the portal's Inbox shows the same ones. "
                "Marking decides nothing. An API key has no marks. Prints how many items wait "
                "(`waiting`) and how many of them you haven't opened (`unseen`)."
            ),
        )
        mark.add_argument(
            "row_ids",
            nargs="+",
            metavar="ID",
            help="An item's `id` in `cayu cloud inbox list` (not its `item_id`).",
        )

    show = actions.add_parser(
        "show",
        help="One item's state, wherever it was settled.",
        description=(
            "One item's state: pending with the item, settled with who decided and when, "
            "superseded, or unavailable. For held mail, what it says, and for a proposed "
            "sender, the proposal, also once decided."
        ),
    )
    show.add_argument("item_id")
    show.add_argument("--application", required=True, help=_APPLICATION_HELP)

    for name, what in (
        ("approve", "Approve an approval."),
        ("deny", "Deny an approval."),
        ("answer", "Answer a question."),
        (
            "recover",
            "Recover a recovery item's tool call whose outcome is unknown, from evidence the "
            "Agent checks, continuing its session.",
        ),
        ("dismiss", "End the session waiting on an approval, question or recovery item."),
        ("keep", "Keep a knowledge proposal."),
        ("drop", "Drop a knowledge proposal."),
        ("acknowledge", "Acknowledge a notice, which takes it out of the inbox."),
    ):
        decide = actions.add_parser(
            name,
            # A shortened --confirm must never stand for --confirm-unproven.
            allow_abbrev=name != "approve",
            help=what,
            description=(
                f"{what} Cayu Cloud carries the decision to the Agent as you, and the Agent "
                "records you as the person who decided. It needs a signed-in person, not an "
                "API key, and an Agent on Cayu Cloud sign-in."
                + (f" {CLOUD_SESSION_HELP}" if name in {"recover", "dismiss"} else "")
                + (_RECOVER_HELP if name == "recover" else "")
                + _MAIL_HELP.get(name, "")
            ),
        )
        decide.add_argument("item_id")
        decide.add_argument("--application", required=True, help=_APPLICATION_HELP)
        if name in {"approve", "deny"}:
            decide.add_argument(
                "--reason",
                help="Why, recorded on the approval."
                + (f" {DENY_ANSWER_HELP}" if name == "deny" else ""),
            )
        if name == "acknowledge":
            decide.add_argument("--reason", help="Why, recorded with the acknowledgement.")
        if name == "dismiss":
            decide.add_argument(
                "--reason", required=True, help="Why, recorded with the session's abandonment."
            )
        if name == "recover":
            decide.add_argument("--reason", required=True, help="Why, recorded with the recovery.")
            add_recovery_evidence_arguments(decide)
            decide.set_defaults(_cloud_preflight=_preflight_recover)
        if name == "approve":
            decide.add_argument(
                "--arguments-file",
                type=Path,
                help=(
                    "Approve with changes: a file holding a JSON object of the arguments the "
                    "tool runs with instead."
                ),
            )
            add_release_arguments(decide)
        if name == "answer":
            text = decide.add_mutually_exclusive_group(required=True)
            text.add_argument("--answer", help="The answer.")
            text.add_argument("--answer-file", type=Path, help="Read the answer from this file.")
        add_idempotency_key_argument(decide)
        add_acting_agent_argument(decide)

    decisions = actions.add_parser(
        "decisions",
        help="The decisions Cayu Cloud carried and what each Agent answered, newest first.",
        description=(
            "Cayu Cloud's records of the decisions it carried to the Agents you may see, newest "
            "first: who decided what on which item and session, and what the Agent answered "
            "(settled, replayed, refused with its code, or failed when Cloud couldn't tell). "
            "One page at a time: go on with --cursor and the same filters."
        ),
    )
    decisions.add_argument("--application", help=f"Only this Agent's. {_APPLICATION_HELP}")
    decisions.add_argument(
        "--since",
        type=log_time,
        help="Asked at or after this time: a span back from now (90m, 12h, 2d) or ISO 8601.",
    )
    decisions.add_argument(
        "--until",
        type=log_time,
        help="Asked before this time: a span back from now or an ISO 8601 time.",
    )
    decisions.add_argument(
        "--outcome",
        action="append",
        choices=DECISION_OUTCOMES,
        help="Only this outcome; repeat it for several.",
    )
    decisions.add_argument(
        "--item", dest="item_id", metavar="ITEM_ID", help="Only decisions on this item."
    )
    decisions.add_argument(
        "--session",
        dest="session_id",
        metavar="SESSION_ID",
        help="Only decisions on this session's items, including ones asked again after a Release.",
    )
    add_actor_filter_arguments(decisions)
    decisions.add_argument(
        "--limit",
        type=_positive_whole_number,
        help="At most this many; Cayu Cloud decides when it is left out.",
    )
    decisions.add_argument(
        "--cursor", help="Go on from a page: the next_cursor it printed, with the same filters."
    )


def inbox_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None,
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    """Run one `cayu cloud inbox` command and return its JSON answer.

    ``application_id`` is the Agent `--application` names, already resolved, or None.
    ``recovery_arguments`` make a command it suggests act where this one did.
    """

    action = arguments.inbox_command
    if action == "count":
        return _answer(action, _records(client, "count"))
    if action == "list":
        recorded = arguments.from_records or arguments.unread or arguments.fyi
        if application_id is not None and not recorded:
            return _answer(action, client.request("GET", _agent(application_id)))
        if arguments.from_agents:
            return _answer(action, client.request("GET", "/v1/inbox"))
        if arguments.unread:
            _require_person(client)
        rows = _records(client, "rows", application_id)
        if arguments.unread:
            rows = _only(rows, "seen", is_=False, missing=_marks_unsupported())
        elif arguments.fyi:
            rows = _only(rows, "fyi", is_=True, missing=_fyi_unsupported())
        return _answer(action, rows)
    if action in MARKS:
        return _answer(action, _mark(client, arguments.row_ids, seen=action == "mark-read"))
    if action == "decisions":
        return _answer(action, _decisions(arguments, client, application_id))
    assert application_id is not None
    kind = mail_kind(arguments.item_id)
    if kind is not None:
        return mail_item_command(
            arguments,
            client=client,
            application_id=application_id,
            kind=kind,
            recovery_arguments=recovery_arguments,
        )
    refuse_release_options(arguments)
    item = f"{_agent(application_id)}/{quote(arguments.item_id, safe='')}"
    if action == "show":
        return _answer(action, client.request("GET", item))
    actor = deciding_headers(arguments.acting_agent)
    key = write_key(arguments, f"inbox.{action}")
    try:
        result = send_write(
            client,
            "POST",
            f"{item}/settle",
            key=key,
            payload=_decision(arguments),
            headers=actor,
        )
    except CloudWriteError as exc:
        if action == "recover" and cloud_predates_recover(exc):
            raise CloudWriteError(
                CloudApiError(
                    "api_request_rejected",
                    CLOUD_CANT_RECOVER,
                    status_code=422,
                    code="recover_unsupported",
                ),
                idempotency_key=key,
            ) from None
        if action == "acknowledge" and cloud_predates_recover(exc):
            # The same refusal of a decision it doesn't know, from a Cloud older still.
            raise CloudWriteError(
                CloudApiError(
                    "api_request_rejected",
                    "This Cayu Cloud can't acknowledge a notice yet. Acknowledge it in the "
                    "Agent's own app.",
                    status_code=409,
                    code="notice_decisions_off",
                ),
                idempotency_key=key,
            ) from None
        # The Agent's refusal names the item's current state, and Cloud its record of the try.
        body = exc.body or {}
        exc.details.update(
            {name: body[name] for name in ("item", "decision") if isinstance(body.get(name), dict)}
        )
        raise
    return {**_answer(action, result), "idempotency_key": key}


def _preflight_list(arguments: argparse.Namespace) -> None:
    if arguments.application is not None and arguments.from_agents:
        raise CloudApiError(
            "invalid_input",
            "--from-agents reads every Agent; --application alone reads that one's own inbox.",
        )


def _records(
    client: CloudApiClient, what: str, application_id: str | None = None
) -> dict[str, Any]:
    """Cloud's own list of what waits (``rows``), or how many (``count``); with
    ``application_id``, only that Agent's rows."""

    query = None if application_id is None else {"application_id": application_id}
    try:
        found = client.request("GET", f"/v1/inbox/{what}", query=query)
        return found if application_id is None else _of_agent(found, application_id)
    except CloudApiError as exc:
        if _no_such_route(exc):
            raise CloudApiError(
                "inbox_records_unsupported",
                "This Cayu Cloud doesn't list what waits from its own records yet. "
                "`cayu cloud inbox list --from-agents` reads the Agents.",
                status_code=exc.status_code,
            ) from None
        raise


def _of_agent(rows: dict[str, Any], application_id: str) -> dict[str, Any]:
    """The rows of one Agent, also from a Cloud that predates the filter and lists them all."""

    items, unlisted = rows.get("items"), rows.get("unlisted")
    if isinstance(items, list):
        kept = [
            item
            for item in items
            if isinstance(item, dict) and item.get("application_id") == application_id
        ]
        rows = {**rows, "items": kept}
    if isinstance(unlisted, dict):
        only = {application_id: unlisted[application_id]} if application_id in unlisted else {}
        rows = {**rows, "unlisted": only}
    return rows


def _no_such_route(exc: CloudApiError) -> bool:
    """Whether this Cloud lacks the route, for one that takes no name that could be missing: a
    404 or 405 that gives no reason of its own."""

    return exc.status_code in {404, 405} and exc.code is None and not exc.structured


def _marks_unsupported(status_code: int | None = None) -> CloudApiError:
    return CloudApiError(
        "inbox_marks_unsupported",
        "This Cayu Cloud doesn't keep which items you have opened yet.",
        status_code=status_code,
    )


def _fyi_unsupported() -> CloudApiError:
    return CloudApiError(
        "inbox_fyi_unsupported",
        "This Cayu Cloud doesn't say which items have nothing to decide yet.",
    )


def _require_person(client: CloudApiClient) -> None:
    """Refuse an API key, whose list Cloud answers with every item unopened."""

    if client.request("GET", "/v1/me").get("authentication") == "api_key":
        raise CloudApiError(
            "person_required",
            "Only a signed-in person has opened items; an API key has none. List them without "
            "--unread, or sign in with `cayu cloud login`.",
            status_code=403,
            code="person_required",
        )


def _only(rows: dict[str, Any], field: str, *, is_: bool, missing: CloudApiError) -> dict[str, Any]:
    """Cloud's list with only the items whose ``field`` is ``is_``; ``missing`` when it lists
    any without that field, as a Cloud that predates it does."""

    items = rows.get("items")
    items = items if isinstance(items, list) else []
    if any(not isinstance(item, dict) or not isinstance(item.get(field), bool) for item in items):
        raise missing
    return {**rows, "items": [item for item in items if item[field] is is_]}


def _mark(client: CloudApiClient, row_ids: list[str], *, seen: bool) -> dict[str, Any]:
    try:
        return client.request("POST", "/v1/inbox/seen", payload={"ids": row_ids, "seen": seen})
    except CloudApiError as exc:
        if _no_such_route(exc):
            raise _marks_unsupported(exc.status_code) from None
        raise


def _decision(arguments: argparse.Namespace) -> dict[str, object]:
    payload: dict[str, object] = {"decision": arguments.inbox_command}
    if getattr(arguments, "reason", None) is not None:
        payload["reason"] = arguments.reason
    if arguments.inbox_command == "recover":
        payload.update(arguments.recover_evidence)
    if getattr(arguments, "arguments_file", None) is not None:
        path = arguments.arguments_file
        try:
            changed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CloudApiError(
                "invalid_input", f"Could not read the arguments JSON in {path}."
            ) from exc
        if not isinstance(changed, dict):
            raise CloudApiError("invalid_input", f"The arguments in {path} must be a JSON object.")
        payload["arguments"] = changed
    if arguments.inbox_command == "answer":
        if arguments.answer_file is None:
            payload["answer"] = arguments.answer
        else:
            try:
                payload["answer"] = arguments.answer_file.read_text(encoding="utf-8")
            except OSError as exc:
                raise CloudApiError(
                    "invalid_input", f"Could not read the answer file {arguments.answer_file}."
                ) from exc
    return payload


def _preflight_recover(arguments: argparse.Namespace) -> None:
    """Check `recover`'s reason and evidence, as `cayu inbox recover` does, before Cloud is
    called."""

    try:
        check_reason(arguments.reason)
        arguments.recover_evidence = recovery_evidence(arguments)
    except ValueError as exc:
        raise CloudApiError("invalid_input", str(exc)) from None


def _decisions(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str | None
) -> dict[str, Any]:
    filters: dict[str, str | list[str]] = {
        name: value
        for name, value in (
            ("since", None if arguments.since is None else arguments.since.isoformat()),
            ("until", None if arguments.until is None else arguments.until.isoformat()),
            ("outcome", arguments.outcome),
            ("item_id", arguments.item_id),
            ("session_id", arguments.session_id),
            ("actor_type", arguments.actor_type),
            ("acting_agent", arguments.acting_agent),
        )
        if value is not None
    }
    query: dict[str, str | list[str]] = dict(filters)
    for name, value in (
        ("application_id", application_id),
        ("limit", None if arguments.limit is None else str(arguments.limit)),
        ("cursor", arguments.cursor),
    ):
        if value is not None:
            query[name] = value
    try:
        result = client.request("GET", "/v1/inbox/decisions", query=query or None)
    except CloudApiError as exc:
        raise _invalid_here(exc) or exc from None
    if filters and not isinstance(result.get("filters"), dict):
        # A Cloud that doesn't echo the filters ignored them, and listed every record.
        raise CloudApiError("decision_filters_unsupported", DECISION_FILTERS_UNSUPPORTED)
    if ignores_actor_filters(filters, result.get("filters")):
        raise CloudApiError("decision_filters_unsupported", ACTOR_FILTERS_UNSUPPORTED)
    return result


def _agent(application_id: str) -> str:
    return f"/v1/applications/{quote(application_id, safe='')}/inbox"


def _answer(operation: str, result: dict[str, Any]) -> dict[str, Any]:
    return {"operation": f"inbox.{operation}", "result": result}
