"""`cayu cloud inbox show|approve|deny` for the mail that waits in the Inbox.

Two kinds of the Inbox's rows are Cloud's own and not an Agent's: `held_mail`, a message held for
an admin, and `mail_sender`, an address an Agent asks to hear from. Each is decided by the Agent's
email routes, as `cayu cloud email held` and `email senders` do, and never by the Agent. Their
`item_id` starts with its kind's prefix, where an Agent's own item starts with `inbox_`
(`cayu.sessions._inbox_item_ids`), so the id says which it is without another read.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from cayu.cli._cloud_actor import deciding_headers
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_email import (
    EXIT_DECIDED_OTHERWISE,
    decide_sender,
    decided_as_asked,
    read_proposal,
)
from cayu.cli._cloud_email_held import delete_held, release_held
from cayu.cli._cloud_email_routes import email_path, email_request

HELD_MAIL = "held_mail"
MAIL_SENDER = "mail_sender"
_KINDS = {"msg_": HELD_MAIL, "snd_": MAIL_SENDER}
#: `inbox approve`'s options that only held mail takes.
_RELEASE_OPTIONS = ("add_sender", "confirm_unproven")
#: What a decision on an Agent's item takes and one on mail doesn't.
_AGENT_OPTIONS = ("arguments_file", "idempotency_key")


def add_release_arguments(approve: argparse.ArgumentParser) -> None:
    approve.add_argument(
        "--add-sender",
        action="store_true",
        help="For held mail: also put its sender on the Agent's senders list.",
    )
    approve.add_argument(
        "--confirm-unproven",
        action="store_true",
        help=(
            "For held mail: release it though someone else may have written it than the address "
            "it names."
        ),
    )


def mail_kind(item_id: str) -> str | None:
    """The kind of mail row ``item_id`` names, or None for an Agent's own item."""

    return next((kind for prefix, kind in _KINDS.items() if item_id.startswith(prefix)), None)


def refuse_release_options(arguments: argparse.Namespace) -> None:
    """Refuse what only held mail takes, given for anything else."""

    _refuse(arguments, _RELEASE_OPTIONS, "is only for held mail")


def mail_item_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    kind: str,
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    """Show or decide one mail row; the answer's `kind` says which it was."""

    action, item_id = arguments.inbox_command, arguments.item_id
    answer: dict[str, Any] = {"operation": f"inbox.{action}", "kind": kind}
    if action == "show":
        waits = True
        if kind == HELD_MAIL:
            item = email_request(client, "GET", email_path(application_id, "held", item_id))
        else:
            item = read_proposal(client, application_id, item_id)["proposal"]
            waits = item.get("state") == "pending"
        status = "pending" if waits else "settled"
        return {**answer, "result": {"id": item_id, "status": status, "item": item}}
    if action not in {"approve", "deny"}:
        what = "A held message" if kind == HELD_MAIL else "A proposed sender"
        raise CloudApiError(
            "invalid_input", f"{what} takes `inbox approve` or `inbox deny`, not `{action}`."
        )
    _refuse(arguments, _AGENT_OPTIONS, "doesn't apply to mail, so leave it out")
    reason, headers = arguments.reason, deciding_headers(arguments.acting_agent)
    if kind == MAIL_SENDER:
        refuse_release_options(arguments)
        result = decide_sender(
            client, application_id, item_id, action, reason=reason, headers=headers
        )
        if not decided_as_asked(result, action):
            answer["_exit_status"] = EXIT_DECIDED_OTHERWISE
    elif action == "approve":
        result = release_held(
            client,
            application_id,
            item_id,
            add_sender=arguments.add_sender,
            confirm_unproven=arguments.confirm_unproven,
            recovery_arguments=recovery_arguments,
            reason=reason,
            headers=headers,
        )
    else:
        result = delete_held(client, application_id, item_id, reason=reason, headers=headers)
    return {**answer, "result": result}


def _refuse(arguments: argparse.Namespace, names: tuple[str, ...], why: str) -> None:
    for name in names:
        # An empty value was still given: only None and an unset switch weren't.
        if getattr(arguments, name, None) not in (None, False):
            raise CloudApiError("invalid_input", f"--{name.replace('_', '-')} {why}.")
