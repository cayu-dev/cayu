"""`cayu cloud email held list|show|release|delete`: mail held until an admin decides it.

A message from someone the Agent doesn't take mail from, whose sender isn't proven, or that couldn't
be checked for spam and viruses, can be held: the Agent doesn't see it. `list` reads the Organization's (`GET /v1/organization/held-mail`) or one
Agent's, oldest first, `show` what one says, `release` makes it the Agent's mail and `delete`
removes it for good. Releasing a message nothing proves to be from the address it names needs
`--confirm-unproven`: Cloud refuses it with `sender_not_proven` without.

Everything a held message says, its sender's name included, was written by whoever sent it.
"""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

from cayu.cli._cloud_actor import deciding_headers
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_email_routes import (
    MAIL_WIDTH,
    add_application,
    add_decision_arguments,
    add_page_arguments,
    attachment_lines,
    checks_line,
    email_id,
    email_page,
    email_path,
    email_request,
    header_lines,
    mail_text_lines,
    page_end,
    party_cell,
    yes_no,
)
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

_ACROSS_AGENTS = "/v1/organization/held-mail"
_WHY = {
    "not_on_list": "not on the senders list",
    "not_proven": "sender not proven",
    "not_scanned": "not checked for spam and viruses",
}
_MAIL_ID_HELP = "The message's id, from `cayu cloud email held list`."


def add_held_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    held = actions.add_parser(
        "held",
        help="The mail held until an admin releases or deletes it.",
        description=(
            "Read and decide the mail an Agent doesn't see until an admin releases it. Reading "
            "needs a signed-in developer or admin, deciding a signed-in Organization admin."
        ),
    )
    commands = held.add_subparsers(dest="email_held_command", required=True)
    listed = commands.add_parser(
        "list",
        help="List held mail, for the Organization or one Agent.",
        description=(
            "List the mail that waits for an admin, oldest first: who it says it is from, whether "
            "that is proven, and why it is held. `show` reads what one says."
        ),
    )
    listed.add_argument(
        "--application", help=f"Only this Agent's; every Agent's without it. {APPLICATION_HELP}"
    )
    add_page_arguments(listed)
    add_output_argument(listed, render_held_page)
    show = commands.add_parser(
        "show",
        help="Show what a held message says.",
        description=(
            "Show a held message: who wrote it, how its sender was checked, its subject, text "
            "and attachments. Whoever sent it wrote all of that."
        ),
    )
    add_output_argument(show, render_held)
    release = commands.add_parser(
        "release",
        help="Make a held message the Agent's mail (admins).",
        description=(
            "Release a held message: it becomes the Agent's mail and waits for it like any other. "
            "One that nothing proves to be from the address it names needs --confirm-unproven, "
            "once you have read it."
        ),
    )
    release.add_argument(
        "--add-sender",
        action="store_true",
        help=(
            "Also put its sender on the senders list, which lets in their later mail when it "
            "proves the address."
        ),
    )
    release.add_argument(
        "--confirm-unproven",
        action="store_true",
        help="Release it though someone else may have written it than the address it names.",
    )
    add_output_argument(release, render_released)
    delete = commands.add_parser(
        "delete",
        help="Delete a held message for good (admins).",
        description="Delete a held message for good. The Agent never sees it.",
    )
    add_output_argument(delete, render_held_deleted)
    for command in (show, release, delete):
        command.add_argument("mail_id", type=email_id, metavar="MAIL_ID", help=_MAIL_ID_HELP)
        add_application(command)
    for command in (release, delete):
        add_decision_arguments(command)


def held_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None,
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    action = arguments.email_held_command
    if action == "list":
        path = _ACROSS_AGENTS if application_id is None else email_path(application_id, "held")
        result = email_page(client, "GET", path, arguments)
    else:
        assert application_id is not None
        if action == "show":
            path = email_path(application_id, "held", arguments.mail_id)
            result = email_request(client, "GET", path)
        elif action == "release":
            result = release_held(
                client,
                application_id,
                arguments.mail_id,
                add_sender=arguments.add_sender,
                confirm_unproven=arguments.confirm_unproven,
                reason=arguments.reason,
                headers=deciding_headers(arguments.acting_agent),
                recovery_arguments=recovery_arguments,
            )
        else:
            result = delete_held(
                client,
                application_id,
                arguments.mail_id,
                reason=arguments.reason,
                headers=deciding_headers(arguments.acting_agent),
            )
    return {"operation": f"email.held.{action}", "result": result}


def release_held(
    client: CloudApiClient,
    application_id: str,
    mail_id: str,
    *,
    add_sender: bool,
    confirm_unproven: bool,
    reason: str | None,
    headers: Mapping[str, str],
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    """Release a held message: `{"id", "thread_id", "reason", "sender_added"}`, the reason being
    why it was held."""

    # Only what was asked for; Cloud takes neither as false.
    asked = {"add_sender": add_sender, "confirm_unproven": confirm_unproven}
    payload: dict[str, object] = {name: True for name, given in asked.items() if given}
    if reason is not None:
        payload["reason"] = reason
    path = email_path(application_id, "held", mail_id, "release")
    try:
        return email_request(client, "POST", path, payload=payload, headers=headers)
    except CloudApiError as exc:
        if exc.code != "sender_not_proven":
            raise
        held = ("email", "held", "show", mail_id, "--application", application_id)
        read = shlex.join(("cayu", "cloud", *recovery_arguments, *held))
        raise _reworded(
            exc,
            "Nothing proves that this message is from the address it names, so someone else may "
            f"have written it. It wasn't released. Read it with `{read}`, and release it anyway "
            "with --confirm-unproven.",
        ) from None


def delete_held(
    client: CloudApiClient,
    application_id: str,
    mail_id: str,
    *,
    reason: str | None,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    """Delete a held message for good."""

    path = email_path(application_id, "held", mail_id)
    payload: dict[str, object] | None = None if reason is None else {"reason": reason}
    email_request(client, "DELETE", path, payload=payload, headers=headers)
    return {"application_id": application_id, "id": mail_id, "deleted": True}


def render_held_page(output: Mapping[str, Any]) -> str:
    result = output["result"]
    items = result["items"]
    if not items:
        end = page_end(result)
        return "\n".join(["None on this page.", *end]) if end else "No mail is held."
    lines = _table(
        ("ID", "AGENT", "RECEIVED", "SAYS IT IS FROM", "PROVEN", "HELD BECAUSE"),
        [
            (
                _cell(item.get("id")),
                _cell(item.get("application_id")),
                _cell(item.get("at")),
                party_cell(item.get("from")),
                yes_no(item.get("sender_proven")),
                _why(item),
            )
            for item in items
        ],
    )
    return "\n".join([*lines, *page_end(result)])


def _why(item: Mapping[str, Any]) -> str:
    reason = item.get("reason")
    return _WHY.get(str(reason), _cell(reason))


def render_held(output: Mapping[str, Any]) -> str:
    mail = output["result"]
    proven = mail.get("sender_proven") is True
    lines = [
        f"Held message {_cell(mail.get('id'))} for {_cell(mail.get('application_id'))}, received "
        f"{_cell(mail.get('at'))}: {_why(mail)}.",
        f"From: {party_cell(mail.get('from'))}"
        + ("" if proven else " (not proven: someone else may have written it)"),
        checks_line(mail),
    ]
    lines += header_lines(mail)
    lines.append(f"Subject: {_cell(mail.get('subject'), limit=MAIL_WIDTH)}")
    lines += attachment_lines(mail.get("attachments"))
    lines += mail_text_lines("Text", mail.get("text"))
    return "\n".join(lines)


def render_released(output: Mapping[str, Any]) -> str:
    result = output["result"]
    was_held = "" if result.get("reason") is None else f" It was held because: {_why(result)}."
    added = " Its sender is on the senders list now." if result.get("sender_added") is True else ""
    return (
        f"Released {_cell(result.get('id'))}: it waits for the Agent in thread "
        f"{_cell(result.get('thread_id'))}.{was_held}{added}"
    )


def render_held_deleted(output: Mapping[str, Any]) -> str:
    return f"Deleted held message {_cell(output['result']['id'])}. The Agent never saw it."
