"""`cayu cloud email messages list|search|show|save|delete|delete-all`: what an Agent sent and got.

`list` says that messages exist and where each stands, never whom they name or what they say, so
anyone who can see the Agent reads it. `search` is the same list with addresses and subjects, for
developers and admins; its words go in the request's body, since they name people. `show` reads one
message and `save` writes one of its texts or attachments to a file, checked against the length
Cloud gave. `delete` and `delete-all` remove mail for good, from the Agent too; Cloud asks for no
confirmation of `delete-all`, so the command does.

Everything a received message says was written by whoever sent it, an attachment's name included,
so a saved file is never named by it.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_data import _exists, _publish_new, _refuse_existing, _unwritable
from cayu.cli._cloud_email_routes import (
    MAIL_WIDTH,
    add_application,
    add_page_arguments,
    address_cell,
    attachment_lines,
    checks_line,
    email_id,
    email_page,
    email_path,
    email_request,
    explained,
    header_lines,
    mail_text_lines,
    page_end,
    parties_cell,
    party_cell,
    yes_no,
)
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

#: `messages delete-all`'s exit status when Cloud left messages it was sending at that moment.
EXIT_SOME_LEFT = 3
_MAIL_ID_HELP = "The message's id, from `cayu cloud email messages list`."
_FILTERS = ("direction", "state", "thread_id")
# How a saved part's default name ends; an attachment's is its id alone.
_ENDINGS = {"new_text": ".txt", "text": ".txt", "html": ".html"}
_TEMPORARY_PREFIX = ".cayu-mail-"


def add_messages_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    messages = actions.add_parser(
        "messages",
        help="The mail the Agent sent and received.",
        description=(
            "List, search, read, save and delete the mail an Agent sent and received. Held mail "
            "isn't the Agent's: see `cayu cloud email held`."
        ),
    )
    commands = messages.add_subparsers(dest="email_messages_command", required=True)
    listed = commands.add_parser(
        "list",
        help="List messages without what they say or whom they name.",
        description=(
            "List the Agent's mail, newest first: when, which way, which thread, where it stands "
            "and which session has it. It names no address or subject; `search` does."
        ),
    )
    search = commands.add_parser(
        "search",
        help="List messages with their addresses and subjects, or find some by them.",
        description=(
            "List the Agent's mail, newest first, with addresses and subjects, or only the "
            "messages with TEXT in an address or the subject. Needs a signed-in developer or "
            "admin."
        ),
    )
    search.add_argument(
        "search",
        nargs="?",
        metavar="TEXT",
        help="Part of a subject or an address, in any case; every message without it.",
    )
    for command in (listed, search):
        command.add_argument(
            "--direction", choices=("received", "sent"), help="Only received or only sent mail."
        )
        command.add_argument(
            "--state",
            choices=("waiting", "picked_up"),
            help="Only received mail that waits for the Agent, or that a session has.",
        )
        command.add_argument(
            "--thread", dest="thread_id", type=email_id, metavar="THREAD_ID", help="Only this one."
        )
        add_page_arguments(command)
        add_output_argument(command, render_messages)
    show = commands.add_parser(
        "show",
        help="Show one message.",
        description=(
            "Show a message with its new text, without what it quotes, or with --text all of it. "
            "Reading it changes nothing for the Agent. Needs a signed-in developer or admin."
        ),
    )
    show.add_argument(
        "--text", action="store_true", help="Its whole text, with what it quotes, too."
    )
    add_output_argument(show, render_message)
    save = commands.add_parser(
        "save",
        help="Save a message's text, HTML or attachment to a file.",
        description=(
            "Write one part of a message to a new file, whole or not at all. A stranger may have "
            "written it: open it as you would any attachment. Needs a signed-in developer or "
            "admin."
        ),
    )
    delete = commands.add_parser(
        "delete",
        help="Delete one message for good (admins).",
        description=(
            "Delete a message for good, from the Agent too. One that is still being sent is "
            "refused with mail_message_sending; it can be deleted once its state is sent, or 25 "
            "seconds after it was handed to the mail service. Needs a signed-in Organization "
            "admin."
        ),
    )
    add_output_argument(delete, render_deleted)
    delete_all = commands.add_parser(
        "delete-all",
        help="Delete all of the Agent's mail for good (admins).",
        description=(
            "Delete every message the Agent sent and received, for good. Held mail stays. It asks "
            "you to type the Agent's id first, unless --yes is given. When messages being sent at "
            f"that moment were left, it exits {EXIT_SOME_LEFT}: run it again. Needs a signed-in "
            "Organization admin."
        ),
    )
    delete_all.add_argument("--yes", action="store_true", help="Delete them without asking first.")
    add_output_argument(delete_all, render_all_deleted)
    for command in (show, save, delete):
        command.add_argument("mail_id", type=email_id, metavar="MAIL_ID", help=_MAIL_ID_HELP)
    save.add_argument(
        "part",
        type=email_id,
        metavar="PART",
        help="new_text, text, html, or an attachment's id from `messages show`.",
    )
    save.add_argument(
        "--output",
        "-o",
        type=Path,
        help=(
            "Where to write it. By default MAIL_ID-PART in the current directory, with .txt after "
            "new_text and text, and .html after html."
        ),
    )
    save.add_argument("--force", action="store_true", help="Replace an existing file.")
    add_output_argument(save, render_saved)
    for command in commands.choices.values():
        add_application(command)


def messages_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    action = arguments.email_messages_command
    answer: dict[str, Any] = {"operation": f"email.messages.{action.replace('-', '_')}"}
    path = email_path(application_id, "messages")
    if action in {"list", "search"}:
        filters = {name: getattr(arguments, name) for name in _FILTERS}
        if action == "search":
            asked = {"search": arguments.search, **filters}
            answer["result"] = email_page(client, "POST", f"{path}/search", arguments, asked)
        else:
            answer["result"] = email_page(client, "GET", path, arguments, filters)
        return answer
    if action == "delete-all":
        if not arguments.yes:
            _confirm_delete_all(application_id)
        result = email_request(client, "DELETE", path, query={"all": "true"})
        if result.get("sending"):
            answer["_exit_status"] = EXIT_SOME_LEFT
        return {**answer, "result": {"application_id": application_id, **result}}
    path = email_path(application_id, "messages", arguments.mail_id)
    if action == "show":
        query = {"include": "text"} if arguments.text else None
        result = email_request(client, "GET", path, query=query)
        if not isinstance(result.get("message"), dict):
            raise CloudApiError("api_response_invalid", "Cayu Cloud's message is invalid.")
        return {**answer, "result": result}
    if action == "save":
        return {**answer, "result": _save(arguments, client, application_id)}
    email_request(client, "DELETE", path)
    deleted = {"application_id": application_id, "id": arguments.mail_id, "deleted": True}
    return {**answer, "result": deleted}


def _confirm_delete_all(application_id: str) -> None:
    """Say what is deleted and have the person type the Agent's id, on standard error. Without a
    terminal to answer, refuse rather than guess."""

    from cayu.cli.cloud import CloudCommandError

    if not sys.stdin.isatty():
        raise CloudCommandError(
            "confirmation_required",
            "Deleting all of an Agent's mail needs a decision: run it at a terminal, or pass "
            "--yes. Nothing was deleted.",
        )
    print(
        f"Delete all mail Agent {application_id} sent and received? It is gone for good, for the "
        "Agent too; there is no undo.",
        file=sys.stderr,
    )
    print(f"Type {application_id} to delete it: ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip() != application_id:
        raise CloudCommandError("confirmation_refused", "Nothing was deleted.")


def _save(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    """Write one part to a file, put in place only once all of it arrived."""

    mail_id, part = arguments.mail_id, arguments.part
    output = arguments.output or Path(f"{mail_id}-{part}{_ENDINGS.get(part, '')}")
    _refuse_existing(output, force=arguments.force)
    path = email_path(application_id, "messages", mail_id, "content", part)
    try:
        descriptor, temporary = tempfile.mkstemp(dir=output.parent, prefix=_TEMPORARY_PREFIX)
    except OSError as exc:
        raise _unwritable(output, exc) from None
    try:
        with os.fdopen(descriptor, "wb") as stream:
            saved = client.download(path, stream, max_bytes=None, accept="application/octet-stream")
        if arguments.force:
            os.replace(temporary, output)
        else:
            _publish_new(temporary, output)
    except CloudApiError as exc:
        raise explained(exc) from None
    except FileExistsError:
        raise _exists(output) from None
    except OSError as exc:
        raise _unwritable(output, exc) from None
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {
        "application_id": application_id,
        "id": mail_id,
        "part": part,
        "output": str(output),
        "bytes": saved.size,
        "digest": f"sha256:{saved.sha256}",
    }


def render_messages(output: Mapping[str, Any]) -> str:
    """What `list` and `search` print without `--json`."""

    result = output["result"]
    items = result["items"]
    if not items:
        end = page_end(result)
        return "\n".join(["None on this page.", *end]) if end else "No messages."
    named = output["operation"] == "email.messages.search"
    header = ("ID", "TIME", "WAY", "STATE", "THREAD")
    header += ("FROM", "TO", "SUBJECT") if named else ("SESSION", "RECIPIENTS", "ATTACHMENTS")
    rows = []
    for item in items:
        row = (
            _cell(item.get("id")),
            _cell(item.get("at")),
            _cell(item.get("direction")),
            _cell(item.get("state")),
            _cell(item.get("thread_id")),
        )
        if named:
            row += (
                party_cell(item.get("from")),
                parties_cell([*(item.get("to") or ()), *(item.get("cc") or ())]),
                _cell(item.get("subject")),
            )
        else:
            row += (
                _session(item),
                _recipients(item),
                _cell(item.get("attachment_count")),
            )
        rows.append(row)
    return "\n".join([*_table(header, rows), *page_end(result)])


def _session(item: Mapping[str, Any]) -> str:
    """The session that has a received message, or that sent one."""

    session = (item.get("picked_up") or item).get("session") or {}
    return _cell(session.get("id"))


def _recipients(item: Mapping[str, Any]) -> str:
    failed = item.get("failed_recipient_count")
    return _cell(item.get("recipient_count")) + (f" ({_cell(failed)} failed)" if failed else "")


def render_message(output: Mapping[str, Any]) -> str:
    mail = output["result"]["message"]
    received = mail.get("direction") == "received"
    lines = [
        f"Message {_cell(mail.get('id'))}, {_cell(mail.get('direction'))} {_cell(mail.get('at'))}, "
        f"in thread {_cell(mail.get('thread_id'))}"
        + (
            f", answering {_cell(mail['in_reply_to'])}."
            if mail.get("in_reply_to") is not None
            else "."
        ),
        f"State: {_cell(mail.get('state'))}"
        + ("" if _session(mail) == "-" else f", session {_session(mail)}"),
        f"From: {party_cell(mail.get('from'))}",
    ]
    if received:
        lines.append(f"Sender proven: {yes_no(mail.get('sender_proven'))}. {checks_line(mail)}")
    lines += header_lines(mail)
    recipients = mail.get("recipients")
    if recipients:
        lines.append("Delivery:")
        lines += [
            f"  {address_cell(item.get('address'))}: {_cell(item.get('state'))} at "
            f"{_cell(item.get('at'))}"
            for item in recipients
        ]
    lines.append(f"Subject: {_cell(mail.get('subject'), limit=MAIL_WIDTH)}")
    lines += attachment_lines(mail.get("attachments"))
    if "text" in mail:
        lines += mail_text_lines("Whole text", mail["text"])
    else:
        lines += mail_text_lines("New text", mail.get("new_text"))
    return "\n".join(lines)


def render_saved(output: Mapping[str, Any]) -> str:
    result = output["result"]
    return (
        f"Wrote {_cell(result['part'])} of {_cell(result['id'])} to "
        f"{_cell(result['output'], limit=4096)} ({result['bytes']} bytes)."
    )


def render_deleted(output: Mapping[str, Any]) -> str:
    return f"Deleted message {_cell(output['result']['id'])}."


def render_all_deleted(output: Mapping[str, Any]) -> str:
    result = output["result"]
    said = f"Messages deleted: {_cell(result.get('deleted'))}."
    left = result.get("sending")
    if left:
        said += f" Left because they were being sent: {_cell(left)}. They can be deleted once they are sent: run it again then."
    return said
