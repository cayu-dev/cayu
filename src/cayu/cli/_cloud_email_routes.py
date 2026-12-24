"""What the `cayu cloud email` commands share: the routes, their refusals and how mail is shown.

Cloud serves an Agent's email under `/v1/applications/{id}/email`. A Cloud without the route a
command needs answers a 404 that names no reason, which is said as `agent_email_unsupported`;
its other refusals keep their code and message.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_actor import add_acting_agent_argument
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_compass_probes import _positive_whole_number
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_settings import _cell
from cayu.cli._output import terminal_safe

UNSUPPORTED = "This Cayu Cloud doesn't serve agent email yet."
MAIL_OFF = "Mail is off on this Cayu Cloud."
#: The longest an address can be (RFC 5321 bounds its two parts at 64 and 255), shown whole.
ADDRESS_WIDTH = 64 + 1 + 255
#: How much of a subject or a name is shown where a message is shown alone.
MAIL_WIDTH = 1000
_CHECKS = ("dmarc", "spf", "dkim")
# An id is one part of a path, so anything else in it would name another route.
_ID = re.compile(r"[A-Za-z0-9_-]+")


def add_application(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--application", required=True, help=APPLICATION_HELP)


def email_id(value: str) -> str:
    """An id as Cloud gives them, for an argument."""

    if _ID.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(f"{value!r} isn't an id as Cayu Cloud gives them")
    return value


def email_path(application_id: str, *parts: str) -> str:
    agent = f"/v1/applications/{quote(application_id, safe='')}/email"
    return "/".join((agent, *(quote(part, safe="") for part in parts)))


def email_request(
    client: CloudApiClient,
    method: str,
    path: str,
    *,
    payload: dict[str, object] | None = None,
    query: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """`CloudApiClient.request`, with a Cloud that lacks the route and a value it refuses said in
    words."""

    try:
        return client.request(method, path, payload=payload, query=query or None, headers=headers)
    except CloudApiError as exc:
        raise explained(exc) from None


def add_decision_arguments(parser: argparse.ArgumentParser) -> None:
    """What a decision on held mail or a proposed sender records beside the admin."""

    parser.add_argument(
        "--reason",
        metavar="LINE",
        help=(
            "Why, in one line. Cayu Cloud keeps it with the decision, for whoever may read the "
            "Agent's mail."
        ),
    )
    add_acting_agent_argument(parser)


def add_page_arguments(parser: argparse.ArgumentParser, *, what: str = "messages") -> None:
    parser.add_argument(
        "--limit",
        type=_positive_whole_number,
        metavar="N",
        help=f"At most N {what} a page; Cayu Cloud decides when it is left out.",
    )
    parser.add_argument(
        "--cursor", help="Go on from a page: the next_cursor it printed, with the same options."
    )


def email_page(
    client: CloudApiClient,
    method: str,
    path: str,
    arguments: argparse.Namespace,
    asked: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """One page of a list, chosen by ``asked``: in the query, or in a POST's body."""

    given: dict[str, Any] = {
        **(asked or {}),
        "limit": arguments.limit,
        "cursor": arguments.cursor,
    }
    given = {name: value for name, value in given.items() if value is not None}
    if method == "POST":
        page = email_request(client, method, path, payload=given)
    else:
        query = {name: str(value) for name, value in given.items()}
        page = email_request(client, method, path, query=query)
    items = page.get("items")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise CloudApiError("api_response_invalid", "Cayu Cloud's list is invalid.")
    return page


def page_end(page: Mapping[str, Any]) -> list[str]:
    """How to go on, where Cloud gave a cursor: a page may hold fewer than its limit, or none,
    with more to come."""

    cursor = page.get("next_cursor")
    if not isinstance(cursor, str):
        return []
    return ["", f"More follow: pass --cursor {terminal_safe(cursor)} with the same options."]


def explained(exc: CloudApiError) -> CloudApiError:
    if _route_missing(exc) and not exc.structured:
        return _reworded(exc, UNSUPPORTED, category="agent_email_unsupported")
    return _invalid_here(exc) or exc


def address_cell(value: object) -> str:
    return _cell(value, limit=ADDRESS_WIDTH)


def party_cell(party: Any) -> str:
    """An address, then the name written beside it, which proves nothing."""

    if not isinstance(party, Mapping):
        return "-"
    name = party.get("name")
    return address_cell(party.get("address")) + (f' ("{_cell(name)}")' if name else "")


def parties_cell(parties: Any) -> str:
    return ", ".join(map(party_cell, parties)) if isinstance(parties, list) and parties else "-"


def yes_no(value: object) -> str:
    return "yes" if value is True else "no" if value is False else "-"


def checks_line(mail: Mapping[str, Any]) -> str:
    checked = mail.get("authentication") or {}
    results = ", ".join(f"{name.upper()} {_cell(checked.get(name))}" for name in _CHECKS)
    return f"Checks: {results}."


def header_lines(mail: Mapping[str, Any]) -> list[str]:
    """Whom a message names beside its sender, and whether a program sent it."""

    lines = [
        f"{label}: {parties_cell(mail[name])}"
        for label, name in (("To", "to"), ("Cc", "cc"))
        if mail.get(name)
    ]
    if mail.get("reply_to"):
        lines.append(f"Reply to: {', '.join(address_cell(item) for item in mail['reply_to'])}")
    if mail.get("automatic") is True:
        lines.append("Sent automatically, by a program.")
    return lines


def attachment_lines(attachments: Any) -> list[str]:
    if not isinstance(attachments, list) or not attachments:
        return []
    lines = ["Attachments:"]
    for item in attachments:
        # Held mail's have no id: they can be saved once it is released.
        known = f"{_cell(item['id'])}: " if item.get("id") is not None else ""
        lines.append(
            f"  {known}{_cell(item.get('filename'), limit=MAIL_WIDTH)} "
            f"({_cell(item.get('content_type'))}, {_cell(item.get('bytes'))} bytes)"
        )
    return lines


def mail_text_lines(label: str, text: object) -> list[str]:
    """A message's text under ``label``, as its sender wrote it but for control characters."""

    if not isinstance(text, str) or not text.strip():
        return [f"{label}: none"]
    return [f"{label}:", "", terminal_safe(text.replace("\r\n", "\n"), keep_lines=True)]
