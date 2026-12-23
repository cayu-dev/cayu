"""What the `cayu cloud email` commands share: the routes, their refusals and how mail is shown.

Cloud serves an Agent's email under `/v1/applications/{id}/email`. A Cloud without the route a
command needs answers a 404 that names no reason, which is said as `agent_email_unsupported`;
its other refusals keep their code and message.
"""

from __future__ import annotations

import argparse
import re
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_settings import _cell

UNSUPPORTED = "This Cayu Cloud doesn't serve agent email yet."
MAIL_OFF = "Mail is off on this Cayu Cloud."
#: The longest an address can be (RFC 5321 bounds its two parts at 64 and 255), shown whole.
ADDRESS_WIDTH = 64 + 1 + 255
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
) -> dict[str, Any]:
    """`CloudApiClient.request`, with a Cloud that lacks the route and a value it refuses said in
    words."""

    try:
        return client.request(method, path, payload=payload)
    except CloudApiError as exc:
        raise explained(exc) from None


def explained(exc: CloudApiError) -> CloudApiError:
    if _route_missing(exc) and not exc.structured:
        return _reworded(exc, UNSUPPORTED, category="agent_email_unsupported")
    return _invalid_here(exc) or exc


def address_cell(value: object) -> str:
    return _cell(value, limit=ADDRESS_WIDTH)
