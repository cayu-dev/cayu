"""`cayu cloud notifications emails show|set`: which notifications reach you by email.

Cayu Cloud emails people about their Agents, such as an approval that waits. Each signed-in person
chooses for themselves which kinds they get in an Organization (`/v1/me/notification-emails`);
whom the Organization emails at all is its admins' choice. An address several people share
gets a kind until each of them has turned it off. An install that sends no notification
email, or can't leave one person out of it, has nothing to choose, which `show` says.

Both print text, or the JSON envelope with `--json`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

_PATH = "/v1/me/notification-emails"
#: The `notifications emails` commands that change something.
WRITES = ("set",)
UNSUPPORTED = "This Cayu Cloud doesn't let people choose their notification email yet."
_TITLE_WIDTH = 200


def add_notifications_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add `notifications` to `cayu cloud`."""

    notifications = commands.add_parser(
        "notifications",
        help="Choose which notifications reach you by email.",
        description="Your own notifications from Cayu Cloud, in the Organization acted in.",
    )
    groups = notifications.add_subparsers(dest="notifications_command", required=True)
    emails = groups.add_parser(
        "emails",
        help="The kinds of notification you get by email.",
        description=(
            "Show and choose the kinds of notification you get by email. The choice is yours "
            "alone, for the Organization acted in, and needs a signed-in person, not an API key."
        ),
    )
    actions = emails.add_subparsers(dest="notification_emails_command", required=True)
    show = actions.add_parser(
        "show",
        help="Show each kind and whether you get it.",
        description=(
            "Show each kind of notification and whether you get it by email where your "
            "Organization sends it to you, or say that there is nothing to choose here."
        ),
    )
    add_output_argument(show, render_notification_emails)
    change = actions.add_parser(
        "set",
        help="Turn kinds on or off for your own email.",
        description=(
            "Turn the kinds it names on or off for your own notification email, leaving the "
            "others as they are. An address you share with other people still gets a kind until "
            "each of them has turned it off."
        ),
    )
    for flag, what in (
        ("--on", "Turn these kinds on for you"),
        ("--off", "Turn these kinds off for you"),
    ):
        change.add_argument(
            flag,
            nargs="+",
            action="extend",
            default=[],
            metavar="KIND",
            help=f"{what}; the kinds are the ones `show` lists.",
        )
    add_output_argument(change, render_notification_emails)


def notifications_command(
    arguments: argparse.Namespace, *, client: CloudApiClient
) -> dict[str, Any]:
    """Run one `cayu cloud notifications emails` command and return its JSON answer."""

    action = arguments.notification_emails_command
    payload: dict[str, object] | None = None
    if action != "show":
        payload = {"kinds": _chosen(arguments.on, arguments.off)}
    try:
        result = client.request("GET" if payload is None else "PUT", _PATH, payload=payload)
    except CloudApiError as exc:
        raise _explained(exc) from None
    kinds = result.get("kinds")
    if not isinstance(kinds, list) or not all(isinstance(item, dict) for item in kinds):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud's answer about notification email is invalid."
        )
    return {"operation": f"notifications.emails.{action}", "result": result}


def _chosen(on: list[str], off: list[str]) -> dict[str, bool]:
    if not on and not off:
        raise CloudApiError("invalid_input", "Name a kind to change: --on KIND or --off KIND.")
    both = sorted(set(on) & set(off))
    if both:
        raise CloudApiError(
            "invalid_input", f"A kind is turned on or off, not both: {', '.join(both)}."
        )
    return {**dict.fromkeys(on, True), **dict.fromkeys(off, False)}


def _explained(exc: CloudApiError) -> CloudApiError:
    if _route_missing(exc) and not exc.structured:
        return _reworded(exc, UNSUPPORTED, category="notification_emails_unsupported")
    if exc.status_code == 422 and not exc.structured:
        # The kinds are all a request holds.
        return _reworded(
            exc,
            "Cayu Cloud doesn't know a kind this names; nothing changed. `cayu cloud "
            "notifications emails show` lists the kinds.",
        )
    if exc.code == "organization_directory_unavailable":
        # The client's words for this code are about admins, and anyone chooses here.
        return _reworded(
            exc,
            "Cayu Cloud can't confirm your membership just now; nothing changed. Run the same "
            "command again.",
        )
    return exc


def render_notification_emails(output: Mapping[str, Any]) -> str:
    """What `show` and `set` print without `--json`."""

    result = output["result"]
    if result.get("email_choice") is not True:
        if result.get("email_available") is True:
            return (
                "There is nothing to choose: this Cayu Cloud sends notification email, but can't "
                "leave one person out of it."
            )
        return "There is nothing to choose: this Cayu Cloud sends no notification email."
    rows = [
        (
            _cell(item.get("kind")),
            "on" if item.get("email") is True else "off",
            _cell(item.get("title"), limit=_TITLE_WIDTH),
        )
        for item in result["kinds"]
    ]
    return "\n".join(_table(("KIND", "EMAIL", "WHAT IT SAYS"), rows))
