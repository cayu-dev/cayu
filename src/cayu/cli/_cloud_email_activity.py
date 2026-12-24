"""`cayu cloud email activity`: what happened to an Agent's email, newest first.

One entry for each message sent, refused, received, held, released, deleted or dropped, and for each
bounce and complaint (`GET /v1/applications/{id}/email/activity`): when, what, its result, its size
and the ids it names. An entry never has a subject, an address or a text, so it stays when its
message is deleted. The events and results are open sets, shown as Cloud says them.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from cayu.cli._cloud_api import CloudApiClient
from cayu.cli._cloud_email_routes import (
    add_application,
    add_page_arguments,
    email_page,
    email_path,
)
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_service_logs import log_time
from cayu.cli._cloud_settings import _cell, _table
from cayu.cli._output import terminal_safe


def add_activity_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    activity = actions.add_parser(
        "activity",
        help="What happened to the Agent's email: sent, received, held, dropped, bounced.",
        description=(
            "List what happened to the Agent's email, newest first: when, what, its result, the "
            "message's id and its size. Never a subject, an address or a text. Cayu Cloud keeps "
            "an entry for its install's retention, also once its message is deleted. Needs a "
            "developer or an admin, or an API key that can read."
        ),
    )
    add_application(activity)
    activity.add_argument(
        "--since",
        type=log_time,
        metavar="TIME",
        help=(
            "At or after this time: a span back from now (90m, 12h, 2d) or ISO 8601. The last "
            "24 hours when it is left out."
        ),
    )
    activity.add_argument(
        "--until",
        type=log_time,
        metavar="TIME",
        help="Before this time: a span back from now or an ISO 8601 time.",
    )
    add_page_arguments(activity, what="entries")
    add_output_argument(activity, render_activity)


def activity_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    asked = {
        name: None if time is None else time.isoformat()
        for name, time in (("since", arguments.since), ("until", arguments.until))
    }
    path = email_path(application_id, "activity")
    result = email_page(client, "GET", path, arguments, asked)
    return {"operation": "email.activity", "result": result}


def render_activity(output: Mapping[str, Any]) -> str:
    result = output["result"]
    items = result["items"]
    # The window this page read, as instants: a span back from now would move with the clock.
    window = [(name, result[name]) for name in ("since", "until") if result.get(name) is not None]
    said = "".join(f" {name} {_cell(time)}" for name, time in window)
    lines = []
    if items:
        lines += _table(
            ("TIME", "EVENT", "RESULT", "MESSAGE", "BYTES", "RECIPIENT", "BY"),
            [
                tuple(
                    _cell(item.get(name))
                    for name in (
                        "at",
                        "event",
                        "result",
                        "message_id",
                        "bytes",
                        "recipient",
                        "user_id",
                    )
                )
                for item in items
            ],
        )
        lines += ["", f"{len(items)} {'entry' if len(items) == 1 else 'entries'}{said}."]
    else:
        lines.append(f"Nothing happened to the Agent's email{said}.")
    cursor = result.get("next_cursor")
    if isinstance(cursor, str):
        same = "".join(f" --{name} {_cell(time)}" for name, time in window)
        lines.append(f"More follow: pass --cursor {terminal_safe(cursor)}{same}.")
    return "\n".join(lines)
