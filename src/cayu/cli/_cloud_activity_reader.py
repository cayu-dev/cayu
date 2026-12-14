"""`cayu cloud activity reader show|setup|restart`: the reader Cloud follows an Agent's activity
with.

Cloud sets the reader up itself; `setup` runs that now, and `restart` reads the Agent's store
again from its beginning, as after a restore. They call the Agent's own route
(`GET`/`PUT /v1/applications/{id}/activity-reader`), which Cloud serves only to a signed-in
admin of the Agent's Organization, so an Organization API key or a developer is refused with
``organization_admin_required``. `activity status` is where the reader stands, for anyone who
may see the Agent.
"""

from __future__ import annotations

import argparse
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_reference import APPLICATION_HELP

# The reader commands that change the Agent, refused outside where the Agent deploys.
READER_CHANGES = ("setup", "restart")


def add_reader_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser], *, organization_help: str
) -> None:
    """``organization_help`` describes `show`'s own `--organization`."""

    reader = actions.add_parser(
        "reader",
        help="Show, set up or restart the reader Cloud follows an Agent's activity with.",
        description=(
            "The reader Cloud follows an Agent's Runtime activity with, which Cloud sets up "
            "itself: show its configuration, set it up now, or restart it after the Agent's "
            "store was restored. Needs a signed-in admin of the Agent's Organization."
        ),
    )
    commands = reader.add_subparsers(dest="reader_command", required=True)
    for action, summary in (
        ("show", "Show the reader's configuration, availability error and revision."),
        (
            "setup",
            "Run Cloud's setup now: prepare a first reader and activate it once the Agent's "
            "Runtime answers.",
        ),
        ("restart", "Read the Agent's store again from its beginning, as after a restore."),
    ):
        command = commands.add_parser(action, help=summary, description=summary)
        command.add_argument("--application", required=True, help=APPLICATION_HELP)
        if action == "show":
            # The changing commands get theirs with the other changes' (`_CHANGING_COMMANDS`).
            command.add_argument(
                "--organization",
                dest="intended_organization",
                metavar="ORG_ID",
                default=argparse.SUPPRESS,
                help=organization_help,
            )


def reader_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    action = arguments.reader_command
    path = f"/v1/applications/{quote(application_id, safe='')}/activity-reader"
    if action == "show":
        result = client.request("GET", path)
    elif action == "setup":
        result = client.request("PUT", path, payload={"action": "setup"})
    else:
        reader = client.request("GET", path).get("reader")
        if not isinstance(reader, dict):
            raise CloudApiError(
                "activity_reader_not_set_up",
                f"Agent {application_id} has no activity reader yet; `cayu cloud activity "
                "reader setup` sets one up.",
            )
        revision = reader.get("revision")
        if revision is None:
            raise CloudApiError("api_response_invalid", "The activity reader has no revision.")
        # Cloud restarts it only at the revision just read, so a change since is refused.
        result = client.request(
            "PUT", path, payload={"action": "restart", "expected_revision": revision}
        )
    return {"operation": f"activity.reader.{action}", "result": result}
