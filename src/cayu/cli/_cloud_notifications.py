"""`cayu cloud notifications`: whom an Organization notifies, of what, by email and in Slack.

- `show`: the whole setup and the latest notifications (`GET /v1/notifications`). It lists the
  kinds a group can hear, which are Cloud's to say: a kind is sent as it was typed.
- `groups create|set|delete|test`: a group is the kinds it hears, of every Agent or of some.
- `destinations create|set|delete|test`: an email address or a Slack channel, in one or more groups.
- `agent-people` and `administrators`: whether Cloud emails the people of each Agent about it, and
  the administrators what only they may decide.
- `emails` (`_cloud_notification_emails`): each person's own choice.

All but `emails` need a signed-in Organization admin. Each prints text, or the JSON envelope with
`--json`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_email import _require_whole_options
from cayu.cli._cloud_email_routes import address_cell
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_notification_emails import WRITES as EMAIL_WRITES
from cayu.cli._cloud_notification_emails import add_emails_parser, notification_emails_command
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

_PATH = "/v1/notifications"
_ACTIONS = ("create", "set", "delete", "test")
_SWITCHES = {
    "agent-people": "the people of each Agent about its approvals and questions",
    "administrators": "the administrators what only they may decide, such as a connection request",
}
#: The `notifications` commands that change something, or send someone a message.
CHANGES: tuple[tuple[str, ...], ...] = (
    *(("emails", action) for action in EMAIL_WRITES),
    *(("groups", action) for action in _ACTIONS),
    *(("destinations", action) for action in _ACTIONS),
    *((switch,) for switch in _SWITCHES),
)
UNSUPPORTED = "This Cayu Cloud doesn't serve an Organization's notification setup yet."
_ADMIN = " Needs a signed-in Organization admin."
_TEXT_WIDTH = 200


def add_notifications_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add `notifications` to `cayu cloud`."""

    notifications = commands.add_parser(
        "notifications",
        help="Whom Cayu Cloud notifies, of what, and which notifications reach you by email.",
        description=(
            "An Organization's notifications from Cayu Cloud: the groups that hear of its Agents, "
            "the email addresses and Slack channels in them, and which kinds reach you by email."
        ),
    )
    actions = notifications.add_subparsers(dest="notifications_command", required=True)
    add_emails_parser(actions)
    show = actions.add_parser(
        "show",
        help="Show the Organization's notification setup and its latest notifications (admins).",
        description=(
            "Show the kinds of notification, the groups and destinations with their ids, whom "
            "Cayu Cloud emails without a group, and the latest notifications with how each "
            "went." + _ADMIN
        ),
    )
    add_output_argument(show, render_setup)
    _add_groups_parser(actions)
    _add_destinations_parser(actions)
    for switch, whom in _SWITCHES.items():
        command = actions.add_parser(
            switch,
            help=f"Turn on or off emailing {whom} (admins).",
            description=f"Choose whether Cayu Cloud emails {whom}, without a group." + _ADMIN,
        )
        chosen = command.add_mutually_exclusive_group(required=True)
        chosen.add_argument("--on", action="store_true", help="Email them.")
        chosen.add_argument("--off", action="store_true", help="Don't email them.")
        add_output_argument(command, _render_switch)
    for name, command in actions.choices.items():
        if name != "emails":
            _require_whole_options(command)


def _add_groups_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    groups = actions.add_parser(
        "groups",
        help="The groups, each hearing some kinds of notification (admins).",
        description=(
            "Create, change, delete and test the groups that hear of the Organization's Agents. "
            "`cayu cloud notifications show` lists them."
        ),
    )
    commands = groups.add_subparsers(dest="notification_groups_command", required=True)
    create = commands.add_parser(
        "create",
        help="Create a group.",
        description="Create a group that hears the kinds it names." + _ADMIN,
    )
    change = commands.add_parser(
        "set",
        help="Change a group's name, kinds or Agents.",
        description=(
            "Change what is named and leave the rest of the group as it is. --kind and --agent "
            "replace the group's list with the ones given." + _ADMIN
        ),
    )
    _add_group_id(change)
    for command, required in ((create, True), (change, False)):
        command.add_argument("--name", required=required, help="The group's name.")
        command.add_argument(
            "--kind",
            nargs="+",
            action="extend",
            required=required,
            metavar="KIND",
            help="The kinds it hears, as `cayu cloud notifications show` lists them.",
        )
        which = command.add_mutually_exclusive_group()
        which.add_argument(
            "--agent",
            nargs="+",
            action="extend",
            metavar="AGENT",
            help="Only of these Agents, each by its id or name.",
        )
        which.add_argument(
            "--all-agents",
            action="store_true",
            help="Of every Agent" + (", as without --agent." if required else "."),
        )
        add_output_argument(command, _render_group)
    delete = commands.add_parser(
        "delete",
        help="Delete a group.",
        description=(
            "Delete a group. It is refused while a destination belongs to this group alone: move "
            "or delete that one first." + _ADMIN
        ),
    )
    _add_group_id(delete)
    add_output_argument(delete, _render_deleted)
    test = commands.add_parser(
        "test",
        help="Send a test notification to a group's destinations.",
        description=(
            "Send a test notification to every address and channel in the group. It is queued: "
            "`cayu cloud notifications show` says how it went." + _ADMIN
        ),
    )
    _add_group_id(test)
    add_output_argument(test, _render_group_test)


def _add_destinations_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    destinations = actions.add_parser(
        "destinations",
        help="The email addresses and Slack channels in the groups (admins).",
        description=(
            "Create, change, delete and test the addresses and channels notifications go to. "
            "`cayu cloud notifications show` lists them."
        ),
    )
    commands = destinations.add_subparsers(dest="notification_destinations_command", required=True)
    create = commands.add_parser(
        "create",
        help="Add an email address or a Slack channel to groups.",
        description=(
            "Send the groups' notifications to an email address, or to a public Slack channel "
            "through one of the Organization's Slack connections, whose app must be in the "
            "channel." + _ADMIN
        ),
    )
    where = create.add_mutually_exclusive_group(required=True)
    where.add_argument("--email", metavar="ADDRESS", help="The address to email.")
    where.add_argument(
        "--slack-channel", metavar="CHANNEL", help="The channel: '#name', quoted, or its id."
    )
    create.add_argument(
        "--slack-connection",
        metavar="NAME",
        help="With --slack-channel: the Slack connection to post through.",
    )
    change = commands.add_parser(
        "set",
        help="Change the groups a destination is in.",
        description="Put a destination in exactly the groups named." + _ADMIN,
    )
    _add_destination_id(change)
    for command in (create, change):
        command.add_argument(
            "--group",
            nargs="+",
            action="extend",
            required=True,
            metavar="GROUP_ID",
            help="The groups it is in, by id.",
        )
        add_output_argument(command, _render_destination)
    delete = commands.add_parser(
        "delete",
        help="Delete a destination.",
        description=(
            "Stop sending to a destination and delete it. An address Cayu Cloud also keeps for "
            "someone it emails without a group only leaves its groups." + _ADMIN
        ),
    )
    _add_destination_id(delete)
    add_output_argument(delete, _render_deleted)
    test = commands.add_parser(
        "test",
        help="Post a test message to a Slack destination.",
        description=(
            "Check a Slack destination's channel again and post a test message there. An email "
            "address is tested with `cayu cloud notifications groups test`." + _ADMIN
        ),
    )
    _add_destination_id(test)
    add_output_argument(test, _render_destination)


def _add_group_id(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("group_id", metavar="GROUP_ID", help="The group's id.")


def _add_destination_id(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("destination_id", metavar="DESTINATION_ID", help="The destination's id.")


def notifications_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    agent_ids: Callable[[Sequence[str]], list[str]],
) -> dict[str, Any]:
    """Run one `cayu cloud notifications` command and return its JSON answer. ``agent_ids``
    resolves the Agents `--agent` names."""

    command = arguments.notifications_command
    if command == "emails":
        return notification_emails_command(arguments, client=client)
    if command == "show":
        return {"operation": "notifications.show", "result": _setup(client)}
    if command in _SWITCHES:
        result = _request(client, "PUT", f"{_PATH}/{command}", {"enabled": arguments.on})
        return {"operation": f"notifications.{command}", "result": result}
    if command == "groups":
        action = arguments.notification_groups_command
        result = _groups(arguments, client, action, agent_ids)
    else:
        action = arguments.notification_destinations_command
        result = _destinations(arguments, client, action)
    return {"operation": f"notifications.{command}.{action}", "result": result}


def _groups(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    action: str,
    agent_ids: Callable[[Sequence[str]], list[str]],
) -> dict[str, Any]:
    if action == "create":
        body: dict[str, object] = {
            "name": arguments.name,
            "kinds": arguments.kind,
            "application_ids": None if arguments.agent is None else agent_ids(arguments.agent),
        }
        return _request(client, "POST", f"{_PATH}/groups", body)
    group_id = arguments.group_id
    path = f"{_PATH}/groups/{quote(group_id, safe='')}"
    if action == "test":
        return _request(client, "POST", f"{path}/test")
    if action == "delete":
        _request(client, "DELETE", path)
        return {"id": group_id, "deleted": True}
    changes: dict[str, object] = {}
    if arguments.name is not None:
        changes["name"] = arguments.name
    if arguments.kind is not None:
        changes["kinds"] = arguments.kind
    if arguments.all_agents:
        changes["application_ids"] = None
    elif arguments.agent is not None:
        changes["application_ids"] = agent_ids(arguments.agent)
    if not changes:
        raise CloudApiError(
            "invalid_input", "Name what to change: --name, --kind, --agent or --all-agents."
        )
    # Cloud takes a group whole, so what isn't named is sent as it is now.
    now = next((item for item in _setup(client)["groups"] if item.get("id") == group_id), None)
    if now is None:
        raise CloudApiError(
            "api_request_rejected",
            "No such notification group.",
            code="notification_group_not_found",
        )
    kept = {name: now.get(name) for name in ("name", "kinds", "application_ids")}
    return _request(client, "PUT", path, {**kept, **changes})


def _destinations(
    arguments: argparse.Namespace, client: CloudApiClient, action: str
) -> dict[str, Any]:
    if action == "create":
        if (arguments.slack_channel is None) != (arguments.slack_connection is None):
            raise CloudApiError(
                "invalid_input",
                "A Slack channel takes both --slack-channel and --slack-connection.",
            )
        where: dict[str, object] = (
            {"type": "email", "address": arguments.email}
            if arguments.email is not None
            else {
                "type": "slack",
                "connection": arguments.slack_connection,
                "channel": arguments.slack_channel,
            }
        )
        body = {**where, "group_ids": arguments.group}
        return _request(client, "POST", f"{_PATH}/destinations", body)
    destination_id = arguments.destination_id
    path = f"{_PATH}/destinations/{quote(destination_id, safe='')}"
    if action == "set":
        return _request(client, "PUT", path, {"group_ids": arguments.group})
    if action == "test":
        return _request(client, "POST", f"{path}/test")
    _request(client, "DELETE", path)
    return {"id": destination_id, "deleted": True}


def _setup(client: CloudApiClient) -> dict[str, Any]:
    result = _request(client, "GET", _PATH)
    for name in ("groups", "destinations", "notifications"):
        items = result.get(name)
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise CloudApiError(
                "api_response_invalid", "Cayu Cloud's answer about notifications is invalid."
            )
    return result


def _request(
    client: CloudApiClient, method: str, path: str, payload: dict[str, object] | None = None
) -> dict[str, Any]:
    try:
        return client.request(method, path, payload=payload)
    except CloudApiError as exc:
        raise _explained(exc) from None


def _explained(exc: CloudApiError) -> CloudApiError:
    if _route_missing(exc) and not exc.structured:
        return _reworded(exc, UNSUPPORTED, category="notifications_unsupported")
    if any(path.startswith("body.kinds.") for path, _ in exc.rejected_fields):
        return _reworded(
            exc,
            "Cayu Cloud doesn't know a kind this names; nothing changed. `cayu cloud "
            "notifications show` lists the kinds.",
        )
    return _invalid_here(exc) or exc


def _list_cell(values: object) -> str:
    items = values if isinstance(values, list) else []
    return _cell(", ".join(map(str, items)), limit=_TEXT_WIDTH) if items else "-"


def _agents_cell(group: Mapping[str, Any]) -> str:
    agents = group.get("application_ids")
    return "every Agent" if agents is None else _list_cell(agents)


def _where_cell(destination: Mapping[str, Any]) -> str:
    channel = destination.get("channel")
    if isinstance(channel, Mapping):
        return f"Slack #{_cell(channel.get('name'))}"
    return address_cell(destination.get("address"))


def _status_cell(destination: Mapping[str, Any]) -> str:
    status, reason = _cell(destination.get("status")), destination.get("lapsed_reason")
    return status if reason is None else f"{status} ({_cell(reason)})"


def render_setup(output: Mapping[str, Any]) -> str:
    """What `show` prints without `--json`."""

    result = output["result"]
    lines = [f"Kinds: {_list_cell(result.get('kinds'))}"]
    if result.get("email_available") is False:
        lines.append("This Cayu Cloud sends no notification email.")
    people = []
    for name, whom in (("administrators", "administrators"), ("agent_people", "Agents' people")):
        kept = result.get(name)
        if not isinstance(kept, Mapping):
            continue
        # What an admin chose; whether any email goes out is the line above and each address's
        # status.
        switch = "on" if kept.get("enabled") is True else "off"
        lines.append(f"Emails to {whom}: {switch} ({_list_cell(kept.get('kinds'))})")
        people += [(whom, person) for person in kept.get("people") or ()]
    lines += _section(
        "Groups",
        ("ID", "NAME", "KINDS", "AGENTS"),
        [
            (
                _cell(group.get("id")),
                _cell(group.get("name")),
                _list_cell(group.get("kinds")),
                _agents_cell(group),
            )
            for group in result["groups"]
        ],
    )
    lines += _section(
        "Destinations",
        ("ID", "WHERE", "STATUS", "GROUPS"),
        [
            (
                _cell(item.get("id")),
                _where_cell(item),
                _status_cell(item),
                _list_cell(item.get("group_ids")),
            )
            for item in result["destinations"]
        ],
    )
    if people:
        lines += _section(
            "Addresses kept without a group",
            ("WHO", "ADDRESS", "STATUS"),
            [
                (whom, address_cell(person.get("address")), _status_cell(person))
                for whom, person in people
            ],
        )
    lines += _section(
        "Latest notifications",
        ("TIME", "WHAT", "AGENT", "STATUS", "ERROR"),
        [
            (
                _cell(item.get("created_at")),
                _cell(item.get("title")),
                _cell(item.get("application_id")),
                _cell(item.get("status")),
                _list_cell(_errors(item)),
            )
            for item in result["notifications"]
        ],
    )
    return "\n".join(lines)


def _section(title: str, header: Sequence[str], rows: list[tuple[str, ...]]) -> list[str]:
    if not rows:
        return ["", f"{title}: none"]
    return ["", f"{title}:", *_table(header, rows)]


def _errors(notification: Mapping[str, Any]) -> list[object]:
    """Why a notification, or its message to any one destination, failed; each reason once."""

    parts = [
        notification,
        *(notification.get("email_deliveries") or ()),
        *(notification.get("slack_deliveries") or ()),
    ]
    return list(dict.fromkeys(part["last_error"] for part in parts if part.get("last_error")))


def _render_group(output: Mapping[str, Any]) -> str:
    group = output["result"]
    return (
        f"Group {_cell(group.get('id'))}, {_cell(group.get('name'))}: hears "
        f"{_list_cell(group.get('kinds'))} of {_agents_cell(group)}."
    )


def _render_group_test(output: Mapping[str, Any]) -> str:
    sent = output["result"]
    if sent.get("status") == "no_destinations":
        return "The group has no destination, so nothing was sent."
    return (
        f"Test notification {_cell(sent.get('id'))} is {_cell(sent.get('status'))} for "
        f"{_list_cell(sent.get('group_ids'))}."
    )


def _render_destination(output: Mapping[str, Any]) -> str:
    destination = output["result"]
    tested = "Posted a test message. " if output["operation"].endswith(".test") else ""
    return (
        f"{tested}Destination {_cell(destination.get('id'))}, {_where_cell(destination)}: "
        f"{_status_cell(destination)}, in {_list_cell(destination.get('group_ids'))}."
    )


def _render_deleted(output: Mapping[str, Any]) -> str:
    return f"Deleted {_cell(output['result']['id'])}."


def _render_switch(output: Mapping[str, Any]) -> str:
    whom = _SWITCHES[output["operation"].removeprefix("notifications.")]
    does = "emails" if output["result"].get("enabled") is True else "doesn't email"
    return f"Cayu Cloud {does} {whom}."
