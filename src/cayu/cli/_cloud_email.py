"""`cayu cloud email`: an Agent's email address, who may write to it, and what may be sent.

- `show` and `set`: the Agent's address and display name (`GET` and `PUT .../email`). Cloud gives
  an Agent its address when a Release declares a connection slot for `agent-email`; an admin
  changes the part before the `@` and the display name.
- `senders list|add|remove`: who may write to the Agent. A list written in the Agent's code is
  changed there. `senders show` reads one address the Agent asked to hear from, decided or not,
  and `senders approve|deny` decides it; one decided before is answered as it was, and exits
  `EXIT_DECIDED_OTHERWISE` when that isn't what was asked.
- `held` (`_cloud_email_held`) and `messages` (`_cloud_email_messages`): the mail that waits
  for an admin, and the mail the Agent sent and received.
- `activity` (`_cloud_email_activity`): what happened to its mail, without what any of it says.
- `sending show|set`: what the Organization's Agents sent today, all of them together, against
  its daily cap, and whether sending is paused.

Each prints text, or the JSON envelope with `--json`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any

from cayu.cli._cloud_actor import add_acting_agent_argument, deciding_headers
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_email_activity import activity_command, add_activity_parser
from cayu.cli._cloud_email_held import add_held_parser, held_command
from cayu.cli._cloud_email_messages import add_messages_parser, messages_command
from cayu.cli._cloud_email_routes import (
    MAIL_OFF,
    add_application,
    add_decision_arguments,
    address_cell,
    email_id,
    email_path,
    email_request,
)
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table
from cayu.cli._output import terminal_safe

_SENDING = "/v1/organization/email-sending"
#: The `email` commands that change something, and what each changes.
CHANGES: dict[tuple[str, ...], str] = {
    ("set",): "agent",
    **{("senders", action): "agent" for action in ("add", "remove", "approve", "deny")},
    **{("held", action): "agent" for action in ("release", "delete")},
    **{("messages", action): "agent" for action in ("delete", "delete-all")},
    ("sending", "set"): "organization",
}
#: `senders approve|deny`'s exit status when the proposal had been decided the other way.
EXIT_DECIDED_OTHERWISE = 3
_DECIDED = {"approve": "allowed", "deny": "denied"}
_TEXT_WIDTH = 200
_PAUSED = {
    "bounces": "too many messages bounced",
    "complaints": "too many recipients complained",
    "operator": "by the install's operator",
}


def add_email_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `email` to `cayu cloud`."""

    email = commands.add_parser(
        "email",
        help="An Agent's email: its address, senders, held mail, messages and daily cap.",
        description=(
            "Work with the email of an Agent that has an address of its own: the address, the "
            "senders allowed to write to it, the mail held for an admin, the mail it sent and "
            "received, and what the Organization's Agents may send in a day. Needs a Cayu "
            "Cloud that serves agent email."
        ),
    )
    actions = email.add_subparsers(dest="email_command", required=True)
    show = actions.add_parser(
        "show",
        help="Show the Agent's address and display name.",
        description=(
            "Show the Agent's address, its display name, whether mail is on at this Cayu Cloud "
            "and whether the Release the Agent runs declares email (`in_force`): without that it "
            "can't send or read any. Anyone who can see the Agent can read it."
        ),
    )
    add_application(show)
    add_output_argument(show, render_address)
    change = actions.add_parser(
        "set",
        help="Change the Agent's address or display name (admins).",
        description=(
            "Change the part of the address before the @, the display name, or both: either "
            "all of it changes or nothing does. The old address stays with the Organization, "
            "and any of its Agents may take it. Needs a signed-in Organization admin."
        ),
    )
    add_application(change)
    change.add_argument("--local-part", metavar="NAME", help="The address's part before the @.")
    name = change.add_mutually_exclusive_group()
    name.add_argument("--display-name", metavar="NAME", help="The name its mail is sent under.")
    name.add_argument(
        "--reset-display-name", action="store_true", help="Use the Agent's own name again."
    )
    add_output_argument(change, render_address)
    _add_senders_parser(actions)
    add_held_parser(actions)
    add_messages_parser(actions)
    add_activity_parser(actions)
    _add_sending_parser(actions)
    _require_whole_options(email)


def _require_whole_options(parser: argparse.ArgumentParser) -> None:
    """Take each option of ``parser`` and its commands only by its whole name, so that a shortened
    one, such as --confirm for --confirm-unproven, never consents to more than it says."""

    parser.allow_abbrev = False
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for command in action.choices.values():
                _require_whole_options(command)


def _add_senders_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    senders = actions.add_parser(
        "senders",
        help="Who may write to the Agent, and the senders it proposed.",
        description=(
            "List and change the addresses allowed to write to the Agent, and decide the ones it "
            "asked to hear from."
        ),
    )
    commands = senders.add_subparsers(dest="email_senders_command", required=True)
    listed = commands.add_parser(
        "list",
        help="List the allowed senders and the proposed ones.",
        description=(
            "List who may write to the Agent, where that list is kept (`managed_in`: the Agent's "
            "code or Cayu Cloud) and the senders it proposed that wait for an admin. Needs a "
            "signed-in developer or admin."
        ),
    )
    add_output_argument(listed, render_senders)
    for action, what in (
        ("add", "Add addresses to the Agent's senders list (admins)."),
        ("remove", "Take addresses off the Agent's senders list (admins)."),
    ):
        change = commands.add_parser(
            action,
            help=what,
            description=(
                f"{what} It counts for mail that arrives from then on, and releases nothing "
                "held. Someone the Agent wrote to can still answer that mail without being on the "
                "list, when their address is proven. "
                "A list written in the Agent's code is changed there, with a deploy. Needs a "
                "signed-in Organization admin."
            ),
        )
        change.add_argument(
            "addresses", nargs="+", metavar="ADDRESS", help="A whole address, as ana@example.com."
        )
        add_acting_agent_argument(change)
        add_output_argument(change, render_senders)
    show = commands.add_parser(
        "show",
        help="Show one sender the Agent proposed, decided or not.",
        description=(
            "Show an address the Agent asked to hear from, why, and whether it waits for an admin "
            "or who decided it and how. Needs a signed-in developer or admin."
        ),
    )
    _add_proposal(show)
    add_output_argument(show, render_proposal)
    for action, what in (
        ("approve", "Allow a sender the Agent proposed (admins)."),
        ("deny", "Refuse a sender the Agent proposed (admins)."),
    ):
        decide = commands.add_parser(
            action,
            help=what,
            description=(
                f"{what} A proposal decided before is answered as it was decided; when that is "
                f"the other way, the command exits {EXIT_DECIDED_OTHERWISE}. Needs a signed-in "
                "Organization admin."
            ),
        )
        _add_proposal(decide)
        add_decision_arguments(decide)
        add_output_argument(decide, render_proposal)
    for command in commands.choices.values():
        add_application(command)


def _add_proposal(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "proposal_id",
        type=email_id,
        metavar="PROPOSAL_ID",
        help="Its id, from `cayu cloud email senders list`.",
    )


def _add_sending_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sending = actions.add_parser(
        "sending",
        help="What the Organization's Agents sent today, and their daily cap.",
        description=(
            "Show what all the Organization's Agents sent today against its daily cap and "
            "whether sending is paused, and set the cap."
        ),
    )
    commands = sending.add_subparsers(dest="email_sending_command", required=True)
    show = commands.add_parser(
        "show",
        help="Show today's count, the cap and whether sending is paused.",
        description=(
            "Show how many messages the Organization's Agents sent today, when the count starts "
            "again, the cap in force and whether sending is paused. Needs a developer or an "
            "admin, or an API key that can read."
        ),
    )
    add_output_argument(show, render_sending)
    change = commands.add_parser(
        "set",
        help="Set or reset the daily cap (admins).",
        description=(
            "Set how many messages the Organization's Agents may send in a day, all of them "
            "together, or go back to the default. It is in force from the next send. Only the "
            "install's operator raises the ceiling a cap may not pass. Needs a signed-in "
            "Organization admin."
        ),
    )
    cap = change.add_mutually_exclusive_group(required=True)
    cap.add_argument(
        "--daily-cap", type=_messages, metavar="N", help="Messages a day; 0 sends nothing."
    )
    cap.add_argument("--reset-daily-cap", action="store_true", help="Use the default cap again.")
    add_output_argument(change, render_sending)


def _messages(value: str) -> int:
    if not (value.isascii() and value.isdigit()):
        raise argparse.ArgumentTypeError(f"must be a whole number from 0, not {value!r}")
    return int(value)


def email_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None,
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    """Run one `cayu cloud email` command and return its JSON answer. ``application_id`` is the
    Agent `--application` names, already resolved, or None, and ``recovery_arguments`` what makes
    a command it suggests act where this one did."""

    action = arguments.email_command
    if action == "sending":
        return _sending(arguments, client)
    if action == "held":
        return held_command(
            arguments,
            client=client,
            application_id=application_id,
            recovery_arguments=recovery_arguments,
        )
    assert application_id is not None
    if action == "messages":
        return messages_command(arguments, client=client, application_id=application_id)
    if action == "activity":
        return activity_command(arguments, client=client, application_id=application_id)
    if action == "senders":
        return _senders(arguments, client, application_id)
    path = email_path(application_id)
    if action == "show":
        return {"operation": "email.show", "result": email_request(client, "GET", path)}
    payload: dict[str, object] = {}
    if arguments.local_part is not None:
        payload["local_part"] = arguments.local_part
    if arguments.reset_display_name or arguments.display_name is not None:
        payload["display_name"] = arguments.display_name
    if not payload:
        raise CloudApiError(
            "invalid_input",
            "Name what to change: --local-part, --display-name or --reset-display-name.",
        )
    return {
        "operation": "email.set",
        "result": email_request(client, "PUT", path, payload=payload),
    }


def _senders(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    action = arguments.email_senders_command
    operation = f"email.senders.{action}"
    if action == "show":
        result = read_proposal(client, application_id, arguments.proposal_id)
        return {"operation": operation, "result": result}
    if action in _DECIDED:
        result = decide_sender(
            client,
            application_id,
            arguments.proposal_id,
            action,
            reason=arguments.reason,
            headers=deciding_headers(arguments.acting_agent),
        )
        answer: dict[str, Any] = {"operation": operation, "result": result}
        if not decided_as_asked(result, action):
            answer["_exit_status"] = EXIT_DECIDED_OTHERWISE
        return answer
    path = email_path(application_id, "senders")
    if action == "list":
        result = email_request(client, "GET", path)
    else:
        result = email_request(
            client,
            "POST",
            path,
            payload={action: arguments.addresses},
            headers=deciding_headers(arguments.acting_agent),
        )
    return {"operation": operation, "result": result}


def decide_sender(
    client: CloudApiClient,
    application_id: str,
    proposal_id: str,
    action: str,
    *,
    reason: str | None,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    """`approve` or `deny` a proposed sender: `{"proposal"}` as it is decided now."""

    path = email_path(application_id, "sender-proposals", proposal_id, action)
    payload: dict[str, object] | None = None if reason is None else {"reason": reason}
    return _proposal(email_request(client, "POST", path, payload=payload, headers=headers))


def read_proposal(client: CloudApiClient, application_id: str, proposal_id: str) -> dict[str, Any]:
    """One proposed sender, `{"proposal"}`, decided or not. A Cloud that can't read one alone still
    lists the ones that wait."""

    path = email_path(application_id, "sender-proposals", proposal_id)
    try:
        return _proposal(email_request(client, "GET", path))
    except CloudApiError as exc:
        if exc.category != "agent_email_unsupported":
            raise
    listed = email_request(client, "GET", email_path(application_id, "senders"))
    for item in listed.get("proposals") or ():
        if item.get("id") == proposal_id:
            waiting = {"state": "pending", "proposed_at": item.get("at"), "decided_by": None}
            return {"proposal": {**item, **waiting}}
    raise CloudApiError(
        "api_request_rejected",
        "No such proposal waits for an admin, and this Cayu Cloud can't show a decided one yet.",
        code="sender_proposal_not_found",
    )


def _proposal(result: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(result.get("proposal"), dict):
        raise CloudApiError("api_response_invalid", "Cayu Cloud's sender proposal is invalid.")
    return result


def decided_as_asked(result: Mapping[str, Any], action: str) -> bool:
    return result["proposal"].get("state") == _DECIDED[action]


def _sending(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    action = arguments.email_sending_command
    if action == "show":
        result = email_request(client, "GET", _SENDING)
    else:
        # None, for --reset-daily-cap, is Cloud's default again.
        result = email_request(client, "PUT", _SENDING, payload={"daily_cap": arguments.daily_cap})
    return {"operation": f"email.sending.{action}", "result": result}


def render_address(output: Mapping[str, Any]) -> str:
    """What `show` and `set` print without `--json`."""

    result = output["result"]
    address, off = result.get("address"), result.get("mail") == "off"
    lines = [MAIL_OFF] if off else []
    if address is None:
        lines.append("This Agent has no email address.")
        if not off:
            lines.append(
                "Cayu Cloud gives it one when a Release declares a connection slot for agent-email."
            )
        return "\n".join(lines)
    lines.append(f"Address: {address_cell(address)}")
    whose = "set by an admin" if result.get("display_name_set") else "the Agent's own name"
    lines.append(f"Display name: {_cell(result.get('display_name'), limit=_TEXT_WIDTH)} ({whose})")
    if not off and (said := in_force_line(result)) is not None:
        lines.append(said)
    return "\n".join(lines)


def in_force_line(email: Mapping[str, Any]) -> str | None:
    """What the Agent can't do while the Release it runs doesn't declare email; None when it does,
    or from a Cloud that doesn't say."""

    if email.get("in_force", True) is None:
        return "Cayu Cloud can't tell just now whether the Release the Agent runs declares email."
    if email.get("in_force") is False:
        return (
            "The Release the Agent runs doesn't declare email: it keeps its address, and mail to "
            "it arrives and waits, but it can't send or read any."
        )
    return None


def render_senders(output: Mapping[str, Any]) -> str:
    """What `senders list|add|remove` print without `--json`."""

    result = output["result"]
    kept = result.get("managed_in")
    if kept is None:
        lines = ["No Release of the Agent has declared its email yet, so nobody is on the list."]
    else:
        where = {
            "code": "the Agent's code; its developer changes it there and deploys",
            "cloud": "Cayu Cloud",
        }.get(kept, _cell(kept))
        lines = [f"The senders list is kept in {where}."]
        addresses = result.get("addresses") or []
        lines.append("Allowed senders:" if addresses else "Allowed senders: none")
        lines += [f"  {address_cell(address)}" for address in addresses]
    proposals = result.get("proposals") or []
    if proposals:
        lines.append("Proposed by the Agent, waiting for an admin:")
        rows = [
            (
                _cell(item.get("id")),
                address_cell(item.get("address")),
                _cell(item.get("at")),
                _listed_reason(item),
            )
            for item in proposals
        ]
        lines += [f"  {line}" for line in _table(("ID", "ADDRESS", "PROPOSED", "REASON"), rows)]
    return "\n".join(lines)


def _reason_left_out(proposal: Mapping[str, Any]) -> bool:
    """Whether Cloud's list left the reason out for its length: it gives only its size then."""

    return proposal.get("reason") is None and proposal.get("reason_bytes") is not None


def _listed_reason(proposal: Mapping[str, Any]) -> str:
    if _reason_left_out(proposal):
        return (
            f"{_cell(proposal['reason_bytes'])} bytes, too long to list; read it with "
            "`cayu cloud email senders show`"
        )
    return _cell(proposal.get("reason"), limit=_TEXT_WIDTH)


def render_proposal(output: Mapping[str, Any]) -> str:
    """What `senders show|approve|deny` print without `--json`."""

    result = output["result"]
    proposal = result["proposal"]
    address, state = address_cell(proposal.get("address")), _cell(proposal.get("state"))
    if state == "pending":
        said = f"{address}: waiting for an admin."
    else:
        said = f"{address}: {state} by {_cell(proposal.get('decided_by'))}"
        said += f" at {_cell(proposal.get('at'))}."
        if proposal.get("decision_reason") is not None:
            said += f"\nDecided because: {terminal_safe(str(proposal['decision_reason']))}"
    action = output["operation"].rpartition(".")[2]
    if action == "show":
        reason = proposal.get("reason")
        if _reason_left_out(proposal):
            why = f"{_cell(proposal['reason_bytes'])} bytes, which this Cayu Cloud left out"
        else:
            why = "-" if reason is None else terminal_safe(str(reason), keep_lines=True)
        return f"{said}\nProposed: {_cell(proposal.get('proposed_at'))}\nReason: {why}"
    if decided_as_asked(result, action):
        return said
    return f"It was decided before, and stays as it was. {said}"


def render_sending(output: Mapping[str, Any]) -> str:
    """What `sending show|set` print without `--json`."""

    result = output["result"]
    cap, own = result.get("daily_cap"), result.get("daily_cap_set")
    lines = [MAIL_OFF] if result.get("mail") == "off" else []
    lines.append(sent_today(result))
    if own is None:
        chosen = "the default"
    elif own == cap:
        chosen = "set by an admin"
    else:
        chosen = f"an admin set {_cell(own)}, which the ceiling holds down"
    lines.append(
        f"Daily cap: {_cell(cap)} ({chosen}). At most {_cell(result.get('daily_cap_ceiling'))}, "
        "which only the install's operator raises."
    )
    if result.get("set_at") is not None:
        lines.append(
            f"Cap last changed: {_cell(result['set_at'])} by {_cell(result.get('set_by'))}"
        )
    if result.get("paused") is not None:
        lines.append(paused_line(result))
    return "\n".join(lines)


def sent_today(sending: Mapping[str, Any]) -> str:
    return (
        f"Sent today by all the Organization's Agents: {_cell(sending.get('sent_today'))} of "
        f"{_cell(sending.get('daily_cap'))}; the count starts again at "
        f"{_cell(sending.get('resets_at'))}."
    )


def paused_line(sending: Mapping[str, Any]) -> str:
    reason, since = str(sending.get("paused")), sending.get("paused_at")
    return (
        "Sending is paused"
        + ("" if since is None else f" since {_cell(since)}")
        + f": {_PAUSED.get(reason, _cell(reason))}."
    )
