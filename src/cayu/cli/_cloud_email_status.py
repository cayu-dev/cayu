"""The Agent's email in `cayu cloud service status`: Cloud's `email`, with what it says in words.

Cloud answers `{"mail", "address", "in_force", "received", "sending"}` there; null when it couldn't read it
just then, and nothing at all from a Cloud older than agent email, which then isn't mentioned.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cayu.cli._cloud_email import in_force_line, paused_line, sent_today
from cayu.cli._cloud_email_routes import MAIL_OFF, address_cell
from cayu.cli._cloud_settings import _cell


def with_email_message(service: Mapping[str, Any]) -> dict[str, Any]:
    """``service`` with a `message` in its `email`, where Cloud answered one."""

    email = service.get("email")
    if not isinstance(email, Mapping):
        return dict(service)
    return {**service, "email": {**email, "message": _message(email)}}


def email_warnings(service: Mapping[str, Any]) -> list[str]:
    if "email" not in service:
        return []
    email = service["email"]
    if email is None:
        return ["Cayu Cloud couldn't read the Agent's email just now; run the command again."]
    sending = email.get("sending") if isinstance(email, Mapping) else None
    if isinstance(sending, Mapping) and sending.get("paused") is not None:
        return [paused_line(sending)]
    return []


def _message(email: Mapping[str, Any]) -> str:
    said = [MAIL_OFF] if email.get("mail") == "off" else []
    address = email.get("address")
    if address is None:
        return " ".join([*said, "This Agent has no email."])
    said.append(f"Address: {address_cell(address)}.")
    if email.get("mail") != "off" and (stands := in_force_line(email)) is not None:
        said.append(stands)
    received, sending = email.get("received"), email.get("sending")
    if isinstance(received, Mapping):
        said.append(
            f"Waiting for the Agent: {_cell(received.get('waiting'))}. Held for an admin: "
            f"{_cell(received.get('held'))}. Proposed senders: "
            f"{_cell(received.get('proposed_senders'))}."
        )
        dropped = received.get("dropped")
        if isinstance(dropped, Mapping) and dropped:
            counts = ", ".join(f"{_cell(why)} {_cell(count)}" for why, count in dropped.items())
            said.append(f"Dropped: {counts}, last at {_cell(received.get('last_dropped_at'))}.")
    if isinstance(sending, Mapping):
        said.append(sent_today(sending))
        if sending.get("paused") is not None:
            said.append(paused_line(sending))
    return " ".join(said)
