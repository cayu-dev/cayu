"""A local credential for a Slack slot, off Cayu Cloud: a bot token."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING

from cayu.connections import CloudConnectionBroker, ConnectionClient, LocalConnections, LocalSlot
from cayu.connectors.slack.client import API_URL
from cayu.connectors.slack.toolkit import DEFAULT_SLOT

if TYPE_CHECKING:
    import httpx

TOKEN_ENVIRONMENT = "SLACK_BOT_TOKEN"


def token_connections(
    token: str,
    *,
    slot: str = DEFAULT_SLOT,
    api_url: str = API_URL,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LocalConnections:
    """``slot`` straight to Slack with ``token``, a bot token (``xoxb-...``): every call is
    the bot's, with the token's scopes."""

    if not token.strip():
        raise ValueError("The Slack token must not be empty.")
    return LocalConnections(
        {slot: LocalSlot(api_url, {"authorization": f"Bearer {token.strip()}"})},
        transport=transport,
    )


def connections_from_environment(
    environ: Mapping[str, str] | None = None, *, slot: str = DEFAULT_SLOT
) -> ConnectionClient | None:
    """Cayu Cloud's broker when this process has one; else ``SLACK_BOT_TOKEN`` as
    ``token_connections``; else None."""

    environ = os.environ if environ is None else environ
    broker = CloudConnectionBroker.from_environment(environ)
    if broker is not None:
        return broker
    token = environ.get(TOKEN_ENVIRONMENT, "").strip()
    return token_connections(token, slot=slot) if token else None
