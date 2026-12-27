"""GitHub's API at one base URL, for a slot that calls GitHub directly."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from cayu.connections import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_BODY_BYTES,
    ConnectionResponse,
    LocalConnections,
    LocalSlot,
    Query,
)
from cayu.connectors.github.client import GRAPHQL_PATH
from cayu.vaults import SecretRedactor

if TYPE_CHECKING:
    import httpx

#: The end of a GitHub Enterprise Server's REST base, ``https://HOST/api/v3``.
_ENTERPRISE_REST = "/api/v3"


class GitHubApiConnections(LocalConnections):
    """Slots straight to GitHub. A GitHub Enterprise Server answers REST under ``/api/v3`` and
    GraphQL beside it, at ``/api/graphql``; github.com answers both under one base."""

    #: Takes the slots' credential, when they hold one, out of what a caller keeps.
    redactor = SecretRedactor()

    def __init__(
        self,
        slots: Mapping[str, LocalSlot],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_answer_bytes: int = MAX_BODY_BYTES,
    ) -> None:
        super().__init__(slots, transport=transport, timeout_seconds=timeout_seconds)
        self._graphql = LocalConnections(
            {name: replace(slot, base_url=_graphql_base(slot)) for name, slot in slots.items()},
            transport=transport,
            timeout_seconds=timeout_seconds,
        )
        self._max_answer_bytes = self._graphql._max_answer_bytes = max_answer_bytes

    async def request(
        self,
        slot: str,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> ConnectionResponse:
        send = self._graphql.request if path == GRAPHQL_PATH else super().request
        return await send(slot, method, path, query=query, headers=headers, body=body)


def _graphql_base(slot: LocalSlot) -> str:
    base = slot.base_url.rstrip("/")
    return base.removesuffix("/v3") if base.endswith(_ENTERPRISE_REST) else base
