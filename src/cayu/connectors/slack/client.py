"""Slack's Web API from an Agent's own code, through a connection slot."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import datetime
from typing import Any

from cayu._clock import utc_clock
from cayu.connections import CloudConnectionBroker, ConnectionClient
from cayu.connectors.slack.toolkit import DEFAULT_SLOT, call, delete_body, post_body

#: Slack's Web API host; each method is under ``/api/``.
API_URL = "https://slack.com"
#: A Web API method's name (``chat.postMessage``, ``oauth.v2.access``), which is all a call's path may hold.
_METHOD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*)+")


class SlackClient:
    """Slack through ``slot`` of ``client`` (default: Cayu Cloud's broker), for code such as a
    workflow or a task handler: the same calls, answers and ``SlackError`` as the Slack tools,
    without a model in between.

    ``call(method, query=..., body=...)`` answers any Web API method; ``post_message`` posts,
    and ``delete_message`` deletes a message the slot's bot posted.
    On Cayu Cloud the broker attaches the bot token and checks each method against the
    binding's scopes; off it, give ``connections_from_environment()``.

    ``clock`` (aware times, default: the system's) and ``sleep`` (default: ``asyncio.sleep``)
    are what ``post_once``, ``post_thread_once`` and ``find_post`` read the time with and wait
    with, for Slack's rate limits and a ``deadline``: a test gives its own, or takes
    ``FakeSlack.client()``, which waits no real time."""

    def __init__(
        self,
        client: ConnectionClient | None = None,
        slot: str = DEFAULT_SLOT,
        *,
        clock: Callable[[], datetime] | None = None,
        sleep: Callable[[float], Awaitable[object]] | None = None,
    ) -> None:
        resolved = client if client is not None else CloudConnectionBroker.from_environment()
        if resolved is None:
            raise ValueError(
                "This process has no connection client: outside Cayu Cloud, give one, such as "
                "slack.connections_from_environment()."
            )
        if sleep is not None and not callable(sleep):
            raise TypeError("sleep, when given, is an async function taking seconds.")
        self._client = resolved
        self._slot = slot
        self._clock = utc_clock(clock)
        self._sleep = asyncio.sleep if sleep is None else sleep

    def __repr__(self) -> str:
        return f"SlackClient(slot={self._slot!r})"

    @property
    def slot(self) -> str:
        return self._slot

    async def call(
        self,
        method: str,
        *,
        query: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Slack's answer to ``method`` (``conversations.history``): its JSON body when ``ok``,
        else ``SlackError``. A ``body`` is sent as a JSON ``POST``, as Slack's writes take it;
        without one, ``query`` goes as a ``GET``'s parameters (text values), as its reads take
        them. A method that isn't a Web API method's name, a ``query`` with a ``body``, or a
        query value that isn't text raises ``ValueError`` unsent."""

        if not isinstance(method, str) or not _METHOD.fullmatch(method):
            raise ValueError(
                f"method is a Web API method's name, such as chat.postMessage: {method!r}."
            )
        if query is not None and body is not None:
            raise ValueError("Give a query (a read) or a body (a write), not both.")
        if query is not None and not all(
            isinstance(name, str) and isinstance(value, str) for name, value in query.items()
        ):
            raise ValueError('Each query value is text, as Slack reads them: "5", "true".')
        return await call(self._client, self._slot, method, query=query, body=body)

    async def post_message(
        self,
        channel: str,
        text: str,
        *,
        thread_ts: str | None = None,
        mrkdwn: bool | None = None,
        unfurl_links: bool | None = None,
        unfurl_media: bool | None = None,
        blocks: Iterable[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Post ``text`` to ``channel`` (its ID, or its ``#name``), or reply in ``thread_ts``'s
        thread; Slack's answer, with the post's ``channel`` ID and ``ts``.

        ``mrkdwn``, ``unfurl_links`` and ``unfurl_media`` are sent only when given, so Slack's
        defaults hold otherwise. With ``blocks``, ``text`` is the notification's and the
        fallback's text. ``metadata`` is Slack's message metadata (``event_type`` and
        ``event_payload``). An argument Slack would refuse raises ``ValueError`` unsent; the
        post is sent once, never again on a failure."""

        body = post_body({"channel": channel, "text": text, "thread_ts": thread_ts})
        for name, flag in (
            ("mrkdwn", mrkdwn),
            ("unfurl_links", unfurl_links),
            ("unfurl_media", unfurl_media),
        ):
            if flag is None:
                continue
            if type(flag) is not bool:
                raise ValueError(f"{name}, when given, is true or false.")
            body[name] = flag
        if blocks is not None:
            given = [] if isinstance(blocks, (str, bytes, Mapping)) else list(blocks)
            if not given or not all(
                isinstance(block, Mapping)
                and isinstance(block.get("type"), str)
                and block["type"].strip()
                for block in given
            ):
                raise ValueError(
                    "blocks, when given, is a nonempty list of Block Kit objects, each with a type."
                )
            body["blocks"] = [dict(block) for block in given]
        if metadata is not None:
            if (
                not isinstance(metadata, Mapping)
                or not isinstance(metadata.get("event_type"), str)
                or not metadata["event_type"].strip()
                or not isinstance(metadata.get("event_payload"), Mapping)
            ):
                raise ValueError(
                    "metadata, when given, has an event_type (text) and an event_payload "
                    "(an object)."
                )
            body["metadata"] = dict(metadata)
        return await self.call("chat.postMessage", body=body)

    async def delete_message(self, channel: str, ts: str) -> dict[str, Any]:
        """Delete the message ``ts`` in ``channel`` (its ID); Slack's answer, with the
        ``channel`` and ``ts`` it deleted.

        On Cayu Cloud the broker deletes only a message this Agent posted through a slot while
        the install keeps the call that posted it, and refuses any other unsent
        (``message_not_own``). Slack answers ``message_not_found`` for one already deleted, so a
        delete whose failure is ``ambiguous`` is settled by reading the channel, or for a reply
        its thread (``conversations.replies``), not by sending it again. A blank ``channel`` or
        ``ts`` raises ``ValueError`` unsent."""

        return await self.call("chat.delete", body=delete_body({"channel": channel, "ts": ts}))
