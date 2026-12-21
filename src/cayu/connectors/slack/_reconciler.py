"""Settling a ``slack_post_message`` call a restart left unknown, by asking Slack.

Each post carries message metadata naming its call (``toolkit.call_metadata``). When the runtime
hands the reconciler the call's arguments and they name a channel by its ID, a lookup reads only
that channel's history, or that thread's replies, from the call's dispatch time first and then
the rest. Otherwise it reads every public channel the app is a member of, all of each one's
history and every thread the app replied in. It settles the call as completed when it finds that
message. A receipt naming a message is checked the same way, by reading that message. Slack can't
prove a message was never posted, so a lookup that read everything and found nothing leaves the
call unknown; one that couldn't read everything raises ``SlackLookupIncomplete`` saying what it
couldn't read and why.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Literal

from cayu.connections import ConnectionClient
from cayu.connectors import _common
from cayu.connectors.slack.toolkit import (
    MAX_PAGE_SIZE,
    POST_MESSAGE,
    SlackError,
    call,
    next_cursor,
    posted_by_call,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    MAX_RECONCILER_TIMEOUT_SECONDS,
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationResult,
)

RECEIPT_SCHEMA = "cayu.slack.post_message"
#: Each page asks Slack for the most the toolkit's reads ask for (Slack's advised page size).
_PAGE = str(MAX_PAGE_SIZE)
#: A lookup may take as long as the runtime lets any reconciler wait, since it reads everything
#: the app can see: the upper bound of ``ToolEffectReconcilerSpec.timeout_seconds``.
LOOKUP_TIMEOUT_SECONDS = MAX_RECONCILER_TIMEOUT_SECONDS


#: A conversation's ID (``C`` for a channel, ``G`` and ``D`` for group and direct messages), as
#: opposed to its name, which holds no upper-case letters, or a user's ID (``U``, ``W``), which
#: Slack turns into a direct message. A name can point at another channel after a rename, so only
#: an ID narrows a lookup.
_CONVERSATION_ID = re.compile(r"[CGD][A-Z0-9]+")


class SlackLookupIncomplete(RuntimeError):
    """A lookup that couldn't read everything it must, so it can't say the post isn't there.
    A tool call stays unknown; ask again later, or submit a receipt naming the message.
    ``error`` is the ``SlackError`` that stopped it, when one did."""

    def __init__(self, message: str, error: SlackError | None = None) -> None:
        super().__init__(message)
        self.error = error


_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "channel": {"type": "string"},
        "ts": {"type": "string"},
        "thread_ts": {"type": ["string", "null"]},
    },
    "required": ["channel", "ts", "thread_ts"],
    "additionalProperties": False,
}


def post_message_reconciler(
    client: ConnectionClient | None, slot: str
) -> ToolEffectReconciliationRegistration:
    """The reconciler of ``slack_post_message`` on ``slot``, calling through ``client``."""

    return ToolEffectReconciliationRegistration(
        reconciler=PostMessageReconciler(client, slot),
        spec=ToolEffectReconcilerSpec(
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name=f"cayu.connectors.slack.{POST_MESSAGE}",
                behavior_version="1",
                implementation_version="1",
            ),
            receipt_schema=RECEIPT_SCHEMA,
            receipt_schema_version=1,
            supports_lookup=True,
            timeout_seconds=LOOKUP_TIMEOUT_SECONDS,
            result_schema=_RESULT_SCHEMA,
        ),
    )


class PostMessageReconciler:
    """Whether Slack holds the message a ``slack_post_message`` call posted. Never posts."""

    def __init__(self, client: ConnectionClient | None, slot: str) -> None:
        self._client = client
        self._slot = slot

    async def reconcile(
        self,
        *,
        context: ToolEffectReconciliationContext,
        receipt: ToolEffectReceipt | None,
    ) -> ToolEffectReconciliationResult:
        key = context.idempotency_key
        lookup = _Lookup(self._client, self._slot, asyncio.get_running_loop().time())
        if receipt is None:
            destination = _destination(context.arguments)
            if destination is None:
                found = await lookup.search(key)
            else:
                found = await lookup.search_destination(key, *destination, context.dispatched_at)
            if found is None:
                return _unknown("not_found")
            return _completed(context, *found)
        named = _named_message(receipt)
        if named is None:
            return _unknown("conflict")
        found = await lookup.read(key, *named)
        if found is None:
            # The message the receipt names isn't this call's, or isn't there.
            return _unknown("conflict")
        return _completed(context, *found)


class _Lookup:
    """One lookup: every page of every member channel and thread, newest first, waiting out
    Slack's rate limits while the runtime's wait for it lasts. One ``started`` at None is an
    application's own, which no runtime waits for and no receipt settles; it waits with
    ``wait``, given the seconds and the error that named them, which may raise instead."""

    def __init__(
        self,
        client: ConnectionClient | None,
        slot: str,
        started: float | None,
        *,
        wait: Callable[[float, SlackError], Awaitable[None]] | None = None,
    ) -> None:
        self._client = client
        self._slot = slot
        self._wait = wait
        self._deadline = math.inf if started is None else started + LOOKUP_TIMEOUT_SECONDS
        self._or_else = "." if started is None else ", or submit a receipt naming the message."

    async def search(self, key: str) -> tuple[str, str, str | None] | None:
        user = (await self._get("auth.test", {}, "who the app is")).get("user_id")
        channels = [
            item["id"]
            async for item in self._pages(
                "conversations.list",
                {"types": "public_channel", "exclude_archived": "true"},
                "channels",
                "the public channels",
            )
            if item.get("is_member") is True and isinstance(item.get("id"), str)
        ]
        # Slack answers history newest first: read one page of every channel in turn, and the
        # threads the app replied in on that page, before any channel's older pages, so a recent
        # post is found early however long the histories are.
        cursors: dict[str, str | None] = dict.fromkeys(channels)
        while cursors:
            for channel, cursor in list(cursors.items()):
                query = {"channel": channel, "include_all_metadata": "true", "limit": _PAGE}
                if cursor is not None:
                    query["cursor"] = cursor
                page = await self._get("conversations.history", query, f"the history of {channel}")
                threads: list[str] = []
                for message in _messages(page):
                    if posted_by_call(message, key):
                        return _found(channel, message)
                    replied = message.get("reply_users")
                    if isinstance(user, str) and isinstance(replied, list) and user in replied:
                        threads.append(message["ts"])
                for thread in threads:
                    async for message in self._pages(
                        "conversations.replies",
                        {"channel": channel, "ts": thread, "include_all_metadata": "true"},
                        "messages",
                        f"the thread {thread} in {channel}",
                    ):
                        if posted_by_call(message, key):
                            return _found(channel, message)
                following = next_cursor(page)
                if following is None:
                    del cursors[channel]
                else:
                    cursors[channel] = following
        return None

    async def search_destination(
        self, key: str, channel: str, thread_ts: str | None, dispatched_at: datetime | None
    ) -> tuple[str, str, str | None] | None:
        """The post in the one channel or thread the call posted to.

        Slack stamps a message's ``ts`` with its own clock when the post arrives, after the
        runtime's clock read ``dispatched_at``. With the clocks in step the post is at or after
        it, so that part is read first. Slack states no bound on how far its clock may be from
        ours, so the part before it is read too before the lookup says the post isn't there:
        the dispatch time only orders the reads, and clock skew can cost reads but never a post.
        """

        if thread_ts is None:
            method = "conversations.history"
            query = {"channel": channel, "include_all_metadata": "true"}
            what = f"the history of {channel}"
        else:
            method = "conversations.replies"
            query = {"channel": channel, "ts": thread_ts, "include_all_metadata": "true"}
            what = f"the thread {thread_ts} in {channel}"
        if dispatched_at is None:
            parts = [query]
        else:
            # Slack's ts is seconds since the epoch with six decimal places.
            since = f"{dispatched_at.timestamp():.6f}"
            parts = [
                {**query, "oldest": since, "inclusive": "true"},
                {**query, "latest": since, "inclusive": "true"},
            ]
        for part in parts:
            async for message in self._pages(method, part, "messages", what):
                if posted_by_call(message, key):
                    return _found(channel, message)
        return None

    async def read(
        self, key: str, channel: str, ts: str, thread_ts: str | None
    ) -> tuple[str, str, str | None] | None:
        """The message at ``ts`` in ``channel`` (in the thread ``thread_ts``), if the call
        posted it."""

        bounds = {"oldest": ts, "latest": ts, "inclusive": "true", "include_all_metadata": "true"}
        if thread_ts is None:
            # The one message at ts.
            answer = await self._get(
                "conversations.history",
                {"channel": channel, "limit": "1", **bounds},
                f"the message {ts} in {channel}",
            )
        else:
            answer = await self._get(
                "conversations.replies",
                {"channel": channel, "ts": thread_ts, "limit": _PAGE, **bounds},
                f"the message {ts} in the thread {thread_ts} in {channel}",
            )
        for message in _messages(answer):
            if message.get("ts") == ts and posted_by_call(message, key):
                return _found(channel, message)
        return None

    async def _pages(
        self, method: str, query: Mapping[str, str], items: str, what: str
    ) -> AsyncIterator[dict[str, Any]]:
        """Every item of every page Slack answers for ``method``, following its cursor."""

        query = {**query, "limit": _PAGE}
        while True:
            answer = await self._get(method, query, what)
            for item in answer.get(items) or []:
                if isinstance(item, dict) and (items != "messages" or _has_ts(item)):
                    yield item
            cursor = next_cursor(answer)
            if cursor is None:
                return
            query = {**query, "cursor": cursor}

    async def _get(self, method: str, query: Mapping[str, str], what: str) -> dict[str, Any]:
        """Slack's answer, after waiting out each rate limit that ends before the deadline."""

        loop = asyncio.get_running_loop()
        while True:
            if loop.time() >= self._deadline:
                # The runtime has stopped waiting too (ToolEffectReconciliationTimeout); stop
                # reading rather than run on unheard.
                raise SlackLookupIncomplete(
                    f"The lookup's wait ran out before reading {what}. The post may be there; "
                    f"look it up again{self._or_else}"
                )
            try:
                return await call(self._client, self._slot, method, query=query)
            except SlackError as error:
                details = error.result.structured or {}
                code = details.get("error")
                delay = details.get("retry_after_seconds")
                if code != "too_many_calls":
                    raise SlackLookupIncomplete(
                        f"Couldn't read {what}: {details.get('message') or code}. The post "
                        f"may be there; fix that and look it up again{self._or_else}",
                        error,
                    ) from None
                if self._wait is not None and isinstance(delay, int | float):
                    await self._wait(delay, error)
                    continue
                if not isinstance(delay, int | float) or loop.time() + delay >= self._deadline:
                    raise SlackLookupIncomplete(
                        f"Slack rate-limited reading {what}"
                        + ("" if delay is None else f" for {delay} seconds")
                        + ", past the lookup's wait. The post may be there; look it up again "
                        f"later{self._or_else}",
                        error,
                    ) from None
                await asyncio.sleep(delay)


def _has_ts(message: Mapping[str, Any]) -> bool:
    return isinstance(message.get("ts"), str)


def _messages(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        item for item in answer.get("messages") or [] if isinstance(item, dict) and _has_ts(item)
    ]


def _found(channel: str, message: Mapping[str, Any]) -> tuple[str, str, str | None]:
    thread_ts = message.get("thread_ts")
    ts = message["ts"]
    return channel, ts, thread_ts if isinstance(thread_ts, str) and thread_ts != ts else None


def _destination(arguments: Mapping[str, Any] | None) -> tuple[str, str | None] | None:
    """The channel ID and thread the call's arguments posted to, when they name them exactly."""

    if arguments is None:
        return None
    channel, thread_ts = arguments.get("channel"), arguments.get("thread_ts")
    if not (isinstance(channel, str) and _CONVERSATION_ID.fullmatch(channel)):
        return None
    if thread_ts is not None and not (isinstance(thread_ts, str) and thread_ts.strip()):
        return None
    return channel, thread_ts


def _named_message(receipt: ToolEffectReceipt) -> tuple[str, str, str | None] | None:
    """The channel, ts and thread a receipt names, from its ``structured`` result."""

    named = receipt.structured or {}
    channel, ts, thread_ts = named.get("channel"), named.get("ts"), named.get("thread_ts")
    if not (isinstance(channel, str) and channel and isinstance(ts, str) and ts):
        return None
    if thread_ts is not None and not (isinstance(thread_ts, str) and thread_ts):
        return None
    return channel, ts, thread_ts


def _completed(
    context: ToolEffectReconciliationContext, channel: str, ts: str, thread_ts: str | None
) -> ToolEffectReconciliationResult:
    structured = {"channel": channel, "ts": ts, "thread_ts": thread_ts}
    return ToolEffectReconciliationResult(
        outcome="completed",
        observation="sent",
        receipt=ToolEffectReceipt(
            receipt_id=f"{channel}/{ts}",
            receipt_schema=RECEIPT_SCHEMA,
            receipt_schema_version=1,
            tool_call_id=context.tool_call_id,
            idempotency_key=context.idempotency_key,
            tool_name=context.tool_name,
            external_system="slack",
            outcome="completed",
            # What the call itself answers: the same object, and its JSON for the model.
            message=_common.answer_result(structured).content,
            structured=structured,
            observed_at=datetime.now(UTC),
            source="reconciler",
        ),
    )


def _unknown(
    outcome: Literal["not_found", "conflict"],
) -> ToolEffectReconciliationResult:
    return ToolEffectReconciliationResult(
        outcome=outcome,
        observation="outcome_unknown",
    )
