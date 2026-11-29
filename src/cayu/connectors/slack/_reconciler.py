"""Settling a ``slack_post_message`` call a restart left unknown, by asking Slack.

Each post carries message metadata naming its call (``toolkit.call_metadata``). A lookup reads
the public channels the app is a member of, their newest messages and the threads it replied in,
and settles the call as completed when it finds that message. A receipt naming a message is
checked the same way, by reading that message. Slack can't prove a message was never posted, so
anything else leaves the call unknown.
"""

from __future__ import annotations

from collections.abc import Mapping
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
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationResult,
)

RECEIPT_SCHEMA = "cayu.slack.post_message"
#: The pages of public channels a lookup reads to find the ones the app is a member of.
LOOKUP_CHANNEL_PAGES = 5
#: The member channels a lookup reads, and the threads (the app replied in) it reads in all.
LOOKUP_MAX_CHANNELS = 50
LOOKUP_MAX_THREADS = 20
_PAGE = str(MAX_PAGE_SIZE)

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
            timeout_seconds=120.0,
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
        try:
            if receipt is None:
                found = await self._search(key)
            else:
                named = _named_message(receipt)
                if named is None:
                    return _unknown("conflict")
                found = await self._read(key, *named)
                if found is None:
                    # The message the receipt names isn't this call's, or isn't there.
                    return _unknown("conflict")
        except SlackError:
            return _unknown("not_found", retryable=True)
        if found is None:
            return _unknown("not_found")
        return _completed(context, *found)

    async def _search(self, key: str) -> tuple[str, str, str | None] | None:
        """The call's message among the newest messages and the app's threads of the channels
        the app is a member of."""

        user = (await self._get("auth.test", {})).get("user_id")
        threads = 0
        for channel in await self._member_channels():
            history = await self._get(
                "conversations.history",
                {"channel": channel, "limit": _PAGE, "include_all_metadata": "true"},
            )
            messages = _messages(history)
            for message in messages:
                if posted_by_call(message, key):
                    return _found(channel, message)
            for parent in messages:
                replied = parent.get("reply_users")
                if threads >= LOOKUP_MAX_THREADS or not (
                    isinstance(user, str) and isinstance(replied, list) and user in replied
                ):
                    continue
                threads += 1
                replies = await self._get(
                    "conversations.replies",
                    {
                        "channel": channel,
                        "ts": parent["ts"],
                        "limit": _PAGE,
                        "include_all_metadata": "true",
                    },
                )
                for message in _messages(replies):
                    if posted_by_call(message, key):
                        return _found(channel, message)
        return None

    async def _member_channels(self) -> list[str]:
        channels: list[str] = []
        query = {"types": "public_channel", "exclude_archived": "true", "limit": _PAGE}
        for _ in range(LOOKUP_CHANNEL_PAGES):
            answer = await self._get("conversations.list", query)
            for item in answer.get("channels") or []:
                member = isinstance(item, dict) and item.get("is_member") is True
                if member and isinstance(item.get("id"), str):
                    channels.append(item["id"])
            cursor = next_cursor(answer)
            if cursor is None or len(channels) >= LOOKUP_MAX_CHANNELS:
                break
            query = {**query, "cursor": cursor}
        return channels[:LOOKUP_MAX_CHANNELS]

    async def _read(
        self, key: str, channel: str, ts: str, thread_ts: str | None
    ) -> tuple[str, str, str | None] | None:
        """The message at ``ts`` in ``channel`` (in the thread ``thread_ts``), if the call
        posted it."""

        bounds = {"oldest": ts, "latest": ts, "inclusive": "true", "include_all_metadata": "true"}
        if thread_ts is None:
            answer = await self._get(
                "conversations.history", {"channel": channel, "limit": "1", **bounds}
            )
        else:
            answer = await self._get(
                "conversations.replies",
                {"channel": channel, "ts": thread_ts, "limit": _PAGE, **bounds},
            )
        for message in _messages(answer):
            if message.get("ts") == ts and posted_by_call(message, key):
                return _found(channel, message)
        return None

    async def _get(self, method: str, query: Mapping[str, str]) -> dict[str, Any]:
        return await call(self._client, self._slot, method, query=query)


def _messages(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in answer.get("messages") or []
        if isinstance(item, dict) and isinstance(item.get("ts"), str)
    ]


def _found(channel: str, message: Mapping[str, Any]) -> tuple[str, str, str | None]:
    thread_ts = message.get("thread_ts")
    ts = message["ts"]
    return channel, ts, thread_ts if isinstance(thread_ts, str) and thread_ts != ts else None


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
    outcome: Literal["not_found", "conflict"], *, retryable: bool = False
) -> ToolEffectReconciliationResult:
    return ToolEffectReconciliationResult(
        outcome=outcome,
        observation="outcome_unknown",
        retryable=retryable,
    )
