"""Slack's Web API as tools, through a connection slot."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from typing import Any

from cayu._validation import thaw_json_value
from cayu.connections import ConnectionCallError, ConnectionClient, ConnectionResponse
from cayu.connectors import _common
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicy

DEFAULT_SLOT = "slack"
#: The Cayu Cloud connectors a slot of these tools may be bound to.
CONNECTORS = ("slack",)
_DESCRIPTION = "Slack channels, threads and people"
#: Messages, replies or channels one read answers unless the call asks for another number.
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
#: The longest message text Slack accepts.
MAX_MESSAGE_CHARACTERS = 40_000
#: How long a read message's text may be, tried in turn until the answer fits.
_READ_TEXT_LIMITS = (4_000, 1_000, 300, 100)
#: How long a channel's topic and purpose may be, tried in turn until the page fits.
_TOPIC_LIMITS = (250, 80, 0)
_JSON = {"content-type": "application/json; charset=utf-8"}
#: How to tell whether a write that may have taken effect did, before sending it again.
_CHECK_POSTED = "read the channel's latest messages"
#: A reply isn't in the channel's history (``conversations.history``), only in its thread's.
_CHECK_DELETED = (
    "read the channel's latest messages, or for a reply its thread's (conversations.replies)"
)
#: Slack's errors for a call it failed partway, which may have taken effect before it failed.
_SLACK_FAILURES = frozenset({"fatal_error", "internal_error"})
#: The message metadata a post carries, naming the call that made it, so a lookup can find it.
_CALL_EVENT_TYPE = "cayu_tool_call"
_CALL_MARKER_NAMESPACE = b"cayu.connectors.slack.post_message:"

POST_MESSAGE = "slack_post_message"
UPDATE_MESSAGE = "slack_update_message"
DELETE_MESSAGE = "slack_delete_message"
LIST_CHANNELS = "slack_list_channels"
READ_CHANNEL = "slack_read_channel"
READ_THREAD = "slack_read_thread"
LOOKUP_USER = "slack_lookup_user"

_CHANNEL_ID = {"type": "string", "description": "The channel's ID (C...), not its name."}
_POST_CHANNEL = {
    "type": "string",
    "description": "The channel's ID (C...), or its name (#general).",
}
_PAGE = {
    "limit": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_PAGE_SIZE,
        "description": f"How many to return (default {DEFAULT_PAGE_SIZE}).",
    },
    "cursor": {"type": "string", "description": "The next_cursor of the previous page."},
}


def tools(
    client: ConnectionClient | None = None,
    slot: str = DEFAULT_SLOT,
    *,
    include_writes: bool = False,
) -> list[Tool]:
    """The Slack read tools on ``slot``, and with ``include_writes=True`` the post, edit and
    delete tools too (pair them with ``approval_policy()``), calling through ``client``
    (default: Cayu Cloud's broker)."""

    from cayu.connectors.slack._reconciler import post_message_reconciler

    resolved = _common.resolved_client(client)
    kinds: tuple[type[_SlackTool], ...] = (_ListChannels, _ReadChannel, _ReadThread, _LookupUser)
    if include_writes is True:
        kinds = (_PostMessage, _UpdateMessage, _DeleteMessage, *kinds)
    made: list[Tool] = [
        _common.declaring(
            kind(resolved, slot),
            slot,
            connectors=CONNECTORS,
            scopes=kind.SCOPES,
            description=_DESCRIPTION,
        )
        for kind in kinds
    ]
    for tool in made:
        if isinstance(tool, _PostMessage):
            tool.tool_effect_reconciler = post_message_reconciler(resolved, slot)
    return made


def approval_policy(inner: ToolPolicy | None = None) -> ToolPolicy:
    """Ask for approval before posting, editing or deleting a message, naming the channel;
    every other decision is ``inner``'s (default: allow)."""

    return _common.approval_policy(inner, _REASONS)


def review_fields() -> dict[str, tuple[str, ...]]:
    """The arguments an approver sees, for ``ToolArgumentReview``."""

    return {
        POST_MESSAGE: ("channel", "thread_ts", "text"),
        UPDATE_MESSAGE: ("channel", "ts", "text"),
        DELETE_MESSAGE: ("channel", "ts"),
    }


def _post_reason(arguments: Mapping[str, Any]) -> str:
    channel = _common.reason_argument(arguments.get("channel"))
    if arguments.get("thread_ts"):
        return f"Reply in a Slack thread in {channel}."
    return f"Post a Slack message to {channel}."


def _update_reason(arguments: Mapping[str, Any]) -> str:
    return f"Edit a Slack message in {_common.reason_argument(arguments.get('channel'))}."


def _delete_reason(arguments: Mapping[str, Any]) -> str:
    return f"Delete a Slack message in {_common.reason_argument(arguments.get('channel'))}."


#: Each with a stable identity, so a pending approval continues after a restart.
_REASONS: dict[str, Callable[[Mapping[str, Any]], str]] = {
    POST_MESSAGE: _common.IdentifiedReason("cayu:slack:post-message-reason", _post_reason),
    UPDATE_MESSAGE: _common.IdentifiedReason("cayu:slack:update-message-reason", _update_reason),
    DELETE_MESSAGE: _common.IdentifiedReason("cayu:slack:delete-message-reason", _delete_reason),
}


class SlackError(Exception):
    """A Slack call that failed, holding the tool error that says so (``result``).

    ``code`` names the failure: ``slack_error`` when Slack refused the method, with Slack's own
    ``error`` in ``slack_error`` (``channel_not_found``, ``not_in_channel``, ...);
    ``too_many_calls`` with ``retry_after`` when it was rate-limited; ``upstream_status`` with
    the HTTP ``status`` of an answer that wasn't Slack's JSON; ``no_connection_client``; or the
    slot's refusal (``connection_unbound``, ``upstream_failed``, ...). ``ambiguous`` is true for
    a write that may have taken effect before it failed: check before sending it again."""

    def __init__(self, result: ToolResult) -> None:
        super().__init__(result.content)
        self.result = result

    @property
    def code(self) -> str:
        return str(self._detail("error"))

    @property
    def slack_error(self) -> str | None:
        return self._detail("slack_error")

    @property
    def status(self) -> int | None:
        return self._detail("status")

    @property
    def retry_after(self) -> float | None:
        return self._detail("retry_after_seconds")

    @property
    def ambiguous(self) -> bool:
        return self._detail("ambiguous") is True

    def _detail(self, name: str) -> Any:
        return (self.result.structured or {}).get(name)


class _InvalidArguments(ValueError):
    pass


class _SlackTool(Tool):
    runs_in_any_session = True
    #: The bot scopes of the Slack methods the tool calls.
    SCOPES: tuple[str, ...] = ()

    def __init__(self, client: ConnectionClient | None, slot: str) -> None:
        super().__init__()
        self._client = client
        self._slot = slot

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            return await self._run(ctx, args)
        except SlackError as error:
            return error.result
        except _InvalidArguments as error:
            return _common.invalid_arguments(str(error))

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        raise NotImplementedError

    async def _call(
        self,
        method: str,
        *,
        query: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Slack's answer to ``method``: its JSON body when ``ok``; otherwise a tool error."""

        return await call(self._client, self._slot, method, query=query, body=body)


async def call(
    client: ConnectionClient | None,
    slot: str,
    method: str,
    *,
    query: Mapping[str, str] | None = None,
    body: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Slack's answer to ``method`` on ``slot``: its JSON body when ``ok``; otherwise raises
    ``SlackError`` holding the tool error."""

    if client is None:
        raise SlackError(_common.no_client_result())
    check = _CHECK_DELETED if method == "chat.delete" else _CHECK_POSTED
    try:
        if body is None:
            response = await client.request(slot, "GET", f"/api/{method}", query=query)
        else:
            response = await client.request(
                slot,
                "POST",
                f"/api/{method}",
                headers=_JSON,
                body=json.dumps(thaw_json_value(body), ensure_ascii=False).encode(),
            )
    except ConnectionCallError as error:
        raise SlackError(
            _common.call_error_result(error, slot, write=body is not None, check=check)
        ) from None
    return _answer(method, response, write=body is not None, check=check)


def call_metadata(idempotency_key: str) -> dict[str, Any]:
    """The message metadata a post carries for the call with ``idempotency_key``: a digest of
    the key, never the key itself."""

    return {
        "event_type": _CALL_EVENT_TYPE,
        "event_payload": {"call": _call_marker(idempotency_key)},
    }


def posted_by_call(message: Mapping[str, Any], idempotency_key: str) -> bool:
    """Whether Slack's ``message`` (read with ``include_all_metadata``) is the one the call with
    ``idempotency_key`` posted."""

    metadata = message.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("event_type") != _CALL_EVENT_TYPE:
        return False
    payload = metadata.get("event_payload")
    return isinstance(payload, dict) and payload.get("call") == _call_marker(idempotency_key)


def _call_marker(idempotency_key: str) -> str:
    return hashlib.sha256(_CALL_MARKER_NAMESPACE + idempotency_key.encode()).hexdigest()


def _answer(
    method: str, response: ConnectionResponse, *, write: bool, check: str = _CHECK_POSTED
) -> dict[str, Any]:
    """Slack's JSON answer when ``ok``, else ``SlackError``. A write answered with a 5xx, a
    200 that isn't Slack's JSON, or Slack's own ``fatal_error`` or ``internal_error`` may have
    taken effect: its error is ``ambiguous``."""

    if response.status == 429:
        raise SlackError(_common.connector_rate_limited(response, "Slack"))
    answer = _common.json_body(response)
    if response.status != 200 or answer is None:
        message = f"Slack answered {method} with HTTP {response.status}."
        failed = response.status >= 500 or response.status == 200
        raise SlackError(
            _common.ambiguous_write_result(
                "upstream_status", message, check, status=response.status
            )
            if write and failed
            else _common.error_result(
                "upstream_status",
                message,
                _common.TEMPORARY if failed else None,
                status=response.status,
            )
        )
    if answer.get("ok") is not True:
        error = answer.get("error")
        error = error if isinstance(error, str) and error else "unknown_error"
        message = f"Slack refused {method}: {error}."
        failed = error in _SLACK_FAILURES
        raise SlackError(
            _common.ambiguous_write_result("slack_error", message, check, slack_error=error)
            if write and failed
            else _common.error_result(
                "slack_error", message, _common.TEMPORARY if failed else None, slack_error=error
            )
        )
    return answer


def _required(args: Mapping[str, Any], name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str) or not value.strip():
        raise _InvalidArguments(f"{name} must be a nonblank string.")
    return value


def _optional(args: Mapping[str, Any], name: str) -> str | None:
    return None if args.get(name) is None else _required(args, name)


def _page(args: Mapping[str, Any]) -> dict[str, str]:
    limit = args.get("limit", DEFAULT_PAGE_SIZE)
    if type(limit) is not int or not 1 <= limit <= MAX_PAGE_SIZE:
        raise _InvalidArguments(f"limit must be an integer from 1 to {MAX_PAGE_SIZE}.")
    query = {"limit": str(limit)}
    cursor = _optional(args, "cursor")
    if cursor is not None:
        query["cursor"] = cursor
    return query


def _items(answer: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    return [item for item in answer.get(name) or [] if isinstance(item, dict)]


def next_cursor(answer: Mapping[str, Any]) -> str | None:
    metadata = answer.get("response_metadata")
    cursor = metadata.get("next_cursor") if isinstance(metadata, dict) else None
    return cursor if isinstance(cursor, str) and cursor else None


def _message(item: Mapping[str, Any], limit: int) -> dict[str, Any]:
    text, cut = _common.shortened(str(item.get("text") or ""), limit)
    message: dict[str, Any] = {
        name: item[name]
        for name in ("ts", "user", "bot_id", "subtype", "thread_ts", "reply_count")
        if item.get(name) is not None
    }
    message["text"] = text
    if cut:
        message["text_shortened"] = True
    return message


def _messages_result(channel: str, answer: Mapping[str, Any]) -> ToolResult:
    """The page of messages, each text shortened as far as the answer needs to fit."""

    items = _items(answer, "messages")
    for limit in _READ_TEXT_LIMITS:
        result = _common.answer_result(
            {
                "channel": channel,
                "messages": [_message(item, limit) for item in items],
                "has_more": answer.get("has_more") is True,
                "next_cursor": next_cursor(answer),
            }
        )
        if _common.answer_fits(result):
            return result
    return _common.error_result(
        "answer_too_large",
        "The page is too large to answer.",
        "Ask for fewer messages with a smaller limit.",
    )


def _spec(
    name: str, description: str, properties: dict[str, Any], required: list[str], **kwargs: Any
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
        max_terminal_payload_bytes=_common.MAX_TERMINAL_PAYLOAD_BYTES,
        **kwargs,
    )


class _PostMessage(_SlackTool):
    # Reading the channels and their messages is how a lookup finds a post a restart left unknown.
    SCOPES = ("chat:write", "channels:read", "channels:history")
    spec = _spec(
        POST_MESSAGE,
        "Post a message to a public Slack channel, or reply in a thread with thread_ts. It may "
        "need a person's approval first.",
        {
            "channel": _POST_CHANNEL,
            "text": {"type": "string", "maxLength": MAX_MESSAGE_CHARACTERS},
            "thread_ts": {"type": "string", "description": "The thread's parent message ts."},
        },
        ["channel", "text"],
        effect=ToolEffect.EXTERNAL,
        parallel_safe=False,
    )

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        body = post_body(args)
        if ctx.idempotency_key is not None:
            body["metadata"] = call_metadata(ctx.idempotency_key)
        answer = await self._call("chat.postMessage", body=body)
        return _common.answer_result(
            {
                "channel": answer.get("channel"),
                "ts": answer.get("ts"),
                "thread_ts": body.get("thread_ts"),
            }
        )


class _UpdateMessage(_SlackTool):
    SCOPES = ("chat:write",)
    spec = _spec(
        UPDATE_MESSAGE,
        "Replace the text of a message this app posted, in the channel given by its ID. It may "
        "need a person's approval first.",
        {
            "channel": _CHANNEL_ID,
            "ts": {"type": "string", "description": "The message's ts."},
            "text": {"type": "string", "maxLength": MAX_MESSAGE_CHARACTERS},
        },
        ["channel", "ts", "text"],
        effect=ToolEffect.IDEMPOTENT,
        parallel_safe=False,
    )

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        answer = await self._call(
            "chat.update",
            body={
                "channel": _required(args, "channel"),
                "ts": _required(args, "ts"),
                "text": _message_text(args),
            },
        )
        return _common.answer_result({"channel": answer.get("channel"), "ts": answer.get("ts")})


class _DeleteMessage(_SlackTool):
    SCOPES = ("chat:write",)
    spec = _spec(
        DELETE_MESSAGE,
        "Delete a message this app posted, in the channel given by its ID. It may need a "
        "person's approval first.",
        {"channel": _CHANNEL_ID, "ts": {"type": "string", "description": "The message's ts."}},
        ["channel", "ts"],
        # Sent again, a delete answers Slack's message_not_found: nothing makes the second call
        # say the first one landed, so a delete whose outcome is unknown is never repeated.
        effect=ToolEffect.EXTERNAL,
        parallel_safe=False,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="cayu:slack:delete-message", behavior_version="1", implementation_version="1"
        ),
    )

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        answer = await self._call("chat.delete", body=delete_body(args))
        return _common.answer_result({"channel": answer.get("channel"), "ts": answer.get("ts")})


def delete_body(args: Mapping[str, Any]) -> dict[str, Any]:
    """``chat.delete``'s body for ``args``' ``channel`` (its ID) and ``ts``; a ``ValueError``
    names an argument that isn't one."""

    return {"channel": _required(args, "channel"), "ts": _required(args, "ts")}


def post_body(args: Mapping[str, Any]) -> dict[str, Any]:
    """``chat.postMessage``'s body for ``args``' ``channel``, ``text`` and ``thread_ts``; a
    ``ValueError`` names an argument that isn't one."""

    body: dict[str, Any] = {"channel": _required(args, "channel"), "text": _message_text(args)}
    thread_ts = _optional(args, "thread_ts")
    if thread_ts is not None:
        body["thread_ts"] = thread_ts
    return body


def _message_text(args: Mapping[str, Any]) -> str:
    text = _required(args, "text")
    if len(text) > MAX_MESSAGE_CHARACTERS:
        raise _InvalidArguments(f"text is at most {MAX_MESSAGE_CHARACTERS} characters.")
    return text


class _ListChannels(_SlackTool):
    untrusted_content_source = True
    SCOPES = ("channels:read",)
    spec = _spec(
        LIST_CHANNELS,
        "List the workspace's public channels, a page at a time.",
        dict(_PAGE),
        [],
        effect=ToolEffect.NONE,
    )

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        query = {"types": "public_channel", "exclude_archived": "true", **_page(args)}
        answer = await self._call("conversations.list", query=query)
        items = _items(answer, "channels")
        for limit in _TOPIC_LIMITS:
            result = _channels_result(items, limit, answer)
            if _common.answer_fits(result):
                return result
        # Even without topics the page doesn't fit: ask again for as many as do, from the same
        # cursor, so the next page's cursor still follows the last channel answered.
        fitting = max(len(items) - 1, 1)
        while fitting > 1 and not _common.answer_fits(_channels_result(items[:fitting], 0, {})):
            fitting = fitting * 3 // 4
        answer = await self._call("conversations.list", query={**query, "limit": str(fitting)})
        return _channels_result(_items(answer, "channels")[:fitting], 0, answer)


def _channels_result(
    items: list[dict[str, Any]], topic_limit: int, answer: Mapping[str, Any]
) -> ToolResult:
    return _common.answer_result(
        {
            "channels": [_channel(item, topic_limit) for item in items],
            "next_cursor": next_cursor(answer),
        }
    )


def _channel(item: Mapping[str, Any], topic_limit: int) -> dict[str, Any]:
    channel = {
        name: item[name]
        for name in ("id", "name", "is_member", "num_members")
        if item.get(name) is not None
    }
    for name in ("topic", "purpose") if topic_limit else ():
        detail = item.get(name)
        value = detail.get("value") if isinstance(detail, dict) else None
        if isinstance(value, str) and value:
            channel[name] = _common.shortened(value, topic_limit)[0]
    return channel


class _ReadChannel(_SlackTool):
    untrusted_content_source = True
    SCOPES = ("channels:history",)
    spec = _spec(
        READ_CHANNEL,
        "Read a public channel's messages, newest first, a page at a time. oldest and latest "
        "bound them by ts.",
        {
            "channel": _CHANNEL_ID,
            **_PAGE,
            "oldest": {"type": "string", "description": "Only messages after this ts."},
            "latest": {"type": "string", "description": "Only messages before this ts."},
        },
        ["channel"],
        effect=ToolEffect.NONE,
    )

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        channel = _required(args, "channel")
        query = {"channel": channel, **_page(args)}
        for bound in ("oldest", "latest"):
            value = _optional(args, bound)
            if value is not None:
                query[bound] = value
        return _messages_result(channel, await self._call("conversations.history", query=query))


class _ReadThread(_SlackTool):
    untrusted_content_source = True
    SCOPES = ("channels:history",)
    spec = _spec(
        READ_THREAD,
        "Read a thread: its parent message, then its replies, a page at a time.",
        {
            "channel": _CHANNEL_ID,
            "thread_ts": {"type": "string", "description": "The thread's parent message ts."},
            **_PAGE,
        },
        ["channel", "thread_ts"],
        effect=ToolEffect.NONE,
    )

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        channel = _required(args, "channel")
        query = {"channel": channel, "ts": _required(args, "thread_ts"), **_page(args)}
        return _messages_result(channel, await self._call("conversations.replies", query=query))


class _LookupUser(_SlackTool):
    untrusted_content_source = True
    SCOPES = ("users:read", "users:read.email")
    spec = _spec(
        LOOKUP_USER,
        "Look up a Slack user by user_id (U...) or by email; give exactly one.",
        {"user_id": {"type": "string"}, "email": {"type": "string"}},
        [],
        effect=ToolEffect.NONE,
    )

    async def _run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        user_id = _optional(args, "user_id")
        email = _optional(args, "email")
        if user_id is not None and email is None:
            answer = await self._call("users.info", query={"user": user_id})
        elif email is not None and user_id is None:
            answer = await self._call("users.lookupByEmail", query={"email": email})
        else:
            raise _InvalidArguments("Give exactly one of user_id and email.")
        user = answer.get("user")
        return _common.answer_result({"user": _user(user if isinstance(user, dict) else {})})


def _user(item: Mapping[str, Any]) -> dict[str, Any]:
    profile = item.get("profile")
    profile = profile if isinstance(profile, dict) else {}
    user = {
        name: item[name]
        for name in ("id", "name", "real_name", "tz", "is_bot", "deleted")
        if item.get(name) is not None
    }
    for name in ("display_name", "email", "title"):
        if profile.get(name):
            user[name] = profile[name]
    return user
