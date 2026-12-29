"""A fake Slack for an application's tests: a ``ConnectionClient`` answering from data.

``FakeSlack`` takes the place of Cayu Cloud's broker or ``token_connections``, so a test runs the
real ``SlackClient`` (and the Slack tools) against Slack-shaped answers: ``ok`` and the method's
fields, or ``ok: false`` with Slack's ``error``. Channels and their messages are plain objects a
test sets up and may change; every call is recorded in ``requests``, and every message posted in
``posts``. Its ``client()`` waits no real time: each wait the post helpers make is kept in
``waits`` and moves the fake's time (``now()``) on instead.

It answers ``auth.test``, ``chat.postMessage``, ``chat.update``, ``conversations.history``,
``conversations.list`` and ``conversations.replies``, and ``chat.delete`` for a message without
replies. Any
other method, or an argument of these it doesn't know, raises ``NotImplementedError`` rather
than being guessed or ignored, and is kept in ``unanswered``, which a test asserts is empty in
case the application caught the error.
"""

from __future__ import annotations

import base64
import copy
import fnmatch
import itertools
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from cayu.connections import ConnectionCallError, ConnectionResponse, Query
from cayu.connections.client import checked_headers, query_text
from cayu.connectors.slack.client import SlackClient
from cayu.connectors.slack.toolkit import DEFAULT_SLOT, MAX_MESSAGE_CHARACTERS

#: Who the fake's posts are by, unless ``FakeSlack(bot_id=..., user_id=...)`` names another.
DEFAULT_BOT_ID = "B0CAYUAGENT"
DEFAULT_USER_ID = "U0CAYUAGENT"
#: Who a message ``add_message`` makes is by, unless it names another.
DEFAULT_AUTHOR = "U0TEAMMATE"
#: Slack's page size for a history or a thread when the call names none, and the most it allows.
DEFAULT_LIMIT = 100
MAX_LIMIT = 999
#: The longest text ``chat.update`` takes, by its ``msg_too_long`` error; a post takes more.
MAX_UPDATE_CHARACTERS = 4_000
_API = "/api/"
_POST_ARGUMENTS = frozenset(
    {
        "channel",
        "text",
        "thread_ts",
        "mrkdwn",
        "unfurl_links",
        "unfurl_media",
        "blocks",
        "metadata",
    }
)
_UPDATE_ARGUMENTS = frozenset({"channel", "ts", "text", "blocks", "metadata", "attachments"})
_DELETE_ARGUMENTS = frozenset({"channel", "ts"})
_READ_ARGUMENTS = frozenset(
    {"channel", "limit", "cursor", "oldest", "latest", "inclusive", "include_all_metadata"}
)
_LIST_ARGUMENTS = frozenset({"types", "exclude_archived", "limit", "cursor"})
#: The conversation types ``conversations.list`` answers here: the fake has no direct messages.
_CHANNEL_TYPES = frozenset({"public_channel", "private_channel"})
_CURSOR_PREFIX = "next_ts:"


def reply(
    status: int = 200, body: Any = None, headers: Mapping[str, str] | None = None
) -> ConnectionResponse:
    """An answer as Slack gives it: ``body`` as JSON (bytes and text as they are)."""

    if isinstance(body, bytes):
        content = body
    elif isinstance(body, str):
        content = body.encode()
    else:
        content = b"" if body is None else json.dumps(body).encode()
    sent = {"content-type": "application/json; charset=utf-8", **(headers or {})}
    return ConnectionResponse(status, tuple((k.lower(), v) for k, v in sent.items()), content)


def _ok(**fields: Any) -> ConnectionResponse:
    return reply(200, {"ok": True, **fields})


def _refused(error: str) -> ConnectionResponse:
    return reply(200, {"ok": False, "error": error})


@dataclass(frozen=True)
class Call:
    """One request the fake was sent, whatever it answered."""

    method: str
    path: str
    query: Mapping[str, str]
    headers: Mapping[str, str]
    body: bytes

    @property
    def api_method(self) -> str:
        """The Web API method called (``chat.postMessage``)."""

        return self.path.removeprefix(_API)

    def json(self) -> Any:
        return json.loads(self.body) if self.body else None

    @property
    def arguments(self) -> Mapping[str, Any]:
        """The method's arguments: a ``POST``'s JSON body, else the query."""

        return self.json() if self.method == "POST" else self.query


@dataclass(frozen=True)
class Post:
    """A message ``chat.postMessage`` posted: its channel's ID, its ``ts``, its text, the
    thread it replied in, and every argument the call sent."""

    channel: str
    ts: str
    text: str
    thread_ts: str | None
    arguments: Mapping[str, Any]


@dataclass
class Channel:
    """A channel and every message in it, replies included, in the order they were added. A
    message is the object Slack answers for it. ``private`` and ``archived`` say what
    ``conversations.list`` answers for it."""

    id: str
    name: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    private: bool = False
    archived: bool = False

    def message(self, ts: str) -> dict[str, Any] | None:
        return next((message for message in self.messages if message["ts"] == ts), None)


@dataclass
class _Fault:
    method: str
    times: int
    answer: Callable[[], ConnectionResponse]


class FakeSlack:
    """Slack in memory, behind a connection slot: give it where a ``ConnectionClient`` goes, or
    take ``client()``. Posts are by the bot ``bot_id`` and its user ``user_id``; a message's
    ``ts`` is ``now()``'s second and a sequence number, so each is later than the last."""

    def __init__(
        self,
        *,
        slot: str = DEFAULT_SLOT,
        bot_id: str = DEFAULT_BOT_ID,
        user_id: str = DEFAULT_USER_ID,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.slot = slot
        self.bot_id = bot_id
        self.user_id = user_id
        self.clock = clock
        #: Each channel by its ID.
        self.channels: dict[str, Channel] = {}
        #: Every call, oldest first, including those a fault answered.
        self.requests: list[Call] = []
        #: Every message ``chat.postMessage`` posted, oldest first.
        self.posts: list[Post] = []
        #: Every call the fake couldn't answer (an unknown method or argument), also raised as
        #: ``NotImplementedError``. An application may catch that, so a test asserts this is
        #: empty.
        self.unanswered: list[Call] = []
        #: The seconds of each wait ``client()``'s callers made, oldest first, none of it waited.
        self.waits: list[float] = []
        #: The seconds waited in all, kept apart from ``waits`` so clearing that keeps the time.
        self._waited = 0.0
        self._sequence = itertools.count(1)
        self._channel_ids = itertools.count(1)
        self._last = Decimal(0)
        self._faults: list[_Fault] = []

    def client(self) -> SlackClient:
        """A ``SlackClient`` on this fake that waits no real time: a wait (a rate limit's
        ``Retry-After``, the second between a thread's posts) is kept in ``waits`` and moves
        ``now()`` on. ``SlackClient(fake)`` waits as against Slack."""

        return SlackClient(self, self.slot, clock=self.now, sleep=self._skip)

    def now(self) -> datetime:
        """The fake's time: ``clock``, moved on by every wait ``client()``'s callers made, also
        those since cleared from ``waits``."""

        return datetime.fromtimestamp(self._seconds(), UTC)

    # ---------------------------------------------------------------- state

    def add_channel(
        self, name: str, id: str | None = None, *, private: bool = False, archived: bool = False
    ) -> Channel:
        """A channel named ``name`` (without its ``#``), with ``id`` or a made-up one: public
        unless ``private``, open unless ``archived``."""

        name = name.removeprefix("#")
        channel_id = id if id is not None else f"C{next(self._channel_ids):08d}"
        if channel_id in self.channels or self._named(name) is not None:
            raise ValueError(f"A channel {channel_id} or #{name} is there already.")
        channel = self.channels[channel_id] = Channel(
            channel_id, name, private=private, archived=archived
        )
        return channel

    def channel(self, ref: str) -> Channel:
        """The channel whose ID or ``#name`` is ``ref``."""

        found = self._resolve(ref, names=True)
        if found is None:
            raise KeyError(ref)
        return found

    def add_message(
        self,
        channel: str,
        text: str,
        *,
        user: str = DEFAULT_AUTHOR,
        ts: str | None = None,
        thread_ts: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """A message by ``user`` in ``channel`` (its ID or ``#name``), or a reply in
        ``thread_ts``'s thread; ``fields`` are any others Slack answers (``bot_id``,
        ``metadata``, ...)."""

        found = self.channel(channel)
        if ts is None:
            ts = self._next_ts()
        elif found.message(ts) is not None:
            raise ValueError(f"The message {ts} is in {found.id} already.")
        else:
            self._last = max(self._last, _ts_key(ts))
        message = {"type": "message", "ts": ts, "user": user, "text": text, **fields}
        self._place(found, message, thread_ts)
        return message

    # ------------------------------------------------------------- behaviour

    def fail(
        self,
        method: str = "*",
        *,
        error: str = "fatal_error",
        status: int = 200,
        headers: Mapping[str, str] | None = None,
        times: int = 1,
    ) -> None:
        """The next ``times`` calls of ``method`` (a glob: ``chat.*``) answer ``ok: false``
        with ``error``, with HTTP ``status`` and ``headers``: ``status=429`` with
        ``{"retry-after": "30"}`` is Slack's rate limit. Of the faults set up, the first one
        set up that matches answers."""

        body = {"ok": False, "error": error}
        self._fault(method, times, lambda: reply(status, body, headers))

    def refuse(
        self,
        code: str,
        method: str = "*",
        *,
        status: int | None = None,
        retry_after: float | None = None,
        times: int = 1,
    ) -> None:
        """The next ``times`` calls of ``method`` fail at the slot's host with ``code``:
        ``upstream_failed`` when Slack gave no answer (a timeout), or a refusal that never
        reached Slack (``connection_unbound``, ``too_many_calls`` with ``retry_after``, ...)."""

        def answer() -> ConnectionResponse:
            raise ConnectionCallError(
                f"Refused ({code}).", code=code, status=status, retry_after=retry_after
            )

        self._fault(method, times, answer)

    # --------------------------------------------------------- the slot side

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
        if slot != self.slot:
            raise ConnectionCallError(
                f"The slot {slot} isn't configured.", code="connection_unbound"
            )
        sent = checked_headers(path, headers, body)
        given = query_text(query)
        # A list of one value is that value, and an empty one isn't sent, as on the wire.
        one = {
            name: value if isinstance(value, str) else value[0]
            for name, value in given.items()
            if isinstance(value, str) or len(value) == 1
        }
        call = Call(method.upper(), path, one, sent, body)
        self.requests.append(call)
        if any(isinstance(value, list) and len(value) > 1 for value in given.values()):
            raise self.unanswerable(call, "FakeSlack answers a query of one value a name.")
        for fault in self._faults:
            if fnmatch.fnmatchcase(call.api_method, fault.method):
                fault.times -= 1
                if fault.times == 0:
                    self._faults.remove(fault)
                return fault.answer()
        answer = _METHODS.get(call.api_method) if path.startswith(_API) else None
        if answer is None:
            raise self.unanswerable(call, f"FakeSlack doesn't answer {call.method} {path}.")
        if call.method not in ("GET", "POST") or (call.method == "POST" and call.query):
            raise self.unanswerable(
                call, "FakeSlack answers a GET's query or a POST's JSON body, not both."
            )
        try:
            arguments = call.arguments
        except ValueError:
            arguments = None
        if not isinstance(arguments, Mapping):
            raise self.unanswerable(call, "FakeSlack answers a POST whose body is a JSON object.")
        allowed, handler = answer
        unknown = sorted(set(arguments) - allowed)
        if unknown:
            raise self.unanswerable(
                call, f"FakeSlack doesn't answer {call.api_method} with {', '.join(unknown)}."
            )
        return handler(self, call, arguments)

    def unanswerable(self, call: Call, message: str) -> NotImplementedError:
        """The error for a call the fake can't answer, recorded in ``unanswered``."""

        self.unanswered.append(call)
        return NotImplementedError(message)

    # -------------------------------------------------------------- helpers

    def _fault(self, method: str, times: int, answer: Callable[[], ConnectionResponse]) -> None:
        if times < 1:
            raise ValueError("times is at least 1.")
        self._faults.append(_Fault(method, times, answer))

    def _named(self, name: str) -> Channel | None:
        return next((found for found in self.channels.values() if found.name == name), None)

    def _resolve(self, ref: object, *, names: bool) -> Channel | None:
        if not isinstance(ref, str):
            return None
        found = self.channels.get(ref)
        if found is None and names:
            found = self._named(ref.removeprefix("#"))
        return found

    async def _skip(self, seconds: float) -> None:
        self.waits.append(seconds)
        self._waited += seconds

    def _seconds(self) -> float:
        return self.clock() + self._waited

    def _next_ts(self) -> str:
        second = max(int(self._seconds()), int(self._last))
        ts = f"{second}.{next(self._sequence):06d}"
        while _ts_key(ts) <= self._last:
            second += 1
            ts = f"{second}.{next(self._sequence):06d}"
        self._last = _ts_key(ts)
        return ts

    def _place(self, channel: Channel, message: dict[str, Any], thread_ts: str | None) -> None:
        if thread_ts is not None:
            parent = self._parent(channel, thread_ts)
            if parent is None:
                raise ValueError(f"The thread {thread_ts} isn't in {channel.id}.")
            parent["thread_ts"] = parent["ts"]
            parent["reply_count"] = parent.get("reply_count", 0) + 1
            parent["latest_reply"] = message["ts"]
            message["thread_ts"] = parent["ts"]
        channel.messages.append(message)

    def _parent(self, channel: Channel, ts: str) -> dict[str, Any] | None:
        """The thread's parent of the message ``ts``: itself, or the parent it replied to, as
        Slack keeps threads one level deep."""

        found = channel.message(ts)
        if found is None:
            return None
        return channel.message(found.get("thread_ts") or found["ts"])


def _ts_key(ts: str) -> Decimal:
    try:
        return Decimal(ts)
    except InvalidOperation:
        raise ValueError(f"A message's ts is seconds.sequence, not {ts!r}.") from None


def _flag(value: Any) -> bool:
    return value is True or value in ("true", "1")


def _post_message(fake: FakeSlack, call: Call, arguments: Mapping[str, Any]) -> ConnectionResponse:
    channel = fake._resolve(arguments.get("channel"), names=True)
    if channel is None:
        return _refused("channel_not_found")
    text = arguments.get("text", "")
    if not isinstance(text, str) or not (text.strip() or arguments.get("blocks")):
        return _refused("no_text")
    if len(text) > MAX_MESSAGE_CHARACTERS:
        return _refused("msg_too_long")
    thread_ts = arguments.get("thread_ts")
    if thread_ts is not None and (
        not isinstance(thread_ts, str) or fake._parent(channel, thread_ts) is None
    ):
        raise fake.unanswerable(
            call,
            f"FakeSlack has no message {thread_ts} in {channel.id} to reply to; add it with "
            "add_message().",
        )
    message: dict[str, Any] = {
        "type": "message",
        "ts": fake._next_ts(),
        "user": fake.user_id,
        "bot_id": fake.bot_id,
        "text": text,
    }
    for name in ("blocks", "metadata"):
        if arguments.get(name) is not None:
            message[name] = copy.deepcopy(arguments[name])
    fake._place(channel, message, thread_ts)
    posted_in = message.get("thread_ts")
    fake.posts.append(Post(channel.id, message["ts"], text, posted_in, dict(arguments)))
    return _ok(channel=channel.id, ts=message["ts"], message=message)


def _auth_test(fake: FakeSlack, call: Call, arguments: Mapping[str, Any]) -> ConnectionResponse:
    """Who the slot posts as: the fake's bot and its user."""

    return _ok(user_id=fake.user_id, bot_id=fake.bot_id)


def _update(fake: FakeSlack, call: Call, arguments: Mapping[str, Any]) -> ConnectionResponse:
    """Edit a message the fake's bot posted, as Slack documents ``chat.update``: a ``text``
    without ``blocks`` removes the message's blocks, and ``metadata`` left out is kept (an empty
    object removes it), as are ``attachments`` (an empty list removes them)."""

    channel = fake._resolve(arguments.get("channel"), names=False)
    if channel is None:
        return _refused("channel_not_found")
    ts = arguments.get("ts")
    message = channel.message(ts) if isinstance(ts, str) else None
    if message is None:
        return _refused("message_not_found")
    if message.get("bot_id") != fake.bot_id:
        return _refused("cant_update_message")
    text, blocks, metadata = (arguments.get(name) for name in ("text", "blocks", "metadata"))
    if text is None and blocks is not None:
        raise fake.unanswerable(
            call, "FakeSlack edits blocks with their text; Slack doesn't say what it keeps without."
        )
    if not isinstance(text, str) or not (text.strip() or blocks):
        return _refused("no_text")
    if len(text) > MAX_UPDATE_CHARACTERS:
        return _refused("msg_too_long")
    message["text"] = text
    if blocks:
        message["blocks"] = copy.deepcopy(blocks)
    else:
        message.pop("blocks", None)
    if metadata:
        message["metadata"] = copy.deepcopy(metadata)
    elif metadata is not None:
        message.pop("metadata", None)
    attachments = arguments.get("attachments")
    if attachments:
        message["attachments"] = copy.deepcopy(attachments)
    elif attachments is not None:
        message.pop("attachments", None)
    return _ok(channel=channel.id, ts=ts, text=text, message=message)


def _delete(fake: FakeSlack, call: Call, arguments: Mapping[str, Any]) -> ConnectionResponse:
    """Delete a message the fake's bot posted, as Slack documents ``chat.delete``; a reply
    leaves its thread's count one less, and the parent keeps its ``thread_ts`` when the last
    goes, as Slack's does. A thread's parent with replies isn't answered: Slack doesn't document
    what it leaves of the thread."""

    channel = fake._resolve(arguments.get("channel"), names=False)
    if channel is None:
        return _refused("channel_not_found")
    ts = arguments.get("ts")
    message = channel.message(ts) if isinstance(ts, str) else None
    if message is None:
        return _refused("message_not_found")
    if message.get("bot_id") != fake.bot_id:
        return _refused("cant_delete_message")
    if message.get("reply_count"):
        raise fake.unanswerable(call, "FakeSlack doesn't delete a thread's parent with replies.")
    channel.messages.remove(message)
    parent_ts = message.get("thread_ts")
    parent = channel.message(parent_ts) if parent_ts not in (None, ts) else None
    if parent is not None:
        parent["reply_count"] -= 1
        later = [
            found["ts"]
            for found in channel.messages
            if found.get("thread_ts") == parent_ts and found["ts"] != parent_ts
        ]
        if later:
            parent["latest_reply"] = max(later, key=_ts_key)
        else:
            parent.pop("latest_reply", None)
    return _ok(channel=channel.id, ts=ts)


def _history(fake: FakeSlack, call: Call, arguments: Mapping[str, Any]) -> ConnectionResponse:
    channel = fake._resolve(arguments.get("channel"), names=False)
    if channel is None:
        return _refused("channel_not_found")
    top = [
        message for message in channel.messages if message.get("thread_ts") in (None, message["ts"])
    ]
    return _page(fake, call, arguments, top, newest_first=True)


def _replies(fake: FakeSlack, call: Call, arguments: Mapping[str, Any]) -> ConnectionResponse:
    channel = fake._resolve(arguments.get("channel"), names=False)
    if channel is None:
        return _refused("channel_not_found")
    ts = arguments.get("ts")
    parent = fake._parent(channel, ts) if isinstance(ts, str) else None
    if parent is None:
        return _refused("thread_not_found")
    parent_ts = parent["ts"]
    thread = [
        message
        for message in channel.messages
        if message["ts"] == parent_ts or message.get("thread_ts") == parent_ts
    ]
    return _page(fake, call, arguments, thread, newest_first=False)


def _page(
    fake: FakeSlack,
    call: Call,
    arguments: Mapping[str, Any],
    messages: list[dict[str, Any]],
    *,
    newest_first: bool,
) -> ConnectionResponse:
    """A page of ``messages`` as Slack's ``conversations.*`` answer it: within ``oldest`` and
    ``latest`` (each excluded unless ``inclusive``), ``limit`` at a time from ``cursor``."""

    try:
        limit = int(arguments.get("limit", DEFAULT_LIMIT))
    except (TypeError, ValueError):
        raise fake.unanswerable(call, "FakeSlack answers a limit that is a number.") from None
    limit = min(max(limit, 1), MAX_LIMIT)
    inclusive = _flag(arguments.get("inclusive"))
    ordered = sorted(messages, key=lambda message: _ts_key(message["ts"]), reverse=newest_first)
    for bound, later in (("oldest", True), ("latest", False)):
        value = arguments.get(bound)
        if value is None:
            continue
        try:
            edge = _ts_key(str(value))
        except ValueError:
            return _refused(f"invalid_ts_{bound}")
        ordered = [
            message
            for message in ordered
            if (_ts_key(message["ts"]) > edge if later else _ts_key(message["ts"]) < edge)
            or (inclusive and _ts_key(message["ts"]) == edge)
        ]
    cursor = arguments.get("cursor")
    if cursor:
        start = _cursor_ts(cursor)
        if start is None:
            return _refused("invalid_cursor")
        ordered = [
            message
            for message in ordered
            if (
                _ts_key(message["ts"]) <= start if newest_first else _ts_key(message["ts"]) >= start
            )
        ]
    page, rest = ordered[:limit], ordered[limit:]
    shown = [copy.deepcopy(message) for message in page]
    if not _flag(arguments.get("include_all_metadata")):
        for message in shown:
            message.pop("metadata", None)
    following = _cursor(rest[0]["ts"]) if rest else ""
    return _ok(messages=shown, has_more=bool(rest), response_metadata={"next_cursor": following})


def _list(fake: FakeSlack, call: Call, arguments: Mapping[str, Any]) -> ConnectionResponse:
    """The channels of ``types`` (``public_channel`` by default, as Slack's), in the order they
    were added, ``limit`` at a time (100 by default); ``exclude_archived`` leaves archived ones
    out. Each is answered with its ``id``, ``name``, ``is_channel``, ``is_private``,
    ``is_archived`` and ``is_member`` (the fake's bot is in every channel)."""

    types = set(str(arguments.get("types", "public_channel")).split(","))
    if not types <= _CHANNEL_TYPES:
        raise fake.unanswerable(
            call, f"FakeSlack lists only {', '.join(sorted(_CHANNEL_TYPES))} conversations."
        )
    try:
        limit = int(arguments.get("limit", DEFAULT_LIMIT))
        cursor = arguments.get("cursor")
        start = int(base64.b64decode(str(cursor), validate=True)) if cursor else 0
    except ValueError:
        return _refused("invalid_cursor" if "cursor" in arguments else "invalid_limit")
    listed = [
        channel
        for channel in fake.channels.values()
        if ("private_channel" if channel.private else "public_channel") in types
        and not (channel.archived and _flag(arguments.get("exclude_archived")))
    ]
    page = listed[start : start + max(limit, 1)]
    following = start + len(page)
    answered = [
        {
            "id": channel.id,
            "name": channel.name,
            "is_channel": True,
            "is_private": channel.private,
            "is_archived": channel.archived,
            "is_member": True,
        }
        for channel in page
    ]
    cursor = base64.b64encode(str(following).encode()).decode() if following < len(listed) else ""
    return _ok(channels=answered, response_metadata={"next_cursor": cursor})


def _cursor(ts: str) -> str:
    return base64.b64encode(f"{_CURSOR_PREFIX}{ts}".encode()).decode()


def _cursor_ts(cursor: Any) -> Decimal | None:
    try:
        text = base64.b64decode(str(cursor), validate=True).decode()
        return (
            _ts_key(text.removeprefix(_CURSOR_PREFIX)) if text.startswith(_CURSOR_PREFIX) else None
        )
    except ValueError:
        return None


_Handler = Callable[[FakeSlack, Call, Mapping[str, Any]], ConnectionResponse]
_METHODS: dict[str, tuple[frozenset[str], _Handler]] = {
    "auth.test": (frozenset(), _auth_test),
    "chat.delete": (_DELETE_ARGUMENTS, _delete),
    "chat.postMessage": (_POST_ARGUMENTS, _post_message),
    "chat.update": (_UPDATE_ARGUMENTS, _update),
    "conversations.history": (_READ_ARGUMENTS, _history),
    "conversations.list": (_LIST_ARGUMENTS, _list),
    "conversations.replies": (_READ_ARGUMENTS | {"ts"}, _replies),
}
