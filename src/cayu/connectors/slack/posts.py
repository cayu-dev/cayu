"""Slack posts that happen once however often a task restarts: a message, or a message and its
thread, carrying metadata that names the caller's key, looked up first among what the slot's own
bot posted, and brought up to date in place."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Any

from cayu._clock import normalize_utc_datetime
from cayu._validation import thaw_json_value
from cayu.connectors.slack._reconciler import (
    _CONVERSATION_ID,
    SlackLookupIncomplete,
    _Lookup,
)
from cayu.connectors.slack.client import SlackClient
from cayu.connectors.slack.toolkit import SlackError

#: The longest text a write-once post takes. Slack may split a longer one into several messages
#: (``chat.postMessage``, "Truncating content"), and ``chat.update`` refuses it
#: (``msg_too_long``), so it couldn't be one message found and edited later.
MAX_SINGLE_MESSAGE_CHARACTERS = 4_000
#: Slack asks an app for at most one message a second in a channel, and doesn't promise to store
#: or show those of a burst ("Rate limits", "Posting messages"): a thread's writes keep to it.
_WRITE_SPACING_SECONDS = 1.0
#: The message metadata of a write-once post: digests of its key and its content, and its place
#: in its thread (0: the message itself, or a post made on its own).
_EVENT_TYPE = "cayu_post_once"
_KEY_NAMESPACE = b"cayu.connectors.slack.post_once:"


class PostOutcome(StrEnum):
    CREATED = "created"
    FOUND = "found"
    UPDATED = "updated"
    #: A message posted before these functions, named by ``adopt_ts``: given the call's content
    #: and the metadata that finds it for the key from then on.
    ADOPTED = "adopted"


@dataclass(frozen=True)
class SlackPost:
    """A message the slot's own bot posted for a key: its channel's ID, its ``ts``, the thread
    it replied in, and the message as Slack answered it."""

    channel: str
    ts: str
    thread_ts: str | None
    message: Mapping[str, Any]


@dataclass(frozen=True)
class PostedOnce:
    """What a write-once post did, and where the message is. ``current`` is false when a message
    found was left with other content than the call gave, by the digest these functions last
    wrote: an edit made another way isn't seen."""

    outcome: PostOutcome
    channel: str
    ts: str
    thread_ts: str | None = None
    current: bool = True


@dataclass(frozen=True)
class PostedThread:
    """What ``post_thread_once`` did: the message, its replies in order, and ``extra``, the
    replies an earlier call posted beyond these."""

    message: PostedOnce
    replies: tuple[PostedOnce, ...]
    extra: tuple[PostedOnce, ...] = ()


class SlackPostUnknown(SlackError):
    """A post whose answer was lost and that Slack doesn't show: it may never have arrived, or
    may still appear. Slack can't prove which, so it isn't posted again here; calling again looks
    first, and posts when it still isn't there."""


class SlackDeadlineReached(RuntimeError):
    """A wait for Slack's rate limits that would have ended past the call's ``deadline``, so the
    call stopped before what it was waiting to send: that post, edit or read wasn't made.
    ``wait`` is the seconds it would have waited, and ``error`` the ``SlackError`` that named
    them (Slack's ``Retry-After``), or None for the second Slack asks between a channel's
    posts. What was written before stays; calling again goes on from there."""

    def __init__(self, deadline: datetime, wait: float, error: SlackError | None) -> None:
        reason = "Slack rate-limited a call" if error is not None else "Slack asks for a second"
        super().__init__(
            f"{reason}, a wait of {wait:g} seconds that ends past the deadline "
            f"{deadline.isoformat()}; nothing more was sent."
        )
        self.deadline = deadline
        self.wait = wait
        self.error = error


async def resolve_channel(
    slack: SlackClient, channel: str, *, deadline: datetime | None = None
) -> str:
    """The ID of ``channel``: an ID (``C...``) as it is, or a channel's name (``releases`` or
    ``#releases``) looked up among the workspace's public channels (``conversations.list``,
    which needs ``channels:read``), then the private ones the app was added to (which needs
    ``groups:read``). Archived channels don't count. A name no channel has, or a private list
    refused for a missing scope, raises ``LookupError``; a list that couldn't be read otherwise
    raises ``SlackLookupIncomplete``.

    A name can point at another channel after a rename, and the list is read on each call:
    keep the ID this answers to look it up once. Rate limits are waited out as the post
    helpers wait them, with ``deadline`` as theirs."""

    return await _resolve(slack, channel, _Waits(slack, deadline))


async def _resolve(slack: SlackClient, channel: str, waits: _Waits) -> str:

    if not isinstance(channel, str) or not channel.strip():
        raise ValueError("channel is a channel's ID (C...) or its name (#releases).")
    if _CONVERSATION_ID.fullmatch(channel):
        return channel
    name = channel.removeprefix("#")
    lookup = _Lookup(slack._client, slack.slot, None, wait=waits.wait)
    public = await _named(lookup, name, "public_channel")
    if public is not None:
        return public
    try:
        private = await _named(lookup, name, "private_channel")
    except SlackLookupIncomplete as error:
        # Only a missing scope says the name can't be looked up; another failure may pass.
        if error.error is None or error.error.slack_error != "missing_scope":
            raise
        raise LookupError(
            f"No public channel is named #{name}, and the private channels couldn't be read: "
            f"{error} A private channel's name needs groups:read, and the app added to it; or "
            "give the channel's ID."
        ) from error
    if private is None:
        raise LookupError(
            f"No channel the app can see is named #{name}: public channels need channels:read, "
            "private ones groups:read and the app added to them."
        )
    return private


async def _named(lookup: _Lookup, name: str, kind: str) -> str | None:
    query = {"types": kind, "exclude_archived": "true"}
    async for found in lookup._pages("conversations.list", query, "channels", f"the {kind}s"):
        if found.get("name") == name and isinstance(found.get("id"), str):
            return found["id"]
    return None


async def find_post(
    slack: SlackClient,
    channel: str,
    key: str,
    *,
    thread_ts: str | None = None,
    since: datetime | None = None,
    deadline: datetime | None = None,
) -> SlackPost | None:
    """The message ``post_once`` posted for ``key`` in ``channel`` (its ID, or its name, as
    ``resolve_channel`` reads it), or in ``thread_ts``'s thread; None when everything was read
    and it isn't there.

    None says Slack doesn't show the message, never that it wasn't posted: a post still on its
    way, or one since deleted, isn't there either. A lookup that couldn't read everything raises
    ``SlackLookupIncomplete`` instead. Rate limits are waited out for as long as Slack says, or
    with ``deadline`` (an aware time) until a wait would end past it, which raises
    ``SlackDeadlineReached``. The waits and the time are the client's ``sleep`` and ``clock``.

    ``since`` reads only messages Slack stamped after it, by Slack's own clock, so a channel's
    whole history isn't read: it is safe only when the post can't be older.
    """

    waits = _Waits(slack, deadline)
    place = _Place(slack, await _resolve(slack, channel, waits), key, thread_ts, waits=waits)
    found, _ = await place.find(since=_ts(since))
    return found


async def post_once(
    slack: SlackClient,
    channel: str,
    text: str,
    *,
    key: str,
    thread_ts: str | None = None,
    update: bool = False,
    since: datetime | None = None,
    deadline: datetime | None = None,
    adopt_ts: str | None = None,
    blocks: Iterable[Mapping[str, Any]] | None = None,
    mrkdwn: bool | None = None,
    unfurl_links: bool | None = None,
    unfurl_media: bool | None = None,
) -> PostedOnce:
    """Post ``text`` to ``channel`` (its ID, or its name, as ``resolve_channel`` reads it), or in
    ``thread_ts``'s thread, once for ``key``.

    The message is looked for first, as ``find_post`` does (``since`` is its). Found, it is left
    (``FOUND``), or with ``update`` edited in place when ``text`` or ``blocks`` differ from what
    was last written (``UPDATED``); else it is posted (``CREATED``). Slack's edit takes only the
    text and the blocks: ``mrkdwn``, ``unfurl_links`` and ``unfurl_media`` go on a new post.

    Rate limits are waited out as Slack says; with ``deadline``, a wait that would end past it
    raises ``SlackDeadlineReached`` instead, and the call it held back isn't sent.

    A post whose answer was lost is looked for again and never resent: when it isn't there,
    ``SlackPostUnknown`` is raised. Calling again after it, or after a process that stopped
    mid-post, looks first and posts when nothing is found; Slack can't prove a message was never
    posted, so a caller for whom a second message is worse than none keeps the attempt in
    ``TaskSteps.act_once`` and settles it with ``find_post``. Two callers posting one key at the
    same time can both find nothing and both post: give a key to one task at a time.

    ``key`` is the application's own: every application on a shared Slack connection posts as
    the same bot, so start it with the application's name. Slack holds only a digest of it.

    ``adopt_ts`` names a message posted before these functions, such as by an earlier version of
    the application, in the same place: when no message carries the key, that one is read, and
    if the slot's own bot posted it and it carries no write-once metadata, it is edited to the
    call's content (its attachments removed) with the key's metadata (``ADOPTED``). From then on
    the key finds it. A message that can't be adopted raises ``LookupError`` unwritten.
    """

    content = _content(text, blocks)
    _check_adopt_ts(adopt_ts)
    waits = _Waits(slack, deadline)
    place = _Place(slack, await _resolve(slack, channel, waits), key, thread_ts, waits=waits)
    found, newest = await place.find(since=_ts(since))
    if found is None and adopt_ts is not None:
        found = await place.named(adopt_ts)
    options = {"mrkdwn": mrkdwn, "unfurl_links": unfurl_links, "unfurl_media": unfurl_media}
    return await place.settle(found, content, newest, update=update, options=options)


async def post_thread_once(
    slack: SlackClient,
    channel: str,
    text: str,
    replies: Sequence[str],
    *,
    key: str,
    retired_text: str | None = None,
    since: datetime | None = None,
    deadline: datetime | None = None,
    adopt_ts: str | None = None,
    mrkdwn: bool | None = None,
    unfurl_links: bool | None = None,
    unfurl_media: bool | None = None,
) -> PostedThread:
    """Post ``text`` to ``channel`` (its ID, or its name, as ``resolve_channel`` reads it) with
    ``replies`` in its thread once for ``key``, or bring the message and the replies an earlier
    call posted up to date.

    Each is settled as ``post_once`` settles one with ``update=True``: the message, then each
    reply by its place, edited when it differs and posted when the thread lacks it. So calling
    again finishes a thread a stopped process left partway, and changes only what differs. A
    reply an earlier call posted beyond ``replies`` is edited to ``retired_text`` when given and
    always listed in ``extra``: nothing is deleted, as a slot may allow edits and not deletions.

    Writes are a second apart, as Slack asks, and wait out its rate limits; with ``deadline``, a
    wait that would end past it raises ``SlackDeadlineReached``. A failure raises and leaves
    what was written; call again to go on from there.

    ``adopt_ts`` names a thread's parent posted before these functions, adopted as ``post_once``
    adopts one. In that thread, the replies the slot's own bot posted without write-once metadata
    are adopted too: they take the places after those the key's metadata names, oldest first,
    and each is given its reply's content, or ``retired_text`` beyond them, which ``adopt_ts``
    needs so that every adopted message shows this call's content.
    """

    if isinstance(replies, str):
        raise TypeError("replies is a sequence of texts, not one text.")
    contents = [_content(reply, None) for reply in replies]
    retired = None if retired_text is None else _content(retired_text, None)
    _check_adopt_ts(adopt_ts)
    if adopt_ts is not None and retired is None:
        raise ValueError(
            "adopt_ts needs retired_text: an adopted reply beyond replies is given it, so every "
            "message adopted shows this call's content."
        )
    content = _content(text, None)
    waits = _Waits(slack, deadline)
    channel = await _resolve(slack, channel, waits)
    place = _Place(slack, channel, key, None, waits=waits)
    found, newest = await place.find(since=_ts(since))
    if found is None and adopt_ts is not None:
        found = await place.named(adopt_ts)
    options = {"mrkdwn": mrkdwn, "unfurl_links": unfurl_links, "unfurl_media": unfurl_media}
    posted: dict[int, SlackPost] = {}
    last_reply = None
    # An adoption is unfinished while the named parent carries no key: its replies are written
    # first and the parent last, so once the parent is the key's, no later reply is adopted.
    adopting = found is not None and found.ts == adopt_ts and place.adopted(found)
    if found is not None:
        # Read before the first write, so a thread that can't be read changes nothing.
        replies_of = _Place(slack, channel, key, found.ts, waits=waits, bot=place.bot)
        posted, last_reply = await replies_of.parts(adopting=adopting)
    if adopting:
        assert found is not None
        thread = _Place(slack, channel, key, found.ts, waits=waits, bot=place.bot)
        settled, extra = await _settle_replies(
            thread, posted, contents, retired, last_reply or found.ts, options
        )
        place.wrote = thread.wrote
        message = await place.settle(found, content, newest, update=True, options=options)
    else:
        message = await place.settle(found, content, newest, update=True, options=options)
        thread = _Place(
            slack, channel, key, message.ts, waits=waits, bot=place.bot, wrote=place.wrote
        )
        settled, extra = await _settle_replies(
            thread, posted, contents, retired, last_reply or message.ts, options
        )
    return PostedThread(message, tuple(settled), tuple(extra))


async def _settle_replies(
    thread: _Place,
    posted: Mapping[int, SlackPost],
    contents: Sequence[_Content],
    retired: _Content | None,
    newest: str,
    options: Mapping[str, bool | None],
) -> tuple[list[PostedOnce], list[PostedOnce]]:
    """Each reply settled in its place, then those beyond the list retired or listed."""

    settled = [
        await thread.settle(
            posted.get(part), reply, newest, update=True, options=options, part=part
        )
        for part, reply in enumerate(contents, start=1)
    ]
    extra = []
    for part in sorted(part for part in posted if part > len(contents)):
        beyond = posted[part]
        if retired is None:
            extra.append(
                PostedOnce(
                    PostOutcome.FOUND, thread.channel, beyond.ts, beyond.thread_ts, current=False
                )
            )
        else:
            extra.append(
                await thread.settle(beyond, retired, newest, update=True, options={}, part=part)
            )
    return settled, extra


def _check_adopt_ts(adopt_ts: str | None) -> None:
    if adopt_ts is not None and (not isinstance(adopt_ts, str) or not adopt_ts.strip()):
        raise ValueError("adopt_ts, when given, is the ts of a message posted before.")


class _Waits:
    """One call's waits, with the client's ``sleep`` and ``clock``: each refused when it would
    end past ``deadline``."""

    def __init__(self, slack: SlackClient, deadline: datetime | None) -> None:
        self._sleep = slack._sleep
        self._clock = slack._clock
        self._deadline = None if deadline is None else normalize_utc_datetime(deadline, "deadline")

    async def wait(self, seconds: float, error: SlackError | None) -> None:
        if self._deadline is not None and self._clock() + timedelta(seconds=seconds) > (
            self._deadline
        ):
            raise SlackDeadlineReached(self._deadline, seconds, error)
        await self._sleep(seconds)


@dataclass(frozen=True)
class _Content:
    """What a message shows, and the digest of it its metadata keeps: Slack rewrites a text it
    stores (links, escapes), so its own copy can't be compared with the one sent."""

    text: str
    blocks: list[Any] | None
    digest: str


def _content(text: str, blocks: Iterable[Mapping[str, Any]] | None) -> _Content:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A post's text is a nonblank string.")
    if len(text) > MAX_SINGLE_MESSAGE_CHARACTERS:
        raise ValueError(
            f"A post's text is at most {MAX_SINGLE_MESSAGE_CHARACTERS:,} characters: Slack may "
            "split a longer one, and doesn't edit it. Put the rest in the thread."
        )
    given = None if blocks is None else [thaw_json_value(block) for block in blocks]
    shown = json.dumps([text, given], sort_keys=True, separators=(",", ":"))
    return _Content(text, given, hashlib.sha256(shown.encode()).hexdigest())


class _Place:
    """Where a key's message is or goes: a channel's top level, or one thread of it."""

    def __init__(
        self,
        slack: SlackClient,
        channel: str,
        key: str,
        thread_ts: str | None,
        *,
        waits: _Waits,
        bot: tuple[str, str] | None = None,
        wrote: bool = False,
    ) -> None:
        if not isinstance(channel, str) or not _CONVERSATION_ID.fullmatch(channel):
            raise ValueError(
                f"channel is the channel's ID (C...), which Slack's history is read by: {channel!r}."
            )
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key is a nonblank string naming what must be posted once.")
        if thread_ts is not None and (not isinstance(thread_ts, str) or not thread_ts.strip()):
            raise ValueError("thread_ts, when given, is the ts of the thread's parent message.")
        self._slack = slack
        self._waits = waits
        self._lookup = _Lookup(slack._client, slack.slot, None, wait=waits.wait)
        self._channel = channel
        self._thread_ts = thread_ts
        self._key = hashlib.sha256(_KEY_NAMESPACE + key.encode()).hexdigest()
        #: Who the slot posts as: the message field that says it, and its value.
        self.bot = bot
        #: Whether this call wrote to the channel already, so its next write waits its turn.
        self.wrote = wrote

    async def find(
        self, *, since: str | None, part: int = 0
    ) -> tuple[SlackPost | None, str | None]:
        """The key's message, and the newest ``ts`` read, else ``since``: what a post made next
        comes after, by Slack's own clock."""

        await self._who()
        newest = since
        async for message in self._messages(since):
            newest = _later(newest, message["ts"])
            if self._part(message) == part:
                return self._post(message), newest
        return None, newest

    async def parts(self, *, adopting: bool = False) -> tuple[dict[int, SlackPost], str | None]:
        """The key's replies in the thread by their place, the earliest of each, and the newest
        ``ts`` read. ``adopting``, the slot's own replies without write-once metadata follow,
        oldest first: an adoption stopped partway left those it reached named."""

        found: dict[int, SlackPost] = {}
        adopted: list[SlackPost] = []
        newest = self._thread_ts
        async for message in self._messages(None):
            newest = _later(newest, message["ts"])
            part = self._part(message)
            if part:
                found.setdefault(part, self._post(message))
            elif adopting and self._own(message) and not _write_once(message):
                adopted.append(self._post(message))
        for place, post in enumerate(adopted, start=max(found, default=0) + 1):
            found[place] = post
        return found, newest

    async def named(self, ts: str) -> SlackPost:
        """The message at ``ts`` in this place, to adopt: the slot's own, with no write-once
        metadata, or the key's own already. Else ``LookupError``, nothing written."""

        await self._who()
        query = {
            "channel": self._channel,
            "oldest": ts,
            "latest": ts,
            "inclusive": "true",
            "include_all_metadata": "true",
        }
        if self._thread_ts is None:
            method, what = "conversations.history", f"the message {ts} in {self._channel}"
            query["limit"] = "1"
        else:
            method = "conversations.replies"
            query["ts"] = self._thread_ts
            what = f"the message {ts} in the thread {self._thread_ts} in {self._channel}"
        answer = await self._lookup._get(method, query, what)
        here = [
            message
            for message in answer.get("messages") or []
            if isinstance(message, dict)
            and message.get("ts") == ts
            and (message.get("thread_ts") not in (None, ts)) is (self._thread_ts is not None)
        ]
        if not here:
            raise LookupError(f"Slack doesn't show {what} to adopt; nothing was written.")
        message = here[0]
        if self._part(message) == 0:
            return self._post(message)
        if not self._own(message):
            raise LookupError(
                f"{what} isn't by the slot's own bot, so it can't be adopted; nothing was written."
            )
        if _write_once(message):
            raise LookupError(
                f"{what} is already another key's write-once post; nothing was written."
            )
        return self._post(message)

    async def settle(
        self,
        found: SlackPost | None,
        content: _Content,
        newest: str | None,
        *,
        update: bool,
        options: Mapping[str, bool | None],
        part: int = 0,
    ) -> PostedOnce:
        """``found`` left or brought up to date, or ``content`` posted when it is None."""

        metadata = {
            "event_type": _EVENT_TYPE,
            "event_payload": {"key": self._key, "part": part, "content": content.digest},
        }
        if found is not None:
            # A message to adopt carries none of the key's metadata. What it shows can't be
            # compared with the call's content (Slack rewrites text it stores), so it is given
            # that content whatever ``update`` says.
            adopted = self.adopted(found)
            current = not adopted and (
                found.message["metadata"]["event_payload"].get("content") == content.digest
            )
            outcome = PostOutcome.FOUND
            if (update or adopted) and not current:
                body: dict[str, Any] = {"channel": self._channel, "ts": found.ts}
                body |= {"text": content.text, "metadata": metadata}
                if content.blocks is not None:
                    body["blocks"] = content.blocks
                if adopted:
                    # Slack keeps attachments an edit leaves out; an empty list removes them.
                    body["attachments"] = []
                # Sending the same edit again changes nothing, so a lost answer is just raised.
                await self._write(lambda: self._slack.call("chat.update", body=body))
                outcome = PostOutcome.ADOPTED if adopted else PostOutcome.UPDATED
                current = True
            return PostedOnce(outcome, self._channel, found.ts, found.thread_ts, current)
        try:
            answer = await self._write(
                lambda: self._slack.post_message(
                    self._channel,
                    content.text,
                    thread_ts=self._thread_ts,
                    blocks=content.blocks,
                    metadata=metadata,
                    **options,
                )
            )
        except SlackError as error:
            if not error.ambiguous:
                raise
            landed = await self._landed(newest, part, error)
            return PostedOnce(PostOutcome.CREATED, self._channel, landed.ts, landed.thread_ts)
        return PostedOnce(PostOutcome.CREATED, self._channel, answer["ts"], self._thread_ts)

    async def _landed(self, newest: str | None, part: int, error: SlackError) -> SlackPost:
        """The post whose answer ``error`` lost, read among the messages after ``newest``."""

        try:
            landed, _ = await self.find(since=newest, part=part)
        except (SlackLookupIncomplete, SlackDeadlineReached):
            landed = None
        if landed is None:
            raise SlackPostUnknown(error.result) from error
        return landed

    async def _write(self, send: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        """Slack's answer to ``send``, a second after this call's last write; a rate-limited
        write wasn't made, so it is sent again after the wait Slack names."""

        while True:
            if self.wrote:
                await self._waits.wait(_WRITE_SPACING_SECONDS, None)
            self.wrote = True
            try:
                return await send()
            except SlackError as error:
                if error.code != "too_many_calls" or error.ambiguous or error.retry_after is None:
                    raise
                await self._waits.wait(error.retry_after, error)

    async def _who(self) -> None:
        if self.bot is None:
            me = await self._lookup._get("auth.test", {}, "who the slot posts as")
            # A bot's token names its bot; a person's token only the person.
            self.bot = next(
                ((name, me[own]) for name, own in _AUTHORS if isinstance(me.get(own), str)), None
            )
        if self.bot is None:
            raise SlackLookupIncomplete(
                "Slack's auth.test names neither a bot nor a user, so the slot's own posts can't "
                "be told from others'; nothing was posted."
            )

    async def _messages(self, since: str | None) -> AsyncIterator[dict[str, Any]]:
        """The place's messages after ``since``: a channel's newest first, without the replies
        shown in it, or a thread's replies oldest first, without its parent."""

        query = {"channel": self._channel, "include_all_metadata": "true"}
        if since is not None:
            query["oldest"] = since
        if self._thread_ts is None:
            method, what = "conversations.history", f"the history of {self._channel}"
        else:
            method = "conversations.replies"
            query["ts"] = self._thread_ts
            what = f"the thread {self._thread_ts} in {self._channel}"
        async for message in self._lookup._pages(method, query, "messages", what):
            reply = message.get("thread_ts") not in (None, message["ts"])
            if reply is (self._thread_ts is not None):
                yield message

    def _part(self, message: Mapping[str, Any]) -> int | None:
        """The place in its thread of the key's ``message``; None for any other message. Any app
        in the workspace can read metadata and post its copy, so the author is checked too."""

        metadata = message.get("metadata")
        if not self._own(message) or not isinstance(metadata, dict):
            return None
        payload = metadata.get("event_payload")
        if metadata.get("event_type") != _EVENT_TYPE or not isinstance(payload, dict):
            return None
        part = payload.get("part")
        return part if payload.get("key") == self._key and type(part) is int else None

    @property
    def channel(self) -> str:
        return self._channel

    def adopted(self, found: SlackPost) -> bool:
        """Whether ``found`` is a message to adopt: it carries none of the key's metadata."""

        return self._part(found.message) is None

    def _own(self, message: Mapping[str, Any]) -> bool:
        """Whether the slot's own bot posted ``message``."""

        assert self.bot is not None
        name, own = self.bot
        return message.get(name) == own

    def _post(self, message: Mapping[str, Any]) -> SlackPost:
        return SlackPost(self._channel, message["ts"], self._thread_ts, message)


def _write_once(message: Mapping[str, Any]) -> bool:
    """Whether ``message`` carries these functions' metadata, for any key."""

    metadata = message.get("metadata")
    return isinstance(metadata, dict) and metadata.get("event_type") == _EVENT_TYPE


#: A message's field naming its author, and ``auth.test``'s naming the slot's own.
_AUTHORS = (("bot_id", "bot_id"), ("user", "user_id"))


def _later(one: str | None, other: str) -> str:
    return other if one is None else max(one, other, key=Decimal)


def _ts(moment: datetime | None) -> str | None:
    """``moment`` as Slack writes a ``ts``: seconds since the epoch, six decimal places."""

    if moment is None:
        return None
    if moment.tzinfo is None:
        raise ValueError("since is a timezone-aware time.")
    return f"{moment.timestamp():.6f}"
