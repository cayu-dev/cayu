"""Slack posts that happen once for a key: the lookup, the post, the edit in place, a thread
brought up to date, and what a lost answer leaves."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu.connections import ConnectionCallError, ConnectionResponse
from cayu.connectors import slack
from cayu.connectors.slack.testing import FakeSlack
from cayu.connectors.slack.toolkit import call_metadata
from cayu.tasks import TASK_STEP_NOT_DONE, InMemoryTaskStepStore, TaskStepUnresolved, task_steps

run = asyncio.run
KEY = "acme-digest/2026-12-19"
OLD = datetime(2020, 1, 1, tzinfo=UTC)


class _Losing(FakeSlack):
    """A fake whose next answers to ``method`` are lost after the call took effect."""

    def __init__(
        self, method: str = "chat.postMessage", *, after: int = 0, **settings: Any
    ) -> None:
        super().__init__(**settings)
        self.method, self.after, self.lost = method, after, False

    async def request(self, slot: str, method: str, path: str, **sent: Any) -> ConnectionResponse:
        answer = await super().request(slot, method, path, **sent)
        if path == f"/api/{self.method}" and not self.lost:
            self.after -= 1
            if self.after < 0:
                self.lost = True
                raise ConnectionCallError("No answer.", code="upstream_failed")
        return answer


def _setup(fake: FakeSlack | None = None) -> tuple[FakeSlack, str, slack.SlackClient]:
    # Time stands still but for the waits, so no deadline passes on a slow machine.
    fake = fake or FakeSlack(clock=lambda: 1_800_000_000.0)
    channel = fake.add_channel("digests", "C0DIGESTS").id
    return fake, channel, fake.client()


def _methods(fake: FakeSlack) -> list[str]:
    return [call.api_method for call in fake.requests]


def _texts(fake: FakeSlack, channel: str) -> list[str]:
    return [message["text"] for message in fake.channel(channel).messages]


# --------------------------------------------------------------------- post_once


def test_a_post_is_made_once_for_its_key() -> None:
    fake, channel, client = _setup()
    fake.add_message(channel, "earlier")

    first = run(slack.post_once(client, channel, "Digest", key=KEY, unfurl_links=False))
    again = run(slack.post_once(client, channel, "Digest", key=KEY, unfurl_links=False))
    other = run(slack.post_once(client, channel, "Digest", key="acme-digest/2026-12-20"))

    assert first.outcome is slack.PostOutcome.CREATED
    assert again == slack.PostedOnce(slack.PostOutcome.FOUND, channel, first.ts)
    assert other.outcome == "created" and other.ts != first.ts
    assert [post.ts for post in fake.posts] == [first.ts, other.ts]
    assert fake.posts[0].arguments["unfurl_links"] is False
    # Anyone in the workspace can read a message's metadata: it holds no key, only a digest.
    assert KEY not in str(fake.posts[0].arguments["metadata"])
    assert not fake.unanswered


def test_a_found_post_is_left_unless_asked_to_update_it() -> None:
    fake, channel, client = _setup()
    first = run(slack.post_once(client, channel, "Draft", key=KEY))

    left = run(slack.post_once(client, channel, "Final", key=KEY))
    assert (left.outcome, left.ts, left.current) == (slack.PostOutcome.FOUND, first.ts, False)
    assert _texts(fake, channel) == ["Draft"]

    blocks = [{"type": "divider"}]
    for outcome in (slack.PostOutcome.UPDATED, slack.PostOutcome.FOUND):
        edited = run(slack.post_once(client, channel, "Final", key=KEY, update=True, blocks=blocks))
        assert (edited.outcome, edited.ts, edited.current) == (outcome, first.ts, True)
    [message] = fake.channel(channel).messages
    assert (message["text"], message["blocks"]) == ("Final", blocks)
    # The same text without its blocks is other content.
    run(slack.post_once(client, channel, "Final", key=KEY, update=True))
    assert "blocks" not in message
    assert _methods(fake).count("chat.update") == 2
    assert not fake.unanswered


def test_a_text_slack_rewrote_is_still_current() -> None:
    fake, channel, client = _setup()
    run(slack.post_once(client, channel, "See https://example.com", key=KEY))
    fake.channel(channel).messages[0]["text"] = "See <https://example.com>"

    found = run(slack.post_once(client, channel, "See https://example.com", key=KEY, update=True))

    assert (found.outcome, found.current) == (slack.PostOutcome.FOUND, True)


def test_only_the_slots_own_bots_post_for_the_key_counts() -> None:
    fake, channel, client = _setup()
    ours = run(slack.post_once(client, channel, "Digest", key=KEY))
    [message] = fake.channel(channel).messages
    message["bot_id"] = "B0OTHERAPP"  # another app's copy of the metadata
    fake.add_message(channel, "a tool's", bot_id=fake.bot_id, metadata=call_metadata(KEY))
    broken = {"event_type": "cayu_post_once", "event_payload": "?"}
    fake.add_message(channel, "broken", bot_id=fake.bot_id, metadata=broken)

    assert run(slack.find_post(client, channel, KEY)) is None
    posted = run(slack.post_once(client, channel, "Digest", key=KEY))

    assert posted.outcome is slack.PostOutcome.CREATED and posted.ts != ours.ts


def test_a_persons_token_finds_its_own_posts_by_user() -> None:
    class _Person(FakeSlack):
        async def request(self, *args: Any, **sent: Any) -> ConnectionResponse:
            answer = await super().request(*args, **sent)
            if args[2] != "/api/auth.test":
                return answer
            return ConnectionResponse(
                200, answer.headers, b'{"ok": true, "user_id": "U0CAYUAGENT"}'
            )

    _, channel, client = _setup(_Person())
    first = run(slack.post_once(client, channel, "hi", key=KEY))
    assert run(slack.post_once(client, channel, "hi", key=KEY)).ts == first.ts


def test_a_post_in_a_thread_is_looked_for_in_that_thread() -> None:
    _, channel, client = _setup()
    parent = run(slack.post_once(client, channel, "Parent", key=KEY))

    reply = run(slack.post_once(client, channel, "Reply", key=KEY, thread_ts=parent.ts))
    again = run(slack.post_once(client, channel, "Reply", key=KEY, thread_ts=parent.ts))
    found = run(slack.find_post(client, channel, KEY, thread_ts=parent.ts))
    top = run(slack.find_post(client, channel, KEY))

    assert (reply.outcome, reply.thread_ts) == (slack.PostOutcome.CREATED, parent.ts)
    assert (again.outcome, again.ts) == (slack.PostOutcome.FOUND, reply.ts)
    assert found is not None and (found.ts, found.thread_ts) == (reply.ts, parent.ts)
    assert found.message["text"] == "Reply"
    assert top is not None and (top.ts, top.thread_ts) == (parent.ts, None)


def test_a_post_past_the_first_page_is_found_and_since_bounds_the_read() -> None:
    fake, channel, client = _setup()
    first = run(slack.post_once(client, channel, "Digest", key=KEY))
    for number in range(slack.MAX_PAGE_SIZE + 1):
        fake.add_message(channel, f"chat {number}")

    found = run(slack.find_post(client, channel, KEY, since=OLD))
    assert found is not None and found.ts == first.ts
    assert _methods(fake)[-2:] == ["conversations.history"] * 2
    assert fake.requests[-1].query["oldest"] == "1577836800.000000"

    later = datetime.fromtimestamp(float(fake.channel(channel).messages[-1]["ts"]) + 1, UTC)
    assert run(slack.find_post(client, channel, KEY, since=later)) is None


@pytest.mark.parametrize(
    ("arguments", "words"),
    [
        ({"channel": " "}, "channel is"),
        ({"key": " "}, "key is"),
        ({"text": ""}, "text is"),
        ({"text": "x" * (slack.MAX_SINGLE_MESSAGE_CHARACTERS + 1)}, "at most 4,000"),
        ({"thread_ts": ""}, "thread_ts, when given"),
        ({"since": datetime(2026, 1, 1)}, "timezone-aware"),
    ],
)
def test_a_post_that_cant_be_kept_to_one_is_refused_unsent(
    arguments: dict[str, Any], words: str
) -> None:
    fake, channel, client = _setup()
    with pytest.raises(ValueError, match=words):
        run(slack.post_once(client, **{"channel": channel, "text": "x", "key": KEY, **arguments}))
    assert fake.requests == []


# ------------------------------------------------------------- failures and retries


def test_a_lookup_that_cant_read_everything_posts_nothing() -> None:
    fake, channel, client = _setup()
    fake.fail("conversations.history", error="not_in_channel")

    with pytest.raises(slack.SlackLookupIncomplete, match="not_in_channel") as raised:
        run(slack.post_once(client, channel, "Digest", key=KEY))

    assert raised.value.error is not None
    assert raised.value.error.slack_error == "not_in_channel"
    assert "receipt" not in str(raised.value)
    assert fake.posts == []


def test_a_post_whose_answer_was_lost_is_found_not_sent_again() -> None:
    fake, channel, client = _setup(_Losing())
    fake.add_message(channel, "earlier")
    newest = fake.channel(channel).messages[-1]["ts"]

    posted = run(slack.post_once(client, channel, "Digest", key=KEY))

    assert posted.outcome is slack.PostOutcome.CREATED
    assert [post.ts for post in fake.posts] == [posted.ts]
    # Only what came after the first look is read again, by Slack's own clock.
    assert fake.requests[-1].query["oldest"] == newest


def test_a_post_slack_doesnt_show_after_a_lost_answer_is_the_callers_to_settle() -> None:
    fake, channel, client = _setup()
    fake.refuse("upstream_failed", "chat.postMessage")

    with pytest.raises(slack.SlackPostUnknown) as raised:
        run(slack.post_once(client, channel, "Digest", key=KEY))
    assert raised.value.ambiguous and raised.value.code == "upstream_failed"
    assert _methods(fake).count("chat.postMessage") == 1

    # Calling again is the caller's choice: it looks first, then posts.
    assert run(slack.post_once(client, channel, "Digest", key=KEY)).outcome == "created"
    assert len(fake.posts) == 1


def test_a_lost_answer_and_a_failed_second_look_leave_the_post_unknown() -> None:
    fake, channel, client = _setup()
    fake.refuse("upstream_failed", "chat.postMessage")
    real = fake.request

    async def request(slot: str, method: str, path: str, **sent: Any) -> ConnectionResponse:
        if path == "/api/chat.postMessage":
            fake.fail("conversations.history", status=502)
        return await real(slot, method, path, **sent)

    fake.request = request  # type: ignore[method-assign]
    with pytest.raises(slack.SlackPostUnknown):
        run(slack.post_once(client, channel, "Digest", key=KEY))


def test_a_refused_post_is_raised_as_it_is() -> None:
    fake, channel, client = _setup()
    fake.fail("chat.postMessage", error="is_archived")
    with pytest.raises(slack.SlackError, match="is_archived") as refused:
        run(slack.post_once(client, channel, "Digest", key=KEY))
    assert not isinstance(refused.value, slack.SlackPostUnknown)


LIMITED = {"error": "ratelimited", "status": 429}


def test_rate_limits_are_waited_out() -> None:
    fake, channel, client = _setup()
    started = fake.now()
    # Longer than any wait the runtime's own reconciler would give it.
    fake.fail("conversations.history", headers={"retry-after": "900"}, **LIMITED)
    fake.fail("chat.postMessage", headers={"retry-after": "30"}, **LIMITED)

    assert run(slack.post_once(client, channel, "Digest", key=KEY)).outcome == "created"
    # The read's wait, the post's, and the second between the post's two tries.
    assert fake.waits == [900.0, 30.0, 1.0]
    assert fake.now() - started >= timedelta(seconds=931)
    assert len(fake.posts) == 1

    fake.fail("chat.postMessage", **LIMITED)
    with pytest.raises(slack.SlackError) as unnamed:
        run(slack.post_once(client, channel, "Other", key="other"))
    assert unnamed.value.code == "too_many_calls"


def test_a_lost_edit_is_raised_and_the_next_call_settles_it() -> None:
    fake, channel, client = _setup(_Losing("chat.update"))
    run(slack.post_once(client, channel, "Draft", key=KEY))

    with pytest.raises(slack.SlackError) as lost:
        run(slack.post_once(client, channel, "Final", key=KEY, update=True))
    assert lost.value.ambiguous

    settled = run(slack.post_once(client, channel, "Final", key=KEY, update=True))
    assert (settled.outcome, settled.current) == (slack.PostOutcome.FOUND, True)
    assert _texts(fake, channel) == ["Final"]


def test_a_task_step_settles_a_lost_post_with_the_lookup() -> None:
    async def steps(fake: FakeSlack) -> None:
        channel = fake.add_channel("digests").id
        client = fake.client()
        kept = task_steps(InMemoryTaskStepStore(), "task-1")

        async def post(_: Any) -> str:
            return (await slack.post_once(client, channel, "Digest", key=KEY)).ts

        async def look(_: Any) -> str:
            found = await slack.find_post(client, channel, KEY)
            if found is None:
                raise LookupError("Slack doesn't show the post; a person decides.")
            return found.ts

        async def look_then_post(claim: Any) -> Any:
            try:
                return await look(claim)
            except LookupError:
                return TASK_STEP_NOT_DONE

        fake.refuse("upstream_failed", "chat.postMessage")
        with pytest.raises(slack.SlackPostUnknown):
            await kept.act_once("post", post, reconcile=look)
        with pytest.raises(TaskStepUnresolved):
            await kept.act_once("post", post, reconcile=look)
        assert fake.posts == []
        ts = await kept.act_once("post", post, reconcile=look_then_post)
        assert [sent.ts for sent in fake.posts] == [ts]

    run(steps(FakeSlack()))


# --------------------------------------------------------------- post_thread_once


def _thread(client: slack.SlackClient, channel: str, *texts: str, **settings: Any) -> Any:
    text, *replies = texts
    return run(slack.post_thread_once(client, channel, text, replies, key=KEY, **settings))


def test_a_thread_is_posted_once_a_second_apart() -> None:
    fake, channel, client = _setup()

    posted = _thread(client, channel, "Day", "one", "two", mrkdwn=True)

    assert posted.message.outcome == "created"
    assert [reply.outcome for reply in posted.replies] == ["created", "created"]
    assert {reply.thread_ts for reply in posted.replies} == {posted.message.ts}
    assert fake.waits == [1.0, 1.0]
    assert [post.arguments["mrkdwn"] for post in fake.posts] == [True] * 3
    again = _thread(client, channel, "Day", "one", "two", mrkdwn=True)
    assert [again.message.ts, *(reply.ts for reply in again.replies)] == [
        post.ts for post in fake.posts
    ]
    assert len(fake.posts) == 3 and "chat.update" not in _methods(fake)


def test_a_thread_is_brought_up_to_date_in_place() -> None:
    fake, channel, client = _setup()
    first = _thread(client, channel, "Day", "one", "two", "three")
    fake.add_message(channel, "a person's reply", thread_ts=first.message.ts)

    shorter = _thread(client, channel, "Day, again", "one", "2", retired_text="_Gone._")

    assert shorter.message.outcome == "updated" and shorter.message.ts == first.message.ts
    assert [reply.outcome for reply in shorter.replies] == ["found", "updated"]
    assert [(gone.outcome, gone.ts) for gone in shorter.extra] == [("updated", first.replies[2].ts)]
    assert _texts(fake, channel) == ["Day, again", "one", "2", "_Gone._", "a person's reply"]

    same = _thread(client, channel, "Day, again", "one", "2", retired_text="_Gone._")
    assert [gone.outcome for gone in same.extra] == ["found"]
    # Without a text for them, extra replies are reported as they are.
    [left] = _thread(client, channel, "Day, again", "one", "2").extra
    assert (left.outcome, left.ts, left.current) == ("found", first.replies[2].ts, False)

    longer = _thread(client, channel, "Day, again", "one", "2", "3", "4")
    assert [reply.outcome for reply in longer.replies] == ["found", "found", "updated", "created"]
    assert longer.replies[2].ts == first.replies[2].ts and longer.extra == ()
    assert _texts(fake, channel)[-1] == "4"


def test_a_thread_a_stopped_process_left_is_finished() -> None:
    fake, channel, client = _setup()
    fake.add_message(channel, "chat")
    real = fake.request

    async def request(slot: str, method: str, path: str, **sent: Any) -> ConnectionResponse:
        if path == "/api/chat.postMessage" and len(fake.posts) == 2:
            raise RuntimeError("the worker died")
        return await real(slot, method, path, **sent)

    fake.request = request  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        _thread(client, channel, "Day", "one", "two")
    fake.request = real  # type: ignore[method-assign]
    finished = _thread(client, channel, "Day", "one", "two")

    assert finished.message.outcome == "found"
    assert [reply.outcome for reply in finished.replies] == ["found", "created"]
    assert _texts(fake, channel) == ["chat", "Day", "one", "two"]


def test_a_thread_that_cant_be_read_leaves_the_message_as_it_was() -> None:
    fake, channel, client = _setup()
    _thread(client, channel, "Day", "one")
    fake.fail("conversations.replies", error="missing_scope")

    with pytest.raises(slack.SlackLookupIncomplete, match="missing_scope"):
        _thread(client, channel, "Day, again", "1")

    assert _texts(fake, channel) == ["Day", "one"]


@pytest.mark.parametrize("after", [0, 1, 2])
def test_a_lost_answer_in_a_thread_is_found(after: int) -> None:
    fake, channel, client = _setup(_Losing(after=after))

    posted = _thread(client, channel, "Day", "one", "two")

    assert [posted.message.ts, *(reply.ts for reply in posted.replies)] == [
        post.ts for post in fake.posts
    ]
    assert _texts(fake, channel) == ["Day", "one", "two"]


def test_a_thread_refuses_a_bad_reply_before_posting_anything() -> None:
    fake, channel, client = _setup()
    with pytest.raises(TypeError, match="sequence of texts"):
        run(slack.post_thread_once(client, channel, "Day", "one", key=KEY))
    with pytest.raises(ValueError, match="nonblank"):
        _thread(client, channel, "Day", "one", " ")
    assert fake.requests == []


# ------------------------------------------------------------------- channel names


def test_a_channel_is_named_by_its_id_or_its_name() -> None:
    fake, channel, client = _setup()
    fake.add_channel("other")

    posted = run(slack.post_once(client, "#digests", "Digest", key=KEY))

    assert posted.channel == channel and fake.posts[0].channel == channel
    assert run(slack.find_post(client, "digests", KEY)).ts == posted.ts
    thread = _thread(client, "digests", "Day", "one")
    assert thread.message.channel == channel
    # An ID is used as it is, with no list read.
    assert run(slack.resolve_channel(client, channel)) == channel
    listed = [call.query for call in fake.requests if call.api_method == "conversations.list"]
    assert len(listed) == 3
    assert all(query["types"] == "public_channel" for query in listed)
    assert all(query["exclude_archived"] == "true" for query in listed)


def test_a_name_is_found_past_the_first_page_and_among_private_channels() -> None:
    fake = FakeSlack()
    for number in range(205):
        fake.add_channel(f"team-{number}")
    secret = fake.add_channel("secret", private=True)
    client = fake.client()

    assert run(slack.resolve_channel(client, "team-204")) == fake.channel("#team-204").id
    assert run(slack.resolve_channel(client, "#secret")) == secret.id
    types = [call.query["types"] for call in fake.requests]
    assert types == ["public_channel"] * 2 + ["public_channel"] * 2 + ["private_channel"]


def test_an_unknown_or_archived_name_is_a_lookup_error_and_nothing_is_posted() -> None:
    fake = FakeSlack()
    fake.add_channel("old-digests", archived=True)
    client = fake.client()

    with pytest.raises(LookupError, match="#old-digests"):
        run(slack.post_once(client, "#old-digests", "Digest", key=KEY))
    assert not fake.posts


def test_a_private_name_without_groups_read_says_what_it_needs() -> None:
    class _NoGroupsRead(FakeSlack):
        async def request(self, slot: str, method: str, path: str, **sent: Any) -> Any:
            if (sent.get("query") or {}).get("types") == "private_channel":
                self.fail("conversations.list", error="missing_scope")
            return await super().request(slot, method, path, **sent)

    fake = _NoGroupsRead()
    fake.add_channel("secret", private=True)

    with pytest.raises(LookupError, match="groups:read") as missing:
        run(slack.post_once(fake.client(), "#secret", "Digest", key=KEY))
    assert isinstance(missing.value.__cause__, slack.SlackLookupIncomplete)
    assert not fake.posts


def test_a_private_list_that_fails_otherwise_is_incomplete_not_unknown() -> None:
    class _PrivateDown(FakeSlack):
        async def request(self, slot: str, method: str, path: str, **sent: Any) -> Any:
            if (sent.get("query") or {}).get("types") == "private_channel":
                self.fail("conversations.list", error="internal_error")
            return await super().request(slot, method, path, **sent)

    fake = _PrivateDown()
    fake.add_channel("secret", private=True)

    with pytest.raises(slack.SlackLookupIncomplete, match="internal_error"):
        run(slack.post_once(fake.client(), "#secret", "Digest", key=KEY))
    assert not fake.posts


def test_a_list_that_cant_be_read_raises_and_posts_nothing() -> None:
    fake, _, client = _setup()
    fake.fail("conversations.list", error="missing_scope")

    with pytest.raises(slack.SlackLookupIncomplete, match="missing_scope"):
        run(slack.post_once(client, "#digests", "Digest", key=KEY))
    assert not fake.posts


def test_a_blank_channel_is_refused_unsent() -> None:
    fake, _, client = _setup()
    with pytest.raises(ValueError, match="channel"):
        run(slack.resolve_channel(client, " "))
    assert not fake.requests


# ---------------------------------------------------------------------- waits


def test_a_wait_past_the_deadline_stops_before_the_write() -> None:
    fake, channel, client = _setup()
    deadline = fake.now() + timedelta(seconds=60)
    fake.fail("chat.postMessage", headers={"retry-after": "120"}, **LIMITED)

    with pytest.raises(slack.SlackDeadlineReached) as stopped:
        run(slack.post_once(client, channel, "Digest", key=KEY, deadline=deadline))
    assert stopped.value.wait == 120 and stopped.value.deadline == deadline
    assert stopped.value.error is not None and stopped.value.error.code == "too_many_calls"
    assert not fake.posts and not fake.waits
    # Called again once Slack allows it, it looks first and posts.
    assert run(slack.post_once(client, channel, "Digest", key=KEY)).outcome == "created"


def test_a_wait_within_the_deadline_is_waited() -> None:
    fake, channel, client = _setup()
    deadline = fake.now() + timedelta(seconds=60)
    fake.fail("conversations.history", headers={"retry-after": "20"}, **LIMITED)
    fake.fail("chat.postMessage", headers={"retry-after": "30"}, **LIMITED)

    posted = run(slack.post_once(client, channel, "Digest", key=KEY, deadline=deadline))

    assert posted.outcome == "created" and fake.waits == [20.0, 30.0, 1.0]


def test_a_lookup_past_the_deadline_raises_and_reads_no_further() -> None:
    fake, channel, client = _setup()
    run(slack.post_once(client, channel, "Digest", key=KEY))
    fake.fail("conversations.history", headers={"retry-after": "900"}, **LIMITED)
    deadline = fake.now() + timedelta(minutes=5)

    with pytest.raises(slack.SlackDeadlineReached):
        run(slack.find_post(client, channel, KEY, deadline=deadline))
    assert run(slack.find_post(client, channel, KEY)) is not None


def test_a_thread_stops_at_the_deadline_and_the_next_call_finishes_it() -> None:
    fake, channel, client = _setup()
    # Each write is a second after the last, so the second reply's would end past this.
    deadline = fake.now() + timedelta(seconds=1.5)

    with pytest.raises(slack.SlackDeadlineReached) as stopped:
        _thread(client, channel, "Day", "one", "two", deadline=deadline)
    assert stopped.value.error is None and stopped.value.wait == 1.0
    assert _texts(fake, channel) == ["Day", "one"]

    finished = _thread(client, channel, "Day", "one", "two")
    assert [reply.outcome for reply in finished.replies] == ["found", "created"]
    assert _texts(fake, channel) == ["Day", "one", "two"]


def test_a_deadline_is_an_aware_time() -> None:
    fake, channel, client = _setup()
    with pytest.raises(ValueError, match="timezone-aware"):
        run(slack.post_once(client, channel, "Digest", key=KEY, deadline=datetime(2030, 1, 1)))
    assert not fake.requests


def test_a_lost_answer_whose_second_look_reaches_the_deadline_is_unknown() -> None:
    class _LosingThenLimited(_Losing):
        async def request(self, slot: str, method: str, path: str, **sent: Any) -> Any:
            try:
                return await super().request(slot, method, path, **sent)
            except ConnectionCallError:
                # The look for the lost post is rate-limited past the deadline.
                self.fail("conversations.history", headers={"retry-after": "120"}, **LIMITED)
                raise

    fake, channel, client = _setup(_LosingThenLimited())
    deadline = fake.now() + timedelta(seconds=60)

    with pytest.raises(slack.SlackPostUnknown):
        run(slack.post_once(client, channel, "Digest", key=KEY, deadline=deadline))
    assert len(fake.posts) == 1
    # It did land, so the next call finds it rather than posting again.
    assert run(slack.post_once(client, channel, "Digest", key=KEY)).outcome == "found"


def test_clearing_the_fakes_waits_keeps_its_time() -> None:
    fake, channel, client = _setup()
    deadline = fake.now() + timedelta(seconds=15)
    fake.fail("conversations.history", headers={"retry-after": "10"}, **LIMITED)
    run(slack.find_post(client, channel, KEY, deadline=deadline))
    fake.waits.clear()

    fake.fail("conversations.history", headers={"retry-after": "10"}, **LIMITED)
    with pytest.raises(slack.SlackDeadlineReached):
        run(slack.find_post(client, channel, KEY, deadline=deadline))
    assert not fake.waits


def test_a_slack_client_waits_with_the_sleep_and_clock_it_is_given() -> None:
    fake = FakeSlack()
    channel = fake.add_channel("digests", "C0DIGESTS").id
    slept: list[float] = []
    now = datetime(2030, 1, 1, tzinfo=UTC)

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    client = slack.SlackClient(fake, clock=lambda: now, sleep=sleep)
    fake.fail("chat.postMessage", headers={"retry-after": "5"}, **LIMITED)
    run(slack.post_once(client, channel, "Digest", key=KEY, deadline=now + timedelta(seconds=5)))
    assert slept == [5.0, 1.0] and not fake.waits
    fake.fail("chat.postMessage", headers={"retry-after": "6"}, **LIMITED)
    with pytest.raises(slack.SlackDeadlineReached):
        run(
            slack.post_once(
                client, channel, "Other", key="other", deadline=now + timedelta(seconds=5)
            )
        )


# ---------------------------------------------------------------------- adopt

OLD_TAG = {"event_type": "acme_daily", "event_payload": {"day": "2026-12-19"}}


def _by_bot(fake: FakeSlack, channel: str, text: str, **fields: Any) -> dict[str, Any]:
    return fake.add_message(
        channel, text, user=fake.user_id, bot_id=fake.bot_id, metadata=OLD_TAG, **fields
    )


def _old_thread(fake: FakeSlack, channel: str, *replies: str) -> str:
    old = _by_bot(fake, channel, "Day, the old way")
    for text in replies:
        _by_bot(fake, channel, text, thread_ts=old["ts"])
    return old["ts"]


def test_a_message_posted_before_is_adopted_not_posted_again() -> None:
    fake, channel, client = _setup()
    old = _by_bot(fake, channel, "Digest, the old way", attachments=[{"text": "Old details"}])

    adopted = run(slack.post_once(client, channel, "Digest", key=KEY, adopt_ts=old["ts"]))

    assert adopted.outcome == "adopted" and adopted.ts == old["ts"] and adopted.current
    assert not fake.posts and _texts(fake, channel) == ["Digest"]
    [message] = fake.channel(channel).messages
    assert "attachments" not in message
    # From then on the key finds it, with adopt_ts or without.
    assert run(slack.find_post(client, channel, KEY)).ts == old["ts"]
    again = run(slack.post_once(client, channel, "Digest", key=KEY, adopt_ts=old["ts"]))
    assert again.outcome == "found" and "chat.update" in _methods(fake)
    assert _methods(fake).count("chat.update") == 1


def test_only_the_slots_own_unkeyed_message_is_adopted() -> None:
    fake, channel, client = _setup()
    persons = fake.add_message(channel, "A person's")
    others = fake.add_message(channel, "Another app's", bot_id="B0OTHER")
    another_key = run(slack.post_once(client, channel, "Other", key="acme-other"))

    for ts, words in (
        (persons["ts"], "slot's own"),
        (others["ts"], "slot's own"),
        (another_key.ts, "another key"),
        ("1.000001", "doesn't show"),
    ):
        with pytest.raises(LookupError, match=words):
            run(slack.post_once(client, channel, "Digest", key=KEY, adopt_ts=ts))
    assert len(fake.posts) == 1 and "chat.update" not in _methods(fake)


def test_a_message_carrying_the_key_wins_over_the_one_named() -> None:
    fake, channel, client = _setup()
    first = run(slack.post_once(client, channel, "Digest", key=KEY))
    old = _by_bot(fake, channel, "Posted the old way after")

    found = run(slack.post_once(client, channel, "Digest", key=KEY, adopt_ts=old["ts"]))

    assert found.outcome == "found" and found.ts == first.ts
    assert fake.channel(channel).message(old["ts"])["text"] == "Posted the old way after"


def test_a_reply_posted_before_is_adopted_in_its_thread() -> None:
    fake, channel, client = _setup()
    parent = _old_thread(fake, channel, "one, old")
    reply = fake.channel(channel).messages[-1]

    adopted = run(
        slack.post_once(client, channel, "one", key=KEY, thread_ts=parent, adopt_ts=reply["ts"])
    )

    assert adopted.outcome == "adopted" and adopted.thread_ts == parent
    with pytest.raises(LookupError):
        # A thread's parent isn't one of its replies.
        run(slack.post_once(client, channel, "x", key="acme-x", thread_ts=parent, adopt_ts=parent))


def test_a_thread_posted_before_is_adopted_with_its_replies() -> None:
    fake, channel, client = _setup()
    parent = _old_thread(fake, channel, "one, old", "two, old", "three, old")
    fake.add_message(channel, "A person's reply", thread_ts=parent)
    fake.add_message(channel, "Another app's", thread_ts=parent, bot_id="B0OTHER")

    posted = _thread(client, channel, "Day", "one", "two", adopt_ts=parent, retired_text="Retired")

    assert posted.message.outcome == "adopted" and posted.message.ts == parent
    assert [reply.outcome for reply in posted.replies] == ["adopted", "adopted"]
    assert [extra.outcome for extra in posted.extra] == ["adopted"]
    assert not fake.posts
    assert _texts(fake, channel) == [
        "Day",
        "one",
        "two",
        "Retired",
        "A person's reply",
        "Another app's",
    ]
    # Without adopt_ts it is found whole; the list growing back edits, never posts again.
    grown = _thread(client, channel, "Day", "one", "two", "three", retired_text="Retired")
    assert [reply.outcome for reply in grown.replies] == ["found", "found", "updated"]
    assert not fake.posts and not grown.extra


def test_an_adoption_stopped_partway_is_finished_in_order() -> None:
    fake, channel, client = _setup(_Losing("chat.update", after=2))
    parent = _old_thread(fake, channel, "one, old", "two, old", "three, old")

    with pytest.raises(slack.SlackError):
        _thread(client, channel, "Day", "one", "two", "three", adopt_ts=parent, retired_text="-")
    # The replies go first: two were adopted, and the third's answer was lost.
    assert _texts(fake, channel) == ["Day, the old way", "one", "two", "three"]
    finished = _thread(
        client, channel, "Day", "one", "two", "three", adopt_ts=parent, retired_text="-"
    )

    assert finished.message.outcome == "adopted"
    assert [reply.outcome for reply in finished.replies] == ["found", "found", "found"]
    assert _texts(fake, channel) == ["Day", "one", "two", "three"] and not fake.posts


def test_a_finished_adoption_takes_no_later_reply() -> None:
    fake, channel, client = _setup()
    parent = _old_thread(fake, channel, "one, old")
    _thread(client, channel, "Day", "one", adopt_ts=parent, retired_text="Retired")
    fake.add_message(
        channel,
        "An answer by the same bot",
        thread_ts=parent,
        user=fake.user_id,
        bot_id=fake.bot_id,
    )

    again = _thread(client, channel, "Day", "one", adopt_ts=parent, retired_text="Retired")

    assert again.message.outcome == "found" and not again.extra
    assert _texts(fake, channel) == ["Day", "one", "An answer by the same bot"]


def test_adopting_a_thread_needs_retired_text_and_a_ts() -> None:
    fake, channel, client = _setup()
    parent = _old_thread(fake, channel, "one, old")
    with pytest.raises(ValueError, match="retired_text"):
        _thread(client, channel, "Day", "one", adopt_ts=parent)
    with pytest.raises(ValueError, match="adopt_ts"):
        run(slack.post_once(client, channel, "Digest", key=KEY, adopt_ts=" "))
    assert not fake.requests


def test_a_deadline_bounds_the_channel_list_read() -> None:
    fake, _, client = _setup()
    deadline = fake.now() + timedelta(seconds=60)
    fake.fail("conversations.list", headers={"retry-after": "120"}, **LIMITED)

    with pytest.raises(slack.SlackDeadlineReached):
        run(slack.post_once(client, "#digests", "Digest", key=KEY, deadline=deadline))
    assert not fake.posts and not fake.waits
    fake.fail("conversations.list", headers={"retry-after": "20"}, **LIMITED)
    run(slack.resolve_channel(client, "#digests", deadline=deadline))
    assert fake.waits == [20.0]


def test_a_message_is_adopted_in_a_channel_named_by_name_within_a_deadline() -> None:
    fake, channel, client = _setup()
    old = _by_bot(fake, channel, "Digest, the old way")
    deadline = fake.now() + timedelta(seconds=60)

    adopted = run(
        slack.post_once(
            client, "#digests", "Digest", key=KEY, adopt_ts=old["ts"], deadline=deadline
        )
    )

    assert adopted.outcome == "adopted" and adopted.channel == channel and not fake.posts
