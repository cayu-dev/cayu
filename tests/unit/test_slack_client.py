"""Slack from an Agent's own code: ``SlackClient`` through a slot, the local token fallback, and
the fake Slack an application's tests import."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from cayu.connections import CloudConnectionBroker, ConnectionResponse, LocalConnections
from cayu.connectors import slack
from cayu.connectors.slack.testing import Call, FakeSlack, Post, reply
from cayu.tools.base import ToolResult

run = asyncio.run
BROKER = {
    "CAYU_CONNECTIONS_URL": "https://cloud.example/v1/agent-connections",
    "CAYU_CONNECTIONS_TOKEN": "cayu_conn_x",
}


def _general(fake: FakeSlack) -> str:
    return fake.add_channel("general", "C0GENERAL").id


# ------------------------------------------------------------------ SlackClient


def test_post_message_passes_its_formatting_through_and_answers_slacks_post() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    client = slack.SlackClient(fake)

    answer = run(
        client.post_message(
            "#general",
            "*Digest* <https://example.com|link>",
            mrkdwn=True,
            unfurl_links=False,
            unfurl_media=False,
            blocks=[{"type": "section", "text": {"type": "mrkdwn", "text": "*Digest*"}}],
            metadata={"event_type": "digest", "event_payload": {"day": "2026-12-16"}},
        )
    )

    assert answer["ok"] is True
    assert answer["channel"] == channel
    [sent] = fake.requests
    assert (sent.method, sent.api_method) == ("POST", "chat.postMessage")
    assert sent.headers["content-type"] == "application/json; charset=utf-8"
    assert sent.json() == {
        "channel": "#general",
        "text": "*Digest* <https://example.com|link>",
        "mrkdwn": True,
        "unfurl_links": False,
        "unfurl_media": False,
        "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": "*Digest*"}}],
        "metadata": {"event_type": "digest", "event_payload": {"day": "2026-12-16"}},
    }
    [post] = fake.posts
    assert post == Post(channel, answer["ts"], sent.json()["text"], None, sent.json())
    assert not fake.unanswered


def test_post_message_sends_only_what_it_was_given() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    parent = fake.add_message(channel, "Release today?")
    client = fake.client()

    answer = run(client.post_message(channel, "Yes", thread_ts=parent["ts"]))

    assert fake.requests[0].json() == {"channel": channel, "text": "Yes", "thread_ts": parent["ts"]}
    assert answer["message"]["thread_ts"] == parent["ts"]
    assert fake.posts[0].thread_ts == parent["ts"]
    assert parent["reply_count"] == 1


@pytest.mark.parametrize(
    ("arguments", "words"),
    [
        ({"channel": " ", "text": "x"}, "channel must be"),
        ({"channel": "C1", "text": ""}, "text must be"),
        ({"channel": "C1", "text": "x" * (slack.MAX_MESSAGE_CHARACTERS + 1)}, "at most"),
        ({"channel": "C1", "text": "x", "thread_ts": ""}, "thread_ts must be"),
        ({"channel": "C1", "text": "x", "mrkdwn": "false"}, "mrkdwn, when given"),
        ({"channel": "C1", "text": "x", "unfurl_links": 0}, "unfurl_links, when given"),
        ({"channel": "C1", "text": "x", "blocks": "[]"}, "blocks, when given"),
        ({"channel": "C1", "text": "x", "blocks": [["section"]]}, "blocks, when given"),
        ({"channel": "C1", "text": "x", "blocks": []}, "nonempty list"),
        ({"channel": "C1", "text": "x", "blocks": {"type": "section"}}, "blocks, when given"),
        ({"channel": "C1", "text": "x", "blocks": [{}]}, "each with a type"),
        ({"channel": "C1", "text": "x", "blocks": [{"type": " "}]}, "each with a type"),
        ({"channel": "C1", "text": "x", "metadata": {"event_payload": {}}}, "metadata"),
        ({"channel": "C1", "text": "x", "metadata": {"event_type": "x"}}, "event_payload"),
    ],
)
def test_post_message_refuses_what_slack_would_before_sending(
    arguments: dict[str, Any], words: str
) -> None:
    fake = FakeSlack()
    with pytest.raises(ValueError, match=words):
        run(fake.client().post_message(**arguments))
    assert fake.requests == []


def test_post_message_takes_blocks_from_any_iterable() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    blocks = ({"type": "divider"} for _ in range(2))

    run(fake.client().post_message(channel, "x", blocks=blocks))

    assert fake.requests[0].json()["blocks"] == [{"type": "divider"}, {"type": "divider"}]


def test_post_message_sends_cayus_frozen_json() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    payload = ToolResult(structured={"count": 3, "items": ["a"]}).structured
    block = ToolResult(structured={"type": "divider"}).structured
    assert payload is not None and block is not None

    run(
        fake.client().post_message(
            channel, "x", blocks=[block], metadata={"event_type": "d", "event_payload": payload}
        )
    )
    run(
        fake.client().call(
            "chat.postMessage",
            body=ToolResult(structured={"channel": channel, "text": "y"}).structured,
        )
    )

    sent = fake.requests[0].json()
    assert sent["metadata"]["event_payload"] == {"count": 3, "items": ["a"]}
    assert sent["blocks"] == [{"type": "divider"}]
    assert fake.requests[1].json() == {"channel": channel, "text": "y"}


@pytest.mark.parametrize(
    ("method", "arguments", "words"),
    [
        ("../auth.revoke", {}, "method is"),
        ("chat.postMessage?as_user=1", {}, "method is"),
        ("chat", {}, "method is"),
        ("chat.postMessage", {"query": {"a": "b"}, "body": {"c": "d"}}, "not both"),
        ("conversations.history", {"query": {"limit": 5}}, "text"),
    ],
)
def test_call_refuses_what_isnt_a_method_call_before_sending(
    method: str, arguments: dict[str, Any], words: str
) -> None:
    fake = FakeSlack()
    with pytest.raises(ValueError, match=words):
        run(fake.client().call(method, **arguments))
    assert fake.requests == []


def test_the_fake_reads_a_list_of_one_query_value_as_that_value_and_refuses_repeats() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    for text in ("first", "second"):
        fake.add_message(channel, text)

    def history(limit: Any) -> int:
        answer = run(
            fake.request(
                fake.slot,
                "GET",
                "/api/conversations.history",
                query={"channel": [channel], "limit": limit},
            )
        )
        return len(json.loads(answer.body)["messages"])

    assert (history(1), history([1]), history([])) == (1, 1, 2)
    assert [call.query for call in fake.requests] == [
        {"channel": channel, "limit": "1"},
        {"channel": channel, "limit": "1"},
        {"channel": channel},
    ]
    with pytest.raises(NotImplementedError, match="one value a name"):
        history([1, 2])
    assert fake.unanswered == [fake.requests[-1]]


def test_call_reads_with_a_query_and_writes_with_a_json_body() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    fake.add_message(channel, "hello")
    client = fake.client()

    answer = run(client.call("conversations.history", query={"channel": channel, "limit": "5"}))

    assert [message["text"] for message in answer["messages"]] == ["hello"]
    assert fake.requests[0].method == "GET"
    assert fake.requests[0].query == {"channel": channel, "limit": "5"}
    run(client.call("chat.postMessage", body={"channel": channel, "text": "hi"}))
    assert fake.requests[1].method == "POST"


def test_slack_refusals_and_failures_raise_slack_error_with_their_details() -> None:
    fake = FakeSlack()
    client = fake.client()

    with pytest.raises(slack.SlackError) as refused:
        run(client.post_message("C0MISSING", "hi"))
    assert refused.value.code == "slack_error"
    assert refused.value.slack_error == "channel_not_found"
    assert "channel_not_found" in str(refused.value)
    assert refused.value.ambiguous is False

    fake.fail("chat.*", error="ratelimited", status=429, headers={"retry-after": "30"})
    with pytest.raises(slack.SlackError) as limited:
        run(client.post_message("C0MISSING", "hi"))
    assert (limited.value.code, limited.value.retry_after) == ("too_many_calls", 30.0)

    fake.fail("chat.postMessage", status=502)
    with pytest.raises(slack.SlackError) as upstream:
        run(client.post_message("C0MISSING", "hi"))
    assert (upstream.value.code, upstream.value.status) == ("upstream_status", 502)
    assert upstream.value.ambiguous is True

    fake.refuse("upstream_failed", "chat.postMessage")
    with pytest.raises(slack.SlackError) as lost:
        run(client.post_message("C0MISSING", "hi"))
    assert (lost.value.code, lost.value.ambiguous) == ("upstream_failed", True)
    assert lost.value.retry_after is None

    fake.refuse("too_many_calls", "chat.postMessage", retry_after=4.0)
    with pytest.raises(slack.SlackError) as busy:
        run(client.post_message("C0MISSING", "hi"))
    assert (busy.value.code, busy.value.retry_after) == ("too_many_calls", 4.0)
    assert len(fake.requests) == 5


class _Answering:
    """A connection client answering every call with ``answer``."""

    def __init__(self, answer: ConnectionResponse) -> None:
        self.answer = answer

    async def request(self, slot: str, method: str, path: str, **_: Any) -> ConnectionResponse:
        return self.answer


def test_a_post_answered_with_what_isnt_slacks_json_may_have_been_posted() -> None:
    client = slack.SlackClient(_Answering(reply(200, b"<html>cut off")))
    with pytest.raises(slack.SlackError) as cut:
        run(client.post_message("C1", "hi"))
    assert (cut.value.code, cut.value.status, cut.value.ambiguous) == ("upstream_status", 200, True)


def test_call_takes_a_method_whose_name_has_a_version() -> None:
    client = slack.SlackClient(_Answering(reply(200, {"ok": True, "team": "T1"})))
    assert run(client.call("oauth.v2.access", body={"code": "c"}))["team"] == "T1"


@pytest.mark.parametrize("error", ["fatal_error", "internal_error"])
def test_slacks_own_failure_of_a_write_may_have_taken_effect(error: str) -> None:
    fake = FakeSlack()
    channel = _general(fake)
    fake.fail("chat.postMessage", error=error)
    with pytest.raises(slack.SlackError) as failed:
        run(fake.client().post_message(channel, "hi"))
    assert (failed.value.code, failed.value.slack_error) == ("slack_error", error)
    assert failed.value.ambiguous is True

    fake.fail("conversations.history", error=error)
    with pytest.raises(slack.SlackError) as read:
        run(fake.client().call("conversations.history", query={"channel": channel}))
    assert (read.value.slack_error, read.value.ambiguous) == (error, False)
    assert read.value.result.structured is not None
    assert read.value.result.structured["advice"] == "A temporary failure; retry later."


def test_a_read_slack_failed_is_temporary_not_ambiguous() -> None:
    fake = FakeSlack()
    fake.fail("conversations.history", status=502)
    with pytest.raises(slack.SlackError) as failed:
        run(fake.client().call("conversations.history", query={"channel": "C1"}))
    assert (failed.value.code, failed.value.status) == ("upstream_status", 502)
    assert failed.value.ambiguous is False


def test_a_client_needs_a_connection_client() -> None:
    with pytest.raises(ValueError, match="connections_from_environment"):
        slack.SlackClient()
    assert repr(slack.SlackClient(FakeSlack(slot="team"), "team")) == "SlackClient(slot='team')"


# ------------------------------------------------------- connections_from_environment


def test_connections_from_the_environment_prefer_the_broker_then_the_bot_token() -> None:
    assert slack.connections_from_environment({}) is None
    assert slack.connections_from_environment({"SLACK_BOT_TOKEN": "  "}) is None
    local = slack.connections_from_environment({"SLACK_BOT_TOKEN": "xoxb-1"})
    assert isinstance(local, LocalConnections)
    broker = slack.connections_from_environment({**BROKER, "SLACK_BOT_TOKEN": "xoxb-1"})
    assert isinstance(broker, CloudConnectionBroker)
    with pytest.raises(ValueError, match="CAYU_CONNECTIONS_TOKEN"):
        slack.connections_from_environment({"CAYU_CONNECTIONS_URL": BROKER["CAYU_CONNECTIONS_URL"]})


def test_the_bot_token_serves_its_slot_straight_to_slack() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True, "channel": "C1", "ts": "1.000001"})

    local = slack.token_connections(" xoxb-1 ", slot="team", transport=httpx.MockTransport(answer))
    answer_ = run(slack.SlackClient(local, "team").post_message("C1", "hi", unfurl_links=False))

    assert answer_["ts"] == "1.000001"
    [request] = seen
    assert str(request.url) == f"{slack.API_URL}/api/chat.postMessage"
    assert request.headers["authorization"] == "Bearer xoxb-1"
    assert json.loads(request.content) == {"channel": "C1", "text": "hi", "unfurl_links": False}
    with pytest.raises(ValueError, match="must not be empty"):
        slack.token_connections(" ")


# --------------------------------------------------------------------- FakeSlack


def test_history_answers_top_level_messages_newest_first_a_page_at_a_time() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    first = fake.add_message(channel, "one")
    fake.add_message(channel, "reply", thread_ts=first["ts"])
    fake.add_message(channel, "two")
    fake.add_message(channel, "three", metadata={"event_type": "x", "event_payload": {}})
    client = fake.client()

    page = run(client.call("conversations.history", query={"channel": channel, "limit": "2"}))
    assert [message["text"] for message in page["messages"]] == ["three", "two"]
    assert "metadata" not in page["messages"][0]
    assert page["has_more"] is True
    cursor = page["response_metadata"]["next_cursor"]
    rest = run(
        client.call(
            "conversations.history",
            query={"channel": channel, "cursor": cursor, "include_all_metadata": "true"},
        )
    )
    assert [message["text"] for message in rest["messages"]] == ["one"]
    assert rest["messages"][0]["reply_count"] == 1
    assert (rest["has_more"], rest["response_metadata"]["next_cursor"]) == (False, "")

    newest = run(client.call("conversations.history", query={"channel": channel, "limit": "1"}))
    assert "metadata" not in newest["messages"][0]
    with_metadata = run(
        client.call(
            "conversations.history",
            query={"channel": channel, "limit": "1", "include_all_metadata": "true"},
        )
    )
    assert with_metadata["messages"][0]["metadata"]["event_type"] == "x"
    bounded = run(
        client.call("conversations.history", query={"channel": channel, "oldest": first["ts"]})
    )
    assert [message["text"] for message in bounded["messages"]] == ["three", "two"]
    inclusive = run(
        client.call(
            "conversations.history",
            query={"channel": channel, "latest": first["ts"], "inclusive": "true"},
        )
    )
    assert [message["text"] for message in inclusive["messages"]] == ["one"]


def test_replies_answer_the_parent_then_its_replies_oldest_first() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    parent = fake.add_message(channel, "parent")
    fake.add_message(channel, "elsewhere")
    run(fake.client().post_message(channel, "first", thread_ts=parent["ts"]))
    fake.add_message(channel, "second", thread_ts=parent["ts"])

    thread = run(
        fake.client().call("conversations.replies", query={"channel": channel, "ts": parent["ts"]})
    )

    assert [message["text"] for message in thread["messages"]] == ["parent", "first", "second"]
    assert thread["messages"][1]["bot_id"] == fake.bot_id
    assert thread["messages"][0]["reply_count"] == 2
    second = thread["messages"][2]["ts"]
    run(fake.client().post_message(channel, "third", thread_ts=second))
    same = run(
        fake.client().call("conversations.replies", query={"channel": channel, "ts": second})
    )
    assert [message["text"] for message in same["messages"]] == [
        "parent",
        "first",
        "second",
        "third",
    ]
    assert fake.posts[-1].thread_ts == parent["ts"]
    assert {message["thread_ts"] for message in same["messages"]} == {parent["ts"]}
    with pytest.raises(slack.SlackError, match="thread_not_found"):
        run(fake.client().call("conversations.replies", query={"channel": channel, "ts": "9.9"}))


def test_the_fake_says_who_its_posts_are_by() -> None:
    fake = FakeSlack(bot_id="B0TEAM", user_id="U0TEAM")
    channel = _general(fake)
    client = fake.client()

    me = run(client.call("auth.test"))
    posted = run(client.post_message(channel, "hi"))

    assert (me["bot_id"], me["user_id"]) == ("B0TEAM", "U0TEAM")
    assert posted["message"]["bot_id"] == me["bot_id"]
    assert run(client.call("auth.test", body={}))["user_id"] == "U0TEAM"


def test_the_fake_edits_its_bots_message_in_place() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    client = fake.client()
    metadata = {"event_type": "digest", "event_payload": {"day": "1"}}
    ts = run(client.post_message(channel, "one", blocks=[{"type": "divider"}], metadata=metadata))[
        "ts"
    ]
    message = fake.channel(channel).message(ts)
    assert message is not None

    edited = run(
        client.call("chat.update", body={"channel": channel, "ts": ts, "text": "two &amp; more"})
    )
    assert (edited["channel"], edited["ts"], edited["text"]) == (channel, ts, "two &amp; more")
    # Slack removes the blocks a text comes without, and keeps the metadata.
    assert "blocks" not in message and message["metadata"] == metadata

    blocks = [{"type": "divider"}]
    changed = {"event_type": "digest", "event_payload": {"day": "2"}}
    body = {"channel": channel, "ts": ts, "text": "3", "blocks": blocks, "metadata": changed}
    run(client.call("chat.update", body=body))
    assert (message["blocks"], message["metadata"]) == (blocks, changed)
    cleared = {"channel": channel, "ts": ts, "text": "4", "blocks": [], "metadata": {}}
    run(client.call("chat.update", body=cleared))
    assert message["text"] == "4"
    assert "blocks" not in message and "metadata" not in message
    assert len(fake.posts) == 1 and len(fake.channel(channel).messages) == 1
    assert not fake.unanswered


def test_the_fake_refuses_the_edits_slack_refuses() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    client = fake.client()
    theirs = fake.add_message(channel, "a person's")
    other_app = fake.add_message(channel, "another app's", bot_id="B0OTHER")
    ours = run(client.post_message(channel, "ours"))["ts"]

    for changes, error in (
        ({"ts": theirs["ts"]}, "cant_update_message"),
        ({"ts": other_app["ts"]}, "cant_update_message"),
        ({"ts": "9.000001"}, "message_not_found"),
        ({"channel": "#general"}, "channel_not_found"),
        ({"text": " "}, "no_text"),
        ({"text": "x" * 4_001}, "msg_too_long"),
    ):
        body = {"channel": channel, "ts": ours, "text": "edited", **changes}
        with pytest.raises(slack.SlackError) as refused:
            run(client.call("chat.update", body=body))
        assert refused.value.slack_error == error
    texts = [message["text"] for message in fake.channel(channel).messages]
    assert texts == ["a person's", "another app's", "ours"]
    assert not fake.unanswered
    for blocks in ([{"type": "divider"}], []):
        with pytest.raises(NotImplementedError, match="edits blocks with their text"):
            body = {"channel": channel, "ts": ours, "blocks": blocks}
            run(client.call("chat.update", body=body))
    assert len(fake.unanswered) == 2


def test_delete_message_deletes_the_bots_message_and_the_fake_its_reply() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    client = fake.client()
    parent = run(client.post_message(channel, "parent"))["ts"]
    first = run(client.post_message(channel, "first", thread_ts=parent))["ts"]
    second = run(client.post_message(channel, "second", thread_ts=parent))["ts"]
    alone = run(client.post_message(channel, "alone"))["ts"]

    answered = run(client.delete_message(channel, second))
    assert (answered["channel"], answered["ts"]) == (channel, second)
    assert fake.requests[-1].json() == {"channel": channel, "ts": second}
    kept = fake.channel(channel).message(parent)
    assert kept is not None and (kept["reply_count"], kept["latest_reply"]) == (1, first)
    run(client.delete_message(channel, first))
    # Slack's parent keeps its thread_ts after its last reply is deleted.
    assert (kept["thread_ts"], kept["reply_count"]) == (parent, 0)
    assert "latest_reply" not in kept
    run(client.delete_message(channel, alone))
    assert [message["ts"] for message in fake.channel(channel).messages] == [parent]
    assert not fake.unanswered


def test_the_fake_refuses_the_deletes_slack_refuses() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    client = fake.client()
    theirs = fake.add_message(channel, "a person's")["ts"]
    parent = run(client.post_message(channel, "parent"))["ts"]
    run(client.post_message(channel, "reply", thread_ts=parent))

    for where, ts, error in (
        (channel, theirs, "cant_delete_message"),
        (channel, "9.000001", "message_not_found"),
        ("#general", parent, "channel_not_found"),
    ):
        with pytest.raises(slack.SlackError) as refused:
            run(client.delete_message(where, ts))
        assert refused.value.slack_error == error
    assert not fake.unanswered
    with pytest.raises(NotImplementedError, match="thread's parent with replies"):
        run(client.delete_message(channel, parent))
    with pytest.raises(ValueError, match="ts must be a nonblank string"):
        run(client.delete_message(channel, " "))
    assert len(fake.channel(channel).messages) == 3


def test_the_fake_answers_slacks_refusals() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    client = fake.client()

    for method, query, error in (
        ("conversations.history", {"channel": "general"}, "channel_not_found"),
        ("conversations.history", {"channel": channel, "cursor": "nope"}, "invalid_cursor"),
        ("conversations.history", {"channel": channel, "oldest": "soon"}, "invalid_ts_oldest"),
    ):
        with pytest.raises(slack.SlackError) as refused:
            run(client.call(method, query=query))
        assert refused.value.slack_error == error
    with pytest.raises(slack.SlackError, match="no_text"):
        run(client.call("chat.postMessage", body={"channel": channel, "text": " "}))
    blocks_only = {"channel": channel, "blocks": [{"type": "divider"}]}
    assert run(client.call("chat.postMessage", body=blocks_only))["message"]["text"] == ""
    fake.posts.clear()
    with pytest.raises(slack.SlackError, match="msg_too_long"):
        run(client.call("chat.postMessage", body={"channel": channel, "text": "x" * 40_001}))
    assert fake.posts == []
    assert not fake.unanswered


def test_the_fake_guesses_nothing() -> None:
    fake = FakeSlack()
    channel = _general(fake)
    client = fake.client()

    with pytest.raises(NotImplementedError, match="users.info"):
        run(client.call("users.info", query={"user": "U1"}))
    with pytest.raises(NotImplementedError, match="reply_broadcast"):
        run(
            client.call(
                "chat.postMessage", body={"channel": channel, "text": "x", "reply_broadcast": True}
            )
        )
    with pytest.raises(NotImplementedError, match="add_message"):
        run(client.post_message(channel, "x", thread_ts="1.000001"))
    assert [call.api_method for call in fake.unanswered] == [
        "users.info",
        "chat.postMessage",
        "chat.postMessage",
    ]
    assert all(isinstance(call, Call) for call in fake.requests)
    assert fake.posts == []


def test_the_fake_serves_only_its_slot_and_counts_down_its_faults() -> None:
    fake = FakeSlack(slot="team")
    channel = _general(fake)
    with pytest.raises(slack.SlackError) as unbound:
        run(slack.SlackClient(fake).post_message(channel, "x"))
    assert unbound.value.code == "connection_unbound"

    fake.fail("chat.postMessage", error="not_in_channel", times=2)
    client = fake.client()
    for _ in range(2):
        with pytest.raises(slack.SlackError, match="not_in_channel"):
            run(client.post_message(channel, "x"))
    assert run(client.post_message(channel, "x"))["ok"] is True
    with pytest.raises(ValueError, match="times"):
        fake.fail(times=0)


def test_the_fakes_messages_are_its_own_and_their_ts_only_grow() -> None:
    fake = FakeSlack(clock=lambda: 1_700_000_000.0)
    channel = _general(fake)
    given = fake.add_message(channel, "given", ts="1800000000.000001")
    posted = run(fake.client().post_message(channel, "after"))

    assert float(posted["ts"]) > float(given["ts"])
    posted["message"]["text"] = "changed"
    assert fake.channel(channel).message(posted["ts"])["text"] == "after"
    with pytest.raises(ValueError, match="already"):
        fake.add_message(channel, "again", ts=given["ts"])
    with pytest.raises(ValueError, match="already"):
        fake.add_channel("#general")
    with pytest.raises(KeyError):
        fake.channel("C0MISSING")


def test_the_slack_tools_run_against_the_fake() -> None:
    from tests.connector_broker_support import context

    fake = FakeSlack()
    channel = _general(fake)
    fake.add_message(channel, "hello")
    tools = {tool.name: tool for tool in slack.tools(fake, include_writes=True)}

    posted = run(tools["slack_post_message"].run(context(), {"channel": channel, "text": "hi"}))
    read = run(tools["slack_read_channel"].run(context(), {"channel": channel}))

    assert not posted.is_error
    assert [message["text"] for message in read.structured["messages"]] == ["hi", "hello"]
    assert not fake.unanswered


@pytest.mark.parametrize("in_thread", [False, True])
def test_the_post_reconciler_finds_a_post_in_the_fake(in_thread: bool) -> None:
    from datetime import UTC, datetime

    from tests.connector_broker_support import context

    from cayu.runtime._tool_effect_reconciliation import register_tool_effect_reconciler
    from cayu.runtime.tool_effects import (
        ToolEffectReconciliationContext,
        tool_effect_arguments_digest,
    )
    from cayu.tools import ToolEffect
    from cayu.vaults.redaction import SecretRedactor

    fake = FakeSlack(clock=lambda: 1_700_000_000.0)
    channel = _general(fake)
    fake.add_message(channel, "earlier")
    parent = fake.add_message(channel, "parent")
    arguments = {"channel": channel, "text": "hi"}
    if in_thread:
        arguments["thread_ts"] = parent["ts"]
    [post] = [
        tool
        for tool in slack.tools(fake, include_writes=True)
        if tool.name.endswith("post_message")
    ]
    run(post.run(context(idempotency_key="call-key"), arguments))
    fake.add_message(channel, "later", thread_ts=parent["ts"] if in_thread else None)
    assert post.tool_effect_reconciler is not None
    registered = register_tool_effect_reconciler(
        post.tool_effect_reconciler, effect=ToolEffect.EXTERNAL, redactor=SecretRedactor()
    )
    found = run(
        registered.operation(
            context=ToolEffectReconciliationContext(
                session_id="session-1",
                session_instance_id="instance-1",
                tool_round_id="round-1",
                tool_call_id="call-1",
                tool_name="slack_post_message",
                idempotency_key="call-key",
                intent_digest="a" * 64,
                arguments_digest=tool_effect_arguments_digest(arguments),
                record_revision=1,
                arguments=arguments,
                dispatched_at=datetime.fromtimestamp(1_700_000_000, UTC),
            ),
            receipt=None,
        )
    )

    assert found.outcome == "completed" and found.receipt is not None
    assert found.receipt.structured == {
        "channel": channel,
        "ts": fake.posts[0].ts,
        "thread_ts": parent["ts"] if in_thread else None,
    }
    assert [call.api_method for call in fake.requests].count("chat.postMessage") == 1
    assert not fake.unanswered
