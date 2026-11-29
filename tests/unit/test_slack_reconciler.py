"""A Slack post a restart left unknown: the toolkit's reconciler asks Slack, and never posts."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import SecretStr
from tests.connector_broker_support import Answer, FakeBroker, Sent, context
from tests.core.test_targeted_tool_grants import _Provider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.connectors import slack
from cayu.connectors.slack import _reconciler as reconciler_module
from cayu.connectors.slack._reconciler import RECEIPT_SCHEMA, SlackLookupIncomplete
from cayu.connectors.slack.toolkit import MAX_PAGE_SIZE, call_metadata
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime._tool_effect_reconciliation import (
    register_tool_effect_reconciler,
    validate_reconciliation_result,
)
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.tools import Tool, ToolEffect
from cayu.vaults.redaction import SecretRedactor

KEY = "call-key"


class FakeSlack:
    """Slack's channels and messages, answering the calls the toolkit makes."""

    def __init__(self, channels: dict[str, list[dict[str, Any]]], *, members: set[str]) -> None:
        self.channels = channels
        self.members = members
        self.threads: dict[str, list[dict[str, Any]]] = {}
        self.broker = FakeBroker(self.answer)

    def answer(self, sent: Sent) -> Answer:
        method = sent.path.removeprefix("/api/")
        query = sent.query
        if method == "auth.test":
            return _ok(user_id="UAPP")
        if method == "conversations.list":
            items = [{"id": id, "is_member": id in self.members} for id in self.channels]
            return _page(query, "channels", items)
        if method == "conversations.history":
            messages = self.channels[query["channel"]]
            if "oldest" in query:
                messages = [item for item in messages if item["ts"] == query["oldest"]]
            return _page(query, "messages", messages)
        if method == "conversations.replies":
            replies = self.threads.get(query["ts"], [])
            if "oldest" in query:
                replies = [item for item in replies if item["ts"] == query["oldest"]]
            return _page(query, "messages", replies)
        if method == "chat.postMessage":
            body = sent.json()
            message = {"ts": f"17000.{len(self.channels[body['channel']]) + 1}", "user": "UAPP"}
            if "metadata" in body:
                message["metadata"] = body["metadata"]
            self.channels[body["channel"]].insert(0, message)
            raise RuntimeError("the worker died before Slack's answer arrived")
        raise AssertionError(f"unexpected Slack call {method}")

    def methods(self) -> list[str]:
        return [sent.path.removeprefix("/api/") for sent in self.broker.sent]


def _ok(**body: Any) -> Answer:
    return Answer(body={"ok": True, **body})


def _page(query: dict[str, Any], name: str, items: list[dict[str, Any]]) -> Answer:
    """One page of ``items`` as Slack answers it: ``limit`` of them from the cursor on."""

    start, limit = int(query.get("cursor") or 0), int(query["limit"])
    more = start + limit < len(items)
    return _ok(
        **{name: items[start : start + limit]},
        has_more=more,
        response_metadata={"next_cursor": str(start + limit) if more else ""},
    )


def _posted(ts: str, key: str = KEY, **fields: Any) -> dict[str, Any]:
    """A message as Slack reads it back, posted by the call with ``key``."""

    return {"ts": ts, "user": "UAPP", "metadata": call_metadata(key), **fields}


def _post_tool(broker: FakeBroker) -> Tool:
    [post] = [
        tool
        for tool in slack.tools(broker.client, include_writes=True)
        if tool.name == "slack_post_message"
    ]
    return post


def _reconcile(
    fake: FakeSlack, receipt: ToolEffectReceipt | None = None
) -> ToolEffectReconciliationResult:
    registration = _post_tool(fake.broker).tool_effect_reconciler
    assert registration is not None
    registered = register_tool_effect_reconciler(
        registration, effect=ToolEffect.EXTERNAL, redactor=SecretRedactor()
    )
    call_context = ToolEffectReconciliationContext(
        session_id="session-1",
        session_instance_id="instance-1",
        tool_round_id="round-1",
        tool_call_id="call-1",
        tool_name="slack_post_message",
        idempotency_key=KEY,
        intent_digest="a" * 64,
        arguments_digest="b" * 64,
        record_revision=1,
    )
    result = asyncio.run(registered.operation(context=call_context, receipt=receipt))
    # What the runtime itself checks against the registered contract before settling.
    return validate_reconciliation_result(result, registered=registered, context=call_context)


def _receipt(**structured: Any) -> ToolEffectReceipt:
    return ToolEffectReceipt(
        receipt_id="named-by-a-person",
        receipt_schema=RECEIPT_SCHEMA,
        receipt_schema_version=1,
        tool_call_id="call-1",
        idempotency_key=KEY,
        tool_name="slack_post_message",
        outcome="completed",
        message="Found it.",
        structured=structured,
        observed_at=datetime(2026, 1, 1, tzinfo=UTC),
        source="operator",
    )


def test_a_post_names_its_call_in_metadata_without_the_key() -> None:
    broker = FakeBroker(lambda _: _ok(channel="C1", ts="1.1"))
    post = _post_tool(broker)
    asyncio.run(post.run(context(idempotency_key=KEY), {"channel": "C1", "text": "Hi"}))
    asyncio.run(post.run(context(), {"channel": "C1", "text": "Hi"}))

    keyed, unkeyed = (sent.json() for sent in broker.sent)
    assert keyed["metadata"]["event_type"] == "cayu_tool_call"
    assert KEY not in json.dumps(keyed)
    assert keyed["metadata"] == call_metadata(KEY) != call_metadata("another-call")
    assert "metadata" not in unkeyed
    assert set(post.connection_slots[0].scopes) >= {"channels:read", "channels:history"}


def test_registering_the_toolkit_registers_the_post_reconciler() -> None:
    fake = FakeSlack({"C1": []}, members={"C1"})
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="agent", model="test"),
        tools=slack.tools(fake.broker.client, include_writes=True),
    )
    tools = app.get_agent("agent").tools
    registered = tools["slack_post_message"].effect_reconciler
    assert registered is not None and registered.material()["supports_lookup"] is True
    assert all(
        tool.effect_reconciler is None
        for name, tool in tools.items()
        if name != "slack_post_message"
    )

    class Own:
        async def reconcile(self, *, context, receipt):
            raise AssertionError("not called")

    own = ToolEffectReconciliationRegistration(
        reconciler=Own(),
        spec=ToolEffectReconcilerSpec.model_validate(
            registered.material() | {"receipt_schema": "own"}
        ),
    )
    app.register_agent(
        AgentSpec(name="other", model="test"),
        tools=slack.tools(fake.broker.client, include_writes=True),
        tool_effect_reconcilers={"slack_post_message": own},
    )
    chosen = app.get_agent("other").tools["slack_post_message"].effect_reconciler
    assert chosen is not None and chosen.material()["receipt_schema"] == "own"
    assert fake.broker.sent == []


def test_paths_that_cant_register_a_tools_own_reconciler_refuse_it() -> None:
    # Fork-controller and refreshed MCP tools reach an agent without register_agent.
    from cayu._application_agent_registry import _refuse_unregistered_reconciler

    fake = FakeSlack({}, members=set())
    with pytest.raises(ValueError, match="carries an effect reconciler"):
        _refuse_unregistered_reconciler(_post_tool(fake.broker))
    [read, *_] = slack.tools(fake.broker.client)
    _refuse_unregistered_reconciler(read)


def test_a_lookup_finds_the_post_in_a_member_channel_and_never_posts() -> None:
    fake = FakeSlack(
        {
            "C1": [{"ts": "5.0", "user": "U2"}, _posted("4.0", key="another-call")],
            "C2": [_posted("3.0")],
            "C3": [_posted("2.0")],
        },
        members={"C1", "C2"},
    )
    result = _reconcile(fake)

    assert (result.outcome, result.observation) == ("completed", "sent")
    assert result.receipt is not None
    assert result.receipt.structured == {"channel": "C2", "ts": "3.0", "thread_ts": None}
    assert json.loads(result.receipt.message) == result.receipt.structured
    assert result.receipt.source == "reconciler"
    assert "chat.postMessage" not in fake.methods()
    assert {sent.query.get("channel") for sent in fake.broker.sent} >= {"C1", "C2"}
    assert all(sent.query.get("channel") != "C3" for sent in fake.broker.sent)


def test_a_lookup_finds_a_reply_in_a_thread_the_app_replied_in() -> None:
    fake = FakeSlack(
        {"C1": [{"ts": "9.0", "user": "U2", "reply_users": ["UAPP"]}, {"ts": "8.0"}]},
        members={"C1"},
    )
    fake.threads["9.0"] = [{"ts": "9.0", "user": "U2"}, _posted("9.5", thread_ts="9.0")]
    result = _reconcile(fake)

    assert result.outcome == "completed" and result.receipt is not None
    assert result.receipt.structured == {"channel": "C1", "ts": "9.5", "thread_ts": "9.0"}
    replies = [sent.query["ts"] for sent in fake.broker.sent if "replies" in sent.path]
    assert replies == ["9.0"]


def test_a_lookup_that_finds_nothing_leaves_the_post_unknown() -> None:
    fake = FakeSlack({"C1": [_posted("1.0", key="another-call")]}, members={"C1"})
    result = _reconcile(fake)

    assert (result.outcome, result.observation) == ("not_found", "outcome_unknown")
    assert result.receipt is None and result.retryable is False


def test_a_lookup_reads_every_channel_page_and_thread_until_slack_has_no_more() -> None:
    # More channels, messages and threads than one page of each holds.
    pages = 3 * MAX_PAGE_SIZE
    channels = {
        f"C{index}": [{"ts": f"{index}.{n}"} for n in range(pages)] for index in range(pages)
    }
    last = f"C{pages - 1}"
    channels[last] = [{"ts": f"9.{n}", "reply_users": ["UAPP"]} for n in range(MAX_PAGE_SIZE + 1)]
    fake = FakeSlack(channels, members={*list(channels)[-MAX_PAGE_SIZE - 1 :]})
    fake.threads[f"9.{MAX_PAGE_SIZE}"] = [{"ts": "9.9"}] * pages + [
        _posted("10.0", thread_ts=f"9.{MAX_PAGE_SIZE}")
    ]
    result = _reconcile(fake)

    assert result.outcome == "completed" and result.receipt is not None
    assert result.receipt.structured == {
        "channel": last,
        "ts": "10.0",
        "thread_ts": f"9.{MAX_PAGE_SIZE}",
    }
    assert fake.methods().count("conversations.list") == 3


def test_a_lookup_waits_out_slacks_rate_limit() -> None:
    fake = FakeSlack({"C1": [_posted("1.0")]}, members={"C1"})
    limited = [Answer(status=429, headers={"retry-after": "1"})]
    fake.broker.connector = lambda sent: (
        limited.pop() if limited and "history" in sent.path else fake.answer(sent)
    )
    result = _reconcile(fake)

    assert result.outcome == "completed"
    assert fake.methods().count("conversations.history") == 2


@pytest.mark.parametrize(
    "failure,reason",
    [
        (
            Answer(status=429, headers={"retry-after": "1000"}),
            "rate-limited reading the history of C1 for 1000",
        ),
        (Answer(status=429), "rate-limited reading the history of C1, past"),
        (
            Answer(body={"ok": False, "error": "not_in_channel"}),
            "Couldn't read the history of C1: Slack refused conversations.history: not_in_channel",
        ),
    ],
)
def test_a_lookup_that_cant_read_everything_says_what_and_why(failure: Answer, reason: str) -> None:
    fake = FakeSlack({"C1": [_posted("1.0")]}, members={"C1"})
    fake.broker.connector = lambda sent: failure if "history" in sent.path else fake.answer(sent)
    with pytest.raises(SlackLookupIncomplete, match="look it up again") as raised:
        _reconcile(fake)
    assert reason in str(raised.value)
    assert "chat.postMessage" not in fake.methods()


def test_a_lookup_past_its_wait_stops_and_says_so() -> None:
    fake = FakeSlack({"C1": [_posted("1.0")]}, members={"C1"})

    async def search() -> None:
        # A lookup that started a whole wait ago.
        started = asyncio.get_running_loop().time() - reconciler_module.LOOKUP_TIMEOUT_SECONDS
        await reconciler_module._Lookup(fake.broker.client, "slack", started).search(KEY)

    with pytest.raises(SlackLookupIncomplete, match="wait ran out before reading who the app is"):
        asyncio.run(search())
    assert fake.broker.sent == []


def test_a_recent_reply_is_found_before_older_history_is_read() -> None:
    # Newest first: the thread on a channel's first page, before its older pages or the next
    # channel's.
    pages = 3 * MAX_PAGE_SIZE
    history = [{"ts": "9.0", "reply_users": ["UAPP"]}] + [{"ts": f"1.{n}"} for n in range(pages)]
    fake = FakeSlack({"C1": history, "C2": [{"ts": "8.0"}]}, members={"C1", "C2"})
    fake.threads["9.0"] = [{"ts": "9.0"}, _posted("9.5", thread_ts="9.0")]
    result = _reconcile(fake)

    assert result.receipt is not None and result.receipt.structured["ts"] == "9.5"
    assert fake.methods().count("conversations.history") == 1


def test_every_channels_first_page_is_read_before_any_older_page() -> None:
    old = [{"ts": f"1.{n}"} for n in range(MAX_PAGE_SIZE)]
    fake = FakeSlack({"C1": [*old, {"ts": "0.5"}], "C2": [_posted("5.0")]}, members={"C1", "C2"})
    result = _reconcile(fake)

    assert result.receipt is not None and result.receipt.structured["channel"] == "C2"
    histories = [sent for sent in fake.broker.sent if "history" in sent.path]
    assert [sent.query["channel"] for sent in histories] == ["C1", "C2"]
    assert all("cursor" not in sent.query for sent in histories)


def test_a_receipt_is_checked_against_the_message_it_names() -> None:
    fake = FakeSlack({"C1": [_posted("2.0"), _posted("1.0", key="another-call")]}, members=set())
    fake.threads["2.0"] = [_posted("2.0"), _posted("2.5", thread_ts="2.0")]

    named = _reconcile(fake, _receipt(channel="C1", ts="2.0", thread_ts=None))
    assert named.outcome == "completed" and named.receipt is not None
    assert named.receipt.structured == {"channel": "C1", "ts": "2.0", "thread_ts": None}
    assert named.receipt.source == "reconciler" and named.receipt.message != "Found it."

    reply = _reconcile(fake, _receipt(channel="C1", ts="2.5", thread_ts="2.0"))
    assert reply.receipt is not None and reply.receipt.structured["thread_ts"] == "2.0"

    for wrong in (
        _receipt(channel="C1", ts="1.0", thread_ts=None),
        _receipt(channel="C1", ts="7.0", thread_ts=None),
        _receipt(channel="C1"),
    ):
        result = _reconcile(fake, wrong)
        assert (result.outcome, result.observation) == ("conflict", "outcome_unknown")
    assert "chat.postMessage" not in fake.methods()


@pytest.mark.parametrize("raised_by", ["model", "proposal"])
def test_a_post_the_worker_lost_is_settled_by_lookup_without_posting_again(raised_by: str) -> None:
    arguments = {"channel": "C1", "text": "The weekly report."}

    class Provider(_Provider):
        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
            self.requests.append(request)
            if len(self.requests) == 1 and raised_by == "model":
                yield ModelStreamEvent.tool_call(
                    id="post-call", name="slack_post_message", arguments=arguments
                )
                yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            else:
                yield ModelStreamEvent.text_delta("done")
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

    async def scenario() -> None:
        fake = FakeSlack({"C1": [], "C2": []}, members={"C1", "C2"})
        codec = PublicAuthorityAliasCodec(
            PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
        )
        store = InMemorySessionStore(public_authority_alias_codec=codec)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Provider(), default=True)
        toolkit = slack.tools(fake.broker.client, include_writes=True)
        if raised_by == "model":
            app.register_agent(AgentSpec(name="reporter", model="fake-model"), tools=toolkit)
        else:
            # Only application code may raise the post; its reconciler still comes with it.
            [post] = [tool for tool in toolkit if tool.name == "slack_post_message"]
            app.register_agent(
                AgentSpec(name="reporter", model="fake-model"),
                tools=[tool for tool in toolkit if tool is not post],
                proposal_tools=[post],
            )
        try:
            if raised_by == "model":
                events = [
                    event
                    async for event in app.run(
                        RunRequest(
                            session_id="weekly",
                            agent_name="reporter",
                            messages=[Message.text("user", "Send the weekly report.")],
                        )
                    )
                ]
                assert events[-1].type is EventType.SESSION_INTERRUPTED
                started = next(e for e in events if e.type is EventType.TOOL_CALL_STARTED)
                round_id = started.payload["tool_round_id"]
                call_id = started.payload["tool_call_id"]
            else:
                proposed = await app.propose_tool_call(
                    "reporter", "slack_post_message", arguments, session_id="weekly"
                )
                assert proposed.result is None
                assert (await store.load("weekly")).status is SessionStatus.INTERRUPTED
                round_id, call_id = proposed.tool_round_id, proposed.tool_call_id
            assert round_id is not None and call_id is not None

            async def look_up() -> None:
                target = await app.inspect_tool_effect(
                    "weekly", tool_round_id=round_id, tool_call_id=call_id
                )
                request = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
                [event async for event in app.reconcile_tool_effect(request)]

            # A lookup Slack won't let finish says why, and the call can be looked up again.
            fake.broker.connector = lambda sent: (
                Answer(body={"ok": False, "error": "ratelimited"})
                if "history" in sent.path
                else fake.answer(sent)
            )
            with pytest.raises(SlackLookupIncomplete, match="Couldn't read the history of C1"):
                await look_up()
            assert (await store.load("weekly")).status is not SessionStatus.COMPLETED
            fake.broker.connector = fake.answer
            await look_up()

            assert fake.methods().count("chat.postMessage") == 1
            assert "conversations.history" in fake.methods()
            assert (await store.load("weekly")).status is SessionStatus.COMPLETED
            [result] = [
                part
                for message in await store.load_transcript("weekly")
                for part in message.content
                if isinstance(part, ToolResultPart)
            ]
            assert json.loads(result.content) == {
                "channel": "C1",
                "ts": "17000.1",
                "thread_ts": None,
            }
        finally:
            await app.aclose()

    asyncio.run(scenario())
