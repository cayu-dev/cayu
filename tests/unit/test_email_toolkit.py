"""The email tools against the fake email: answers, confirmation, sends that happen once, and the
approval a send waits for."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from tests.connector_broker_support import assert_within_budgets, context, policy_request
from tests.core.test_targeted_tool_grants import _Provider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import ToolArgumentReview
from cayu.connections import MAX_BODY_BYTES, LocalConnections
from cayu.connectors import email
from cayu.connectors.email import _sends
from cayu.connectors.email._sends import RECEIPT_SCHEMA
from cayu.connectors.email.testing import FakeEmail
from cayu.connectors.email.toolkit import send_key
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime._tool_effect_reconciliation import (
    register_tool_effect_reconciler,
    validate_reconciliation_result,
)
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.tools import StaticToolPolicy, Tool, ToolEffect, ToolPolicyDecision, ToolResult
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces.base import WorkspaceReadResult
from cayu.workspaces.local import LocalWorkspace

KEY = "call-key"
ANA = "ana@example.com"
SEND = {"to": [ANA], "subject": "Hello", "text": "Hi Ana"}


def _tools(fake: FakeEmail) -> dict[str, Tool]:
    return {tool.name: tool for tool in email.tools(fake, include_writes=True)}


def _run(fake: FakeEmail, name: str, *, ctx: dict[str, Any] | None = None, **args: Any) -> Any:
    result = asyncio.run(_tools(fake)[name].run(context(**(ctx or {})), args))
    assert_within_budgets(result)
    return result


def _answer(result: ToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    answer = json.loads(result.content)
    assert result.model_dump(mode="json")["structured"] == answer
    return answer


def _error(result: ToolResult) -> dict[str, Any]:
    assert result.is_error
    return result.model_dump(mode="json")["structured"]


def _receive(fake: FakeEmail, text: str, **kwargs: Any) -> str:
    return asyncio.run(fake.receive(ANA, text, **kwargs))


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds settling a send waited, none of it waited."""

    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(_sends.asyncio, "sleep", sleep)
    return waited


def test_the_toolkit_reads_and_writes_only_when_asked() -> None:
    reads = email.tools(LocalConnections({}))
    assert [tool.name for tool in reads] == [
        "email_take_mail",
        "email_list_mail",
        "email_read_mail",
    ]
    tools = {tool.name: tool for tool in email.tools(LocalConnections({}), include_writes=True)}
    assert {name: tool.spec.effect for name, tool in tools.items()} == {
        "email_take_mail": ToolEffect.IDEMPOTENT,
        "email_list_mail": ToolEffect.NONE,
        "email_read_mail": ToolEffect.NONE,
        "email_send": ToolEffect.EXTERNAL,
        "email_propose_sender": ToolEffect.IDEMPOTENT,
    }
    assert {name for name, tool in tools.items() if tool.untrusted_content_source} == {
        tool.name for tool in reads
    }
    for name, tool in tools.items():
        [slot] = tool.connection_slots
        assert (slot.name, slot.connectors) == ("email", ("agent-email",))
        assert slot.scopes == (("mail:send",) if name == "email_send" else ("mail:read",))
        assert tool.execution_profile_identity is not None
    assert "session" not in tools["email_send"].schema["properties"]


def test_without_a_client_a_tool_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAYU_CONNECTIONS_URL", raising=False)
    [take, *_] = email.tools()
    result = asyncio.run(take.run(context(), {}))
    assert _error(result)["error"] == "no_connection_client"


def test_taking_mail_confirms_only_what_an_earlier_call_answered() -> None:
    fake = FakeEmail(senders=[ANA])
    first, second = _receive(fake, "One\n> old", new_text="One"), _receive(fake, "Two")
    page = _answer(_run(fake, "email_take_mail", limit=1))
    assert [item["id"] for item in page["messages"]] == [first]
    assert (page["messages"][0]["new_text"], page["more"], page["confirmed"]) == ("One", True, [])
    assert fake.message(first)["state"] == "waiting"

    page = _answer(_run(fake, "email_take_mail", confirm=[first, "msg_99"]))
    assert page["confirmed"] == [
        {"id": first, "outcome": "picked_up"},
        {"id": "msg_99", "outcome": "not_found"},
    ]
    assert [item["id"] for item in page["messages"]] == [second] and page["more"] is False
    assert fake.message(first)["picked_up"]["session"] == {"id": "session-1", "store_id": None}
    assert fake.message(second)["state"] == "waiting"


@pytest.mark.parametrize("failure", ["refused", "lost"])
def test_a_failed_fetch_keeps_what_the_confirm_did(failure: str) -> None:
    fake = FakeEmail(senders=[ANA])
    mine, theirs = _receive(fake, "One"), _receive(fake, "Two")
    asyncio.run(fake.client().confirm([theirs], {"id": "other", "store_id": None}))
    if failure == "refused":
        fake.refuse("too_many_calls", "GET", "/v1/waiting", status=429, retry_after=5)
    else:
        fake.lose_answer("GET", "/v1/waiting", carried_out=True)
    result = _run(fake, "email_take_mail", confirm=[mine, theirs])
    error = _error(result)
    outcomes = [
        {"id": mine, "outcome": "picked_up"},
        {"id": theirs, "outcome": "already_picked_up"},
    ]
    assert error["error"] == ("too_many_calls" if failure == "refused" else "connection_failed")
    assert error["confirmed"] == outcomes
    assert json.dumps(outcomes, separators=(",", ":")) in result.content
    # Asked again, the same confirm answers the same and the mail comes.
    assert _answer(_run(fake, "email_take_mail", confirm=[mine, theirs]))["confirmed"] == outcomes


def test_a_confirm_whose_outcomes_couldnt_be_told_isnt_made() -> None:
    fake = FakeEmail(senders=[ANA])
    waiting = _receive(fake, "x" * 1_000, subject="s" * 1_000)
    unknown = [f"msg_{n:060d}" for n in range(1_000)]
    refused = _error(_run(fake, "email_take_mail", confirm=unknown))
    assert refused["error"] == "invalid_arguments" and fake.requests == []

    def fits(count: int) -> bool:
        return not _run(FakeEmail(), "email_take_mail", confirm=unknown[:count]).is_error

    most = max(count for count in range(400, 700, 1) if fits(count))
    page = _answer(_run(fake, "email_take_mail", confirm=unknown[:most]))
    assert len(page["confirmed"]) == most
    assert page["messages"] or page["more"] is True
    fake.refuse("mail_off", "GET", "/v1/waiting")
    error = _error(_run(fake, "email_take_mail", confirm=unknown[:most]))
    assert len(error["confirmed"]) == most and fake.message(waiting)["state"] == "waiting"


def test_a_take_answers_as_many_whole_messages_as_fit() -> None:
    fake = FakeEmail(senders=[ANA])
    ids = [_receive(fake, f"{n}" * 20_000) for n in range(6)]
    page = _answer(_run(fake, "email_take_mail"))
    shown = [item["id"] for item in page["messages"]]
    assert 1 < len(shown) < 6 and shown == ids[: len(shown)] and page["more"] is True
    assert all(len(item["new_text"]) == 20_000 for item in page["messages"])


def test_a_take_leaves_no_message_that_would_fit() -> None:
    fake = FakeEmail(senders=[ANA])
    for _ in range(5):
        _receive(fake, "x" * 14_000)
    assert len(_answer(_run(fake, "email_take_mail", limit=4))["messages"]) == 4
    page = _answer(_run(fake, "email_take_mail"))
    assert len(page["messages"]) == 4 and page["more"] is True


def test_a_take_says_when_the_service_left_a_text_out() -> None:
    fake = FakeEmail(senders=[ANA])
    _receive(fake, "x" * MAX_BODY_BYTES)
    [message] = _answer(_run(fake, "email_take_mail"))["messages"]
    assert (message["new_text"], message["new_text_bytes"]) == (None, MAX_BODY_BYTES)
    assert message["shortened"] is True


@pytest.mark.parametrize("text", ["x" * 200_000, '"\\\x00' * 60_000, "\ud83d\ude00" * 60_000])
def test_a_message_too_large_for_an_answer_is_cut_and_says_so(text: str) -> None:
    text = text.encode("utf-16", "surrogatepass").decode("utf-16")
    fake = FakeEmail(senders=[ANA])
    got = _receive(fake, text)
    [taken] = _answer(_run(fake, "email_take_mail"))["messages"]
    read = _answer(_run(fake, "email_read_mail", message_id=got))["message"]
    for message in (taken, read):
        assert message["shortened"] is True and len(message["new_text"]) > 1_000
        assert message["new_text_bytes"] == len(text.encode())


def test_a_message_whose_other_fields_dont_fit_is_cut_too() -> None:
    fake = FakeEmail(senders=[ANA])
    people = [f"person{n}@example.com" for n in range(5_000)]
    got = _receive(fake, "Hi", cc=people, subject="s" * 100_000)
    for name, args in (
        ("email_read_mail", {"message_id": got}),
        ("email_take_mail", {}),
        ("email_list_mail", {}),
    ):
        answer = _answer(_run(fake, name, **args))
        message = answer.get("message") or answer["messages"][0]
        assert (message["id"], message["shortened"]) == (got, True)


def test_reading_answers_the_new_text_or_all_of_it() -> None:
    fake = FakeEmail(senders=[ANA])
    got = _receive(fake, "New\n> old", new_text="New")
    new = _answer(_run(fake, "email_read_mail", message_id=got))["message"]
    whole = _answer(_run(fake, "email_read_mail", message_id=got, full_text=True))["message"]
    assert new["new_text"] == "New" and "text" not in new and "shortened" not in new
    assert whole["text"] == "New\n> old" and "new_text" not in whole
    assert new["sender_proven"] is True and fake.message(got)["state"] == "waiting"
    missing = _error(_run(fake, "email_read_mail", message_id="msg_99"))
    assert missing["error"] == "mail_message_not_found"


def test_a_text_the_service_leaves_out_is_read_as_content() -> None:
    fake = FakeEmail(senders=[ANA])
    got = _receive(fake, "y" * (6 * 1024 * 1024), new_text="New")
    message = _answer(_run(fake, "email_read_mail", message_id=got, full_text=True))["message"]
    assert message["shortened"] is True and message["text"].startswith("yyy")


def test_the_list_pages_without_skipping_a_message() -> None:
    fake = FakeEmail(senders=[ANA])
    ids = [_receive(fake, "x", subject=f"{n} " + "s" * 2_000) for n in range(60)]
    seen: list[str] = []
    cursor: dict[str, str] = {}
    while True:
        page = _answer(_run(fake, "email_list_mail", direction="received", **cursor))
        seen += [item["id"] for item in page["messages"]]
        if page["next_cursor"] is None:
            break
        cursor = {"cursor": page["next_cursor"]}
    assert seen == ids[::-1]
    assert "new_text" not in page["messages"][0]
    assert len(_answer(_run(fake, "email_list_mail", limit=2, search="7 s"))["messages"]) == 2


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("email_take_mail", {"confirm": "msg_01"}),
        ("email_take_mail", {"limit": 0}),
        ("email_read_mail", {}),
        ("email_read_mail", {"message_id": "msg_01", "full_text": "yes"}),
        ("email_send", {**SEND, "to": []}),
        ("email_send", {**SEND, "text": " "}),
        ("email_send", {**SEND, "attachments": ["a.txt"]}),
        ("email_propose_sender", {"address": ""}),
    ],
)
def test_invalid_arguments_ask_the_service_nothing(name: str, args: dict[str, Any]) -> None:
    fake = FakeEmail()
    assert _error(_run(fake, name, **args))["error"] == "invalid_arguments"
    assert fake.requests == []


def test_a_send_names_the_call_by_a_digest_and_its_session() -> None:
    fake = FakeEmail(senders=[ANA])
    got = _receive(fake, "Tuesday?")
    result = _run(
        fake, "email_send", ctx={"idempotency_key": KEY}, **SEND, cc=["ben@example.com"],
        html="<p>Hi</p>", in_reply_to=got,
    )  # fmt: skip
    answer = _answer(result)
    [sent] = fake.sent
    assert (answer["id"], answer["state"]) == (sent.id, "sent")
    assert [item["address"] for item in answer["recipients"]] == [ANA, "ben@example.com"]
    assert sent.key == send_key(KEY) and KEY not in sent.key
    assert (sent.html, sent.in_reply_to) == ("<p>Hi</p>", got)
    assert sent.session == {"id": "session-1", "store_id": None}
    # Outside the runtime there is no call to name, so two sends are two.
    _run(fake, "email_send", **SEND)
    _run(fake, "email_send", **SEND)
    assert len({each.key for each in fake.sent}) == 3


def test_attachments_are_read_from_the_workspace_within_the_services_limits(tmp_path: Path) -> None:
    fake = FakeEmail()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "report.pdf").write_bytes(b"\x00pdf")
    (tmp_path / "logs.tar.gz").write_bytes(b"gz")
    (tmp_path / "empty.unknown-type").write_bytes(b"")
    ctx = {"workspace": LocalWorkspace(tmp_path)}
    paths = ["out/report.pdf", "logs.tar.gz", "empty.unknown-type"]
    _answer(_run(fake, "email_send", ctx=ctx, **SEND, attachments=paths))
    assert [(f.filename, f.content_type, f.content) for f in fake.sent[0].attachments] == [
        ("report.pdf", "application/pdf", b"\x00pdf"),
        ("logs.tar.gz", "application/gzip", b"gz"),
        ("empty.unknown-type", "application/octet-stream", b""),
    ]
    for missing in ("none.txt", "../outside.txt"):
        result = _run(fake, "email_send", ctx=ctx, **SEND, attachments=[missing])
        assert _error(result)["error"] == "invalid_arguments"
    fake.max_message_bytes = 6
    result = _run(fake, "email_send", ctx=ctx, **SEND, attachments=paths)
    assert _error(result)["error"] == "mail_over_limit"
    assert len(fake.sent) == 1


class _PagedWorkspace(LocalWorkspace):
    """One read holds at most ``page`` bytes, as in a sandbox whose command output is capped."""

    page = 1_000
    #: What each read after the first finds the file to be, when a test changes it.
    rewritten: bytes | None = None
    reads = 0

    async def read_bytes(
        self, path: str, *, offset: int = 0, max_bytes: int | None = None
    ) -> WorkspaceReadResult:
        self.reads += 1
        if self.reads > 1 and self.rewritten is not None:
            (self.root / path).write_bytes(self.rewritten)
        most = self.page if max_bytes is None else min(self.page, max_bytes)
        return await super().read_bytes(path, offset=offset, max_bytes=most)


def test_an_attachment_the_workspace_reads_in_pages_is_sent_whole(tmp_path: Path) -> None:
    fake = FakeEmail()
    content = bytes(range(256)) * 10
    (tmp_path / "data.bin").write_bytes(content)
    (tmp_path / "after.txt").write_bytes(b"after")

    def attach(workspace: _PagedWorkspace, *paths: str) -> ToolResult:
        ctx = {"workspace": workspace}
        return _run(fake, "email_send", ctx=ctx, **SEND, attachments=list(paths))

    whole = _PagedWorkspace(tmp_path)
    _answer(attach(whole, "data.bin", "after.txt"))
    assert [item.content for item in fake.sent[0].attachments] == [content, b"after"]
    assert whole.reads == 4

    # Over the limit by its size, it isn't read further.
    fake.max_message_bytes = 2_000
    large = _PagedWorkspace(tmp_path)
    assert _error(attach(large, "data.bin"))["error"] == "mail_over_limit" and large.reads == 1
    fake.max_message_bytes = None
    changed = _PagedWorkspace(tmp_path)
    changed.rewritten = content + b"more"
    assert _error(attach(changed, "data.bin"))["error"] == "invalid_arguments"
    assert len(fake.sent) == 1


def test_a_refused_send_says_nothing_was_sent_and_what_refused_it() -> None:
    fake = FakeEmail()
    fake.suppressed[ANA] = "bounced"
    result = _run(fake, "email_send", **SEND)
    error = _error(result)
    assert error["error"] == "recipient_suppressed" and "ambiguous" not in error
    assert error["advice"].startswith("This call sent nothing.")
    assert error["detail"]["recipients"] == [{"address": ANA, "reason": "bounced"}]
    assert ANA in result.content
    fake.refuse("too_many_calls", status=429, retry_after=3)
    assert _error(_run(fake, "email_send", **SEND))["retry_after_seconds"] == 3


def test_a_lost_answer_is_settled_by_the_same_send_under_the_same_key(waits: list[float]) -> None:
    fake = FakeEmail()
    for key, carried_out in ((KEY, True), ("other", False)):
        fake.lose_answer(carried_out=carried_out)
        answer = _answer(_run(fake, "email_send", ctx={"idempotency_key": key}, **SEND))
        assert (answer["id"], fake.sent[-1].key) == (fake.sent[-1].id, send_key(key))
    assert len(fake.sent) == 2 and waits == []
    bodies = [call.json() for call in fake.requests]
    assert bodies[0] == bodies[1] and bodies[2] == bodies[3]
    # Lost twice, it is made once more when the service can't be working on the first.
    fake.lose_answer(carried_out=False, times=2)
    _answer(_run(fake, "email_send", ctx={"idempotency_key": "third"}, **SEND))
    assert len(fake.sent) == 3 and waits == [25.0]


@pytest.mark.parametrize("then", ["lost", "refused"])
def test_a_send_nobody_can_settle_is_never_said_unsent(waits: list[float], then: str) -> None:
    fake = FakeEmail()
    fake.lose_answer(carried_out=False)
    if then == "lost":
        fake.lose_answer(carried_out=False, times=2)
    else:
        # The repeat's refusal says nothing about the first call.
        fake.refuse("mail_sending_paused", "POST", times=2)
    result = _run(fake, "email_send", ctx={"idempotency_key": KEY}, **SEND)
    error = _error(result)
    assert (error["error"], error["ambiguous"]) == ("send_unknown", True)
    assert "sent nothing" not in result.content and "Don't send it again" in error["advice"]
    assert len(fake.requests) == 3


def test_a_message_not_known_sent_is_never_advised_to_be_sent_again() -> None:
    fake = FakeEmail()
    fake.send_state = "a_later_state"
    error = _error(_run(fake, "email_send", ctx={"idempotency_key": KEY}, **SEND))
    assert (error["error"], error["ambiguous"]) == ("send_unconfirmed", True)
    assert error["sent"]["id"] == fake.sent[0].id and "don't send it again" in error["advice"]
    # The key is the call's: a call that finds another message under it says which.
    changed = {**SEND, "text": "Something else"}
    error = _error(_run(fake, "email_send", ctx={"idempotency_key": KEY}, **changed))
    assert error["detail"] == {"message_id": fake.sent[0].id}


def test_proposing_a_sender_answers_its_state() -> None:
    fake = FakeEmail()
    answer = _answer(_run(fake, "email_propose_sender", address=ANA, reason="Our supplier"))
    assert (answer["address"], answer["state"]) == (ANA, "pending")
    assert fake.proposals[ANA]["reason"] == "Our supplier"


def test_only_a_send_asks_for_approval_naming_every_recipient() -> None:
    policy = email.approval_policy()

    def decide(name: str, **arguments: Any) -> Any:
        return asyncio.run(policy.authorize(policy_request(name, **arguments)))

    asked = decide("email_send", **SEND, cc=["ben@example.com"])
    assert asked.decision is ToolPolicyDecision.REQUIRE_APPROVAL
    assert asked.reason == ("Send an email to ana@example.com, with a copy to ben@example.com.")
    many = decide("email_send", **{**SEND, "to": [f"person{n}@example.com" for n in range(90)]})
    assert " more." in many.reason
    for name in ("email_take_mail", "email_propose_sender"):
        assert decide(name).decision is ToolPolicyDecision.ALLOW
    denied = email.approval_policy(StaticToolPolicy(deny=["email_send"]))
    request = policy_request("email_send", **SEND)
    assert asyncio.run(denied.authorize(request)).decision is ToolPolicyDecision.DENY

    schema = _tools(FakeEmail())["email_send"].schema
    assert set(email.review_fields()["email_send"]) == set(schema["properties"])
    ToolArgumentReview(email.review_fields(), binding_key=b"k" * 32)


def _reconcile(
    fake: FakeEmail, receipt: ToolEffectReceipt | None = None
) -> ToolEffectReconciliationResult:
    registration = _tools(fake)["email_send"].tool_effect_reconciler
    assert registration is not None
    registered = register_tool_effect_reconciler(
        registration, effect=ToolEffect.EXTERNAL, redactor=SecretRedactor()
    )
    call = ToolEffectReconciliationContext(
        session_id="session-1",
        session_instance_id="instance-1",
        tool_round_id="round-1",
        tool_call_id="call-1",
        tool_name="email_send",
        idempotency_key=KEY,
        intent_digest="a" * 64,
        arguments_digest="b" * 64,
        record_revision=1,
    )
    result = asyncio.run(registered.operation(context=call, receipt=receipt))
    return validate_reconciliation_result(result, registered=registered, context=call)


def test_the_reconciler_completes_only_a_message_the_service_sent() -> None:
    fake = FakeEmail()
    missing = _reconcile(fake)
    assert (missing.outcome, missing.retryable) == ("not_found", True)
    answer = _answer(_run(fake, "email_send", ctx={"idempotency_key": KEY}, **SEND))
    found = _reconcile(fake)
    assert found.outcome == "completed" and found.receipt is not None
    assert found.receipt.structured == answer

    def receipt(message_id: str) -> ToolEffectReceipt:
        return ToolEffectReceipt.model_validate(
            {
                **found.receipt.model_dump(),
                "receipt_schema": RECEIPT_SCHEMA,
                "source": "operator",
                "structured": {**answer, "id": message_id},
            }
        )

    assert _reconcile(fake, receipt(answer["id"])).outcome == "completed"
    assert _reconcile(fake, receipt("msg_99")).outcome == "conflict"

    for state in ("sending", "unknown"):
        unsettled = FakeEmail()
        unsettled.send_state = state
        _run(unsettled, "email_send", ctx={"idempotency_key": KEY}, **SEND)
        found_later = _reconcile(unsettled)
        assert (found_later.outcome, found_later.retryable) == ("not_found", True)
    assert _reconcile(FakeEmail(), receipt(answer["id"])).outcome == "conflict"


class _WorkerLost(FakeEmail):
    """The worker stops once the service has the send, before its answer is back."""

    async def request(self, slot: str, method: str, path: str, **kwargs: Any) -> Any:
        answer = await super().request(slot, method, path, **kwargs)
        if (method, path) == ("POST", "/v1/messages"):
            raise RuntimeError("the worker died")
        return answer


class _Sender(_Provider):
    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.requests.append(request)
        if len(self.requests) == 1:
            yield ModelStreamEvent.tool_call(id="send-call", name="email_send", arguments=SEND)
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
        else:
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})


def test_a_send_the_worker_lost_is_settled_by_lookup_and_names_its_session_store() -> None:
    async def scenario() -> None:
        fake = _WorkerLost()
        codec = PublicAuthorityAliasCodec(
            PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
        )
        store = InMemorySessionStore(public_authority_alias_codec=codec)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(_Sender(), default=True)
        app.register_agent(
            AgentSpec(name="desk", model="fake-model"), tools=email.tools(fake, include_writes=True)
        )
        try:
            request = RunRequest(
                session_id="weekly",
                agent_name="desk",
                messages=[Message.text("user", "Write to Ana.")],
            )
            events = [event async for event in app.run(request)]
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            [sent] = fake.sent
            assert sent.session == {"id": "weekly", "store_id": await store.read_store_identity()}

            started = next(e for e in events if e.type is EventType.TOOL_CALL_STARTED)
            target = await app.inspect_tool_effect(
                "weekly",
                tool_round_id=started.payload["tool_round_id"],
                tool_call_id=started.payload["tool_call_id"],
            )
            lookup = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
            assert [event async for event in app.reconcile_tool_effect(lookup)]
            assert (await store.load("weekly")).status is SessionStatus.COMPLETED
            [result] = [
                part
                for message in await store.load_transcript("weekly")
                for part in message.content
                if isinstance(part, ToolResultPart)
            ]
            assert json.loads(result.content)["id"] == sent.id and len(fake.sent) == 1
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_session_store_that_cant_be_read_stops_the_send() -> None:
    async def unreadable() -> str | None:
        raise ConnectionError("down")

    fake = FakeEmail()
    ctx = context(idempotency_key=KEY)
    ctx._bind_runtime_session_store_identity(unreadable)
    result = asyncio.run(_tools(fake)["email_send"].run(ctx, dict(SEND)))
    assert _error(result)["error"] == "session_store_unavailable" and fake.sent == []
