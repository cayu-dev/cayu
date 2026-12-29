"""``EmailClient`` against the fake email: what each call sends and answers, and how it fails."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Awaitable
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

import httpx
import pytest
from tests.connector_broker_support import BROKER, Answer, FakeBroker, Sent

from cayu.connections import (
    MAX_BODY_BYTES,
    CloudConnectionBroker,
    ConnectionCallError,
)
from cayu.connectors import email
from cayu.connectors.email.testing import FakeEmail

SESSION = {"id": "session-1", "store_id": "a" * 32}
OTHER = {"id": "session-1", "store_id": "b" * 32}
NOON = datetime(2027, 3, 1, 12, tzinfo=UTC)
_T = TypeVar("_T")


def _run(work: Awaitable[_T]) -> _T:
    async def main() -> _T:
        return await work

    return asyncio.run(main())


def _refused(work: Awaitable[Any]) -> email.EmailError:
    with pytest.raises(email.EmailError) as caught:
        _run(work)
    return caught.value


def _send(fake: FakeEmail, key: str = "k1", **changes: Any) -> dict[str, Any]:
    return _run(_sending(fake, key, **changes))


def _sending(fake: FakeEmail, key: str = "k1", **changes: Any) -> Awaitable[dict[str, Any]]:
    given: dict[str, Any] = {"to": ["ana@example.com"], "subject": "Hello", "text": "Hi Ana"}
    given.update(changes)
    return fake.client().send(key=key, **given)


def test_a_send_puts_every_argument_in_the_body_and_nothing_it_wasnt_given() -> None:
    message = {"id": "msg_01", "state": "sent"}
    broker = FakeBroker(lambda _: Answer(body={"replayed": False, "message": message}))
    client = email.EmailClient(broker.client, "desk")
    _run(client.send(["ana@example.com"], "", "Hi", key="k"))
    _run(
        client.send(
            ("ana@example.com",),
            "Hello",
            "Héllo",
            key="k",
            cc=["ben@example.com"],
            html="<p>Héllo</p>",
            attachments=[email.EmailAttachment("a.txt", "text/plain", b"\x00a")],
            in_reply_to="msg_09",
            session=SESSION,
        )
    )
    least, whole = broker.sent
    assert (least.slot, least.method, least.path) == ("desk", "POST", "/v1/messages")
    assert (least.query, least.headers) == ({}, {})
    assert least.json() == {"key": "k", "to": ["ana@example.com"], "subject": "", "text": "Hi"}
    assert whole.json() == {
        "key": "k",
        "to": ["ana@example.com"],
        "cc": ["ben@example.com"],
        "subject": "Hello",
        "text": "Héllo",
        "html": "<p>Héllo</p>",
        "attachments": [
            {
                "filename": "a.txt",
                "content_type": "text/plain",
                "content": base64.b64encode(b"\x00a").decode(),
            }
        ],
        "in_reply_to": "msg_09",
        "session": SESSION,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"key": ""},
        {"to": "ana@example.com"},
        {"to": [1]},
        {"cc": "ben@example.com"},
        {"text": None},
        {"attachments": [{"filename": "a.txt"}]},
        {"in_reply_to": " "},
        {"session": {"id": "session-1"}},
        {"session": {"id": "", "store_id": None}},
    ],
)
def test_an_argument_of_the_wrong_type_is_refused_before_sending(changes: dict[str, Any]) -> None:
    fake = FakeEmail()
    with pytest.raises(ValueError):
        _send(fake, **changes)
    assert fake.requests == []


def test_the_same_key_is_the_same_send_and_another_message_under_it_is_refused() -> None:
    fake = FakeEmail()
    first = _send(fake, session=SESSION)
    assert first["replayed"] is False
    assert first["message"]["session"] == SESSION
    fake.paused, fake.daily_cap = "operator", 0
    again = _send(fake, session=OTHER)
    assert again == {"replayed": True, "message": first["message"]}

    error = _refused(_sending(fake, text="Something else"))
    assert (error.code, error.status) == ("send_key_reused", 409)
    assert error.detail == {"message_id": first["message"]["id"]}
    assert error.ambiguous is False
    [sent] = fake.sent
    assert (sent.to, sent.text, sent.key) == (("ana@example.com",), "Hi Ana", "k1")


def test_a_lost_answer_is_ambiguous_and_the_key_settles_it() -> None:
    fake = FakeEmail()
    client = fake.client()
    fake.lose_answer(carried_out=True)
    error = _refused(_sending(fake))
    assert (error.code, error.ambiguous) == (None, True)
    found = _run(client.find_send("k1"))
    assert found is not None and found["state"] == "sent"
    assert _send(fake)["replayed"] is True

    fake.lose_answer(carried_out=False)
    assert _refused(_sending(fake, "k2")).ambiguous is True
    assert _run(client.find_send("k2")) is None
    assert _send(fake, "k2")["replayed"] is False
    assert len(fake.sent) == 2


@pytest.mark.parametrize(
    ("answer", "ambiguous"),
    [
        (httpx.Response(502, text="Bad gateway"), True),
        (httpx.Response(500, json={"detail": "Internal error"}), True),
        (httpx.Response(200, json={"status": 200, "headers": [], "body": ""}), True),
        (httpx.Response(200, json={"status": 502, "headers": [], "body": ""}), True),
        (httpx.Response(502, json={"detail": {"code": "upstream_failed"}}), True),
        (httpx.Response(502, json={"detail": {"code": "mail_unavailable"}}), False),
        (httpx.Response(403, json={"detail": {"code": "agent_quarantined"}}), False),
        # A refusal a later service adds is a refusal all the same.
        (httpx.Response(409, json={"detail": {"code": "a_later_refusal"}}), False),
    ],
)
def test_only_a_send_without_a_readable_answer_is_ambiguous(
    answer: httpx.Response, ambiguous: bool
) -> None:
    broker = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_test", transport=httpx.MockTransport(lambda _: answer)
    )
    client = email.EmailClient(broker)
    assert _refused(client.send(["ana@example.com"], "", "Hi", key="k")).ambiguous is ambiguous
    assert _refused(client.settings()).ambiguous is False


def test_a_refusal_keeps_all_its_detail_and_its_wait() -> None:
    detail = {
        "code": "mail_daily_cap_reached",
        "message": "The admin can raise it.",
        "daily_cap": 100,
        "refused_by": {"limit": "daily_cap", "changed_by": "organization_admin"},
    }
    answer = httpx.Response(429, json={"detail": detail}, headers={"retry-after": "60"})
    broker = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_test", transport=httpx.MockTransport(lambda _: answer)
    )
    error = _refused(email.EmailClient(broker).send(["ana@example.com"], "", "Hi", key="k"))
    assert str(error) == "The admin can raise it."
    assert (error.code, error.status, error.retry_after) == ("mail_daily_cap_reached", 429, 60.0)
    assert error.detail == {
        "daily_cap": 100,
        "refused_by": {"limit": "daily_cap", "changed_by": "organization_admin"},
    }
    assert isinstance(error.__cause__, ConnectionCallError)
    assert error.__cause__.detail == error.detail


def test_waiting_mail_is_taken_only_by_confirming_it() -> None:
    fake = FakeEmail(senders=["ana@example.com"])
    client = fake.client()

    async def work() -> None:
        first = await fake.receive(
            "Ana@example.com", "Yes.\n> Tuesday?", new_text="Yes.", subject="Re"
        )
        second = await fake.receive("ana@example.com", "And one more")
        page = await client.waiting(limit=1)
        [item] = page["items"]
        assert (item["id"], item["new_text"], item["state"]) == (first, "Yes.", "waiting")
        assert "text" not in item and item["allowed_by"] == "senders_list"
        assert (await client.waiting(limit=1))["items"] == [item]

        assert [each["outcome"] for each in await client.confirm([first, "msg_99"], SESSION)] == [
            "picked_up",
            "not_found",
        ]
        # The page after a message since taken goes on from it.
        rest = await client.waiting(cursor=page["next_cursor"])
        assert [each["id"] for each in rest["items"]] == [second]
        assert rest["next_cursor"] is None
        [again] = await client.confirm([first], SESSION)
        assert again["outcome"] == "picked_up"
        # The same session id in another store is another session.
        [other] = await client.confirm([first], OTHER)
        assert other["outcome"] == "already_picked_up"
        assert other["picked_up"]["session"] == SESSION

    _run(work())


def test_mail_is_let_in_from_a_listed_sender_or_as_a_reply_and_held_otherwise() -> None:
    fake = FakeEmail(senders=["ana@example.com"])
    client = fake.client()

    async def work() -> None:
        sent = (await client.send(["ben@example.com"], "Hi", "Hi Ben", key="k"))["message"]
        reply = await fake.receive("ben@example.com", "Hi back", in_reply_to=sent["id"])
        message = await client.read_message(reply)
        assert message["allowed_by"] == "reply"
        assert message["in_reply_to"] == sent["id"]
        assert message["thread_id"] == sent["thread_id"]
        # A follow-up to the reply still answers what the Agent sent.
        followed = await fake.receive("ben@example.com", "Also", in_reply_to=reply)
        assert fake.message(followed)["in_reply_to"] == sent["id"]

        held = [
            await fake.receive("ben@example.com", "A new thread"),
            await fake.receive("cy@example.com", "Hi", in_reply_to=sent["id"]),
            await fake.receive("ana@example.com", "Hi", sender_proven=False),
        ]
        assert list(fake.held) == held
        with pytest.raises(email.EmailError) as caught:
            await client.read_message(held[0])
        assert caught.value.code == "mail_message_not_found"
        await fake.release(held[0])
        assert (await client.read_message(held[0]))["allowed_by"] == "admin_release"
        assert [item["id"] for item in (await client.waiting())["items"]] == [
            reply,
            followed,
            held[0],
        ]

    _run(work())


def test_the_list_filters_and_pages_newest_first() -> None:
    fake = FakeEmail(senders=["ana@example.com"])
    client = fake.client()

    async def work() -> None:
        got = [await fake.receive("ana@example.com", "x", subject=f"Mail {n}") for n in range(3)]
        sent = (await client.send(["ben@example.com"], "Report", "Hi", key="k"))["message"]["id"]
        first = await client.list_messages(limit=3)
        rest = await client.list_messages(limit=3, cursor=first["next_cursor"])
        assert [item["id"] for item in first["items"]] == [sent, got[2], got[1]]
        assert [item["id"] for item in rest["items"]] == [got[0]] and rest["next_cursor"] is None
        assert not {"text", "new_text"} & set(first["items"][0])

        async def ids(**query: Any) -> list[str]:
            return [item["id"] for item in (await client.list_messages(**query))["items"]]

        assert await ids(direction="sent") == [sent]
        assert await ids(search="BEN@") == [sent]
        assert await ids(search="mail 1") == [got[1]]
        await client.confirm([got[0]], SESSION)
        assert await ids(state="picked_up") == [got[0]]
        thread = fake.message(got[1])["thread_id"]
        assert await ids(thread_id=thread) == [got[1]]

    _run(work())


def test_a_message_and_its_contents_are_read_by_id() -> None:
    fake = FakeEmail(senders=["ana@example.com"])
    client = fake.client()
    large = b"0123456789" * (MAX_BODY_BYTES // 10 + 1)

    async def work() -> None:
        got = await fake.receive(
            "ana@example.com",
            "New\n> old",
            new_text="New",
            html="<p>New</p>",
            attachments=[email.EmailAttachment("big.bin", "application/octet-stream", large)],
        )
        assert "text" not in await client.read_message(got)
        message = await client.read_message(got, include_text=True)
        assert (message["new_text"], message["text"]) == ("New", "New\n> old")
        [file] = message["attachments"]
        assert (file["filename"], file["bytes"]) == ("big.bin", len(large))

        html = await client.read_content(got, "html")
        assert (html.content, html.content_type) == (b"<p>New</p>", "text/html; charset=utf-8")
        assert html.next_offset is None
        part = await client.read_content(got, file["id"])
        assert (len(part.content), part.total_bytes) == (MAX_BODY_BYTES, len(large))
        assert part.next_offset == MAX_BODY_BYTES
        rest = await client.read_content(got, file["id"], offset=part.next_offset)
        assert part.content + rest.content == large and rest.next_offset is None

    _run(work())


def test_a_text_is_left_out_only_when_the_answer_cant_carry_it() -> None:
    fake = FakeEmail(senders=["ana@example.com"])
    client = fake.client()

    async def work() -> None:
        # Measured as sent, in UTF-8: escaped, these would pass the limit.
        accented = await fake.receive("ana@example.com", "\u00e9" * 900_000)
        message = await client.read_message(accented, include_text=True)
        assert message["text"] == message["new_text"] == "\u00e9" * 900_000
        await client.confirm([accented], SESSION)

        large = await fake.receive("ana@example.com", "x" * MAX_BODY_BYTES)
        await fake.receive("ana@example.com", "Next")
        answer = await fake.request("email", "GET", "/v1/waiting")
        assert len(answer.body) <= MAX_BODY_BYTES
        first, second = (await client.waiting())["items"]
        assert (first["id"], first["new_text"]) == (large, None)
        assert first["new_text_bytes"] == MAX_BODY_BYTES and second["new_text"] == "Next"
        assert len((await client.read_content(large, "new_text")).content) == MAX_BODY_BYTES

    _run(work())


def test_an_id_stays_one_segment_of_the_path() -> None:
    def answer(sent: Sent) -> Answer:
        return Answer(body={"message": {"id": "x"}})

    broker = FakeBroker(answer)
    _run(email.EmailClient(broker.client).read_message("a/b?c"))
    assert broker.sent[0].path == "/v1/messages/a%2Fb%3Fc"


def test_a_sender_is_proposed_once_and_a_person_decides() -> None:
    fake = FakeEmail()
    client = fake.client()
    first = _run(client.propose_sender("ana@example.com", "Our supplier"))
    assert first["state"] == "pending"
    assert _run(client.propose_sender("Ana@example.com")) == first
    fake.decide("ana@example.com", allow=False)
    assert _run(client.propose_sender("ana@example.com"))["state"] == "denied"
    fake.decide("ana@example.com", allow=True)
    assert _run(client.settings())["senders"] == {
        "managed_in": "cloud",
        "addresses": ["ana@example.com"],
    }
    # Denied after all, it is off the list again.
    fake.decide("ana@example.com", allow=False)
    assert fake.senders == set()
    assert _run(client.propose_sender("ana@example.com"))["state"] == "denied"
    fake.decide("ana@example.com", allow=True)
    # Removed from the list, it may be proposed again.
    fake.senders.clear()
    assert _run(client.propose_sender("ana@example.com"))["state"] == "pending"
    fake.senders_in_code = True
    assert _refused(client.propose_sender("ben@example.com")).code == "senders_in_code"


def _refusals() -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
    return [
        ("mail_off", {"mail_on": False}, {}, {"limit": "mail", "changed_by": "operator"}),
        ("mail_not_declared", {"declared": False}, {}, {}),
        ("scope_not_allowed", {"scopes": {"mail:read"}}, {}, {}),
        ("mail_invalid", {}, {"to": ["Ana <ana@example.com>"]}, {}),
        ("mail_invalid", {}, {"cc": ["ANA@example.com"]}, {}),
        ("mail_invalid", {}, {"subject": "a\nb"}, {}),
        ("mail_message_not_found", {}, {"in_reply_to": "msg_99"}, {}),
        (
            "mail_over_limit",
            {"max_recipients": 1},
            {"cc": ["ben@example.com"]},
            {"limit": "recipients", "changed_by": "mail_service"},
        ),
        (
            "mail_over_limit",
            {"max_message_bytes": 3},
            {},
            {"limit": "message_bytes", "changed_by": "mail_service"},
        ),
        (
            "mail_sending_paused",
            {"paused": "bounces"},
            {},
            {"limit": "sending", "changed_by": "operator"},
        ),
        (
            "recipient_suppressed",
            {"suppressed": {"ana@example.com": "bounced"}},
            {},
            {"limit": "suppressed_recipients", "changed_by": "operator"},
        ),
        (
            "mail_daily_cap_reached",
            {"daily_cap": 0},
            {},
            {"limit": "daily_cap", "changed_by": "organization_admin"},
        ),
        (
            "mail_daily_cap_reached",
            {"daily_cap": 0, "daily_cap_ceiling": 0},
            {},
            {"limit": "daily_cap_ceiling", "changed_by": "operator"},
        ),
    ]


@pytest.mark.parametrize(("code", "state", "changes", "refused_by"), _refusals())
def test_the_fake_refuses_as_the_service_does_and_a_refused_call_sends_nothing(
    code: str, state: dict[str, Any], changes: dict[str, Any], refused_by: dict[str, Any]
) -> None:
    fake = FakeEmail(clock=lambda: NOON)
    before = {name: getattr(fake, name) for name in state}
    for name, value in state.items():
        setattr(fake, name, value)
    error = _refused(_sending(fake, **changes))
    assert (error.code, error.ambiguous) == (code, False)
    assert error.detail.get("refused_by", {}) == refused_by
    assert isinstance(error.__cause__, ConnectionCallError) and not error.__cause__.ambiguous
    if code == "mail_daily_cap_reached":
        assert error.detail["resets_at"] == "2027-03-02T00:00:00Z"
        assert error.retry_after == 12 * 60 * 60
    assert fake.sent == []
    for name, value in before.items():
        setattr(fake, name, value)
    assert _send(fake)["replayed"] is False


def test_the_cap_counts_a_utc_day_and_a_bounce_suppresses_its_recipient() -> None:
    now = [NOON]
    fake = FakeEmail(clock=lambda: now[0])
    fake.daily_cap = 1
    sent = _send(fake)["message"]["id"]
    assert _refused(_sending(fake, "k2")).code == "mail_daily_cap_reached"
    now[0] += timedelta(days=1)
    assert _run(fake.client().settings())["sending"]["sent_today"] == 0
    _run(fake.bounce(sent, "ana@example.com"))
    found = _run(fake.client().find_send("k1"))
    assert found is not None and found["recipients"][0]["state"] == "bounced"
    error = _refused(_sending(fake, "k2"))
    assert error.detail["recipients"] == [{"address": "ana@example.com", "reason": "bounced"}]


def test_addresses_a_test_sets_are_compared_without_regard_to_case() -> None:
    fake = FakeEmail()
    fake.suppressed = {"Ana@example.com": "bounced"}
    assert _refused(_sending(fake)).code == "recipient_suppressed"
    fake.senders = {"Ben@example.com"}
    got = _run(fake.receive("ben@example.com", "Hi"))
    assert fake.message(got)["allowed_by"] == "senders_list"


def test_a_chosen_refusal_does_nothing_and_unknown_calls_are_refused() -> None:
    fake = FakeEmail()
    fake.refuse("mail_unavailable", "POST", status=502, retry_after=5)
    error = _refused(_sending(fake))
    assert (error.code, error.status, error.retry_after) == ("mail_unavailable", 502, 5)
    assert fake.sent == [] and _send(fake)["replayed"] is False

    for slot, method, path, code in (
        ("other", "GET", "/v1/settings", "connection_unbound"),
        ("email", "GET", "/v1/drafts", "path_not_allowed"),
        ("email", "DELETE", "/v1/messages", "method_not_allowed"),
    ):
        with pytest.raises(ConnectionCallError) as caught:
            _run(fake.request(slot, method, path))
        assert caught.value.code == code
    with pytest.raises(ConnectionCallError) as caught:
        _run(fake.request("email", "GET", "/v1/messages", query={"folder": "x"}))
    assert (caught.value.code, caught.value.detail) == ("mail_invalid", {"field": "folder"})


def test_the_fake_reads_a_list_of_one_query_value_as_that_value_and_refuses_repeats() -> None:
    fake = FakeEmail(senders=["ana@example.com"])
    for text in ("first", "second"):
        _run(fake.receive("ana@example.com", text))

    def waiting(limit: Any) -> int:
        answer = _run(fake.request("email", "GET", "/v1/waiting", query={"limit": limit}))
        return len(json.loads(answer.body)["items"])

    assert (waiting(1), waiting([1]), waiting(["1"]), waiting([])) == (1, 1, 1, 2)
    assert [call.query for call in fake.requests] == [{"limit": "1"}] * 3 + [{}]
    with pytest.raises(ConnectionCallError) as caught:
        waiting([1, 2])
    assert (caught.value.code, caught.value.detail) == ("mail_invalid", {"field": "limit"})
    assert fake.requests[-1].query == {}


def test_without_a_client_off_cloud_the_client_says_what_to_give(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CAYU_CONNECTIONS_URL", raising=False)
    with pytest.raises(ValueError, match="FakeEmail"):
        email.EmailClient()
