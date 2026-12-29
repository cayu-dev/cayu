"""Calls through an application's connection slots: to Cayu Cloud's broker as the Agent, or
straight to a local host."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from cayu.connections import (
    MAX_BODY_BYTES,
    MAX_RETRY_AFTER_SECONDS,
    CloudConnectionBroker,
    ConnectionCallError,
    LocalConnections,
    LocalSlot,
    retry_after_seconds,
)
from cayu.connections.client import broker_answer

BROKER = "https://api.example.test/v1/agent-connections"


def test_from_environment_is_inert_outside_cloud_and_refuses_a_url_alone() -> None:
    assert CloudConnectionBroker.from_environment({}) is None
    with pytest.raises(ValueError, match="CAYU_CONNECTIONS_TOKEN"):
        CloudConnectionBroker.from_environment({"CAYU_CONNECTIONS_URL": BROKER})
    broker = CloudConnectionBroker.from_environment(
        {"CAYU_CONNECTIONS_URL": BROKER, "CAYU_CONNECTIONS_TOKEN": "cayu_conn_x"}
    )
    assert broker is not None
    assert "cayu_conn_x" not in repr(broker)


def test_a_request_goes_to_the_slot_as_the_agent_and_answers_the_connectors_response() -> None:
    sent: list[httpx.Request] = []

    def broker(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "status": 201,
                "headers": [["content-type", "application/json"]],
                "body": base64.b64encode(b'{"ok":true}').decode(),
            },
        )

    client = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(broker)
    )
    answer = asyncio.run(
        client.request(
            "warehouse",
            "post",
            "/api/v2/statements",
            query={"async": "true", "tag": ["a", "b"]},
            headers={"Content-Type": "application/json"},
            body=b'{"statement":"select 1"}',
        )
    )

    [request] = sent
    assert str(request.url) == f"{BROKER}/warehouse/request"
    assert request.headers["authorization"] == "Bearer cayu_conn_x"
    assert json.loads(request.content) == {
        "method": "POST",
        "path": "/api/v2/statements",
        "query": {"async": "true", "tag": ["a", "b"]},
        "headers": {"content-type": "application/json"},
        "body": base64.b64encode(b'{"statement":"select 1"}').decode(),
    }
    assert (answer.status, answer.header("Content-Type"), answer.body) == (
        201,
        "application/json",
        b'{"ok":true}',
    )


def test_a_broker_refusal_names_its_code() -> None:
    def broker(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"detail": {"code": "connection_unbound", "message": "The slot crm isn't bound."}},
        )

    client = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(broker)
    )
    with pytest.raises(ConnectionCallError) as caught:
        asyncio.run(client.request("crm", "GET", "/v1/records"))
    assert (caught.value.code, caught.value.status) == ("connection_unbound", 404)
    assert str(caught.value) == "The slot crm isn't bound."


def test_a_broker_refusal_carries_its_retry_after() -> None:
    def refused(retry_after: str | None) -> ConnectionCallError:
        def broker(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                headers={} if retry_after is None else {"Retry-After": retry_after},
                json={"detail": {"code": "too_many_calls", "message": "Too many calls."}},
            )

        client = CloudConnectionBroker(
            url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(broker)
        )
        with pytest.raises(ConnectionCallError) as caught:
            asyncio.run(client.request("crm", "GET", "/v1"))
        return caught.value

    error = refused("2")
    assert (error.code, error.status, error.retry_after) == ("too_many_calls", 429, 2.0)
    assert refused(None).retry_after is None
    assert refused("soon").retry_after is None
    assert refused("999999999").retry_after == MAX_RETRY_AFTER_SECONDS
    assert retry_after_seconds("\u00b2") is None
    assert retry_after_seconds("  ") is None
    later = format_datetime(datetime.now(UTC) + timedelta(seconds=90), usegmt=True)
    assert 80 < (refused(later).retry_after or 0) <= 90


def test_local_connections_send_straight_to_the_slots_host() -> None:
    sent: list[httpx.Request] = []

    def host(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(302, headers={"location": "https://elsewhere.test/"})

    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test", {"x-acme-key": "dev-key"})},
        transport=httpx.MockTransport(host),
    )
    answer = asyncio.run(
        local.request("crm", "GET", "/v1/records", headers={"X-Acme-Key": "ignored"})
    )

    assert answer.status == 302
    assert sent[0].headers.get_list("x-acme-key") == ["dev-key"]
    assert "dev-key" not in repr(LocalSlot("https://api.acme.test", {"x-acme-key": "dev-key"}))
    with pytest.raises(ConnectionCallError) as caught:
        asyncio.run(local.request("warehouse", "GET", "/"))
    assert caught.value.code == "connection_unbound"


def test_an_integer_in_a_query_is_sent_as_its_decimal_text() -> None:
    to_broker: list[httpx.Request] = []
    to_host: list[httpx.Request] = []

    def broker(request: httpx.Request) -> httpx.Response:
        to_broker.append(request)
        return httpx.Response(200, json={"status": 200, "headers": [], "body": ""})

    def host(request: httpx.Request) -> httpx.Response:
        to_host.append(request)
        return httpx.Response(200)

    query = {"per_page": 5, "ids": [7, "8"], "page": -1, "state": "open"}
    cloud = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(broker)
    )
    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test")}, transport=httpx.MockTransport(host)
    )
    asyncio.run(cloud.request("crm", "GET", "/v1/records", query=query))
    asyncio.run(local.request("crm", "GET", "/v1/records", query=query))

    assert json.loads(to_broker[0].content)["query"] == {
        "per_page": "5",
        "ids": ["7", "8"],
        "page": "-1",
        "state": "open",
    }
    assert to_host[0].url.params.multi_items() == [
        ("per_page", "5"),
        ("ids", "7"),
        ("ids", "8"),
        ("page", "-1"),
        ("state", "open"),
    ]


@pytest.mark.parametrize(
    ("query", "message"),
    [
        (
            {"draft": True},
            "query['draft'] must be a string, an integer or a list of them, not bool",
        ),
        (
            {"per_page": 5.0},
            "query['per_page'] must be a string, an integer or a list of them, not float",
        ),
        (
            {"cursor": b"abc"},
            "query['cursor'] must be a string, an integer or a list of them, not bytes",
        ),
        ({"ids": {7}}, "query['ids'] must be a string, an integer or a list of them, not set"),
        (
            {"since": None},
            "query['since'] must be a string, an integer or a list of them, not NoneType",
        ),
        ({"ids": [7, False]}, "query['ids'][1] must be a string or an integer, not bool"),
        ({"ids": ["a", 1.5]}, "query['ids'][1] must be a string or an integer, not float"),
    ],
)
def test_a_query_value_of_another_type_is_refused_naming_its_key_before_anything_is_sent(
    query: Any, message: str
) -> None:
    sent: list[httpx.Request] = []

    def anywhere(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    cloud = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(anywhere)
    )
    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test")}, transport=httpx.MockTransport(anywhere)
    )
    for client in (cloud, local):
        with pytest.raises(TypeError) as caught:
            asyncio.run(client.request("crm", "GET", "/v1/records", query=query))
        assert str(caught.value) == f"{message}."
    assert sent == []


@pytest.mark.parametrize(
    "path",
    [
        "@evil.test/x",
        ".evil.test/x",
        "/v1/../admin",
        "/v1/%2e%2e/admin",
        "/v1/a%2F..%2Fadmin",
        "//evil.test/x",
        "/%2Fevil.test/x",
        "/v1/a%2F%2Fb",
        "/a%5cb",
        "/a\\b",
        "/a%00b",
        "/a?b",
        "/a#b",
    ],
)
def test_a_path_that_could_leave_the_host_is_refused_before_anything_is_sent(path: str) -> None:
    sent: list[httpx.Request] = []

    def host(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test", {"x-acme-key": "dev-key"})},
        transport=httpx.MockTransport(host),
    )
    broker = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(host)
    )
    for client in (local, broker):
        with pytest.raises(ConnectionCallError) as caught:
            asyncio.run(client.request("crm", "GET", path))
        assert caught.value.code == "path_invalid"
    assert sent == []


@pytest.mark.parametrize(
    "path",
    [
        "/repos/acme/widgets/labels/area%2Fruntime",
        "/repos/acme/widgets/contents/docs/C%23.md",
        "/repos/acme/widgets/contents/why%3F.md",
    ],
)
def test_a_slash_hash_or_question_mark_inside_a_segment_is_sent_still_encoded(path: str) -> None:
    sent: list[httpx.Request] = []

    def host(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.host == "api.example.test":
            return httpx.Response(200, json={"status": 204, "headers": [], "body": ""})
        return httpx.Response(204)

    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test")}, transport=httpx.MockTransport(host)
    )
    broker = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(host)
    )
    for client in (local, broker):
        assert asyncio.run(client.request("crm", "DELETE", path)).status == 204

    assert sent[0].url.raw_path.decode() == path
    assert json.loads(sent[1].content)["path"] == path


def test_headers_twice_and_an_oversized_body_are_refused_before_sending() -> None:
    def never(_: httpx.Request) -> httpx.Response:
        raise AssertionError("nothing is sent")

    broker = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(never)
    )
    with pytest.raises(ConnectionCallError) as caught:
        asyncio.run(broker.request("crm", "GET", "/v1", headers={"X-Key": "a", "x-key": "b"}))
    assert caught.value.code == "headers_invalid"
    with pytest.raises(ConnectionCallError) as caught:
        asyncio.run(broker.request("crm", "POST", "/v1", body=b"x" * (MAX_BODY_BYTES + 1)))
    assert caught.value.code == "body_too_large"


@pytest.mark.parametrize("slot", ["..", ".", "Warehouse", "a/b", "-x", ""])
def test_a_slot_that_isnt_a_slot_name_never_reaches_a_route(slot: str) -> None:
    def never(_: httpx.Request) -> httpx.Response:
        raise AssertionError("nothing is sent")

    broker = CloudConnectionBroker(
        url=BROKER, token="cayu_conn_x", transport=httpx.MockTransport(never)
    )
    with pytest.raises(ConnectionCallError) as caught:
        asyncio.run(broker.request(slot, "GET", "/x"))
    assert caught.value.code == "slot_invalid"


class _Recorded(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.closed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        assert not self.closed
        return httpx.Response(200, json={"status": 200, "headers": [], "body": ""})

    async def aclose(self) -> None:
        self.closed = True


def test_an_applications_transport_stays_open_across_calls() -> None:
    transport = _Recorded()
    broker = CloudConnectionBroker(url=BROKER, token="cayu_conn_x", transport=transport)
    local = LocalConnections({"crm": LocalSlot("https://api.acme.test")}, transport=transport)

    async def calls() -> None:
        await asyncio.gather(
            broker.request("crm", "GET", "/x"),
            broker.request("crm", "GET", "/y"),
            local.request("crm", "GET", "/z"),
        )

    asyncio.run(calls())
    assert not transport.closed


def test_a_local_slot_never_takes_the_applications_host_header() -> None:
    sent: list[httpx.Request] = []

    def host(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test", {"authorization": "Bearer slot-secret"})},
        transport=httpx.MockTransport(host),
    )
    asyncio.run(local.request("crm", "GET", "/", headers={"Host": "attacker.example"}))

    assert sent[0].headers["host"] == "api.acme.test"


@pytest.mark.parametrize(
    ("code", "ambiguous"),
    [
        # Refused before the connector carried the call out.
        ("agent_credential_invalid", False),
        ("connection_unbound", False),
        ("connection_unavailable", False),
        ("connection_not_ready", False),
        ("connector_not_brokered", False),
        ("credential_invalid", False),
        ("scope_not_allowed", False),
        ("path_not_allowed", False),
        ("path_invalid", False),
        ("method_not_allowed", False),
        ("headers_invalid", False),
        ("body_too_large", False),
        ("request_too_large", False),
        ("too_many_calls", False),
        # Answered by the host itself, before anything is sent on.
        ("message_not_own", False),
        ("fact_not_declared", False),
        ("fact_unavailable", False),
        ("scope_not_offered", False),
        ("issue_review_required", False),
        ("request_timed_out", False),
        ("agent_quarantined", False),
        ("organization_suspended", False),
        # Agent email's refusals: the refused call sent nothing.
        ("mail_daily_cap_reached", False),
        ("mail_invalid", False),
        ("mail_message_not_found", False),
        ("mail_not_declared", False),
        ("mail_off", False),
        ("mail_over_limit", False),
        ("mail_rejected", False),
        ("mail_sending_paused", False),
        ("mail_unavailable", False),
        ("recipient_suppressed", False),
        ("send_key_reused", False),
        ("senders_in_code", False),
        # May follow the connector's carrying it out.
        (None, True),
        # A filing's record that couldn't be confirmed, after the call may have gone out.
        ("issue_review_unavailable", True),
        ("connector_failed", True),
        ("upstream_failed", True),
        ("upstream_response_too_large", True),
        ("a_code_this_release_doesnt_know", True),
    ],
)
def test_only_a_refusal_made_before_sending_is_unambiguous(
    code: str | None, ambiguous: bool
) -> None:
    assert ConnectionCallError("Failed.", code=code).ambiguous is ambiguous


@pytest.mark.parametrize("code", ["connection_unbound", "upstream_failed", None])
def test_what_the_host_says_was_sent_decides_whatever_the_code(code: str | None) -> None:
    assert ConnectionCallError("Failed.", code=code, sent=True).ambiguous is True
    assert ConnectionCallError("Failed.", code=code, sent=False).ambiguous is False


def test_a_local_answer_over_the_brokers_limit_is_refused_as_too_large() -> None:
    def host(request: httpx.Request) -> httpx.Response:
        size = MAX_BODY_BYTES + (1 if request.url.path == "/large" else 0)
        return httpx.Response(201, content=b"x" * size)

    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test")}, transport=httpx.MockTransport(host)
    )
    assert len(asyncio.run(local.request("crm", "POST", "/fits")).body) == MAX_BODY_BYTES
    with pytest.raises(ConnectionCallError) as caught:
        asyncio.run(local.request("crm", "POST", "/large"))
    assert caught.value.code == "upstream_response_too_large"
    assert caught.value.ambiguous is True


def test_a_local_slot_asks_for_an_uncompressed_answer_whatever_the_application_asks() -> None:
    sent: list[httpx.Request] = []

    def host(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    local = LocalConnections(
        {"crm": LocalSlot("https://api.acme.test")}, transport=httpx.MockTransport(host)
    )
    asyncio.run(local.request("crm", "GET", "/v1", headers={"Accept-Encoding": "gzip"}))
    assert sent[0].headers["accept-encoding"] == "identity"


@pytest.mark.parametrize(("said", "sent"), [(True, True), (False, False), ("false", None)])
def test_a_refusal_keeps_what_the_host_said_was_sent_only_when_it_is_a_bool(
    said: object, sent: bool | None
) -> None:
    detail = {"code": "connection_unbound", "message": "No.", "sent": said}
    with pytest.raises(ConnectionCallError) as caught:
        broker_answer(httpx.Response(404, json={"detail": detail}))
    assert caught.value.sent is sent
