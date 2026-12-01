"""Slots bound to the asking person's own connection: the identity each broker call site
forwards while a verified request is served, the listing, and Cayu Cloud's refusals."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from tests.connector_broker_support import Answer, FakeBroker, Refusal, Sent, context, served

from cayu.connections import ASKER_REFUSALS, ConnectionCallError
from cayu.connectors import github, sap, slack, snowflake
from cayu.tools import Tool, ToolResult

#: A router-signed identity as an Agent receives it: forwarded exactly as it is.
IDENTITY = "eyJhbGciOiJFUzI1NiJ9.eyJzdWIiOiJwZXJzb24tMSJ9.c2lnbmF0dXJlLV8"
_SLACK_OK = Answer(body={"ok": True, "channels": [], "response_metadata": {"next_cursor": ""}})


def _tool(tools: list[Tool], name: str) -> Tool:
    return next(tool for tool in tools if tool.name == name)


def _run(tool: Tool, **arguments: Any) -> ToolResult:
    return asyncio.run(served(IDENTITY, lambda: tool.run(context(), arguments)))


def _slack(broker: FakeBroker) -> Tool:
    return _tool(slack.tools(broker.client, slot="team-slack"), "slack_list_channels")


def _snowflake(broker: FakeBroker) -> Tool:
    return _tool(snowflake.tools(broker.client, slot="warehouse"), "snowflake_query")


def test_the_broker_forwards_the_identity_unchanged_only_inside_a_served_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    broker = FakeBroker(lambda _: Answer(body={}))

    with caplog.at_level(logging.DEBUG):
        asyncio.run(served(IDENTITY, lambda: broker.client.request("warehouse", "GET", "/rows")))
        asyncio.run(broker.client.request("warehouse", "GET", "/rows"))

    assert [sent.asker for sent in broker.sent] == [IDENTITY, None]
    # Nor in the request the connector gets, nor any log line.
    assert all("x-cayu-identity" not in sent.headers for sent in broker.sent)
    assert IDENTITY not in caplog.text
    assert IDENTITY not in repr(broker.client)


def test_each_connector_forwards_who_is_asking() -> None:
    slack_broker = FakeBroker(lambda _: _SLACK_OK)
    _run(_slack(slack_broker))
    snowflake_broker = FakeBroker(
        lambda _: Answer(body={"resultSetMetaData": {"rowType": [], "numRows": 0}, "data": []})
    )
    _run(_snowflake(snowflake_broker), statement="select 1")
    sap_broker = FakeBroker(lambda _: Answer(body={"d": {"results": []}}))
    _run(_tool(sap.tools(sap_broker.client, slot="erp"), "sap_suppliers"), suppliers=["S1"])
    github_broker = FakeBroker(lambda _: Answer(body={"id": 1}))
    gh = github.GitHubClient(github_broker.client)
    asyncio.run(served(IDENTITY, lambda: gh.get("/repos/acme/widgets")))

    for broker in (slack_broker, snowflake_broker, sap_broker, github_broker):
        assert broker.sent
        assert {sent.asker for sent in broker.sent} == {IDENTITY}


@pytest.mark.parametrize("code", sorted(ASKER_REFUSALS))
def test_each_asker_refusal_is_a_typed_unambiguous_error_with_clouds_message(code: str) -> None:
    message = f"Cloud's words for {code}."
    broker = FakeBroker(lambda _: Refusal(403, code, message))

    with pytest.raises(ConnectionCallError) as raised:
        asyncio.run(broker.client.request("warehouse", "POST", "/statements", body=b"{}"))

    assert raised.value.code == code
    assert raised.value.status == 403
    assert str(raised.value) == message
    # Cloud sent nothing: even a write may be retried once the reason is fixed.
    assert raised.value.ambiguous is False


@pytest.mark.parametrize("code", sorted(ASKER_REFUSALS))
def test_each_asker_refusal_reaches_a_toolkits_tool_as_a_clear_reason(code: str) -> None:
    message = f"Cloud's words for {code}."
    broker = FakeBroker(lambda _: Refusal(403, code, message))

    result = _run(_slack(broker))

    assert result.is_error
    assert result.structured is not None
    assert result.structured["error"] == code
    assert result.structured["message"] == message
    assert "don't retry it unchanged" not in result.structured["advice"]
    assert "ambiguous" not in result.structured


def test_a_refused_write_through_an_own_connection_is_not_ambiguous() -> None:
    broker = FakeBroker(lambda _: Refusal(403, "own_connection_missing", "Connect yours."))
    gh = github.GitHubClient(broker.client)

    with pytest.raises(github.GitHubConnectionRefused) as raised:
        asyncio.run(served(IDENTITY, lambda: gh.post("/repos/acme/widgets/issues", json={})))

    assert raised.value.code == "own_connection_missing"
    assert raised.value.ambiguous is False
    assert "Connect yours." in str(raised.value)


def test_the_listing_keeps_a_slot_bound_to_the_asking_persons_own_connection() -> None:
    asked = {
        "slot": "warehouse",
        "owner": "asker",
        "connector": "snowflake",
        "connection": None,
        "status": None,
        "account": None,
        "scopes": ["read"],
        "bound_at": "2026-12-01T09:00:00+00:00",
    }
    broker = FakeBroker(lambda _: Answer(body={}), slots=[asked])

    assert asyncio.run(broker.client.slots()) == [asked]


def test_a_github_slot_bound_to_the_asker_says_why_its_login_isnt_known() -> None:
    broker = FakeBroker(
        lambda _: Answer(body={}),
        slots=[
            {
                "slot": "github",
                "owner": "asker",
                "connector": "github-app",
                "connection": None,
                "status": None,
                "account": None,
            }
        ],
    )

    with pytest.raises(ValueError, match="each person's own connection"):
        asyncio.run(github.GitHubClient(broker.client).login())


def test_a_toolkit_call_outside_a_request_forwards_nobody() -> None:
    broker = FakeBroker(lambda _: _SLACK_OK)

    asyncio.run(_slack(broker).run(context(), {}))

    assert [sent.asker for sent in broker.sent] == [None]
    assert isinstance(broker.sent[0], Sent)


def test_an_identity_past_its_lifetime_says_to_ask_again() -> None:
    broker = FakeBroker(lambda _: Refusal(403, "asker_expired", "The identity expired."))

    result = _run(_slack(broker))

    assert result.structured is not None
    assert result.structured["error"] == "asker_expired"
    assert "two minutes" in result.structured["advice"]
    assert "ask again" in result.structured["advice"]
    # Forwarded as the router signed it: nothing refreshes it.
    assert [sent.asker for sent in broker.sent] == [IDENTITY]


def test_asker_required_says_only_the_sessions_person_can_use_their_connection() -> None:
    broker = FakeBroker(lambda _: Refusal(403, "asker_required", "Nobody is asking."))

    result = _run(_slack(broker))

    assert result.structured is not None
    assert "only the person who started this session" in result.structured["advice"]
