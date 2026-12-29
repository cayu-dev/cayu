"""``cayu budget`` through a running server and through a Cloud Agent's own API."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from tests.cli import test_session_remote_cli as cloud_agents
from tests.cli.test_session_remote_cli import agent, person  # noqa: F401
from tests.runtime.test_pending_request_charges import RESERVED, Provider, Worker, limit

from cayu.cli import _session_remote, main
from cayu.cli._cloud_agent_api import CayuApi
from cayu.server import BasicAuth, ServerConfig, create_server

HELD = str(RESERVED)


@pytest.fixture
def provider() -> Provider:
    return Provider()


@pytest.fixture(params=["--server-url", "--application"])
def budget(request, provider, monkeypatch, capsys):
    """Runs one command against an app whose three calls wait for their charge."""

    worker = Worker("memory", provider, limit("1"))

    async def three_calls() -> None:
        for number in range(3):
            assert await worker.run(f"s{number}") is None

    asyncio.run(three_calls())
    config = ServerConfig.protected(BasicAuth(username="ana", password="example-password"))
    with TestClient(create_server(worker.app, config=config)) as client:
        client.auth = ("ana", "example-password")
        original = CayuApi.__init__

        def through_test_client(self, base_url, *args, **kwargs):
            kwargs["http"] = client
            original(self, "http://testserver", *args, **kwargs)

        monkeypatch.setattr(CayuApi, "__init__", through_test_client)
        monkeypatch.setattr(
            _session_remote,
            "open_cloud_agent",
            lambda application, **kwargs: (
                CayuApi("http://cloud.invalid"),
                _session_remote._Login("operator", reason="it has its own sign-in"),
            ),
        )
        target = "http://127.0.0.1:8000" if request.param == "--server-url" else "example"

        def run(*arguments: str) -> tuple[int, Any]:
            command = ["budget", *arguments, "--scope", "app", request.param, target, "--json"]
            code = main(command)
            return code, json.loads(capsys.readouterr().out)

        yield run
        asyncio.run(worker.close())


def test_the_calls_are_listed_and_settled_through_a_server(budget, provider) -> None:
    code, first = budget("pending", "--limit", "2")
    assert code == 0 and [c["request_id"] for c in first["calls"]] == ["r0", "r1"]
    code, rest = budget("pending", "--limit", "2", "--cursor", first["next_cursor"])
    [last] = rest["calls"]
    assert code == 0 and rest["next_cursor"] is None
    assert (last["request_id"], last["held"], last["charged"], last["outcome"]) == (
        "r2",
        HELD,
        None,
        "pending",
    )
    code, wrong = budget("pending", "--cursor", "example")
    assert code == 1 and "cursor" in wrong["error"]["message"]

    settle = ("settle", "r1", "--provider", "scripted", "--reason", "invoice", "--yes")
    code, settled = budget(*settle, "--amount", "0.0005")
    [call] = settled["calls"]
    # The server says who it was, not the name of the user at the command line.
    assert code == 0 and (call["changed"], call["amount"]) == (True, "0.0005")
    assert call["settled_by"] == "ana"
    code, again = budget(*settle, "--in-full")
    assert code == 1 and again["calls"][0]["amount"] == "0.0005"
    code, left = budget("pending")
    assert [c["request_id"] for c in left["calls"]] == ["r0", "r2"]
    code, unknown = budget("ask", "r9", "--provider", "scripted")
    assert code == 1 and "No call" in unknown["error"]["message"]
    assert provider.asked == []


def test_a_provider_is_asked_about_one_call_when_somebody_wants_it(budget, provider) -> None:
    def ask(request_id: str) -> tuple[Any, ...]:
        code, found = budget("ask", request_id, "--provider", "scripted")
        if code:
            return (found["error"]["message"],)
        [call] = found["calls"]
        return call["outcome"], call["charged"], call["counted"]

    assert ask("r0") == ("pending", None, HELD)
    provider.charges["r0"] = TimeoutError("The secret address did not answer.")
    [failed] = ask("r0")
    assert "TimeoutError" in failed and "secret address" not in failed
    provider.charges = {"r0": "0.0004", "r1": None}
    assert ask("r0") == ("reported", "0.0004", "0.0004")
    assert ask("r1") == ("unavailable", None, HELD)
    # What the provider said once isn't asked again, and only the named calls were asked.
    assert ask("r0") == ("reported", "0.0004", "0.0004")
    assert ask("r1") == ("unavailable", None, HELD)
    assert provider.asked == ["r0", "r0", "r0", "r1"]
    _, listed = budget("pending", "--all")
    assert sum(Decimal(c["counted"]) for c in listed["calls"]) == Decimal("0.0004") + 2 * RESERVED


def test_a_store_alone_cannot_ask(tmp_path, capsys) -> None:
    path = tmp_path / "state.sqlite"
    worker = Worker(f"sqlite:{path}", Provider())

    async def one_call() -> None:
        await worker.run("s0")
        await worker.close()

    asyncio.run(one_call())
    command = ["budget", "ask", "r0", "--provider", "scripted", "--scope", "app"]
    assert main([*command, "--sqlite", str(path)]) == 1
    assert "--server-url or --application" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("login", "settled_by"), [("person", "person-alice"), ("agent", "operator")]
)
def test_a_cloud_settlement_records_the_person_where_the_agent_signs_people_in(
    request, provider, monkeypatch, capsys, login, settled_by
) -> None:
    worker = Worker("memory", provider, limit("1"))
    assert asyncio.run(worker.run("s0")) is None
    monkeypatch.setattr(cloud_agents, "_app", lambda: worker.app)
    signed_in = request.getfixturevalue(login)
    command = ["budget", "settle", "r0", "--scope", "app", "--provider", "scripted"]
    options = ["--amount", "0.0005", "--reason", "invoice", "--yes", "--json"]
    assert main([*command, *options, "--application", "example-agent"]) == 0
    captured = capsys.readouterr()
    [call] = json.loads(captured.out)["calls"]
    assert (call["changed"], call["settled_by"]) == (True, settled_by)
    assert ("names no person" in captured.err) == (settled_by == "operator")
    if login == "person":
        assert len(signed_in.opened) == 1 and signed_in.ended == signed_in.opened
