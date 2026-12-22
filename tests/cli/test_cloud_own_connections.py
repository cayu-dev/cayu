"""`cayu cloud connections ... --own`, `bind --asker` and `cayu cloud connectors personal` over
Cloud's routes for a person's own connections."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import httpx
import pytest
from tests.cli.test_cloud_connections import (
    _AGENTS,
    _APPS,
    _COMPLETE,
    _LIST_CONNECTORS,
    _SIGNING_IN,
    _STATE,
    _answers,
    _AnyQuery,
    _completions,
    _field,
    _run,
    cloud,
    pauses,
)

from cayu.cli import _cloud_connections, main

__all__ = ["cloud", "pauses"]

_OWN = "/v1/me/connections"
_SNOWFLAKE = {
    "id": "snowflake",
    "personal": True,
    "personal_allowed": True,
    "fields": [
        _field("account", secret=False),
        _field("user", secret=False),
        _field("private_key", multiline=True),
    ],
}
_CHAT_CONNECTOR = {"id": "example-chat", "personal": True, "completion": "poll", "fields": []}
_CONNECTORS = {"items": [_SNOWFLAKE, _CHAT_CONNECTOR]}
_MINE = {
    "name": "snowflake-ada",
    "connector": "snowflake",
    "owner": "user-ada",
    "status": "ready",
    "error": None,
    "check_error": None,
}
_CHAT_LINK = "https://connect.example.com/session?token=example"
_CHAT = {
    "name": "example-chat-ada",
    "connector": "example-chat",
    "owner": "user-ada",
    "status": "pending",
    "account": None,
    "error": None,
}


def _polling(request: httpx.Request, *, status: int = 200) -> httpx.Response:
    port = json.loads(request.content or b"{}").get("return_port")
    state = _STATE if port is None else f"{_STATE}.{port}"
    started = {**_CHAT, "authorization_url": _CHAT_LINK, "completion": "poll", "state": state}
    return httpx.Response(status, json=started)


def test_connect_own_sends_the_credential_to_the_callers_own_connections(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("POST", _OWN): httpx.Response(201, json=_MINE),
        }
    )
    key = tmp_path / "snowflake.p8"
    key.write_text("fake-key-material-secret\n")

    code, output = _run(
        [
            "connections",
            "connect",
            "snowflake",
            "--own",
            "--credential",
            "account=acme-xy12345",
            "--credential",
            "user=ADA",
            "--credential",
            f"private_key=@{key}",
            "--scope",
            "read",
        ],
        capsys,
    )

    assert code == 0
    (post,) = (request for request in fake.requests if request.method == "POST")
    assert post.url.path == _OWN
    assert json.loads(post.content) == {
        "connector": "snowflake",
        "credential": {
            "account": "acme-xy12345",
            "user": "ADA",
            "private_key": "fake-key-material-secret",
        },
        "scopes": ["read"],
    }
    assert (output["operation"], output["result"]) == ("connections.connect", _MINE)
    assert "secret" not in json.dumps(output)


def test_connect_needs_own(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _run(["connections", "connect", "snowflake"], capsys)

    assert code == 2
    assert "--own" in output["error"]["message"]
    assert fake.requests == []


def test_connect_own_signs_in_by_poll_and_completes_as_the_person(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    completed = {**_CHAT, "status": "ready", "account": {"id": "W1", "name": "Example Workspace"}}
    fake = cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("POST", _OWN): partial(_polling, status=201),
            _COMPLETE: _answers(
                httpx.Response(202, json={**_CHAT, "sign_in": "pending"}),
                httpx.Response(200, json={**completed, "sign_in": "completed"}),
            ),
        }
    )
    opened: list[str] = []
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", opened.append)

    code = main(["cloud", "connections", "connect", "example-chat", "--own"])

    assert code == 0
    started = json.loads(fake.requests[1].content)
    assert started == {"connector": "example-chat", "return_port": started["return_port"]}
    assert _completions(fake) == [{"state": f"{_STATE}.{started['return_port']}"}] * 2
    assert opened == [_CHAT_LINK]
    assert capsys.readouterr().out == "example-chat-ada is connected to Example Workspace.\n"


def test_an_own_sign_in_that_times_out_says_how_to_start_it_again(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("POST", _OWN): partial(_polling, status=201),
            _COMPLETE: httpx.Response(202, json={**_CHAT, "sign_in": "pending"}),
        }
    )
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", lambda _url: True)

    code, output = _run(
        ["connections", "connect", "example-chat", "--own", "--wait-seconds", "3", "--json"],
        capsys,
    )

    assert code != 0
    assert output["error"]["category"] == "sign_in_timed_out"
    assert "cayu cloud connections authorize --own example-chat" in output["error"]["message"]


def test_connect_own_without_waiting_prints_where_to_approve_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    started = {**_CHAT, "authorization_url": "https://chat.example/approve", "state": "s"}
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(
                200, json={"items": [{**_CHAT_CONNECTOR, "completion": None}]}
            ),
            ("POST", _OWN): httpx.Response(201, json=started),
        }
    )

    assert main(["cloud", "connections", "connect", "example-chat", "--own", "--no-wait"]) == 0

    (post,) = (request for request in fake.requests if request.method == "POST")
    assert json.loads(post.content) == {"connector": "example-chat"}
    printed = capsys.readouterr().out
    assert "https://chat.example/approve" in printed
    assert "cayu cloud connections authorize --own example-chat" in printed


def test_list_own_reads_the_callers_own_connections(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _OWN): httpx.Response(200, json={"items": [_MINE]})})

    code, output = _run(["connections", "list", "--own"], capsys)

    assert code == 0
    assert (output["operation"], output["result"]) == ("connections.list", {"items": [_MINE]})
    assert [request.url.path for request in fake.requests] == [_OWN]


def test_authorize_own_starts_the_callers_own_sign_in_again(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    started = {**_CHAT, "authorization_url": "https://chat.example/approve", "state": "s"}
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(
                200, json={"items": [{**_CHAT_CONNECTOR, "completion": None}]}
            ),
            ("POST", f"{_OWN}/example-chat/authorize"): httpx.Response(200, json=started),
        }
    )

    code, output = _run(
        ["connections", "authorize", "example-chat", "--own", "--no-wait", "--json"], capsys
    )

    assert code == 0
    assert output["result"]["authorization_url"] == "https://chat.example/approve"
    assert "state" not in output["result"]
    # The connector names it: nothing is read from the Organization's connections.
    assert [request.url.path for request in fake.requests] == [
        "/v1/connectors",
        f"{_OWN}/example-chat/authorize",
    ]


def test_remove_own_removes_the_callers_own_connection(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("DELETE", f"{_OWN}/snowflake"): httpx.Response(204)})

    code, output = _run(["connections", "remove", "snowflake", "--own"], capsys)

    assert code == 0
    assert output["result"] == {"connector": "snowflake", "own": True, "removed": True}
    assert [(request.method, request.url.path) for request in fake.requests] == [
        ("DELETE", f"{_OWN}/snowflake")
    ]


def test_remove_own_that_kept_the_grant_says_where_to_remove_the_app(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = {"provider": "Microsoft", "access_url": "https://myapps.example.com/"}
    cloud(
        {
            ("DELETE", f"{_OWN}/outlook"): httpx.Response(
                200, json={"connector": "outlook", "grant_kept_at_provider": kept}
            )
        }
    )

    assert main(["cloud", "connections", "remove", "outlook", "--own"]) == 0
    assert capsys.readouterr().out == (
        "Removed your own outlook connection. Access through Cayu has ended, but your Microsoft "
        "account still lists the app. Remove it at https://myapps.example.com/.\n"
    )

    code, output = _run(["connections", "remove", "outlook", "--own", "--json"], capsys)

    assert code == 0
    assert output["result"] == {
        "connector": "outlook",
        "own": True,
        "removed": True,
        "grant_kept_at_provider": kept,
    }


def test_remove_own_that_ended_the_grant_prints_no_notice(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("DELETE", f"{_OWN}/snowflake"): httpx.Response(
                200, json={"connector": "snowflake", "grant_kept_at_provider": None}
            )
        }
    )

    code, output = _run(["connections", "remove", "snowflake", "--own"], capsys)

    assert code == 0
    assert output["result"] == {
        "connector": "snowflake",
        "own": True,
        "removed": True,
        "grant_kept_at_provider": None,
    }


def test_remove_own_without_one_reports_clouds_reason(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("DELETE", f"{_OWN}/snowflake"): httpx.Response(
                404,
                json={
                    "detail": {
                        "code": "own_connection_missing",
                        "message": "You have no own connection to snowflake.",
                    }
                },
            )
        }
    )

    code, output = _run(["connections", "remove", "snowflake", "--own"], capsys)

    assert code != 0
    assert output["error"]["code"] == "own_connection_missing"


def test_activity_own_reads_the_calls_through_the_callers_own_connection(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = {
        "items": [
            {
                "at": "2026-12-01T09:00:00+00:00",
                "application_id": "my-agent",
                "application_name": "My agent",
                "slot": "warehouse",
                "method": "POST",
                "path": "/api/v2/statements",
                "status": 200,
                "duration_ms": 120,
                "user_id": "user-ada",
            }
        ],
        "next_cursor": None,
        "since": "2026-11-24T09:00:00+00:00",
        "until": None,
        "retention_days": 30,
    }
    fake = cloud(
        _AnyQuery({("GET", f"{_OWN}/snowflake/activity"): httpx.Response(200, json=calls)})
    )

    code = main(
        ["cloud", "connections", "activity", "snowflake", "--own", "--limit", "5", "--since", "7d"]
    )

    assert code == 0
    (request,) = fake.requests
    assert request.url.params["limit"] == "5"
    assert "since" in request.url.params
    printed = capsys.readouterr().out
    assert "My agent" in printed
    assert "POST /api/v2/statements" in printed


def test_bind_asker_binds_a_slot_to_the_asking_persons_own_connection(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    slot = f"{_APPS}/my-agent/connections/warehouse"
    bound = {
        "application_id": "my-agent",
        "slot": "warehouse",
        "owner": "asker",
        "connector": "snowflake",
        "connection": None,
        "scopes": ["read"],
        "repositories": [],
        "repositories_warning": None,
    }
    fake = cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            ("PUT", slot): httpx.Response(200, json=bound),
        }
    )

    code, output = _run(
        [
            "connections",
            "bind",
            "warehouse",
            "--asker",
            "--connector",
            "snowflake",
            "--scope",
            "read",
            "--application",
            "My agent",
        ],
        capsys,
    )

    assert code == 0
    (put,) = (request for request in fake.requests if request.method == "PUT")
    assert json.loads(put.content) == {
        "owner": "asker",
        "connector": "snowflake",
        "scopes": ["read"],
    }
    assert (output["operation"], output["result"]) == ("connections.bind", bound)


@pytest.mark.parametrize(
    ("given", "said"),
    [
        (["warehouse", "--asker"], "--asker --connector"),
        (["warehouse", "--connector", "snowflake"], "--asker --connector"),
        (["warehouse", "team-warehouse", "--asker", "--connector", "snowflake"], "no CONNECTION"),
        (
            ["warehouse", "--asker", "--connector", "snowflake", "--repository", "a/b"],
            "--repository",
        ),
        (
            ["warehouse", "--asker", "--connector", "snowflake", "--model", "m"],
            "moved to `cayu cloud gateway models use`",
        ),
    ],
)
def test_bind_asker_refuses_what_it_cant_bind_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str], given: list[str], said: str
) -> None:
    fake = cloud({("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS)})

    code, output = _run(["connections", "bind", *given, "--application", "my-agent"], capsys)

    assert code == 2
    assert said in output["error"]["message"]
    assert all(request.method == "GET" for request in fake.requests)


def test_bound_shows_a_slot_bound_to_the_asker_as_each_persons_own(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_APPS}/my-agent/connections"): httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "application_id": "my-agent",
                            "slot": "primary",
                            "connection": "team-anthropic",
                            "scopes": [],
                            "repositories": [],
                        },
                        {
                            "application_id": "my-agent",
                            "slot": "warehouse",
                            "owner": "asker",
                            "connector": "snowflake",
                            "connection": None,
                            "scopes": ["read"],
                            "repositories": [],
                        },
                    ]
                },
            ),
        }
    )

    assert main(["cloud", "connections", "bound", "--application", "my-agent"]) == 0

    printed = capsys.readouterr().out
    header, primary, warehouse = printed.splitlines()
    assert header.split() == ["SLOT", "CONNECTION", "SCOPES", "RESOURCES"]
    assert primary.split() == ["primary", "team-anthropic", "-", "-"]
    assert warehouse.split() == ["warehouse", "each", "person's", "own", "snowflake", "read", "-"]
    assert "None" not in printed


@pytest.mark.parametrize(
    ("switch", "allowed", "said"),
    [
        ("--on", True, "may connect their own snowflake account"),
        ("--off", False, "own snowflake connections are off"),
    ],
)
def test_connectors_personal_turns_own_connections_on_or_off(
    cloud, capsys: pytest.CaptureFixture[str], switch: str, allowed: bool, said: str
) -> None:
    route = ("PUT", "/v1/organization/connectors/snowflake")
    fake = cloud(
        {route: httpx.Response(200, json={"connector": "snowflake", "personal_allowed": allowed})}
    )

    assert main(["cloud", "connectors", "personal", "snowflake", switch]) == 0

    (put,) = fake.requests
    assert json.loads(put.content) == {"personal": allowed}
    assert said in capsys.readouterr().out


def test_connectors_personal_reports_a_connector_that_takes_no_own_account(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("PUT", "/v1/organization/connectors/slack"): httpx.Response(
                422,
                json={
                    "detail": {
                        "code": "connector_not_personal",
                        "message": "slack takes no person's own account.",
                    }
                },
            )
        }
    )

    code, output = _run(["connectors", "personal", "slack", "--off", "--json"], capsys)

    assert code != 0
    assert output["error"]["code"] == "connector_not_personal"


def test_connectors_personal_needs_a_setting(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _run(["connectors", "personal", "snowflake"], capsys)

    assert code == 2
    assert output["error"]["message"] == "Give --on or --off, --asker-binding RULE, or both."
    assert fake.requests == []


@pytest.mark.parametrize("as_json", [False, True])
def test_authorize_own_waits_and_prints_one_envelope(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    pauses: list[float],
    as_json: bool,
) -> None:
    completed = {**_CHAT, "status": "ready", "account": {"id": "W1", "name": "Example Workspace"}}
    cloud(
        {
            ("POST", f"{_OWN}/example-chat/authorize"): _polling,
            _COMPLETE: httpx.Response(200, json={**completed, "sign_in": "completed"}),
        }
    )
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", lambda _url: True)

    command = ["cloud", "connections", "authorize", "example-chat", "--own"]
    code = main([*command, "--json"] if as_json else command)

    assert code == 0
    printed = capsys.readouterr().out
    if as_json:
        output = json.loads(printed)
        assert output["operation"] == "connections.authorize"
        assert output["sign_in"] == "completed"
        assert output["result"]["name"] == "example-chat-ada"
        assert "operation" not in output["result"]
    else:
        assert printed == "example-chat-ada is connected to Example Workspace.\n"


@pytest.mark.parametrize(
    "command",
    [
        ["connections", "list", "--own"],
        ["connections", "remove", "snowflake", "--own"],
        ["connectors", "personal", "snowflake", "--off"],
    ],
)
def test_a_cloud_from_before_own_connections_says_so(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    missing = httpx.Response(404, json={"detail": "Not Found"})
    cloud(
        _AnyQuery(
            {
                ("GET", _OWN): missing,
                ("DELETE", f"{_OWN}/snowflake"): missing,
                ("PUT", "/v1/organization/connectors/snowflake"): missing,
                ("GET", "/v1/connections-status"): httpx.Response(200, json={"enabled": True}),
            }
        )
    )

    code, output = _run([*command, "--json"] if command[0] == "connectors" else command, capsys)

    assert code != 0
    assert output["error"]["category"] == "own_connections_unavailable"
    assert "predates them" in output["error"]["message"]
