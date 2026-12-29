"""`cayu cloud connectors` and `cayu cloud connections` over Cloud's connection routes."""

from __future__ import annotations

import contextlib
import json
import re
import socket
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import _cloud_connections, _cloud_sign_in, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_agent_homes import Organization

cloud = _cloud

_APPS = "/v1/applications"
_CONNECTION = {"name": "team-anthropic", "connector": "anthropic", "status": "ready"}
_AGENTS = {"items": [{"id": "my-agent", "name": "My agent"}]}


def _field(
    name: str, *, secret: bool = True, optional: bool = False, multiline: bool = False
) -> dict[str, Any]:
    return {
        "name": name,
        "title": name.replace("_", " ").capitalize(),
        "secret": secret,
        "optional": optional,
        "multiline": multiline,
        "pem": multiline,
        "hint": None,
    }


_SAP_SETTINGS = [
    _field("base_url", secret=False),
    _field("token_url", secret=False),
    _field("client_id", secret=False),
    _field("client_secret"),
    _field("oauth_scope", secret=False, optional=True),
    _field("sap_client", secret=False, optional=True),
    _field("ca_bundle", secret=False, optional=True, multiline=True),
]
#: Cloud's `GET /v1/connectors`, with each connector's credential fields.
_CONNECTORS = {
    "items": [
        {"id": "anthropic", "fields": [_field("api_key")]},
        {
            "id": "snowflake",
            "fields": [
                _field("account", secret=False),
                _field("user", secret=False),
                _field("private_key", multiline=True),
            ],
        },
        {
            "id": "github-app",
            "fields": [_field("app_id", secret=False), _field("private_key", multiline=True)],
        },
        {"id": "sap", "fields": _SAP_SETTINGS},
        {
            "id": "sap-certificate",
            "fields": [
                _field("base_url", secret=False),
                _field("client_certificate", secret=False, multiline=True),
                _field("client_key", multiline=True),
                _field("sap_client", secret=False, optional=True),
                _field("ca_bundle", secret=False, optional=True, multiline=True),
            ],
        },
    ]
}
_LIST_CONNECTORS = ("GET", "/v1/connectors")
#: The catalog as a sign-in reads it: one that doesn't list the connector says nothing of it.
_SIGNING_IN = httpx.Response(200, json=_CONNECTORS)


def _sent(fake: Any) -> dict[str, Any]:
    """What the command sent Cloud: its one write."""

    (write,) = (request for request in fake.requests if request.method in {"POST", "PUT"})
    return json.loads(write.content)


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", *arguments])
    return code, json.loads(capsys.readouterr().out)


def test_add_reads_the_key_from_a_file_and_never_prints_it(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )
    key_file = tmp_path / "anthropic-key"
    key_file.write_text("sk-ant-secret\n")

    code, output = _run(
        [
            "connections",
            "add",
            "anthropic",
            "--name",
            "team-anthropic",
            "--key-file",
            str(key_file),
            "--agent",
            "My agent",
        ],
        capsys,
    )

    assert code == 0
    (post,) = (request for request in fake.requests if request.method == "POST")
    assert json.loads(post.content) == {
        "connector": "anthropic",
        "name": "team-anthropic",
        "credential": {"api_key": "sk-ant-secret"},
        "agents": ["my-agent"],
    }
    assert output["operation"] == "connections.add"
    assert "sk-ant-secret" not in json.dumps(output)


def test_add_without_a_name_asks_for_one_once_the_app_is_known(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # Read first, so a model provider is pointed to `gateway providers add` instead.
    fake = cloud({_LIST_CONNECTORS: _SIGNING_IN})
    key_file = tmp_path / "snowflake-key"
    key_file.write_text("placeholder\n")

    code, output = _run(["connections", "add", "snowflake", "--key-file", str(key_file)], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert output["error"]["message"] == "Name the connection with --name NAME."
    assert [(request.method, request.url.path) for request in fake.requests] == [_LIST_CONNECTORS]


def test_a_key_pair_takes_its_secret_field_from_a_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )
    private_key = tmp_path / "snowflake.p8"
    private_key.write_text("-----BEGIN PRIVATE KEY-----\n")

    code, _ = _run(
        [
            "connections",
            "add",
            "snowflake",
            "--name",
            "warehouse",
            "--credential",
            "account=acme",
            "--credential",
            "user=cayu",
            "--credential",
            f"private_key=@{private_key}",
        ],
        capsys,
    )

    assert code == 0
    assert _sent(fake)["credential"] == {
        "account": "acme",
        "user": "cayu",
        "private_key": "-----BEGIN PRIVATE KEY-----",
    }


def test_an_unreadable_credential_file_sends_cloud_nothing(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({_LIST_CONNECTORS: _SIGNING_IN})

    code, output = _run(
        [
            "connections",
            "add",
            "anthropic",
            "--name",
            "team-anthropic",
            "--key-file",
            str(tmp_path / "missing"),
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "missing" not in output["error"]["message"]
    # Only the catalog, which says whether the connector is an app, was read.
    assert [request.url.path for request in fake.requests] == [_LIST_CONNECTORS[1]]


def test_a_secret_field_given_on_the_command_line_is_refused_unrepeated(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({_LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS)})

    for given, said in (
        ("private_key=sk-live-secret", "private_key is secret: give it from a file"),
        ("sk-live-secret", "FIELD=@PATH or FIELD=VALUE"),
        (
            "sk_live_secret=x",
            "isn't one the snowflake app takes: account, user, private_key.",
        ),
    ):
        code, output = _run(
            ["connections", "add", "snowflake", "--name", "warehouse", "--credential", given],
            capsys,
        )
        assert code == 2
        assert said in output["error"]["message"]
        assert "sk-live-secret" not in json.dumps(output)
        assert "sk_live_secret" not in json.dumps(output)
    # Cloud was only asked which fields the connector takes.
    assert {(request.method, request.url.path) for request in fake.requests} == {_LIST_CONNECTORS}


def test_a_plain_field_cloud_describes_is_taken_plain(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A connector this CLI has no list for takes the plain fields Cloud says it has."""

    connectors = {
        "items": [
            {
                "id": "acme",
                "fields": [_field("region", secret=False), _field("client_secret")],
            }
        ]
    }
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=connectors),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )
    secret = tmp_path / "acme-secret"
    secret.write_text("acme-secret-value\n")

    code, _ = _run(
        [
            "connections",
            "add",
            "acme",
            "--name",
            "acme",
            "--credential",
            "region=eu",
            "--credential",
            f"client_secret=@{secret}",
        ],
        capsys,
    )

    assert code == 0
    assert _sent(fake)["credential"] == {"region": "eu", "client_secret": "acme-secret-value"}


def test_an_older_cloud_without_field_descriptions_uses_the_known_fields(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    older = {"items": [{"id": "snowflake", "credential_fields": ["account", "user"]}]}
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=older),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )

    for given, said in (
        ("private_key=sk-live-secret", "The credential field private_key is secret"),
        ("sk_live_secret=x", "The credential field FIELD is secret"),
    ):
        code, output = _run(
            ["connections", "add", "snowflake", "--name", "warehouse", "--credential", given],
            capsys,
        )
        assert code == 2
        assert said in output["error"]["message"]
        assert "sk_live_secret" not in json.dumps(output)

    code, _ = _run(
        [
            "connections",
            "add",
            "snowflake",
            "--name",
            "warehouse",
            "--credential",
            "account=acme",
            "--credential",
            "user=cayu",
        ],
        capsys,
    )
    assert code == 0
    assert _sent(fake)["credential"] == {"account": "acme", "user": "cayu"}


def test_rotate_reads_the_fields_of_the_connections_connector(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    warehouse = {"name": "warehouse", "connector": "snowflake", "status": "ready"}
    fake = cloud(
        {
            ("GET", "/v1/connections/warehouse"): httpx.Response(200, json=warehouse),
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("PUT", "/v1/connections/warehouse/credential"): httpx.Response(200, json=warehouse),
        }
    )
    private_key = tmp_path / "snowflake.p8"
    private_key.write_text("key-pair-material\n")

    code, _ = _run(
        [
            "connections",
            "rotate",
            "warehouse",
            "--credential",
            "account=acme",
            "--credential",
            "user=cayu",
            "--credential",
            f"private_key=@{private_key}",
        ],
        capsys,
    )

    assert code == 0
    assert _sent(fake)["credential"] == {
        "account": "acme",
        "user": "cayu",
        "private_key": "key-pair-material",
    }


def test_many_agents_are_resolved_from_one_list(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    key_file = tmp_path / "anthropic-key"
    key_file.write_text("sk-ant-secret\n")
    agents = {
        "items": [
            {"id": "my-agent", "name": "My agent"},
            {"id": "triage", "name": "Triage"},
        ]
    }
    fake = cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=agents),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )

    code, _ = _run(
        [
            "connections",
            "add",
            "anthropic",
            "--name",
            "team-anthropic",
            "--key-file",
            str(key_file),
            "--agent",
            "My agent",
            "--agent",
            "Triage",
        ],
        capsys,
    )

    assert code == 0
    lists = [request for request in fake.requests if request.url.path == _APPS]
    assert len(lists) == 1
    (post,) = (request for request in fake.requests if request.method == "POST")
    assert json.loads(post.content)["agents"] == ["my-agent", "triage"]


def test_agents_all_makes_it_available_to_every_agent(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {("PUT", "/v1/connections/team-anthropic/agents"): httpx.Response(200, json=_CONNECTION)}
    )

    code, _ = _run(["connections", "agents", "team-anthropic", "--all"], capsys)

    assert code == 0
    assert json.loads(fake.requests[0].content) == {"agents": None}


def test_bind_and_unbind_an_agents_slot(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    slot = f"{_APPS}/my-agent/connections/primary"
    fake = cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            ("PUT", slot): httpx.Response(200, json={"slot": "primary"}),
            ("DELETE", slot): httpx.Response(204),
        }
    )

    code, _ = _run(
        [
            "connections",
            "bind",
            "primary",
            "team-anthropic",
            "--application",
            "My agent",
            "--scope",
            "read",
        ],
        capsys,
    )
    assert code == 0
    (put,) = (request for request in fake.requests if request.method == "PUT")
    assert json.loads(put.content) == {
        "connection": "team-anthropic",
        "scopes": ["read"],
    }

    code, output = _run(["connections", "unbind", "primary", "--application", "my-agent"], capsys)
    assert code == 0
    assert output["result"] == {
        "application_id": "my-agent",
        "slot": "primary",
        "unbound": True,
    }


def test_a_github_app_binding_names_its_repositories(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    slot = f"{_APPS}/my-agent/connections/github"
    fake = cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            ("PUT", slot): httpx.Response(200, json={"slot": "github"}),
        }
    )

    code, _ = _run(
        [
            "connections",
            "bind",
            "github",
            "my-github-app",
            "--application",
            "my-agent",
            "--scope",
            "issues:write",
            "--repository",
            "acme/widgets",
            "--repository",
            "acme-labs/*",
        ],
        capsys,
    )

    assert code == 0
    (put,) = (request for request in fake.requests if request.method == "PUT")
    assert json.loads(put.content) == {
        "connection": "my-github-app",
        "scopes": ["issues:write"],
        "repositories": ["acme/widgets", "acme-labs/*"],
    }


def test_a_github_app_takes_its_id_plain_and_its_key_from_a_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )
    pem = tmp_path / "app.pem"
    pem.write_text("-----BEGIN RSA PRIVATE KEY-----\nfake\n-----END RSA PRIVATE KEY-----\n")

    code, output = _run(
        [
            "connections",
            "add",
            "github-app",
            "--name",
            "my-github-app",
            "--credential",
            "app_id=123456",
            "--credential",
            f"private_key=@{pem}",
        ],
        capsys,
    )

    assert code == 0
    assert _sent(fake)["credential"] == {
        "app_id": "123456",
        "private_key": "-----BEGIN RSA PRIVATE KEY-----\nfake\n-----END RSA PRIVATE KEY-----",
    }
    assert "fake" not in json.dumps(output)


_KEPT = {"provider": "Google", "access_url": "https://myaccount.example.com/connections"}


def test_a_removal_that_kept_the_grant_says_where_to_remove_the_app(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("DELETE", "/v1/connections/team-mail"): httpx.Response(
                200, json={"name": "team-mail", "grant_kept_at_provider": _KEPT}
            )
        }
    )

    assert main(["cloud", "connections", "remove", "team-mail"]) == 0

    assert capsys.readouterr().out == (
        "Removed team-mail. Access through Cayu has ended, but your Google account still lists "
        "the app. Remove it at https://myaccount.example.com/connections.\n"
    )


def test_a_removal_that_kept_the_grant_keeps_it_in_json(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("DELETE", "/v1/connections/team-mail"): httpx.Response(
                200, json={"name": "team-mail", "grant_kept_at_provider": _KEPT}
            )
        }
    )

    code, output = _run(["connections", "remove", "team-mail", "--json"], capsys)

    assert code == 0
    assert output["result"] == {
        "name": "team-mail",
        "removed": True,
        "grant_kept_at_provider": _KEPT,
    }


@pytest.mark.parametrize(
    ("answer", "result"),
    [
        (
            httpx.Response(200, json={"name": "team-mail", "grant_kept_at_provider": None}),
            {"name": "team-mail", "removed": True, "grant_kept_at_provider": None},
        ),
        # An older Cloud answers 204 with no body.
        (httpx.Response(204), {"name": "team-mail", "removed": True}),
    ],
)
def test_a_removal_that_ended_the_grant_prints_no_notice(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response, result: dict[str, Any]
) -> None:
    cloud({("DELETE", "/v1/connections/team-mail"): answer})

    code, output = _run(["connections", "remove", "team-mail"], capsys)

    assert code == 0
    assert output["result"] == result


def test_a_refused_removal_reports_clouds_reason(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("DELETE", "/v1/connections/team-anthropic"): httpx.Response(
                409,
                json={
                    "detail": {
                        "code": "connection_bound",
                        "message": "Agents my-agent are bound to this connection.",
                    }
                },
            )
        }
    )

    code, output = _run(["connections", "remove", "team-anthropic"], capsys)

    assert code != 0
    assert output["error"]["code"] == "connection_bound"
    assert "my-agent" in output["error"]["message"]


_SIGN_IN = {
    "name": "example-slack",
    "connector": "slack",
    "status": "pending",
    "account": None,
    "error": None,
    "authorization_url": "https://slack.com/oauth/v2/authorize?state=abc",
}
#: What a --no-wait sign-in reads first: the connection's connector, and how it completes.
_NO_WAIT_READS = {
    _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
    ("GET", "/v1/connections/example-slack"): httpx.Response(
        200, json={k: v for k, v in _SIGN_IN.items() if k != "authorization_url"}
    ),
}


def test_add_without_a_credential_prints_where_to_approve_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {**_NO_WAIT_READS, ("POST", "/v1/connections"): httpx.Response(201, json=_SIGN_IN)}
    )

    code = main(
        [
            "cloud",
            "connections",
            "add",
            "slack",
            "--name",
            "example-slack",
            "--scope",
            "chat:write",
            "--no-wait",
        ]
    )

    assert code == 0
    assert json.loads(fake.requests[-1].content) == {
        "connector": "slack",
        "name": "example-slack",
        "scopes": ["chat:write"],
    }
    printed = capsys.readouterr().out
    assert "  https://slack.com/oauth/v2/authorize?state=abc\n" in printed
    assert "signed in to the Cayu Cloud portal as the same person" in " ".join(printed.split())
    assert "cayu cloud connections authorize example-slack" in printed


def test_add_without_a_credential_with_json_prints_the_link_in_the_envelope(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({**_NO_WAIT_READS, ("POST", "/v1/connections"): httpx.Response(201, json=_SIGN_IN)})

    code, output = _run(
        ["connections", "add", "slack", "--name", "example-slack", "--json", "--no-wait"], capsys
    )

    assert code == 0
    assert output["operation"] == "connections.add"
    assert output["result"] == _SIGN_IN


def test_authorize_prints_a_new_link(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            **_NO_WAIT_READS,
            ("POST", "/v1/connections/example-slack/authorize"): httpx.Response(
                200, json={**_SIGN_IN, "authorization_url": "https://slack.com/new"}
            ),
        }
    )

    assert main(["cloud", "connections", "authorize", "example-slack", "--no-wait"]) == 0
    assert fake.requests[-1].content == b""
    assert "  https://slack.com/new\n" in capsys.readouterr().out

    code, output = _run(
        ["connections", "authorize", "example-slack", "--json", "--no-wait"], capsys
    )
    assert code == 0
    assert output["operation"] == "connections.authorize"
    assert output["result"]["authorization_url"] == "https://slack.com/new"


def test_a_refused_sign_in_reports_clouds_reason(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            **_NO_WAIT_READS,
            ("POST", "/v1/connections/example-slack/authorize"): httpx.Response(
                403,
                json={
                    "detail": {
                        "code": "admin_required",
                        "message": "Only an organization admin can do this.",
                    }
                },
            ),
        }
    )

    code, output = _run(["connections", "authorize", "example-slack", "--no-wait"], capsys)

    assert code != 0
    assert output["error"]["code"] == "admin_required"


_STATE = "s" * 43
_READY = {
    **{key: value for key, value in _SIGN_IN.items() if key != "authorization_url"},
    "status": "ready",
    "account": {"id": "T0123", "name": "Example Workspace"},
}
_COMPLETE = ("POST", "/v1/connections/sign-in/complete")


def _returning(request: httpx.Request, *, status: int = 201) -> httpx.Response:
    """Cloud's answer to a sign-in that returns to the command: a state ending in its port."""

    port = json.loads(request.content)["return_port"]
    url = f"https://slack.com/oauth/v2/authorize?state={_STATE}.{port}"
    return httpx.Response(status, json={**_SIGN_IN, "authorization_url": url})


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _status(opener: Any, url: str, cookie: str = "") -> tuple[int, str]:
    try:
        request = Request(url, headers={"Cookie": cookie} if cookie else {})
        with opener.open(request, timeout=10) as answer:
            return answer.status, answer.headers.get("Location", "")
    except HTTPError as refused:
        return refused.code, refused.headers.get("Location", "")
    except URLError:
        # Nothing listens any more: the command already stopped.
        return 0, ""


def _begin(start: str) -> tuple[str, str]:
    """What a browser opening the command's start page gets: the sign-in's state, from the
    approval page it is sent on to, and the cookie it then carries back (``name=value``)."""

    try:
        with _NOT_FOLLOWING.open(start, timeout=10) as answer:
            headers = answer.headers
    except HTTPError as redirected:
        headers = redirected.headers
    approval = headers["Location"]
    cookie = headers["Set-Cookie"].split(";")[0]
    return parse_qs(urlsplit(approval).query)["state"][0], cookie


class _Browser:
    """The browser and the portal: given the link, it opens the command's start page, then comes
    back to the command's loopback port once for each visit, ``visit(state)`` naming the path
    and the query (and, as a third item, False to come back without the start page's cookie)."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *visits: Callable[[str], tuple[Any, ...]],
    ) -> None:
        self.visits = visits
        self.answers: list[tuple[int, str]] = []
        #: Where each visit ended, after any redirect: what the address bar shows.
        self.addresses: list[str] = []
        self.opened: list[str] = []
        self.thread: threading.Thread | None = None
        monkeypatch.setattr(_cloud_connections.webbrowser, "open", self.open)

    def open(self, url: str) -> bool:
        self.opened.append(url)
        self.thread = threading.Thread(target=self._return, args=(url,), daemon=True)
        self.thread.start()
        return True

    def _return(self, url: str) -> None:
        # The command's own start page sends the browser on to the approval page.
        try:
            state, cookie = _begin(url)
        except URLError:
            return
        port = _port_of(url)
        for visit in self.visits:
            path, query, *carried = visit(state)
            headers = {"Cookie": cookie} if carried != [False] else {}
            address = f"http://127.0.0.1:{port}{path}?{urlencode(query)}"
            try:
                with _DIRECT.open(Request(address, headers=headers)) as answer:
                    self.answers.append((answer.status, answer.read().decode()))
                    self.addresses.append(answer.geturl())
            except HTTPError as refused:
                self.answers.append((refused.code, refused.read().decode()))
                self.addresses.append(refused.geturl())
            except URLError:
                # The command stopped listening (Ctrl-C) before the browser came back.
                self.answers.append((0, ""))

    def joined(self) -> list[tuple[int, str]]:
        assert self.thread is not None
        self.thread.join(timeout=10)
        assert not self.thread.is_alive()
        return self.answers


_RETURN = "/cayu-cloud/sign-in"
_DIRECT = build_opener(ProxyHandler({}))
#: A browser that shows where a redirect goes instead of following it.
_NOT_FOLLOWING = build_opener(ProxyHandler({}), _NoRedirect)


def test_add_waits_for_the_sign_in_and_completes_only_its_own_state(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("POST", "/v1/connections"): _returning,
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    browser = _Browser(
        monkeypatch,
        lambda state: ("/elsewhere", {"state": state, "code": "the-code"}),
        lambda state: (_RETURN, {"state": f"{_STATE}.1", "code": "the-code"}),
        lambda state: (_RETURN, {"state": state}),
        lambda state: (_RETURN, {"state": state, "code": "the-code"}),
    )

    code = main(["cloud", "connections", "add", "slack", "--name", "example-slack"])

    assert code == 0
    started = json.loads(fake.requests[1].content)
    assert started == {
        "connector": "slack",
        "name": "example-slack",
        "return_port": started["return_port"],
    }
    state = f"{_STATE}.{started['return_port']}"
    # Only the state it started, once, with what came back and nothing else.
    completions = [request for request in fake.requests if request.url.path == _COMPLETE[1]]
    assert [json.loads(request.content) for request in completions] == [
        {"state": state, "code": "the-code"}
    ]
    answers = browser.joined()
    assert [status for status, _text in answers] == [400, 400, 400, 200]
    assert (
        "example-slack is connected to Example Workspace. You can close this tab." in answers[-1][1]
    )
    # The browser ends on a page whose address holds neither the code nor the state.
    port = started["return_port"]
    ended = urlsplit(browser.addresses[-1])
    assert (ended.netloc, ended.path) == (f"127.0.0.1:{port}", "/cayu-cloud/sign-in/done")
    assert set(parse_qs(ended.query)) == {"t"}
    printed = capsys.readouterr()
    assert printed.out == "example-slack is connected to Example Workspace.\n"
    assert f"Waiting for the sign-in on 127.0.0.1:{port}." in printed.err
    # The browser is opened, and the link printed, at the command's start page with its own
    # secret: no state.
    (opened,) = browser.opened
    start = urlsplit(opened)
    assert (start.netloc, start.path) == (f"127.0.0.1:{port}", "/cayu-cloud/sign-in/start")
    (key,) = parse_qs(start.query)["k"]
    assert len(key) >= 43
    assert f"  {opened}\n" in printed.err
    for secret in (state, _STATE, "the-code"):
        assert secret not in printed.out + printed.err + opened
    # The start page's secret never goes to Cloud.
    for request in fake.requests:
        assert key not in str(request.url) + request.content.decode()


def test_authorize_waits_and_json_prints_the_connected_connection(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    _Browser(monkeypatch, lambda state: (_RETURN, {"state": state, "code": "the-code"}))

    code, output = _run(["connections", "authorize", "example-slack", "--json"], capsys)

    assert code == 0
    assert set(json.loads(fake.requests[0].content)) == {"return_port"}
    assert (output["operation"], output["result"], output["sign_in"]) == (
        "connections.authorize",
        _READY,
        "completed",
    )


def test_a_refused_approval_reports_clouds_reason_to_the_browser_and_the_terminal(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(
                409,
                json={"detail": {"code": "access_denied", "message": "The person refused."}},
            ),
        }
    )
    browser = _Browser(
        monkeypatch, lambda state: (_RETURN, {"state": state, "error": "access_denied"})
    )

    code, output = _run(["connections", "authorize", "example-slack"], capsys)

    assert code != 0
    assert output["error"]["code"] == "access_denied"
    assert json.loads(fake.requests[-1].content)["error"] == "access_denied"
    ((status, text),) = browser.joined()
    assert status == 200, text
    assert text == "Couldn't connect (access_denied). See your terminal for more.\n"


def test_waiting_stops_after_its_time_and_leaves_the_connection_as_it_was(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200)}
    )
    browser = _Browser(monkeypatch)

    code = main(
        [
            "cloud",
            "connections",
            "authorize",
            "example-slack",
            "--no-browser",
            "--wait-seconds",
            "0.2",
        ]
    )
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert code != 0
    assert output["error"]["category"] == "sign_in_timed_out"
    assert "cayu cloud connections authorize example-slack" in output["error"]["message"]
    assert browser.opened == []
    # Without a browser the link to open is still the start page, never the state.
    printed = captured.err
    assert re.search(r"  http://127\.0\.0\.1:\d+/cayu-cloud/sign-in/start\?k=[\w-]{43}\n", printed)
    assert _STATE not in printed
    assert [request.url.path for request in fake.requests] == [
        "/v1/connections/example-slack/authorize"
    ]


def test_ctrl_c_stops_waiting_and_says_how_to_go_on(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud({("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200)})
    _Browser(monkeypatch)

    def interrupted(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(_cloud_sign_in.SignInReturn, "wait", interrupted)

    code, output = _run(["connections", "authorize", "example-slack"], capsys)

    assert code != 0
    assert output["error"]["category"] == "sign_in_interrupted"
    assert "cayu cloud connections authorize example-slack" in output["error"]["message"]


def test_authorize_on_a_cloud_that_ignores_the_port_prints_its_link_for_the_portal(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud({("POST", "/v1/connections/example-slack/authorize"): httpx.Response(200, json=_SIGN_IN)})
    browser = _Browser(monkeypatch)

    assert main(["cloud", "connections", "authorize", "example-slack"]) == 0

    printed = capsys.readouterr()
    assert "can't finish a sign-in from the terminal" in printed.err
    assert "  https://slack.com/oauth/v2/authorize?state=abc\n" in printed.out
    assert "signed in to the Cayu Cloud portal as the same person" in " ".join(printed.out.split())
    assert browser.opened == []


def test_add_on_a_cloud_that_refuses_the_port_adds_it_again_for_the_portal(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def older(request: httpx.Request) -> httpx.Response:
        if "return_port" in json.loads(request.content):
            refusal = {
                "code": "invalid_request",
                "message": "The request doesn't have the shape this route takes.",
                "errors": [{"loc": ["return_port"], "msg": "Extra inputs are not permitted"}],
            }
            return httpx.Response(422, json={"detail": refusal})
        return httpx.Response(201, json=_SIGN_IN)

    fake = cloud({_LIST_CONNECTORS: _SIGNING_IN, ("POST", "/v1/connections"): older})
    _Browser(monkeypatch)

    code, output = _run(
        ["connections", "add", "slack", "--name", "example-slack", "--json"], capsys
    )

    assert code == 0
    assert output["result"] == _SIGN_IN
    assert [set(json.loads(request.content)) for request in fake.requests[1:]] == [
        {"connector", "name", "return_port"},
        {"connector", "name"},
    ]


def test_another_invalid_request_is_not_taken_for_an_older_cloud(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = {
        "code": "invalid_request",
        "message": "The request doesn't have the shape this route takes.",
        "errors": [{"loc": ["scopes", 0], "msg": "String should have at most 128 characters"}],
    }
    fake = cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("POST", "/v1/connections"): httpx.Response(422, json={"detail": refusal}),
        }
    )
    _Browser(monkeypatch)

    code, output = _run(["connections", "add", "slack", "--name", "example-slack"], capsys)

    assert code != 0
    assert output["error"]["code"] == "invalid_request"
    assert [request.method for request in fake.requests] == ["GET", "POST"]


def test_an_idle_connection_doesnt_hold_the_command_past_its_wait(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud({("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200)})
    idle: list[socket.socket] = []

    def preconnect(url: str) -> bool:
        port = _port_of(url)
        idle.append(socket.create_connection(("127.0.0.1", port)))
        return True

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", preconnect)
    began = time.monotonic()

    code, output = _run(
        ["connections", "authorize", "example-slack", "--wait-seconds", "0.5"], capsys
    )

    assert time.monotonic() - began < 5
    assert code != 0
    assert output["error"]["category"] == "sign_in_timed_out"
    assert len(idle) == 1
    idle[0].close()


def _port_of(url: str) -> int:
    """The command's loopback port, from the start page the browser is opened at."""

    port = urlsplit(url).port
    assert port is not None
    return port


def test_an_idle_connection_doesnt_delay_the_approval(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    idle: list[socket.socket] = []
    took: list[float] = []
    errors: list[BaseException] = []
    threads: list[threading.Thread] = []

    def approve(url: str) -> bool:
        port = _port_of(url)

        def come_back() -> None:
            try:
                state, cookie = _begin(url)
                # A browser's preconnect: open, and nothing sent, queued before the approval
                # callback arrives.
                idle.append(socket.create_connection(("127.0.0.1", port)))
                began = time.monotonic()
                query = urlencode({"state": state, "code": "the-code"})
                address = f"http://127.0.0.1:{port}{_RETURN}?{query}"
                with _DIRECT.open(
                    Request(address, headers={"Cookie": cookie}),
                    timeout=_cloud_sign_in.REQUEST_SECONDS + 5,
                ) as answer:
                    answer.read()
                took.append(time.monotonic() - began)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=come_back, daemon=True)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", approve)

    try:
        assert (
            main(
                [
                    "cloud",
                    "connections",
                    "authorize",
                    "example-slack",
                    "--wait-seconds",
                    str(_cloud_sign_in.REQUEST_SECONDS + 5),
                ]
            )
            == 0
        )
        assert len(threads) == 1
        threads[0].join(timeout=10)
        assert not threads[0].is_alive()
        assert errors == []
        assert len(took) == 1
        assert took[0] < 2
    finally:
        for connection in idle:
            connection.close()


def test_a_trickling_connection_cant_hold_the_command_past_its_wait(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud({("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200)})
    cut: list[float] = []
    threads: list[threading.Thread] = []

    def trickle(url: str) -> bool:
        port = _port_of(url)

        def send() -> None:
            began = time.monotonic()
            with socket.create_connection(("127.0.0.1", port)) as connection:
                try:
                    for byte in b"GET /cayu-cloud/sign-in?state=" + b"x" * 100:
                        connection.sendall(bytes([byte]))
                        time.sleep(0.05)
                except OSError:
                    pass
            cut.append(time.monotonic() - began)

        thread = threading.Thread(target=send, daemon=True)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", trickle)
    began = time.monotonic()

    code, output = _run(
        ["connections", "authorize", "example-slack", "--wait-seconds", "1"], capsys
    )

    assert time.monotonic() - began < 3
    assert output["error"]["category"] == "sign_in_timed_out"
    assert code != 0
    # Its connection is cut once its time is up, not kept while it trickles on.
    assert len(threads) == 1
    threads[0].join(timeout=10)
    assert not threads[0].is_alive()
    assert len(cut) == 1
    assert cut[0] < 3


def test_two_callbacks_at_once_complete_the_sign_in_once(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rejected = threading.Event()

    def slowly(_request: httpx.Request) -> httpx.Response:
        rejected.wait(timeout=5)
        return httpx.Response(200, json=_READY)

    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: slowly,
        }
    )
    answers: list[int] = []
    errors: list[BaseException] = []
    threads: list[threading.Thread] = []
    lock = threading.Lock()

    def twice(url: str) -> bool:
        port = _port_of(url)
        start = threading.Barrier(2)

        def come_back(state: str, cookie: str) -> None:
            try:
                query = urlencode({"state": state, "code": "the-code"})
                address = f"http://127.0.0.1:{port}{_RETURN}?{query}"
                start.wait()
                try:
                    with _DIRECT.open(Request(address, headers={"Cookie": cookie})) as answer:
                        status = answer.status
                except HTTPError as refused:
                    status = refused.code
                    rejected.set()
                with lock:
                    answers.append(status)
            except BaseException as exc:
                rejected.set()
                with lock:
                    errors.append(exc)

        def open_then_come_back_twice() -> None:
            try:
                state, cookie = _begin(url)
                workers = [
                    threading.Thread(target=come_back, args=(state, cookie), daemon=True)
                    for _ in range(2)
                ]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(timeout=10)
                    assert not worker.is_alive()
            except BaseException as exc:
                rejected.set()
                with lock:
                    errors.append(exc)

        thread = threading.Thread(target=open_then_come_back_twice, daemon=True)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", twice)

    assert main(["cloud", "connections", "authorize", "example-slack"]) == 0
    completions = [request for request in fake.requests if request.url.path == _COMPLETE[1]]
    assert len(completions) == 1
    assert len(threads) == 1
    threads[0].join(timeout=10)
    assert not threads[0].is_alive()
    assert errors == []
    assert sorted(answers) == [200, 400]


_APPROVAL = "https://slack.com/oauth/v2/authorize?state=the-state"


def test_only_the_browser_that_completed_ends_the_wait_on_the_done_page() -> None:
    finishing = _NOT_FOLLOWING
    results: list[dict[str, Any]] = []
    with _cloud_sign_in.SignInReturn() as listener:
        base = f"http://127.0.0.1:{listener.port}"
        opened = listener.opening(_APPROVAL)
        waiting = threading.Thread(
            target=lambda: results.append(
                listener.wait(state="the-state", finish=lambda _r: _READY, seconds=10)
            ),
            daemon=True,
        )
        waiting.start()
        _state, cookie = _begin(opened)
        callback = f"{base}{_RETURN}?state=the-state&code=c"
        status, location = _status(finishing, callback, cookie)
        assert (status, location.startswith("/cayu-cloud/sign-in/done?t=")) == (303, True)
        for stray, carried in (
            ("/cayu-cloud/sign-in/done", cookie),
            ("/cayu-cloud/sign-in/done?t=guess", cookie),
            (location, ""),
        ):
            assert _status(finishing, f"{base}{stray}", carried)[0] == 400
        assert not listener.shown.is_set()
        assert _status(finishing, f"{base}{location}", cookie)[0] == 200
        waiting.join(timeout=5)
    assert results == [_READY]


def test_the_start_page_sends_one_browser_on_and_only_its_callback_counts() -> None:
    completed: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []
    with _cloud_sign_in.SignInReturn() as listener:
        base = f"http://127.0.0.1:{listener.port}"
        opened = listener.opening(_APPROVAL)
        assert "state" not in opened
        waiting = threading.Thread(
            target=lambda: results.append(
                listener.wait(
                    state="the-state",
                    finish=lambda returned: completed.append(returned) or _READY,
                    seconds=10,
                )
            ),
            daemon=True,
        )
        waiting.start()
        try:
            with _NOT_FOLLOWING.open(opened) as answer:
                headers = answer.headers
        except HTTPError as redirected:
            headers = redirected.headers
        assert headers["Location"] == _APPROVAL
        cookie = headers["Set-Cookie"]
        assert cookie.startswith(f"cayu_sign_in_{listener.port}=")
        assert {"Path=/cayu-cloud/sign-in", "HttpOnly", "SameSite=Lax"} <= {
            part.strip() for part in cookie.split(";")
        }
        callback = f"{base}{_RETURN}?state=the-state&code=c"
        # Without the cookie, or with another one, it isn't this browser: the wait goes on.
        for carried in ("", f"cayu_sign_in_{listener.port}=guess"):
            assert _status(_NOT_FOLLOWING, callback, carried)[0] == 400
        assert not listener.finished.is_set()
        status, done = _status(_NOT_FOLLOWING, callback, cookie.split(";")[0])
        assert status == 303
        assert _status(_NOT_FOLLOWING, f"{base}{done}", cookie.split(";")[0])[0] == 200
        waiting.join(timeout=5)
    assert results == [_READY]
    assert completed == [{"state": "the-state", "code": "c"}]


def test_the_start_page_without_its_secret_is_not_found_and_changes_nothing() -> None:
    with _cloud_sign_in.SignInReturn() as listener:
        opened = listener.opening(_APPROVAL)
        base = opened.split("?")[0]

        def wait() -> None:
            with contextlib.suppress(_cloud_sign_in.SignInTimedOut):
                listener.wait(state="the-state", finish=lambda _r: _READY, seconds=1)

        waiting = threading.Thread(target=wait, daemon=True)
        waiting.start()
        for guess in (base, f"{base}?k=guess", f"{base}?k="):
            try:
                _DIRECT.open(guess)
                raise AssertionError("A guess was sent on.")
            except HTTPError as missing:
                assert (missing.code, missing.read().decode()) == (
                    404,
                    "Not this sign-in's link.\n",
                )
        assert not (listener.started or listener.reused)
        first = _status(_NOT_FOLLOWING, opened)
        waiting.join(timeout=5)
    assert first == (303, _APPROVAL)


def test_a_second_opener_of_the_start_page_stops_the_command() -> None:
    completed: list[dict[str, str]] = []
    failures: list[Exception] = []
    with _cloud_sign_in.SignInReturn() as listener:
        base = f"http://127.0.0.1:{listener.port}"
        opened = listener.opening(_APPROVAL)

        def wait() -> None:
            try:
                listener.wait(
                    state="the-state",
                    finish=lambda returned: completed.append(returned) or _READY,
                    seconds=10,
                )
            except Exception as exc:
                failures.append(exc)

        waiting = threading.Thread(target=wait, daemon=True)
        waiting.start()
        _state, cookie = _begin(opened)
        try:
            _DIRECT.open(opened)
            raise AssertionError("A second opener was sent on.")
        except HTTPError as gone:
            assert (gone.code, gone.read().decode()) == (410, f"{_cloud_sign_in.LINK_REUSED}\n")
        # The command stops; a callback even with the first browser's cookie connects nothing.
        status = _status(_NOT_FOLLOWING, f"{base}{_RETURN}?state=the-state&code=c", cookie)
        waiting.join(timeout=5)
    assert status[0] in {0, 400}
    assert completed == []
    assert [type(failure) for failure in failures] == [_cloud_sign_in.SignInLinkReused]


def test_ctrl_c_on_the_way_to_the_done_page_keeps_the_completed_sign_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _cloud_sign_in.SignInReturn() as listener:
        base = f"http://127.0.0.1:{listener.port}"
        opened = listener.opening(_APPROVAL)

        interrupted = False

        def interrupt_at_done_page(_timeout: float) -> bool:
            nonlocal interrupted
            assert listener.finished.is_set()
            interrupted = True
            raise KeyboardInterrupt

        monkeypatch.setattr(listener.shown, "wait", interrupt_at_done_page)

        def come_back() -> None:
            _state, cookie = _begin(opened)
            _status(_NOT_FOLLOWING, f"{base}{_RETURN}?state=the-state&code=c", cookie)

        thread = threading.Thread(target=come_back, daemon=True)
        thread.start()
        result = listener.wait(state="the-state", finish=lambda _r: _READY, seconds=10)
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert interrupted
    assert result == _READY


def test_a_callback_from_another_browser_is_refused_and_the_wait_goes_on(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    browser = _Browser(
        monkeypatch,
        lambda state: (_RETURN, {"state": state, "code": "theirs"}, False),
        lambda state: (_RETURN, {"state": state, "code": "the-code"}),
    )

    assert main(["cloud", "connections", "authorize", "example-slack"]) == 0

    assert [status for status, _text in browser.joined()] == [400, 200]
    completions = [request for request in fake.requests if request.url.path == _COMPLETE[1]]
    assert [json.loads(request.content)["code"] for request in completions] == ["the-code"]


def test_a_sign_in_another_opener_came_back_with_first_fails_loudly(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    late: list[int] = []
    threads: list[threading.Thread] = []

    def raced(url: str) -> bool:
        def attacker_then_victim() -> None:
            # Someone who read the link opens it first and comes straight back with a code of
            # their own; the person's browser opens it after.
            state, cookie = _begin(url)
            query = urlencode({"state": state, "code": "theirs"})
            _status(_NOT_FOLLOWING, f"{url.split('?')[0].rsplit('/', 1)[0]}?{query}", cookie)
            late.append(_status(_NOT_FOLLOWING, url)[0])

        thread = threading.Thread(target=attacker_then_victim, daemon=True)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", raced)

    code, output = _run(["connections", "authorize", "example-slack"], capsys)
    assert len(threads) == 1
    threads[0].join(timeout=10)
    assert not threads[0].is_alive()

    assert code != 0
    assert output["error"]["category"] == "sign_in_link_shared"
    message = output["error"]["message"]
    assert "may be connected to someone else's workspace (Example Workspace)" in message
    assert "cayu cloud connections show example-slack" in message
    assert "Nothing was connected" not in message
    assert late == [410]
    completions = [request for request in fake.requests if request.url.path == _COMPLETE[1]]
    assert [json.loads(request.content)["code"] for request in completions] == ["theirs"]


def test_another_opener_of_the_link_stops_the_command_with_nothing_connected(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    second: list[int] = []
    threads: list[threading.Thread] = []

    def raced(url: str) -> bool:
        def both() -> None:
            _begin(url)
            second.append(_status(_NOT_FOLLOWING, url)[0])

        thread = threading.Thread(target=both, daemon=True)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", raced)

    code, output = _run(["connections", "authorize", "example-slack"], capsys)
    assert len(threads) == 1
    threads[0].join(timeout=10)
    assert not threads[0].is_alive()

    assert code != 0
    assert output["error"]["category"] == "sign_in_link_reused"
    assert output["error"]["message"] == _cloud_sign_in.LINK_REUSED
    assert second == [410]
    assert all(request.url.path != _COMPLETE[1] for request in fake.requests)


def test_a_failure_after_cloud_answers_ends_the_wait_with_an_error(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    _Browser(monkeypatch, lambda state: (_RETURN, {"state": state, "code": "the-code"}))

    def broken(_connection: object) -> str:
        raise ValueError("An answer this command can't read.")

    monkeypatch.setattr(_cloud_sign_in, "connected", broken)
    began = time.monotonic()

    code, output = _run(
        ["connections", "authorize", "example-slack", "--wait-seconds", "30"], capsys
    )

    assert time.monotonic() - began < 10
    assert code != 0
    assert output["error"]["message"] == "An answer this command can't read."


def test_a_flood_of_connections_is_closed_quietly_and_the_approval_still_completes(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    flood: list[socket.socket] = []
    errors: list[BaseException] = []
    threads: list[threading.Thread] = []

    def flooded(url: str) -> bool:
        port = _port_of(url)

        def come_back() -> None:
            try:
                state, cookie = _begin(url)
                # More idle connections than are served at once, then let them go.
                for _ in range(_cloud_sign_in.MAX_CONNECTIONS * 3):
                    flood.append(socket.create_connection(("127.0.0.1", port)))
                # Wait until the server rejects an excess connection before closing the flood.
                excess = flood[-1]
                excess.settimeout(5)
                with contextlib.suppress(ConnectionResetError, BrokenPipeError):
                    assert excess.recv(1) == b""
                for connection in flood:
                    connection.close()
                flood.clear()
                query = urlencode({"state": state, "code": "the-code"})
                address = f"http://127.0.0.1:{port}{_RETURN}?{query}"
                # Handler threads release their connection slots asynchronously after EOF.
                deadline = time.monotonic() + 5
                while True:
                    try:
                        with _DIRECT.open(Request(address, headers={"Cookie": cookie})) as answer:
                            answer.read()
                        break
                    except (URLError, HTTPException):
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.02)
            except BaseException as exc:
                errors.append(exc)
            finally:
                for connection in flood:
                    connection.close()

        thread = threading.Thread(target=come_back, daemon=True)
        threads.append(thread)
        thread.start()
        return True

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", flooded)

    assert main(["cloud", "connections", "authorize", "example-slack", "--wait-seconds", "10"]) == 0
    assert len(threads) == 1
    threads[0].join(timeout=10)
    assert not threads[0].is_alive()
    assert errors == []
    printed = capsys.readouterr()
    assert "connected" in printed.out
    assert "Traceback" not in printed.err


def test_ctrl_c_while_the_sign_in_is_being_completed_says_it_may_have_connected(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    completing = threading.Event()
    stopped = threading.Event()

    def interrupt_during_completion(_timeout: float) -> bool:
        assert completing.wait(timeout=10)
        raise KeyboardInterrupt

    def listen(port: int) -> _cloud_sign_in.SignInReturn:
        listener = _cloud_sign_in.SignInReturn(port)
        monkeypatch.setattr(listener.finished, "wait", interrupt_during_completion)
        return listener

    monkeypatch.setattr(_cloud_connections, "SignInReturn", listen)

    def interrupted(_request: httpx.Request) -> httpx.Response:
        completing.set()
        assert stopped.wait(timeout=15)
        return httpx.Response(200, json=_READY)

    cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: interrupted,
        }
    )
    browser = _Browser(monkeypatch, lambda state: (_RETURN, {"state": state, "code": "the-code"}))

    try:
        code, output = _run(["connections", "authorize", "example-slack"], capsys)
    finally:
        stopped.set()
    browser.joined()

    assert code != 0
    assert output["error"]["category"] == "sign_in_interrupted"
    assert "cayu cloud connections show example-slack" in output["error"]["message"]


def test_port_waits_on_the_port_given_and_says_when_it_is_taken(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    _Browser(monkeypatch, lambda state: (_RETURN, {"state": state, "code": "the-code"}))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    assert main(["cloud", "connections", "authorize", "example-slack", "--port", str(port)]) == 0
    assert json.loads(fake.requests[0].content) == {"return_port": port}
    assert f"127.0.0.1:{port}" in capsys.readouterr().err

    # The catalog doesn't say the connector completes by poll: refused before it starts.
    fake.routes.update(_NO_WAIT_READS)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        busy = taken.getsockname()[1]
        code, output = _run(
            ["connections", "authorize", "example-slack", "--port", str(busy)], capsys
        )
    assert code != 0
    assert output["error"]["category"] == "sign_in_port_unavailable"
    assert [request.method for request in fake.requests[2:]] == ["GET", "GET"]


_CHAT_LINK = "https://connect.example.com/session?token=example"
_CHAT = {
    "name": "example-chat",
    "connector": "example-chat",
    "status": "pending",
    "account": None,
    "error": None,
}
_CHAT_READY = {**_CHAT, "status": "ready", "account": {"id": "W1", "name": "Example Workspace"}}
_CHAT_AUTHORIZE = ("POST", "/v1/connections/example-chat/authorize")


def _polling(request: httpx.Request, *, status: int = 200) -> httpx.Response:
    """Cloud's answer to a sign-in it completes by poll: the link, and the state to complete it
    with (ending in the port it was named, which nothing comes back to)."""

    port = json.loads(request.content or b"{}").get("return_port")
    state = _STATE if port is None else f"{_STATE}.{port}"
    started = {**_CHAT, "authorization_url": _CHAT_LINK, "completion": "poll", "state": state}
    return httpx.Response(status, json=started)


def _answers(*answers: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    """Cloud's answers to each ask in turn, the last one repeated."""

    given = iter(answers)
    last = answers[-1]

    def answer(_request: httpx.Request) -> httpx.Response:
        return next(given, last)

    return answer


_PENDING = httpx.Response(202, json={**_CHAT, "sign_in": "pending"})
_COMPLETED = httpx.Response(200, json={**_CHAT_READY, "sign_in": "completed"})


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The pauses a polling command takes, on a clock that moves only when it pauses."""

    taken: list[float] = []
    monkeypatch.setattr(_cloud_sign_in, "monotonic", lambda: sum(taken))
    monkeypatch.setattr(_cloud_sign_in, "sleep", taken.append)
    return taken


def _completions(fake: Any) -> list[dict[str, Any]]:
    return [json.loads(r.content) for r in fake.requests if r.url.path == _COMPLETE[1]]


def test_add_polls_with_a_growing_pause_until_the_sign_in_is_ready(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("POST", "/v1/connections"): partial(_polling, status=201),
            _COMPLETE: _answers(*[_PENDING] * 6, _COMPLETED),
        }
    )
    opened: list[str] = []
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", opened.append)

    code = main(["cloud", "connections", "add", "example-chat", "--name", "example-chat"])

    assert code == 0
    assert pauses == [1, 2, 4, 5, 5, 5, 5]
    port = json.loads(fake.requests[1].content)["return_port"]
    assert _completions(fake) == [{"state": f"{_STATE}.{port}"}] * 7
    assert opened == [_CHAT_LINK]
    printed = capsys.readouterr()
    assert printed.out == "example-chat is connected to Example Workspace.\n"
    assert f"  {_CHAT_LINK}\n" in printed.err
    assert "Waiting for the sign-in. Ctrl-C stops waiting." in printed.err
    assert "127.0.0.1" not in printed.err
    assert _STATE not in printed.out + printed.err


def test_authorize_polls_and_json_prints_the_connected_connection(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    cloud(
        {
            _CHAT_AUTHORIZE: _polling,
            _COMPLETE: _answers(_PENDING, _COMPLETED),
        }
    )
    opened: list[str] = []
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", opened.append)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    code = main(
        [
            "cloud",
            "connections",
            "authorize",
            "example-chat",
            "--json",
            "--no-browser",
            "--port",
            str(port),
        ]
    )
    printed = capsys.readouterr()

    assert code == 0
    output = json.loads(printed.out)
    assert (output["operation"], output["result"], output["sign_in"]) == (
        "connections.authorize",
        _CHAT_READY,
        "completed",
    )
    assert opened == []
    assert "--port isn't used" in printed.err
    assert _STATE not in printed.out + printed.err


def test_polling_stops_after_its_time_and_says_how_to_go_on(
    cloud, capsys: pytest.CaptureFixture[str], pauses: list[float]
) -> None:
    fake = cloud({_CHAT_AUTHORIZE: _polling, _COMPLETE: _answers(_PENDING)})

    code, output = _run(
        ["connections", "authorize", "example-chat", "--no-browser", "--wait-seconds", "10"],
        capsys,
    )

    assert code != 0
    assert output["error"]["category"] == "sign_in_timed_out"
    assert "cayu cloud connections authorize example-chat" in output["error"]["message"]
    assert pauses == [1, 2, 4, 3]
    assert len(_completions(fake)) == 4


@pytest.mark.parametrize(
    ("status", "code", "hint"),
    [
        (409, "state_expired", "A sign-in lasts 10 minutes"),
        (409, "exchange_failed", "cayu cloud connections authorize example-chat"),
        (409, "account_changed", "add another connection"),
        (409, "state_reused", "already completed or replaced"),
        (404, "state_unknown", "doesn't know this sign-in"),
        (404, "connection_removed", "removed meanwhile; connect it again"),
        (403, "sign_in_not_yours", "Only the person who started a sign-in completes it"),
    ],
)
def test_a_refused_poll_stops_with_clouds_reason_and_what_to_do(
    cloud,
    capsys: pytest.CaptureFixture[str],
    pauses: list[float],
    status: int,
    code: str,
    hint: str,
) -> None:
    refusal = {"detail": {"code": code, "message": f"Signing in failed: {code}."}}
    fake = cloud(
        {
            _CHAT_AUTHORIZE: _polling,
            _COMPLETE: _answers(_PENDING, httpx.Response(status, json=refusal)),
        }
    )

    exit_code, output = _run(["connections", "authorize", "example-chat", "--no-browser"], capsys)

    assert exit_code != 0
    assert output["error"]["code"] == code
    assert f"Signing in failed: {code}." in output["error"]["message"]
    assert hint in output["error"]["message"]
    assert len(_completions(fake)) == 2


def test_ctrl_c_while_polling_leaves_the_connection_pending_and_says_how_to_go_on(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud({_CHAT_AUTHORIZE: _polling, _COMPLETE: _answers(_PENDING)})

    def interrupted(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(_cloud_sign_in, "sleep", interrupted)

    code, output = _run(["connections", "authorize", "example-chat", "--no-browser"], capsys)

    assert code != 0
    assert output["error"]["category"] == "sign_in_interrupted"
    assert "stays as it was" in output["error"]["message"]
    assert "cayu cloud connections authorize example-chat" in output["error"]["message"]


def test_ctrl_c_while_cloud_completes_a_poll_says_it_may_have_connected(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(_request: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt

    cloud({_CHAT_AUTHORIZE: _polling, _COMPLETE: interrupted})

    code, output = _run(["connections", "authorize", "example-chat", "--no-browser"], capsys)

    assert code != 0
    assert output["error"]["category"] == "sign_in_interrupted"
    assert "cayu cloud connections show example-chat" in output["error"]["message"]


def _catalog(completion: str | None) -> dict[tuple[str, str], httpx.Response]:
    """The catalog with example-chat (completing by ``completion``, unsaid for None) and the
    example-chat connection, as a --no-wait sign-in reads them."""

    chat = {"id": "example-chat", "fields": []}
    if completion is not None:
        chat["completion"] = completion
    return {
        _LIST_CONNECTORS: httpx.Response(200, json={"items": [chat]}),
        ("GET", "/v1/connections/example-chat"): httpx.Response(200, json=_CHAT),
    }


_CHAT_COMMANDS = pytest.mark.parametrize(
    "command",
    [
        ["add", "example-chat", "--name", "example-chat", "--scope", "send"],
        ["authorize", "example-chat"],
    ],
)


@_CHAT_COMMANDS
def test_no_wait_for_a_connector_that_completes_by_poll_starts_nothing(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    fake = cloud(_catalog("poll"))

    code, output = _run(["connections", *command, "--no-wait"], capsys)

    assert code != 0
    assert output["error"]["category"] == "sign_in_needs_wait"
    assert "Run the same command without --no-wait" in output["error"]["message"]
    assert "connect it in the portal" in output["error"]["message"]
    assert all(request.method == "GET" for request in fake.requests)


@pytest.mark.parametrize("no_wait", [[], ["--no-wait"]])
def test_add_for_a_connector_authorized_by_nothing_neither_signs_in_nor_waits(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, no_wait: list[str]
) -> None:
    ready = {"name": "own-facts", "connector": "example-self", "status": "ready"}
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(
                200, json={"items": [{"id": "example-self", "auth": "none", "fields": []}]}
            ),
            ("POST", "/v1/connections"): httpx.Response(201, json=ready),
        }
    )
    opened: list[str] = []
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", opened.append)

    code, output = _run(
        [
            "connections",
            "add",
            "example-self",
            "--name",
            "own-facts",
            "--scope",
            "address:read",
            *no_wait,
            "--json",
        ],
        capsys,
    )

    assert code == 0
    assert output["result"] == ready
    assert _sent(fake) == {
        "connector": "example-self",
        "name": "own-facts",
        "scopes": ["address:read"],
    }
    assert [request.method for request in fake.requests] == ["GET", "POST"]
    assert opened == []


def test_no_wait_on_a_polled_sign_in_the_catalog_didnt_name_prints_no_link_nor_state(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({**_catalog(None), _CHAT_AUTHORIZE: _polling})

    assert main(["cloud", "connections", "authorize", "example-chat", "--no-wait"]) == 0
    printed = capsys.readouterr().out
    assert "completes only while a command waits for it" in printed
    assert "`cayu cloud connections authorize example-chat` without --no-wait" in printed
    assert _CHAT_LINK not in printed
    assert _STATE not in printed

    code, output = _run(["connections", "authorize", "example-chat", "--no-wait", "--json"], capsys)
    assert code == 0
    assert output["result"]["completion"] == "poll"
    assert not {"state", "authorization_url"} & set(output["result"])
    assert [request.url.path for request in fake.requests if request.method == "POST"] == [
        _CHAT_AUTHORIZE[1]
    ] * 2


def test_reconnecting_a_ready_connection_polls_until_the_sign_in_completes(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    def ready(request: httpx.Request) -> httpx.Response:
        started = json.loads(_polling(request).content)
        return httpx.Response(
            200, json={**started, "status": "ready", "account": _CHAT_READY["account"]}
        )

    waiting = {**_CHAT_READY, "sign_in": "pending"}
    fake = cloud(
        {
            _CHAT_AUTHORIZE: ready,
            _COMPLETE: _answers(*[httpx.Response(202, json=waiting)] * 2, _COMPLETED),
        }
    )
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", lambda _url: True)

    code, output = _run(["connections", "authorize", "example-chat", "--json"], capsys)

    assert code == 0
    assert (output["result"], output["sign_in"]) == (_CHAT_READY, "completed")
    assert len(_completions(fake)) == 3


_USER_CODE = "WXYZ-1234"


def _device_code(request: httpx.Request, *, status: int = 200) -> httpx.Response:
    """Cloud's answer to a sign-in by device code: a polled one with the code to enter."""

    started = json.loads(_polling(request, status=status).content)
    return httpx.Response(status, json={**started, "user_code": _USER_CODE})


@pytest.mark.parametrize("browser", [True, False])
def test_a_device_code_sign_in_prints_the_code_before_opening_the_page_and_polls(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    pauses: list[float],
    browser: bool,
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: _SIGNING_IN,
            ("POST", "/v1/connections"): partial(_device_code, status=201),
            _COMPLETE: _answers(_PENDING, _PENDING, _COMPLETED),
        }
    )
    seen_before_opening: list[str] = []

    def opened(url: str) -> bool:
        seen_before_opening.append(capsys.readouterr().err)
        return url == _CHAT_LINK

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", opened)
    no_browser = [] if browser else ["--no-browser"]

    code = main(
        ["cloud", "connections", "add", "example-chat", "--name", "example-chat", *no_browser]
    )

    assert code == 0
    printed = capsys.readouterr()
    shown = "".join(seen_before_opening) + printed.err
    assert "open this link and enter the code" in shown
    assert f"  {_CHAT_LINK}\n\n  Code: {_USER_CODE}\n" in shown
    assert len(seen_before_opening) == (1 if browser else 0)
    if browser:
        assert f"Code: {_USER_CODE}" in seen_before_opening[0]
    assert printed.out == "example-chat is connected to Example Workspace.\n"
    port = json.loads(fake.requests[1].content)["return_port"]
    assert _completions(fake) == [{"state": f"{_STATE}.{port}"}] * 3
    assert _STATE not in shown + printed.out


def test_a_device_code_sign_in_with_json_prints_the_connection_and_the_code_on_stderr(
    cloud, capsys: pytest.CaptureFixture[str], pauses: list[float]
) -> None:
    cloud({_CHAT_AUTHORIZE: _device_code, _COMPLETE: _answers(_PENDING, _COMPLETED)})

    code = main(["cloud", "connections", "authorize", "example-chat", "--json", "--no-browser"])
    printed = capsys.readouterr()

    assert code == 0
    output = json.loads(printed.out)
    assert (output["result"], output["sign_in"]) == (_CHAT_READY, "completed")
    assert f"Code: {_USER_CODE}" in printed.err
    assert _USER_CODE not in printed.out
    assert _STATE not in printed.out + printed.err


def test_a_device_code_sign_in_that_expires_says_how_to_go_on(
    cloud, capsys: pytest.CaptureFixture[str], pauses: list[float]
) -> None:
    refusal = {"detail": {"code": "state_expired", "message": "The sign-in expired."}}
    cloud(
        {
            _CHAT_AUTHORIZE: _device_code,
            _COMPLETE: _answers(_PENDING, httpx.Response(409, json=refusal)),
        }
    )

    code, output = _run(["connections", "authorize", "example-chat", "--no-browser"], capsys)

    assert code != 0
    assert output["error"]["code"] == "state_expired"
    assert "cayu cloud connections authorize example-chat" in output["error"]["message"]


def test_no_wait_on_a_device_code_sign_in_prints_neither_the_link_nor_the_codes(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    def with_device_code(request: httpx.Request) -> httpx.Response:
        started = json.loads(_device_code(request).content)
        return httpx.Response(200, json={**started, "device_code": "device-secret"})

    cloud({**_catalog(None), _CHAT_AUTHORIZE: with_device_code})

    code, output = _run(["connections", "authorize", "example-chat", "--no-wait", "--json"], capsys)

    assert code == 0
    assert not {"state", "authorization_url", "user_code", "device_code"} & set(output["result"])
    assert "device-secret" not in json.dumps(output)


@pytest.mark.parametrize("missing", ["state", "authorization_url"])
def test_a_poll_answer_without_its_state_or_link_stops_with_a_command_error(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    def stateless(request: httpx.Request) -> httpx.Response:
        started = json.loads(_polling(request).content)
        return httpx.Response(200, json={k: v for k, v in started.items() if k != missing})

    fake = cloud({_CHAT_AUTHORIZE: stateless})
    opened: list[str] = []
    monkeypatch.setattr(_cloud_connections.webbrowser, "open", opened.append)

    code, output = _run(["connections", "authorize", "example-chat"], capsys)

    assert code != 0
    assert output["error"]["category"] == "sign_in_unfinishable"
    assert opened == []
    assert _completions(fake) == []


@pytest.mark.parametrize(("failures", "connected"), [(1, True), (2, False)])
def test_polling_asks_once_more_when_cloud_cant_be_reached(
    cloud,
    capsys: pytest.CaptureFixture[str],
    pauses: list[float],
    failures: int,
    connected: bool,
) -> None:
    left = [failures]

    def flaky(request: httpx.Request) -> httpx.Response:
        if left[0]:
            left[0] -= 1
            raise httpx.ConnectError("refused", request=request)
        return _COMPLETED

    fake = cloud({_CHAT_AUTHORIZE: _polling, _COMPLETE: flaky})

    code = main(["cloud", "connections", "authorize", "example-chat", "--no-browser"])
    printed = capsys.readouterr().out

    if connected:
        assert (code, printed) == (0, "example-chat is connected to Example Workspace.\n")
    else:
        assert code != 0
        assert json.loads(printed)["error"]["category"] == "api_unavailable"
    assert len(_completions(fake)) == 2


@_CHAT_COMMANDS
@pytest.mark.parametrize("completion", ["poll", "redirect", None])
def test_a_busy_port_refuses_before_starting_unless_the_catalog_says_poll(
    cloud,
    capsys: pytest.CaptureFixture[str],
    pauses: list[float],
    command: list[str],
    completion: str | None,
) -> None:
    fake = cloud(
        {
            **_catalog(completion),
            ("POST", "/v1/connections"): partial(_polling, status=201),
            _CHAT_AUTHORIZE: _polling,
            _COMPLETE: _COMPLETED,
        }
    )

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        busy = taken.getsockname()[1]
        code = main(["cloud", "connections", *command, "--no-browser", "--port", str(busy)])
    printed = capsys.readouterr()

    started = [r for r in fake.requests if r.method == "POST" and r.url.path != _COMPLETE[1]]
    # The catalog is read once: the busy port is judged by what the command already read.
    assert [r.url.path for r in fake.requests].count(_LIST_CONNECTORS[1]) == 1
    if completion == "poll":
        assert code == 0
        assert "return_port" not in json.loads(started[0].content or b"{}")
        assert _completions(fake) == [{"state": _STATE}]
        assert "--port isn't used" in printed.err
    else:
        assert code != 0
        assert json.loads(printed.out)["error"]["category"] == "sign_in_port_unavailable"
        assert started == []


def test_ctrl_c_while_opening_the_browser_stops_waiting_and_says_how_to_go_on(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud({("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200)})

    def interrupted(_url: str) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(_cloud_connections.webbrowser, "open", interrupted)

    code, output = _run(["connections", "authorize", "example-slack"], capsys)

    assert code != 0
    assert output["error"]["category"] == "sign_in_interrupted"
    assert "cayu cloud connections authorize example-slack" in output["error"]["message"]


def test_a_redirect_completion_still_waits_on_the_loopback_port(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def redirecting(request: httpx.Request) -> httpx.Response:
        answer = _returning(request, status=200)
        return httpx.Response(200, json={**json.loads(answer.content), "completion": "redirect"})

    fake = cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): redirecting,
            _COMPLETE: httpx.Response(200, json=_READY),
        }
    )
    _Browser(monkeypatch, lambda state: (_RETURN, {"state": state, "code": "the-code"}))

    assert main(["cloud", "connections", "authorize", "example-slack"]) == 0
    assert "Waiting for the sign-in on 127.0.0.1:" in capsys.readouterr().err
    assert _completions(fake)[0]["code"] == "the-code"


def test_show_carries_the_account_status_and_why_it_failed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {**_SIGN_IN, "status": "error", "error": "access_denied"}
    failed.pop("authorization_url")
    ready = {**failed, "name": "team-slack", "status": "ready", "error": None}
    ready["account"] = {"id": "T0123", "name": "Halden"}
    cloud(
        {
            ("GET", "/v1/connections/example-slack"): httpx.Response(200, json=failed),
            ("GET", "/v1/connections"): httpx.Response(200, json={"items": [failed, ready]}),
        }
    )

    code, output = _run(["connections", "show", "example-slack"], capsys)
    assert code == 0
    assert (output["result"]["status"], output["result"]["error"]) == ("error", "access_denied")

    code, output = _run(["connections", "list"], capsys)
    assert code == 0
    assert [item["account"] for item in output["result"]["items"]] == [
        None,
        {"id": "T0123", "name": "Halden"},
    ]


def test_reconnecting_a_ready_connection_says_it_keeps_working(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            **_NO_WAIT_READS,
            ("POST", "/v1/connections/example-slack/authorize"): httpx.Response(
                200, json={**_SIGN_IN, "status": "ready"}
            ),
        }
    )

    assert main(["cloud", "connections", "authorize", "example-slack", "--no-wait"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith(
        "example-slack keeps working until you sign in again. To reconnect it,"
    )
    assert "waiting for its sign-in" not in printed


def test_an_sap_connection_takes_its_settings_plain_and_its_secrets_from_files(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )
    secret = tmp_path / "sap-secret"
    secret.write_text("fake-client-value\n")
    plain = {
        "base_url": "https://s4.example.test",
        "token_url": "https://s4.example.test/oauth/token",
        "client_id": "CAYU_READER",
        "oauth_scope": "API_BUSINESS_PARTNER_0001",
        "sap_client": "100",
    }

    code, output = _run(
        [
            "connections",
            "add",
            "sap",
            "--name",
            "erp",
            *(
                item
                for name, value in plain.items()
                for item in ("--credential", f"{name}={value}")
            ),
            "--credential",
            f"client_secret=@{secret}",
            "--scope",
            "API_BUSINESS_PARTNER.read",
        ],
        capsys,
    )

    assert code == 0
    sent = _sent(fake)
    assert sent["credential"] == {**plain, "client_secret": "fake-client-value"}
    assert sent["scopes"] == ["API_BUSINESS_PARTNER.read"]
    assert "fake-client-value" not in json.dumps(output)


def test_sap_secret_and_multi_line_fields_given_plain_are_refused_unrepeated(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({_LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS)})

    for connector, field in (
        ("sap", "client_secret"),
        ("sap", "ca_bundle"),
        ("sap-certificate", "client_certificate"),
        ("sap-certificate", "client_key"),
    ):
        code, output = _run(
            [
                "connections",
                "add",
                connector,
                "--name",
                "erp",
                "--credential",
                f"{field}=not-a-file-value",
            ],
            capsys,
        )
        assert code == 2
        why = "secret" if field in {"client_secret", "client_key"} else "multi-line"
        assert output["error"]["message"] == (
            f"The credential field {field} is {why}: give it from a file, {field}=@PATH."
        )
        assert "not-a-file-value" not in json.dumps(output)
    assert all(request.method == "GET" for request in fake.requests)


def test_a_certificate_connection_reads_its_pem_fields_from_files(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("POST", "/v1/connections"): httpx.Response(201, json=_CONNECTION),
        }
    )
    files = {}
    for field in ("client_certificate", "client_key", "ca_bundle"):
        files[field] = tmp_path / f"{field}.pem"
        files[field].write_text(f"-----BEGIN TEST {field}-----\n")

    code, _ = _run(
        [
            "connections",
            "add",
            "sap-certificate",
            "--name",
            "erp",
            "--credential",
            "base_url=https://s4.example.test",
            *(
                item
                for field, path in files.items()
                for item in ("--credential", f"{field}=@{path}")
            ),
        ],
        capsys,
    )

    assert code == 0
    assert _sent(fake)["credential"] == {
        "base_url": "https://s4.example.test",
        **{field: f"-----BEGIN TEST {field}-----" for field in files},
    }


_CHECK = {
    "name": "erp",
    "connector": "sap",
    "status": "ready",
    "error": None,
    "check_error": None,
    "check_message": None,
    "services": [
        {
            "service": "API_BUSINESS_PARTNER",
            "title": "Business partners",
            "scope": "API_BUSINESS_PARTNER.read",
            "result": "ok",
            "status": 200,
            "message": None,
        },
        {
            "service": "API_SUPPLIERINVOICE_PROCESS_SRV",
            "title": "Supplier invoices",
            "scope": "API_SUPPLIERINVOICE_PROCESS_SRV.read",
            "result": "not_authorised",
            "status": 403,
            "message": "The communication arrangement isn't set up.",
        },
    ],
}


def test_check_prints_each_services_result(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("POST", "/v1/connections/erp/check"): httpx.Response(200, json=_CHECK)})

    assert main(["cloud", "connections", "check", "erp"]) == 0

    assert [(request.method, request.url.path) for request in fake.requests] == [
        ("POST", "/v1/connections/erp/check")
    ]
    assert capsys.readouterr().out.splitlines() == [
        "erp: ready",
        "",
        "SERVICE                          RESULT          DETAIL",
        "API_BUSINESS_PARTNER             ok              200",
        "API_SUPPLIERINVOICE_PROCESS_SRV  not_authorised  The communication arrangement isn't set up.",
    ]


def test_check_with_json_prints_the_envelope(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("POST", "/v1/connections/erp/check"): httpx.Response(200, json=_CHECK)})

    code, output = _run(["connections", "check", "erp", "--json"], capsys)
    assert code == 0
    assert output == {"ok": True, "operation": "connections.check", "result": _CHECK}


def test_a_check_that_leaves_the_connection_in_error_fails(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {**_CHECK, "status": "error", "error": "auth_failed", "services": []}
    cloud({("POST", "/v1/connections/erp/check"): httpx.Response(200, json=failed)})

    code, output = _run(["connections", "check", "erp", "--json"], capsys)
    assert code != 0
    assert output["ok"] is False
    assert output["error"]["category"] == "connection_check_failed"
    assert output["error"]["code"] == "auth_failed"
    assert output["error"]["message"] == (
        "erp is in error (auth_failed). See it with `cayu cloud connections show erp`."
    )
    assert output["error"]["result"] == failed

    assert main(["cloud", "connections", "check", "erp"]) == 2
    printed = capsys.readouterr()
    assert (printed.out, printed.err) == ("", "erp: error (auth_failed)\n")


@pytest.mark.parametrize(
    ("status", "check_error", "check_message", "said"),
    [
        (
            "ready",
            "host_unreachable",
            None,
            "The check couldn't reach the connection's host. (host_unreachable)",
        ),
        (
            "ready",
            "token_url_unreachable",
            "The token URL didn't answer.",
            "The token URL didn't answer. (token_url_unreachable)",
        ),
        (
            "error",
            "auth_failed",
            None,
            "SAP rejected the connection's credential; an admin should check or rotate it. "
            "(auth_failed)",
        ),
        (
            "error",
            "auth_failed",
            "SAP's sandbox rejected the API key.",
            "SAP's sandbox rejected the API key. (auth_failed)",
        ),
        (
            "error",
            "certificate_rejected",
            None,
            "SAP rejected the connection's client certificate; an admin should check or rotate "
            "it. (certificate_rejected)",
        ),
        (
            "error",
            "host_not_allowed",
            None,
            "This Cayu Cloud doesn't allow the connection's host; an admin should fix base_url "
            "or ask the install's operator to allow it. (host_not_allowed)",
        ),
        ("error", "something_new", None, "The check failed. (something_new)"),
    ],
)
def test_check_says_why_the_check_itself_failed_and_what_to_do(
    cloud,
    capsys: pytest.CaptureFixture[str],
    status: str,
    check_error: str,
    check_message: str | None,
    said: str,
) -> None:
    failed = {
        **_CHECK,
        "status": status,
        "check_error": check_error,
        "check_message": check_message,
        "services": [],
    }
    cloud({("POST", "/v1/connections/erp/check"): httpx.Response(200, json=failed)})

    code = main(["cloud", "connections", "check", "erp"])
    printed = capsys.readouterr()
    unchanged = " The connection's status is unchanged; try again later."
    said += unchanged if check_error.endswith("_unreachable") else ""
    if status == "error":
        assert (code, printed.out) == (2, "")
        assert printed.err.splitlines() == [f"erp: {status}", said]
    else:
        assert (code, printed.err) == (0, "")
        assert printed.out.splitlines() == [f"erp: {status}", f"Warning: {said}"]


_AUTH_FAILED = {
    **_CHECK,
    "status": "error",
    "error": "auth_failed",
    "check_error": "auth_failed",
    "check_message": "SAP rejected the client secret.",
    "services": [],
}
_UNREACHABLE = {
    **_CHECK,
    "check_error": "host_unreachable",
    "check_message": "The SAP host didn't answer.",
    "services": [],
}
_UNREACHABLE_WARNING = (
    "The SAP host didn't answer. (host_unreachable) The connection's status is unchanged; "
    "try again later."
)


@pytest.mark.parametrize(
    ("command", "route"),
    [
        (
            ["add", "sap", "--name", "erp", "--credential", "base_url=https://s4.example.test"],
            ("POST", "/v1/connections"),
        ),
        (
            ["rotate", "erp", "--credential", "base_url=https://s4.example.test"],
            ("PUT", "/v1/connections/erp/credential"),
        ),
        (["check", "erp", "--json"], ("POST", "/v1/connections/erp/check")),
    ],
)
def test_a_write_cloud_answers_with_a_failed_check_fails(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str], route: tuple[str, str]
) -> None:
    cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("GET", "/v1/connections/erp"): httpx.Response(200, json=_CHECK),
            route: httpx.Response(201 if route[0] == "POST" else 200, json=_AUTH_FAILED),
        }
    )

    code, output = _run(["connections", *command], capsys)

    assert code == 2
    assert output == {
        "ok": False,
        "error": {
            "category": "connection_check_failed",
            "code": "auth_failed",
            "message": "erp is in error: SAP rejected the client secret. (auth_failed)",
            "result": _AUTH_FAILED,
        },
    }


@pytest.mark.parametrize(
    ("command", "route"),
    [
        (
            ["add", "sap", "--name", "erp", "--credential", "base_url=https://s4.example.test"],
            ("POST", "/v1/connections"),
        ),
        (
            ["rotate", "erp", "--credential", "base_url=https://s4.example.test"],
            ("PUT", "/v1/connections/erp/credential"),
        ),
        (["check", "erp", "--json"], ("POST", "/v1/connections/erp/check")),
    ],
)
def test_a_check_that_couldnt_finish_succeeds_with_a_warning(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str], route: tuple[str, str]
) -> None:
    cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json=_CONNECTORS),
            ("GET", "/v1/connections/erp"): httpx.Response(200, json=_CHECK),
            route: httpx.Response(201 if route[0] == "POST" else 200, json=_UNREACHABLE),
        }
    )

    code = main(["cloud", "connections", *command])
    printed = capsys.readouterr()

    assert code == 0
    output = json.loads(printed.out)
    assert output["ok"] is True
    assert output["result"] == _UNREACHABLE
    assert output["warnings"] == [_UNREACHABLE_WARNING]
    assert printed.err.splitlines()[-1] == f"Warning: {_UNREACHABLE_WARNING}"


_ROLE = {
    "name": "my-bedrock",
    "connector": "bedrock-role",
    "status": "error",
    "error": "not_checked",
}
_ROLE_NOTE = (
    "Waiting for Cayu Cloud's Gateway to check the role; read the connection again in a few "
    "minutes."
)


_ROTATE_ROLE = ["connections", "rotate", "my-bedrock", "--credential", "role_arn=ROLE"]
_ROLE_ROTATED = ("PUT", "/v1/connections/my-bedrock/credential")


def test_a_role_the_gateway_hasnt_checked_yet_succeeds_with_a_note(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    role_connector = {
        "id": "bedrock-role",
        "category": "model",
        "fields": [_field("role_arn", secret=False)],
    }
    cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json={"items": [role_connector]}),
            ("GET", "/v1/connections/my-bedrock"): httpx.Response(200, json=_ROLE),
            _ROLE_ROTATED: httpx.Response(200, json=_ROLE),
        }
    )

    code = main(["cloud", *_ROTATE_ROLE])
    printed = capsys.readouterr()

    assert code == 0
    output = json.loads(printed.out)
    assert (output["ok"], output["result"], output["warnings"]) == (True, _ROLE, [_ROLE_NOTE])
    assert printed.err.splitlines()[-1] == f"Warning: {_ROLE_NOTE}"


def test_a_role_check_cloud_leaves_to_the_gateway_is_clouds_refusal(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"detail": {"code": "checked_by_gateway", "message": "The Gateway checks it."}}
    cloud({("POST", "/v1/connections/my-bedrock/check"): httpx.Response(409, json=refusal)})

    code, output = _run(["connections", "check", "my-bedrock", "--json"], capsys)

    assert code == 2
    assert output["error"]["code"] == "checked_by_gateway"
    assert output["error"]["category"] != "connection_check_failed"
    assert "The Gateway checks it." in output["error"]["message"]


def test_an_error_that_isnt_waiting_for_a_check_still_fails(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {**_ROLE, "error": "assume_role_failed"}
    role_connector = {
        "id": "bedrock-role",
        "category": "model",
        "fields": [_field("role_arn", secret=False)],
    }
    cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json={"items": [role_connector]}),
            ("GET", "/v1/connections/my-bedrock"): httpx.Response(200, json=_ROLE),
            _ROLE_ROTATED: httpx.Response(200, json=failed),
        }
    )

    code, output = _run(_ROTATE_ROLE, capsys)

    assert code == 2
    assert (output["ok"], output["error"]["code"]) == (False, "assume_role_failed")


def test_a_loopback_sign_in_that_completes_in_error_fails(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = {**_READY, "status": "error", "error": "exchange_failed"}
    cloud(
        {
            ("POST", "/v1/connections/example-slack/authorize"): partial(_returning, status=200),
            _COMPLETE: httpx.Response(200, json=failed),
        }
    )
    browser = _Browser(monkeypatch, lambda state: (_RETURN, {"state": state, "code": "the-code"}))

    code, output = _run(["connections", "authorize", "example-slack"], capsys)
    browser.joined()

    assert code == 2
    assert output["ok"] is False
    assert output["error"]["category"] == "connection_check_failed"
    assert output["error"]["code"] == "exchange_failed"
    assert output["error"]["result"] == failed


def test_a_check_that_couldnt_finish_on_a_connection_in_error_names_both_reasons(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {**_UNREACHABLE, "status": "error", "error": "auth_failed"}
    cloud({("POST", "/v1/connections/erp/check"): httpx.Response(200, json=failed)})

    code, output = _run(["connections", "check", "erp", "--json"], capsys)

    assert code == 2
    assert output["error"]["code"] == "auth_failed"
    assert output["error"]["message"] == (
        "erp is in error (auth_failed). The check also couldn't finish: " + _UNREACHABLE_WARNING
    )


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (
            "role_not_assumable: AWS refused to assume the role.",
            "role_not_assumable",
            "my-bedrock is in error (role_not_assumable): AWS refused to assume the role. "
            "See it with `cayu cloud connections show my-bedrock`.",
        ),
        (
            "role_not_assumable",
            "role_not_assumable",
            "my-bedrock is in error (role_not_assumable). "
            "See it with `cayu cloud connections show my-bedrock`.",
        ),
        (
            "AWS refused: no such role",
            None,
            "my-bedrock is in error: AWS refused: no such role. "
            "See it with `cayu cloud connections show my-bedrock`.",
        ),
    ],
)
def test_a_stored_error_gives_its_code_and_its_words_apart(
    cloud, capsys: pytest.CaptureFixture[str], error: str, code: str | None, message: str
) -> None:
    role_connector = {
        "id": "bedrock-role",
        "category": "model",
        "fields": [_field("role_arn", secret=False)],
    }
    cloud(
        {
            _LIST_CONNECTORS: httpx.Response(200, json={"items": [role_connector]}),
            ("GET", "/v1/connections/my-bedrock"): httpx.Response(200, json=_ROLE),
            _ROLE_ROTATED: httpx.Response(200, json={**_ROLE, "error": error}),
        }
    )

    exit_code, output = _run(_ROTATE_ROLE, capsys)

    assert exit_code == 2
    assert output["error"].get("code") == code
    assert output["error"]["message"] == message


def test_no_wait_on_a_connection_in_error_starts_its_sign_in_and_succeeds(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {**_SIGN_IN, "status": "error", "error": "access_denied"}
    cloud(
        {
            **_NO_WAIT_READS,
            ("POST", "/v1/connections/example-slack/authorize"): httpx.Response(200, json=failed),
        }
    )

    code, output = _run(
        ["connections", "authorize", "example-slack", "--no-wait", "--json"], capsys
    )

    assert code == 0
    assert output["ok"] is True
    assert output["result"]["authorization_url"] == _SIGN_IN["authorization_url"]


def test_a_completed_sign_in_that_left_the_connection_in_error_fails(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = {**_CHAT, "status": "error", "error": "exchange_failed"}
    cloud(
        {
            _CHAT_AUTHORIZE: _polling,
            _COMPLETE: _answers(httpx.Response(200, json={**failed, "sign_in": "completed"})),
        }
    )
    monkeypatch.setattr(_cloud_sign_in, "sleep", lambda _seconds: None)

    code, output = _run(["connections", "authorize", "example-chat", "--no-browser"], capsys)

    assert code == 2
    assert output["ok"] is False
    assert output["error"]["category"] == "connection_check_failed"
    assert output["error"]["code"] == "exchange_failed"
    assert output["error"]["result"] == failed


def test_a_completed_sign_in_whose_check_couldnt_finish_prints_a_warning(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    unreachable = {**_CHAT_READY, "check_error": "host_unreachable", "check_message": None}
    answer = httpx.Response(200, json={**unreachable, "sign_in": "completed"})
    cloud({_CHAT_AUTHORIZE: _polling, _COMPLETE: _answers(answer)})
    monkeypatch.setattr(_cloud_sign_in, "sleep", lambda _seconds: None)

    assert main(["cloud", "connections", "authorize", "example-chat", "--no-browser"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "example-chat is connected to Example Workspace.",
        "Warning: The check couldn't reach the connection's host. (host_unreachable) The connection's "
        "status is unchanged; try again later.",
    ]


_MISSING = httpx.Response(404, json={"detail": "Not Found"})
_STATUS = ("GET", "/v1/connections-status")
_OFF = httpx.Response(
    200,
    json={
        "enabled": False,
        "message": "Connections are turned off in this Cayu Cloud installation. "
        "Its operator turns them on.",
    },
)


@pytest.mark.parametrize(
    ("arguments", "route"),
    [
        (["connectors"], ("GET", "/v1/connectors")),
        (["connections", "list"], ("GET", "/v1/connections")),
        (["connections", "show", "team-anthropic"], ("GET", "/v1/connections/team-anthropic")),
    ],
)
def test_connections_turned_off_are_named_in_words(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], route: tuple[str, str]
) -> None:
    cloud({route: _MISSING, _STATUS: _OFF})

    code, output = _run(arguments, capsys)

    assert code != 0
    assert output["error"]["category"] == "connections_disabled"
    assert output["error"]["message"] == (
        "Connections are turned off in this Cayu Cloud installation."
    )


def test_an_agents_slots_on_a_cloud_with_connections_off(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_APPS}/my-agent/connections"): _MISSING,
            _STATUS: _OFF,
        }
    )

    code, output = _run(["connections", "bound", "--application", "my-agent"], capsys)

    assert code != 0
    assert output["error"]["category"] == "connections_disabled"


def test_an_older_cloud_without_the_status_route_says_what_that_can_mean(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", "/v1/connections"): _MISSING, _STATUS: _MISSING})

    code, output = _run(["connections", "list"], capsys)

    assert code != 0
    assert output["error"]["category"] == "connections_unavailable"
    assert "turned off in this installation, or it predates them" in output["error"]["message"]


def test_a_bare_404_with_connections_on_is_passed_on(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", "/v1/connections"): _MISSING,
            _STATUS: httpx.Response(200, json={"enabled": True, "message": ""}),
        }
    )

    code, output = _run(["connections", "list"], capsys)

    assert code != 0
    assert output["error"]["category"] == "api_request_rejected"
    assert "404" in output["error"]["message"]


def test_a_missing_connection_is_still_reported_as_missing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", "/v1/connections/absent"): httpx.Response(
                404,
                json={
                    "detail": {"code": "connection_not_found", "message": "No connection absent."}
                },
            )
        }
    )

    code, output = _run(["connections", "show", "absent"], capsys)

    assert code != 0
    assert output["error"]["code"] == "connection_not_found"
    assert not any(request.url.path == "/v1/connections-status" for request in fake.requests)


class _AnyQuery(dict[tuple[str, str], Any]):
    """Routes answered whatever query the request carries."""

    def __missing__(self, key: tuple[str, str]) -> Any:
        method, target = key
        return self[(method, target.split("?", 1)[0])]


_ACTIVITY = {
    "items": [
        {
            "id": "call_" + "1" * 24,
            "at": "2026-11-19T09:05:00+00:00",
            "application_id": "sample-agent",
            "application_name": "Sample Agent",
            "slot": "warehouse",
            "method": "POST",
            "path": "/api/v2/statements",
            "status": 200,
            "error": None,
            "request_bytes": 120,
            "response_bytes": 2048,
            "duration_ms": 231,
        },
        {
            "id": "call_" + "2" * 24,
            "at": "2026-11-19T09:00:00+00:00",
            "application_id": "gone-agent",
            "application_name": None,
            "slot": "warehouse",
            "method": "GET",
            "path": "/api/v2/other",
            "status": None,
            "error": "path_not_allowed",
            "request_bytes": 0,
            "response_bytes": 0,
            "duration_ms": 1,
        },
    ],
    "next_cursor": "MjAyNi0xMS0xOQ==",
    "since": "2026-11-18T09:10:00+00:00",
    "retention_days": 30,
}


def test_activity_prints_the_calls_newest_first_and_how_to_read_on(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {("GET", "/v1/connections/warehouse/activity"): httpx.Response(200, json=_ACTIVITY)}
    )

    assert main(["cloud", "connections", "activity", "warehouse"]) == 0

    [read] = fake.requests
    assert (read.method, read.url.path, dict(read.url.params)) == (
        "GET",
        "/v1/connections/warehouse/activity",
        {},
    )
    assert capsys.readouterr().out.splitlines() == [
        "TIME                       AGENT         SLOT       REQUEST                  RESULT"
        "            DURATION",
        # The Agent's name, or its id for one Cloud no longer has.
        "2026-11-19T09:05:00+00:00  Sample Agent  warehouse  POST /api/v2/statements  200"
        "               231 ms",
        "2026-11-19T09:00:00+00:00  gone-agent    warehouse  GET /api/v2/other        path_not_allowed"
        "  1 ms",
        "",
        "2 calls since 2026-11-18T09:10:00+00:00.",
        # The window as an instant: a relative --since would read a later one next time.
        "More calls follow: pass --cursor MjAyNi0xMS0xOQ== --since 2026-11-18T09:10:00+00:00.",
    ]


def test_activity_sends_since_limit_and_cursor_and_prints_json(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        _AnyQuery(
            {("GET", "/v1/connections/warehouse/activity"): httpx.Response(200, json=_ACTIVITY)}
        )
    )

    code, output = _run(
        [
            "connections",
            "activity",
            "warehouse",
            "--since",
            "7d",
            "--limit",
            "2",
            "--cursor",
            "c1",
            "--json",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "connections.activity"
    assert output["result"] == _ACTIVITY
    [read] = fake.requests
    sent = dict(read.url.params)
    since = datetime.fromisoformat(sent.pop("since"))
    assert abs(datetime.now(UTC) - timedelta(days=7) - since) < timedelta(minutes=1)
    assert sent == {"limit": "2", "cursor": "c1"}

    assert (
        main(["cloud", "connections", "activity", "warehouse", "--since", "2026-11-19T09:00:00Z"])
        == 0
    )
    assert dict(fake.requests[-1].url.params) == {"since": "2026-11-19T09:00:00+00:00"}


def test_activity_with_no_calls_says_so(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    empty = {"items": [], "next_cursor": None, "since": "2026-11-18T09:10:00+00:00"}
    cloud({("GET", "/v1/connections/warehouse/activity"): httpx.Response(200, json=empty)})

    assert main(["cloud", "connections", "activity", "warehouse"]) == 0
    assert capsys.readouterr().out == "No calls since 2026-11-18T09:10:00+00:00.\n"


def test_a_connection_checks_calls_are_labelled_as_such(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    checked = {
        **_ACTIVITY["items"][0],
        "application_id": "",
        "application_name": None,
        "slot": "check",
    }
    answer = {"items": [checked], "next_cursor": None, "since": _ACTIVITY["since"]}
    cloud({("GET", "/v1/connections/warehouse/activity"): httpx.Response(200, json=answer)})

    assert main(["cloud", "connections", "activity", "warehouse"]) == 0
    row = capsys.readouterr().out.splitlines()[1]
    assert row.split("  ")[1:3] == ["connection check", "check"]


def test_activity_names_a_refused_time_range_in_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refused = {"detail": {"code": "invalid_time_range", "message": "until must be after since."}}
    cloud(
        _AnyQuery(
            {("GET", "/v1/connections/warehouse/activity"): httpx.Response(422, json=refused)}
        )
    )

    code, output = _run(["connections", "activity", "warehouse", "--since", "1h"], capsys)

    assert code != 0
    assert "Cayu Cloud refused the time range: give --since" in output["error"]["message"]


def test_activity_refuses_a_cursor_a_cloud_before_paging_would_ignore(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # Such a Cloud answers only `items`, the first page again.
    older = {"items": _ACTIVITY["items"]}
    cloud(
        _AnyQuery({("GET", "/v1/connections/warehouse/activity"): httpx.Response(200, json=older)})
    )

    code, output = _run(["connections", "activity", "warehouse", "--cursor", "c1"], capsys)

    assert code != 0
    assert output["error"]["category"] == "activity_paging_unavailable"
    assert "doesn't page a connection's activity" in output["error"]["message"]

    # Without --cursor its answer still prints.
    assert main(["cloud", "connections", "activity", "warehouse"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "2 calls."


@pytest.mark.parametrize(
    "arguments",
    [
        ["--since", "yesterday"],
        ["--since", "2026-11-19T09:00:00"],
        ["--since", "0d"],
        ["--limit", "0"],
        ["--limit", "many"],
        ["--since", "99999999999d"],
    ],
)
def test_activity_refuses_a_malformed_since_or_limit_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    fake = cloud({})

    code, output = _run(["connections", "activity", "warehouse", *arguments], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert fake.requests == []


def test_activity_sends_a_large_limit_and_shows_clouds_refusal_in_its_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = [{"loc": ["query", "limit"], "msg": "Input is past a fake bound", "type": "x"}]
    route = ("GET", "/v1/connections/warehouse/activity?limit=100000")
    fake = cloud({route: httpx.Response(422, json={"detail": detail})})

    code, output = _run(["connections", "activity", "warehouse", "--limit", "100000"], capsys)

    assert code == 2 and len(fake.requests) == 1
    assert "Input is past a fake bound" in output["error"]["message"]

    with pytest.raises(SystemExit):
        main(["cloud", "connections", "activity", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "500" not in help_text and "default is 100" not in help_text


_REPOSITORIES = ("GET", "/v1/connections/my-github-app/repositories")
_LISTED = {
    "items": [
        {"name": "acme/widgets", "private": False},
        {"name": "acme-labs/engine", "private": True},
    ],
    "complete": True,
}


def _refusal(status: int, code: str, message: str, **headers: str) -> httpx.Response:
    return httpx.Response(
        status, json={"detail": {"code": code, "message": message}}, headers=headers
    )


def test_repositories_prints_what_the_app_reaches(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({_REPOSITORIES: httpx.Response(200, json=_LISTED)})

    assert main(["cloud", "connections", "repositories", "my-github-app"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "NAME              PRIVATE",
        "acme/widgets      no",
        "acme-labs/engine  yes",
    ]


def test_repositories_says_when_the_app_reaches_more(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({_REPOSITORIES: httpx.Response(200, json={**_LISTED, "complete": False})})

    assert main(["cloud", "connections", "repositories", "my-github-app"]) == 0

    assert capsys.readouterr().out.splitlines()[-1] == ("Lists the first 2; the App reaches more.")


def test_repositories_with_json_prints_the_envelope(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({_REPOSITORIES: httpx.Response(200, json={"items": [], "complete": True})})

    code, output = _run(["connections", "repositories", "my-github-app", "--json"], capsys)
    assert code == 0
    assert output["operation"] == "connections.repositories"
    assert output["result"] == {"items": [], "complete": True}

    assert main(["cloud", "connections", "repositories", "my-github-app"]) == 0
    assert capsys.readouterr().out.strip() == (
        "The App reaches no repositories: install it on some in GitHub."
    )


@pytest.mark.parametrize(
    ("answer", "code", "said"),
    [
        (
            _refusal(
                429,
                "too_many_calls",
                "GitHub limits the App's calls for its repositories; try again in 42 seconds.",
                **{"Retry-After": "42"},
            ),
            "too_many_calls",
            "try again in 42 seconds.",
        ),
        (
            _refusal(502, "upstream_failed", "GitHub couldn't be reached."),
            "upstream_failed",
            "GitHub couldn't be reached.",
        ),
        (
            _refusal(
                422,
                "repositories_unavailable",
                "This install can't list the repositories warehouse reaches.",
            ),
            "repositories_unavailable",
            "can't list the repositories warehouse reaches.",
        ),
        (
            _refusal(409, "connection_not_ready", "my-github-app is pending, not ready."),
            "connection_not_ready",
            "my-github-app is pending, not ready.",
        ),
        (
            _refusal(
                422,
                "credential_invalid",
                "GitHub refused the App's key for its repositories (401): it was revoked, or "
                "the App deleted.",
            ),
            "credential_invalid",
            "the App deleted. An admin replaces its key with `cayu cloud connections rotate "
            "my-github-app --credential app_id=APP_ID --credential private_key=@PATH`.",
        ),
    ],
)
def test_repositories_reports_why_cloud_couldnt_list_them(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response, code: str, said: str
) -> None:
    fake = cloud({_REPOSITORIES: answer})

    exit_code, output = _run(["connections", "repositories", "my-github-app"], capsys)

    assert exit_code != 0
    assert output["error"]["code"] == code
    assert output["error"]["message"].endswith(said)
    assert not any(request.url.path == "/v1/connections-status" for request in fake.requests)


def test_repositories_on_a_cloud_that_predates_them_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            _REPOSITORIES: _MISSING,
            _STATUS: httpx.Response(200, json={"enabled": True, "message": ""}),
        }
    )

    code, output = _run(["connections", "repositories", "my-github-app"], capsys)

    assert code != 0
    assert output["error"]["category"] == "repository_listing_unavailable"
    assert output["error"]["message"].startswith(
        "This Cayu Cloud can't list a connection's repositories"
    )


def test_repositories_with_connections_off_says_they_are_off(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({_REPOSITORIES: _MISSING, _STATUS: _OFF})

    code, output = _run(["connections", "repositories", "my-github-app"], capsys)

    assert code != 0
    assert output["error"]["category"] == "connections_disabled"


_GITHUB_SLOT = ("PUT", f"{_APPS}/my-agent/connections/github")
_BIND_GITHUB = [
    "connections",
    "bind",
    "github",
    "my-github-app",
    "--application",
    "my-agent",
    "--repository",
    "acme/widgets",
    "--repository",
    "acme-labs/*",
]


def test_a_binding_github_couldnt_check_prints_the_warning_beside_its_json(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    warning = "Bound, but the repositories weren't checked: GitHub couldn't be reached."
    bound = {"slot": "github", "connection": "my-github-app", "repositories_warning": warning}
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            _GITHUB_SLOT: httpx.Response(200, json=bound),
        }
    )

    assert main(["cloud", *_BIND_GITHUB]) == 0

    printed = capsys.readouterr()
    assert json.loads(printed.out)["result"] == bound
    assert printed.err.splitlines()[-1] == f"Warning: {warning}"


def test_a_checked_binding_prints_no_warning(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            _GITHUB_SLOT: httpx.Response(
                200, json={"slot": "github", "repositories_warning": None}
            ),
        }
    )

    assert main(["cloud", *_BIND_GITHUB]) == 0

    assert "Warning" not in capsys.readouterr().err


def test_a_binding_to_repositories_the_app_isnt_on_says_how_to_see_those_it_is(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            _GITHUB_SLOT: _refusal(
                422,
                "repositories_not_installed",
                "my-github-app can't reach acme/widgets: it isn't installed on it. Install it "
                "there, or leave it out.",
            ),
        }
    )

    code, output = _run(_BIND_GITHUB, capsys)

    assert code != 0
    assert output["error"]["code"] == "repositories_not_installed"
    assert output["error"]["message"] == (
        "Cayu Cloud API returned HTTP 422: my-github-app can't reach acme/widgets: it isn't "
        "installed on it. Install it there, or leave it out. See the repositories it reaches "
        "with `cayu cloud connections repositories my-github-app`."
    )


@pytest.mark.parametrize(
    "code", ["repositories_required", "repository_invalid", "repositories_not_allowed"]
)
def test_a_refused_bindings_repositories_report_clouds_reason(
    cloud, capsys: pytest.CaptureFixture[str], code: str
) -> None:
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            _GITHUB_SLOT: _refusal(422, code, "Name each repository as owner/name."),
        }
    )

    exit_code, output = _run(_BIND_GITHUB, capsys)

    assert exit_code != 0
    assert output["error"]["code"] == code
    assert output["error"]["message"].endswith("Name each repository as owner/name.")


_BOUND_ROUTE = ("GET", f"{_APPS}/my-agent/connections")
_BOUND = {
    "items": [
        {
            "application_id": "my-agent",
            "slot": "github",
            "connection": "my-github-app",
            "scopes": ["issues:write", "contents:read"],
            "repositories": ["acme/widgets", "acme-labs/*"],
        },
        {
            "application_id": "my-agent",
            "slot": "primary",
            "connection": "team-anthropic",
            "scopes": [],
            "repositories": [],
        },
    ],
    "declared": [
        {
            "slot": "github",
            "description": "Triage issues",
            "connectors": ["github-app"],
            "scopes": ["issues:write"],
            "bound": True,
        },
        {
            "slot": "warehouse",
            "description": "Sales figures",
            "connectors": ["snowflake"],
            "scopes": ["read"],
            "bound": False,
        },
    ],
    "release_id": "dep_8k2m",
}


def _bound(cloud: Any, answer: dict[str, Any]) -> None:
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            _BOUND_ROUTE: httpx.Response(200, json=answer),
        }
    )


def test_bound_prints_the_bound_slots_then_the_declared_ones_nobody_bound(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    _bound(cloud, _BOUND)

    assert main(["cloud", "connections", "bound", "--application", "my-agent"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "SLOT     CONNECTION      SCOPES                       RESOURCES",
        "github   my-github-app   issues:write, contents:read  repository: acme/widgets, acme-labs/*",
        "primary  team-anthropic  -                            -",
        "",
        "Declared by release dep_8k2m but not bound:",
        "SLOT       EXPECTS    NEEDS  DESCRIPTION",
        "warehouse  snowflake  read   Sales figures",
        "Bind one with `cayu cloud connections bind SLOT CONNECTION --application AGENT`.",
    ]


def test_bound_on_a_cloud_without_declared_slots_prints_the_bound_ones(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    _bound(cloud, {"items": _BOUND["items"][1:]})

    assert main(["cloud", "connections", "bound", "--application", "my-agent"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "SLOT     CONNECTION      SCOPES  RESOURCES",
        "primary  team-anthropic  -       -",
    ]


def test_bound_without_a_known_release_says_its_slots_arent_shown(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    _bound(cloud, {"items": [], "declared": [], "release_id": None})

    assert main(["cloud", "connections", "bound", "--application", "my-agent"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "No slots bound.",
        "",
        "Cayu Cloud doesn't know which Release serves this Agent, so its declared slots "
        "aren't shown.",
    ]


def test_bound_with_json_prints_clouds_answer(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    _bound(cloud, _BOUND)

    code, output = _run(["connections", "bound", "--application", "my-agent", "--json"], capsys)

    assert code == 0
    assert output["operation"] == "connections.bound"
    assert output["result"] == _BOUND


def test_bound_shortens_long_lists_and_descriptions_and_json_keeps_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    scopes = [
        "issues:write",
        "pull_requests:write",
        "contents:write",
        "checks:write",
        "statuses:write",
        "actions:read",
        "metadata:read",
        "workflows:write",
        "deployments:write",
    ]
    repositories = [f"acme/widgets-{number}" for number in range(40)]
    answer = {
        "items": [
            {
                "slot": "github",
                "connection": "my-github-app",
                "scopes": scopes,
                "repositories": repositories,
            }
        ],
        "declared": [
            {
                "slot": "warehouse",
                "description": "Sales figures " * 20,
                "connectors": ["snowflake"],
                "scopes": [f"schema_{number}.read" for number in range(30)],
                "bound": False,
            }
        ],
        "release_id": "dep_8k2m",
    }
    _bound(cloud, answer)

    assert main(["cloud", "connections", "bound", "--application", "my-agent"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert all(len(line) <= 200 for line in lines)
    assert lines[1] == (
        "github  my-github-app  issues:write, pull_requests:write, ... (+7 more)  "
        "repository: acme/widgets-0, acme/widgets-1, ... (+38 more)"
    )
    assert lines[5] == (
        "warehouse  snowflake  schema_0.read, schema_1.read, schema_2.read, ... (+27 more)  "
        + ("Sales figures " * 5)[:57]
        + "..."
    )

    code, output = _run(["connections", "bound", "--application", "my-agent", "--json"], capsys)
    assert code == 0
    assert output["result"] == answer


def test_a_bindings_warning_is_repeated_only_when_it_is_safe_to_show(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            _GITHUB_SLOT: httpx.Response(
                200, json={"slot": "github", "repositories_warning": "Bound\x1b[2J" + "x" * 600}
            ),
        }
    )

    assert main(["cloud", *_BIND_GITHUB]) == 0

    assert capsys.readouterr().err.splitlines()[-1] == (
        "Warning: Bound, but the repositories were not checked."
    )


def test_a_refusal_naming_many_repositories_names_the_first_and_counts_the_rest(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = ", ".join(f"acme/widgets-{number}" for number in range(50))
    cloud(
        {
            ("GET", f"{_APPS}?lifecycle=all"): httpx.Response(200, json=_AGENTS),
            _GITHUB_SLOT: _refusal(
                422,
                "repositories_not_installed",
                f"my-github-app can't reach {missing}: it isn't installed on them. Install it "
                "there, or leave them out.",
            ),
        }
    )

    code, output = _run(_BIND_GITHUB, capsys)

    assert code != 0
    assert output["error"]["code"] == "repositories_not_installed"
    assert output["error"]["message"] == (
        "Cayu Cloud API returned HTTP 422: my-github-app can't reach acme/widgets-0, "
        "acme/widgets-1, acme/widgets-2, acme/widgets-3, acme/widgets-4, ... (+45 more): it "
        "isn't installed on them. Install it there, or leave them out. See the repositories it "
        "reaches with `cayu cloud connections repositories my-github-app`."
    )


_GITHUB_EVENTS = ("POST", "/v1/connections/my-github-app/github-events")
_ENABLE = ["connections", "github-events", "enable", "my-github-app"]
_HOOK = "https://api.cloud.example/v1/hooks/github/con_0123456789abcdef01234567"


def test_github_events_enable_says_where_the_webhook_goes_and_whats_left(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {_GITHUB_EVENTS: httpx.Response(200, json={"connection": "my-github-app", "url": _HOOK})}
    )

    assert main(["cloud", *_ENABLE]) == 0

    assert _sent(fake) == {"replace": False}
    written = capsys.readouterr()
    # It changes the Organization's connection, so it says which Organization it acts in first.
    assert "Test Organization (org_test)" in written.err
    first, second = written.out.splitlines()
    assert first == f"The GitHub App of my-github-app now sends its webhook to {_HOOK}."
    assert second.startswith("In the App's settings on GitHub, grant the read permission")
    assert "Active" not in second


def test_github_events_enable_replace_moves_a_webhook_that_goes_elsewhere(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {_GITHUB_EVENTS: httpx.Response(200, json={"connection": "my-github-app", "url": _HOOK})}
    )

    code, output = _run([*_ENABLE, "--replace", "--json"], capsys)

    assert code == 0
    assert _sent(fake) == {"replace": True}
    assert output == {
        "ok": True,
        "operation": "connections.github-events.enable",
        "organization": {
            "api_url": "https://cloud.example",
            "id": "org_test",
            "name": "Test Organization",
        },
        "result": {"connection": "my-github-app", "url": _HOOK},
    }


def test_github_events_enable_takes_the_organization_after_the_connection() -> None:
    arguments = cloud_cli._build_parser().parse_args([*_ENABLE, "--organization", "org_01ABC"])

    assert arguments._cloud_change == "organization"
    assert arguments.intended_organization == "org_01ABC"


@pytest.mark.parametrize(
    ("answer", "code", "said"),
    [
        (
            _refusal(
                409,
                "github_webhook_in_use",
                "The App's webhook goes elsewhere, and an App has one webhook. Replace it to "
                "send the App's events to my-github-app instead.",
            ),
            "github_webhook_in_use",
            "instead. `cayu cloud --organization org_test connections github-events enable my-github-app --replace` "
            "moves it.",
        ),
        # Cloud names the address the webhook goes to, which the CLI doesn't repeat.
        (
            _refusal(
                409,
                "github_webhook_in_use",
                "The App's webhook goes to https://hooks.example, and an App has one webhook.",
            ),
            "github_webhook_in_use",
            "HTTP 409: The App's webhook goes to another address, and an App has one. "
            "`cayu cloud --organization org_test connections github-events enable my-github-app --replace` moves it.",
        ),
        (
            _refusal(
                422,
                "github_webhook_config_failed",
                "GitHub answered 422 (see https://docs.github.com/rest): check the App's "
                "settings on GitHub.",
            ),
            "github_webhook_config_failed",
            "HTTP 422: GitHub didn't set the App's webhook, which may be off, or couldn't be "
            "reached. Check the App on GitHub and run this again; if its webhook is off, switch "
            "it on with a temporary URL and run "
            "`cayu cloud --organization org_test connections github-events enable my-github-app --replace`.",
        ),
        # A webhook that is off: Cloud's message names the URL to keep, which the CLI doesn't
        # repeat, so the advice to switch it on comes from the CLI.
        (
            _refusal(
                422,
                "github_webhook_config_failed",
                "GitHub answered 404 for the App's webhook: it is off, and GitHub's API can't "
                "turn it on. Turn the App's webhook on in its GitHub settings, then run this "
                f"again: as is with the URL {_HOOK}, or with replace for any other URL.",
            ),
            "github_webhook_config_failed",
            "if its webhook is off, switch it on with a temporary URL and run "
            "`cayu cloud --organization org_test connections github-events enable my-github-app --replace`.",
        ),
        (
            _refusal(
                422,
                "github_webhook_config_failed",
                "GitHub answered 401 (Bad credentials): GitHub rejected the App's key: replace "
                "the connection's key, then run this again.",
            ),
            "github_webhook_config_failed",
            "replace the connection's key, then run this again.",
        ),
        (
            _refusal(
                502,
                "github_webhook_config_failed",
                "GitHub couldn't be reached to set the App's webhook; run this again.",
            ),
            "github_webhook_config_failed",
            "run this again.",
        ),
        (
            _refusal(502, "github_webhook_config_failed", "GitHub answered 503 at https://x."),
            "github_webhook_config_failed",
            "HTTP 502: GitHub didn't set the App's webhook, which may be off, or couldn't be "
            "reached. Check the App on GitHub and run this again; if its webhook is off, switch "
            "it on with a temporary URL and run "
            "`cayu cloud --organization org_test connections github-events enable my-github-app --replace`.",
        ),
        (
            _refusal(
                422,
                "github_events_unavailable",
                "Only a GitHub App connection's events reach Agents; my-github-app is a slack "
                "connection.",
            ),
            "github_events_unavailable",
            "is a slack connection.",
        ),
        (
            _refusal(
                409,
                "connection_not_ready",
                "Cloud hasn't read my-github-app's App yet: check the connection first.",
            ),
            "connection_not_ready",
            "first. `cayu cloud --organization org_test connections check my-github-app` reads the App.",
        ),
        (
            _refusal(403, "person_required", "Turn events on signed in as a person."),
            "person_required",
            "signed in as a person.",
        ),
        (
            _refusal(403, "admin_required", "Only an organization admin can do this."),
            "admin_required",
            "Only an organization admin can do this.",
        ),
        (
            _refusal(404, "connection_not_found", "No connection is named my-github-app."),
            "connection_not_found",
            "No connection is named my-github-app.",
        ),
    ],
)
def test_github_events_enable_reports_why_cloud_refused(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response, code: str, said: str
) -> None:
    fake = cloud({_GITHUB_EVENTS: answer})

    exit_code, output = _run(_ENABLE, capsys)

    assert exit_code != 0
    assert output["error"]["code"] == code
    assert output["error"]["message"].endswith(said)
    assert not any(request.url.path == "/v1/connections-status" for request in fake.requests)


def test_github_events_enable_retry_acts_where_this_one_did(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Another Organization may have a connection of the same name: a copied retry without
    # this command's context and Organization would move that App's webhook instead.
    monkeypatch.setattr(
        cloud_cli,
        "_acting_organization",
        lambda client: Organization(api_url=client.api_url, id="org_acme", name="Acme"),
    )
    context = tmp_path / "acme staging.json"
    context.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ready",
                "api_url": "https://cloud.example",
                "login_file": "login.json",
            }
        )
    )
    cloud(
        {
            _GITHUB_EVENTS: _refusal(
                422, "github_webhook_config_failed", "GitHub answered 503 at https://x."
            )
        }
    )

    code, output = _run(["--context", str(context), *_ENABLE, "--organization", "org_acme"], capsys)

    assert code != 0
    assert output["error"]["message"].endswith(
        f"run `cayu cloud --context '{context}' --organization org_acme connections "
        "github-events enable my-github-app --replace`."
    )


def test_github_events_enable_on_a_cloud_that_predates_them_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            _GITHUB_EVENTS: _MISSING,
            _STATUS: httpx.Response(200, json={"enabled": True, "message": ""}),
        }
    )

    code, output = _run(_ENABLE, capsys)

    assert code != 0
    assert output["error"]["category"] == "github_events_unavailable"
    assert output["error"]["message"] == (
        "This Cayu Cloud can't set a GitHub App's webhook: it predates GitHub App events."
    )
