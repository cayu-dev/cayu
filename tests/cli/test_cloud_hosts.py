"""`cayu cloud hosts`: the hosts to allow behind a proxy or a sandbox allowlist."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_api import CloudApiClient
from cayu.cli._cloud_auth import CloudAuthCredentials, CloudAuthStore
from cayu.cli._cloud_hosts import _shared_wildcard

_Answer = httpx.Response | Callable[[httpx.Request], httpx.Response]
_PORTAL_CONFIG = {
    "authentication": "workos",
    "workos_api_hostname": "auth.example.com",
    "workos_client_id": "client_test",
    "workos_dev_mode": False,
}
_AGENT_HOST = "my-agent.agents.example.com"


def _session() -> dict[str, object]:
    return {
        "url": f"https://{_AGENT_HOST}",
        "cookie": "__Host-cayu-agent-session",
        "session": "s" * 43,
        "sign_out_url": f"https://{_AGENT_HOST}/.cayu/sign-out",
        "expires_at": 1792000000,
        "role": "developer",
    }


class _Network:
    """Answers requests by host, method and path; anything else fails the test."""

    def __init__(self, routes: dict[tuple[str, str, str], _Answer]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes[(request.url.host, request.method, request.url.raw_path.decode())]
        return answer if isinstance(answer, httpx.Response) else answer(request)


@pytest.fixture
def network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str, str], _Answer]], _Network]:
    # No login, context or key: the command must work before anyone signs in.
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "config" / "config.json"))
    for name in (
        "CAYU_CLOUD_AUTH",
        "CAYU_CLOUD_CONTEXT",
        "CAYU_CLOUD_API_URL",
        "CAYU_CLOUD_API_KEY",
        "CAYU_CLOUD_API_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)

    def install(routes: dict[tuple[str, str, str], _Answer]) -> _Network:
        fake = _Network(routes)
        real_client = httpx.Client
        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        return fake

    return install


def _portal(
    host: str, payload: dict[str, object] | None = None
) -> dict[tuple[str, str, str], _Answer]:
    return {(host, "GET", "/v1/portal-config"): httpx.Response(200, json=payload or _PORTAL_CONFIG)}


def _hosts(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", *arguments, "hosts", "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_it_lists_the_cloud_and_its_sign_in_host_without_a_login(
    network, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = network(
        _portal("cloud.cayu.dev", {**_PORTAL_CONFIG, "workos_api_hostname": "auth.cayu.dev"})
    )

    assert main(["cloud", "hosts"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "cloud.cayu.dev  Cayu Cloud's API and portal, for every `cayu cloud` command",
        "auth.cayu.dev   sign-in, for `cayu cloud login` and renewing a login",
        "",
        "One wildcard entry, *.cayu.dev, covers every host above.",
        "",
        "Not listed: the Agent domain. Cayu Cloud names an Agent's address only to a signed-in "
        "person. Once signed in, `cayu cloud hosts --application AGENT` looks up the Agent "
        "domain from that Agent's address.",
    ]
    (request,) = fake.requests
    assert "authorization" not in request.headers


def test_it_lists_the_hosts_of_the_cloud_the_context_names(
    network, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    network(_portal("cloud.example.com"))
    context = tmp_path / "context.json"
    context.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ready",
                "api_url": "https://cloud.example.com",
                # Never read: listing the hosts needs no login.
                "login_file": str(tmp_path / "missing-auth.json"),
            }
        )
    )

    code, output = _hosts(capsys, "--context", str(context))

    assert code == 0
    assert output["operation"] == "hosts"
    assert output["result"] == {
        "api_url": "https://cloud.example.com",
        "hosts": [
            {
                "for": "api",
                "host": "cloud.example.com",
                "purpose": "Cayu Cloud's API and portal, for every `cayu cloud` command",
            },
            {
                "for": "sign_in",
                "host": "auth.example.com",
                "purpose": "sign-in, for `cayu cloud login` and renewing a login",
            },
        ],
        "not_listed": [
            {
                "for": "agents",
                "reason": "Cayu Cloud names an Agent's address only to a signed-in person. Once "
                "signed in, `cayu cloud hosts --application AGENT` looks up the Agent domain "
                "from that Agent's address.",
            }
        ],
        "wildcard": {"entry": "*.example.com", "any_depth": False},
    }


def test_a_cloud_it_cannot_reach_is_named_and_the_command_exits_1(
    network, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("blocked", request=request)

    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example.com")
    network({("cloud.example.com", "GET", "/v1/portal-config"): refused})

    code, output = _hosts(capsys)

    assert code == 1
    assert [host["host"] for host in output["result"]["hosts"]] == ["cloud.example.com"]
    assert output["result"]["not_listed"][0] == {
        "for": "sign_in",
        "category": "login_unavailable",
        "reason": "Couldn't connect to cloud.example.com (connection failed). If you're behind "
        "a proxy or a sandbox allowlist, allow that host.",
    }
    assert output["result"]["wildcard"] is None


def test_a_cloud_that_answers_no_sign_in_settings_says_so(
    network, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://api.example.com")
    network(
        {
            ("api.example.com", "GET", "/v1/portal-config"): httpx.Response(
                404, json={"detail": "Not Found"}
            )
        }
    )

    code, output = _hosts(capsys)

    assert code == 1
    (sign_in, _agents) = output["result"]["not_listed"]
    assert sign_in["category"] == "portal_config_unavailable"
    assert "answered HTTP 404" in sign_in["reason"]


def test_a_cloud_without_cli_sign_in_has_no_sign_in_host(
    network, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example.com")
    network(
        _portal(
            "cloud.example.com",
            {"authentication": "api_key", "workos_api_hostname": "api.workos.com"},
        )
    )

    code, output = _hosts(capsys)

    assert code == 0
    assert [host["for"] for host in output["result"]["hosts"]] == ["api"]
    assert output["result"]["not_listed"][0] == {
        "for": "sign_in",
        "reason": "This Cayu Cloud doesn't offer `cayu cloud login`, so there is no separate "
        "sign-in host.",
    }


def _signed_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example.com")
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kwargs: CloudApiClient(
            api_url="https://cloud.example.com", api_key="login-token"
        ),
    )


_AGENTS = ("cloud.example.com", "GET", "/v1/applications?lifecycle=all")
_OPEN = ("cloud.example.com", "POST", "/v1/applications/my-agent/sign-in/session")
_SIGN_OUT = (_AGENT_HOST, "POST", "/.cayu/sign-out")


def test_with_an_agent_it_lists_the_agent_domain_and_ends_the_sign_in(
    network, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(monkeypatch)
    fake = network(
        {
            **_portal("cloud.example.com"),
            _AGENTS: httpx.Response(200, json={"items": [{"id": "my-agent", "name": "My agent"}]}),
            _OPEN: httpx.Response(200, json=_session()),
            _SIGN_OUT: httpx.Response(200, text="Signed out"),
        }
    )

    assert main(["cloud", "hosts", "--application", "My agent"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "cloud.example.com     Cayu Cloud's API and portal, for every `cayu cloud` command",
        "auth.example.com      sign-in, for `cayu cloud login` and renewing a login",
        "*.agents.example.com  each Agent's own address, for `cayu cloud agent call` "
        f"({_AGENT_HOST} is one)",
        "",
        "One wildcard entry, *.example.com, covers every host above where the allowlist's "
        "wildcard matches subdomains at any depth.",
    ]
    # The sign-in it opened to learn the address is ended at once, and nothing else is sent.
    assert [(request.url.host, request.url.path) for request in fake.requests][-2:] == [
        ("cloud.example.com", "/v1/applications/my-agent/sign-in/session"),
        (_AGENT_HOST, "/.cayu/sign-out"),
    ]


def test_an_agent_lookup_cloud_refuses_is_reported_after_the_other_hosts(
    network, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(monkeypatch)
    network(
        {
            **_portal("cloud.example.com"),
            _AGENTS: httpx.Response(200, json={"items": [{"id": "my-agent", "name": "My agent"}]}),
            _OPEN: httpx.Response(
                403,
                json={
                    "detail": {
                        "code": "person_required",
                        "message": "Only a person signs in to an Agent.",
                    }
                },
            ),
        }
    )

    code = main(["cloud", "hosts", "--application", "my-agent", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 1
    assert [host["for"] for host in output["result"]["hosts"]] == ["api", "sign_in"]
    (agents,) = output["result"]["not_listed"]
    assert agents["for"] == "agents"
    assert "sign in with `cayu cloud login`" in agents["reason"]


def test_an_agent_lookup_without_a_login_says_to_sign_in(
    network, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example.com")
    network(_portal("cloud.example.com"))

    code = main(["cloud", "hosts", "--application", "my-agent", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 1
    (agents,) = output["result"]["not_listed"]
    assert agents["category"] == "login_required"


@pytest.mark.parametrize(
    ("hosts", "expected"),
    [
        (["cloud.example.com", "auth.example.com"], {"entry": "*.example.com", "any_depth": False}),
        (
            ["cloud.example.com", "auth.example.com", "*.example.com"],
            {"entry": "*.example.com", "any_depth": False},
        ),
        (
            ["cloud.example.com", "auth.id.example.com"],
            {"entry": "*.example.com", "any_depth": True},
        ),
        (["cloud.example.com"], None),
        (["cloud.example.com", "api.workos.example"], None),
        # One label is a top-level domain, never a parent to allow.
        (["a.com", "b.com"], None),
        (["127.0.0.1", "auth.example.com"], None),
        (["cloud.example.com:8443", "auth.example.com"], None),
    ],
)
def test_one_wildcard_covers_hosts_that_share_a_parent_domain(
    hosts: list[str], expected: dict[str, object] | None
) -> None:
    assert _shared_wildcard(hosts) == expected


def test_the_login_help_points_at_the_hosts_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["cloud", "login", "--help"])

    assert "cayu cloud hosts" in " ".join(capsys.readouterr().out.split())


def test_an_agent_lookup_on_another_cloud_than_the_listed_one_is_refused(
    network, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The saved login is for the default Cloud URL, and CAYU_CLOUD_API_URL names another.
    CloudAuthStore().save(
        CloudAuthCredentials(
            api_url=cloud_cli._PRODUCTION_API_URL,
            workos_api_hostname="auth.example.com",
            workos_client_id="client_test",
            access_token="access-token",
            refresh_token="refresh-token",
            expires_at=time.time() + 3600,
            organization_id="org_test",
            user_id="user_test",
        )
    )
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example.com")
    fake = network(_portal("cloud.example.com"))

    code = main(["cloud", "hosts", "--application", "my-agent", "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 1
    assert [host["host"] for host in output["result"]["hosts"]] == [
        "cloud.example.com",
        "auth.example.com",
    ]
    (agents,) = output["result"]["not_listed"]
    assert agents["category"] == "context_api_mismatch"
    assert (
        "names https://cloud.example.com, but the saved login is for "
        f"{cloud_cli._PRODUCTION_API_URL}" in agents["reason"]
    )
    # Nothing was asked of the default Cloud.
    assert [request.url.host for request in fake.requests] == ["cloud.example.com"]
