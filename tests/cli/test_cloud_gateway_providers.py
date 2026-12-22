"""`cayu cloud gateway providers` over Cloud's provider routes, and over `/v1/connections` on a
Cayu Cloud without them."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud
from tests.cli.test_cloud_connections import pauses

from cayu.cli import _cloud_connections, main

cloud = _cloud
__all__ = ["cloud", "pauses"]

_PROVIDERS = "/v1/gateway/providers"
_CONNECTIONS = "/v1/connections"
_CONNECTORS = ("GET", "/v1/connectors")
_SETTINGS = ("POST", "/v1/gateway/policies/providers")
_SET = ("POST", "/v1/gateway/policies/set-providers")
_COMPLETE = ("POST", "/v1/connections/sign-in/complete")
_MISSING = httpx.Response(404, json={"detail": "Not Found"})
_AT = "2026-12-22T12:00:00+00:00"
_LINK = "https://portal.example/connections/sign-ins/abc"
_STATE = "s" * 43
_SWITCHES = [
    {
        "provider": "openai",
        "enabled": True,
        "models": [{"id": "gpt-a", "on": True}, {"id": "gpt-b", "on": False}],
        "fallback_to_cayu": True,
    },
    # Off, so none of its models is in use, though each keeps its own `on`.
    {
        "provider": "bedrock-role",
        "enabled": False,
        "models": [{"id": "claude-a", "on": True}],
        "fallback_to_cayu": True,
    },
    {"provider": "cayu", "enabled": True, "models": [{"id": "gpt-a", "on": True}]},
]


def _account(provider: str, status: str = "ready", error: Any = None) -> dict[str, Any]:
    return {
        "provider": provider,
        "status": status,
        "error": error,
        "added_at": _AT,
        "updated_at": _AT,
    }


def _connection(connector: str, name: str, **changes: Any) -> dict[str, Any]:
    return {
        "name": name,
        "connector": connector,
        "category": "model",
        "status": "ready",
        "error": None,
        "created_at": _AT,
        "updated_at": _AT,
        **changes,
    }


def _read(accounts: list[dict[str, Any]] | None) -> httpx.Response:
    body: dict[str, Any] = {"revision": 3, "providers": _SWITCHES}
    if accounts is not None:
        body["accounts"] = accounts
    return httpx.Response(200, json=body)


def _catalog(**categories: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "items": [
                {"id": kind, "category": category, "fields": [{"name": "api_key"}]}
                for kind, category in categories.items()
            ]
        },
    )


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "gateway", "providers", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _key_file(tmp_path: Path) -> str:
    path = tmp_path / "key"
    path.write_text("sk-secret\n")
    return str(path)


def _paths(fake: Any) -> list[tuple[str, str]]:
    return [(request.method, request.url.path) for request in fake.requests]


# Listing


def test_list_shows_one_row_per_provider_with_its_switch_models_and_account(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    error = {"code": "credential_rejected", "message": "The key was refused."}
    cloud({("GET", _PROVIDERS): _read([_account("openai"), _account("anthropic", "error", error)])})

    code = main(["cloud", "gateway", "providers", "list"])

    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        "PROVIDER      ON   MODELS IN USE  ACCOUNT",
        "cayu          on   1/1            -",
        "openai        on   1/2            ready",
        "bedrock-role  off  0/1            -",
        "anthropic     -    -              error (credential_rejected)",
    ]


def test_list_on_a_cloud_without_accounts_reads_the_model_connections(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    app = {**_connection("slack", "team-slack"), "category": "app"}
    failed = _connection(
        "bedrock-role", "bedrock-role-1", status="error", error="not_checked", external_id="conn_1"
    )
    cloud(
        {
            ("GET", _PROVIDERS): _read(None),
            ("GET", _CONNECTIONS): httpx.Response(
                200, json={"items": [_connection("openai", "team-openai"), app, failed]}
            ),
        }
    )

    code, output = _run(["list"], capsys)

    assert code == 0
    assert output["operation"] == "gateway.providers.list"
    assert output["result"]["accounts"] == [
        _account("openai"),
        {
            **_account("bedrock-role", "error", {"code": "not_checked", "message": None}),
            "external_id": "conn_1",
        },
    ]


@pytest.mark.parametrize(
    "missing", [_MISSING, httpx.Response(405, json={"detail": "Method Not Allowed"})]
)
def test_list_on_a_cloud_without_the_providers_route_lists_the_model_connections(
    cloud, capsys: pytest.CaptureFixture[str], missing: httpx.Response
) -> None:
    cloud(
        {
            ("GET", _PROVIDERS): missing,
            ("GET", _CONNECTIONS): httpx.Response(
                200, json={"items": [_connection("openai", "team-openai")]}
            ),
        }
    )

    code, output = _run(["list"], capsys)

    assert code == 0
    assert output["result"] == {"providers": [], "accounts": [_account("openai")]}


def test_list_on_an_older_cloud_shows_every_account_of_a_kind_and_names_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = _connection("openai", "ci", status="error", error="credential_rejected")
    cloud(
        {
            ("GET", _PROVIDERS): _read(None),
            ("GET", _CONNECTIONS): httpx.Response(
                200, json={"items": [_connection("openai", "team-openai"), failed]}
            ),
        }
    )

    code = main(["cloud", "gateway", "providers", "list"])

    assert code == 0
    printed = capsys.readouterr()
    assert "openai        on   1/2            ready, error (credential_rejected)" in (
        printed.out.splitlines()
    )
    assert printed.err.splitlines()[-1] == (
        "Warning: The Organization has more than one openai account: team-openai, ci. Manage "
        "them with `cayu cloud connections`."
    )


# Adding


def test_add_sends_the_key_from_its_file_and_never_prints_it(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({("POST", _PROVIDERS): httpx.Response(201, json=_account("anthropic"))})

    code, output = _run(["add", "anthropic", "--key-file", _key_file(tmp_path)], capsys)

    assert code == 0
    assert (output["operation"], output["result"]) == (
        "gateway.providers.add",
        _account("anthropic"),
    )
    (request,) = fake.requests
    assert json.loads(request.content) == {
        "provider": "anthropic",
        "credential": {"api_key": "sk-secret"},
    }
    assert "sk-secret" not in json.dumps(output)


@pytest.mark.parametrize(
    "missing", [_MISSING, httpx.Response(405, json={"detail": "Method Not Allowed"})]
)
def test_add_on_a_cloud_without_the_route_adds_a_model_connection(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, missing: httpx.Response
) -> None:
    def added(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        return httpx.Response(201, json=_connection("anthropic", sent["name"]))

    fake = cloud(
        {
            ("POST", _PROVIDERS): missing,
            _CONNECTORS: _catalog(anthropic="model"),
            ("GET", _CONNECTIONS): httpx.Response(200, json={"items": []}),
            ("POST", _CONNECTIONS): added,
        }
    )

    code, output = _run(["add", "anthropic", "--key-file", _key_file(tmp_path)], capsys)

    assert code == 0
    assert output["result"] == _account("anthropic")
    sent = json.loads(fake.requests[-1].content)
    assert re.fullmatch(r"anthropic-[0-9a-f]{8}", sent.pop("name"))
    assert sent == {"connector": "anthropic", "credential": {"api_key": "sk-secret"}}


def test_add_on_a_cloud_without_the_route_refuses_a_second_account_of_a_kind(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            ("POST", _PROVIDERS): _MISSING,
            _CONNECTORS: _catalog(anthropic="model"),
            ("GET", _CONNECTIONS): httpx.Response(
                200, json={"items": [_connection("anthropic", "team-anthropic")]}
            ),
        }
    )

    code, output = _run(["add", "anthropic", "--key-file", _key_file(tmp_path)], capsys)

    assert code == 2
    assert output["error"]["category"] == "model_connection_exists"
    assert "(team-anthropic)" in output["error"]["message"]
    assert ("POST", _CONNECTIONS) not in _paths(fake)


def test_add_on_a_cloud_without_the_route_refuses_an_app(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({("POST", _PROVIDERS): _MISSING, _CONNECTORS: _catalog(slack="app")})

    code, output = _run(["add", "slack", "--key-file", _key_file(tmp_path)], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "slack isn't a kind of model provider" in output["error"]["message"]
    assert ("POST", _CONNECTIONS) not in _paths(fake)


_SUBSCRIPTION_CATALOG = {
    "items": [{"id": "openai-subscription", "category": "model", "completion": "poll"}]
}


def test_add_a_subscription_opens_its_link_and_waits_for_the_sign_in(
    cloud, capsys: pytest.CaptureFixture[str], pauses: list[float]
) -> None:
    started = {
        **_account("openai-subscription", "pending"),
        "authorization_url": _LINK,
        "completion": "poll",
        "state": _STATE,
    }
    completions = iter([{"sign_in": "pending"}, {"sign_in": "completed", "status": "ready"}])
    fake = cloud(
        {
            _CONNECTORS: httpx.Response(200, json=_SUBSCRIPTION_CATALOG),
            ("POST", _PROVIDERS): httpx.Response(201, json=started),
            _COMPLETE: lambda _: httpx.Response(200, json=next(completions)),
            ("GET", _PROVIDERS): _read([_account("openai-subscription")]),
        }
    )

    code = main(["cloud", "gateway", "providers", "add", "openai-subscription", "--no-browser"])

    assert code == 0
    printed = capsys.readouterr()
    assert printed.out == "openai-subscription: ready\n"
    assert f"  {_LINK}\n" in printed.err
    assert "Waiting for the sign-in." in printed.err
    assert pauses == [1, 2]
    # The catalog is read once: whether the kind signs in, and how it completes.
    assert _paths(fake).count(_CONNECTORS) == 1
    sent = json.loads(fake.requests[1].content)
    assert sent["provider"] == "openai-subscription"
    assert [
        json.loads(r.content)["state"] for r in fake.requests if r.url.path == _COMPLETE[1]
    ] == [
        _STATE,
        _STATE,
    ]


@pytest.mark.parametrize(
    ("command", "route", "said"),
    [
        (
            "add",
            ("POST", _PROVIDERS),
            "The sign-in wasn't approved in time. The openai-subscription account is pending; "
            "finish it with `cayu cloud gateway providers sign-in openai-subscription`.",
        ),
        (
            "sign-in",
            ("POST", f"{_PROVIDERS}/openai-subscription/authorize"),
            "The sign-in wasn't approved in time. openai-subscription stays as it was; for a new "
            "link: cayu cloud gateway providers sign-in openai-subscription",
        ),
    ],
)
def test_a_sign_in_not_approved_in_time_says_where_the_account_stands(
    cloud,
    capsys: pytest.CaptureFixture[str],
    pauses: list[float],
    command: str,
    route: tuple[str, str],
    said: str,
) -> None:
    started = {
        **_account("openai-subscription", "pending"),
        "authorization_url": _LINK,
        "completion": "poll",
        "state": _STATE,
    }
    cloud(
        {
            _CONNECTORS: httpx.Response(200, json=_SUBSCRIPTION_CATALOG),
            route: httpx.Response(201, json=started),
            _COMPLETE: httpx.Response(202, json={"sign_in": "pending"}),
        }
    )

    code, output = _run([command, "openai-subscription", "--no-browser"], capsys)

    assert code == 2
    assert output["error"] == {"category": "sign_in_timed_out", "message": said}


_ROLE_NOTE = (
    "Waiting for Cayu Cloud's Gateway to check the role; see it with `cayu cloud gateway "
    "providers list` in a few minutes."
)
_NOT_CHECKED = {"code": "not_checked", "message": "The Gateway hasn't checked it yet."}
#: The catalog's Bedrock role, whose region isn't secret.
_ROLE_CATALOG = httpx.Response(
    200,
    json={
        "items": [
            {
                "id": "bedrock-role",
                "category": "model",
                "fields": [{"name": "region", "secret": False, "multiline": False}],
            }
        ]
    },
)


@pytest.mark.parametrize(
    ("command", "route"),
    [
        (["add", "bedrock-role"], ("POST", _PROVIDERS)),
        (["replace", "bedrock-role"], ("PUT", f"{_PROVIDERS}/bedrock-role/credential")),
    ],
)
def test_a_role_the_gateway_hasnt_checked_yet_succeeds_with_a_note(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str], route: tuple[str, str]
) -> None:
    role = _account("bedrock-role", "error", _NOT_CHECKED)
    fake = cloud(
        {
            _CONNECTORS: _ROLE_CATALOG,
            route: httpx.Response(201 if route[0] == "POST" else 200, json=role),
        }
    )

    code = main(["cloud", "gateway", "providers", *command, "--credential", "region=eu-west-1"])
    printed = capsys.readouterr()

    assert code == 0
    assert printed.out == "bedrock-role: error (not_checked)\n"
    assert printed.err.splitlines()[-1] == f"Warning: {_ROLE_NOTE}"
    assert json.loads(fake.requests[-1].content)["credential"] == {"region": "eu-west-1"}


def test_an_account_left_in_error_fails(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    refused = {"code": "role_not_assumable", "message": "AWS refused to assume the role."}
    cloud(
        {
            _CONNECTORS: _ROLE_CATALOG,
            ("POST", _PROVIDERS): httpx.Response(
                201, json=_account("bedrock-role", "error", refused)
            ),
        }
    )

    code, output = _run(["add", "bedrock-role", "--credential", "region=eu-west-1"], capsys)

    assert code == 2
    assert output["error"]["category"] == "provider_error"
    assert output["error"]["message"] == (
        "bedrock-role is in error (role_not_assumable): AWS refused to assume the role. "
        "Replace its credential with `cayu cloud gateway providers replace bedrock-role`."
    )


def test_add_without_a_credential_for_a_kind_that_takes_one_is_refused(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({_CONNECTORS: _catalog(anthropic="model")})

    code, output = _run(["add", "anthropic"], capsys)

    assert code == 2
    assert output["error"] == {
        "category": "invalid_input",
        "message": "anthropic takes a credential: --key-file or --credential FIELD=@PATH.",
    }
    assert _paths(fake) == [_CONNECTORS]


def test_a_sign_in_takes_no_no_wait(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _run(["add", "openai-subscription", "--no-wait"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


@pytest.mark.parametrize(
    ("refused", "hint"),
    [
        (
            "account_changed",
            "remove it with `cayu cloud gateway providers remove openai-subscription` and add "
            "it again",
        ),
        ("connection_removed", "`cayu cloud gateway providers add openai-subscription`."),
    ],
)
def test_a_refused_sign_in_says_what_to_do_with_the_provider(
    cloud, capsys: pytest.CaptureFixture[str], pauses: list[float], refused: str, hint: str
) -> None:
    kind = "openai-subscription"
    started = {"authorization_url": _LINK, "completion": "poll", "state": _STATE}
    status = 409 if refused == "account_changed" else 404
    cloud(
        {
            ("POST", f"{_PROVIDERS}/{kind}/authorize"): httpx.Response(
                200, json={**_account(kind, "pending"), **started}
            ),
            _COMPLETE: httpx.Response(
                status, json={"detail": {"code": refused, "message": "Signing in failed."}}
            ),
        }
    )

    code, output = _run(["sign-in", kind, "--no-browser"], capsys)

    assert code == 2
    assert output["error"]["code"] == refused
    assert hint in output["error"]["message"]


# Replacing, signing in again and removing


def test_replace_sends_the_new_credential_to_the_provider(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {("PUT", f"{_PROVIDERS}/openai/credential"): httpx.Response(200, json=_account("openai"))}
    )

    code, output = _run(["replace", "openai", "--key-file", _key_file(tmp_path)], capsys)

    assert code == 0
    assert output["operation"] == "gateway.providers.replace"
    assert json.loads(fake.requests[0].content) == {"credential": {"api_key": "sk-secret"}}


def test_replace_on_a_cloud_without_the_route_rotates_the_one_model_connection(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = _cloud_connections._read
    reads: list[Path] = []

    def counted(path: Path) -> str:
        reads.append(path)
        return read(path)

    # A credential from standard input can be read only once.
    monkeypatch.setattr(_cloud_connections, "_read", counted)
    fake = cloud(
        {
            ("PUT", f"{_PROVIDERS}/openai/credential"): _MISSING,
            ("GET", _CONNECTIONS): httpx.Response(
                200, json={"items": [_connection("openai", "team-openai")]}
            ),
            ("PUT", f"{_CONNECTIONS}/team-openai/credential"): httpx.Response(
                200, json=_connection("openai", "team-openai")
            ),
        }
    )

    code, output = _run(["replace", "openai", "--key-file", _key_file(tmp_path)], capsys)

    assert code == 0
    assert output["result"] == _account("openai")
    assert json.loads(fake.requests[-1].content) == {"credential": {"api_key": "sk-secret"}}
    assert len(reads) == 1


def test_a_cloud_without_the_route_with_two_accounts_of_a_kind_names_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("DELETE", f"{_PROVIDERS}/openai"): _MISSING,
            ("GET", _CONNECTIONS): httpx.Response(
                200,
                json={"items": [_connection("openai", "team-openai"), _connection("openai", "ci")]},
            ),
        }
    )

    code, output = _run(["remove", "openai"], capsys)

    assert code == 2
    assert output["error"]["category"] == "provider_ambiguous"
    assert "team-openai, ci" in output["error"]["message"]
    assert "DELETE" not in [request.method for request in fake.requests[1:]]


def test_remove_deletes_the_account(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {("DELETE", f"{_PROVIDERS}/openai"): httpx.Response(200, json={"provider": "openai"})}
    )

    code, output = _run(["remove", "openai"], capsys)

    assert code == 0
    assert output["result"] == {"provider": "openai", "removed": True}
    assert _paths(fake) == [("DELETE", f"{_PROVIDERS}/openai")]


def test_remove_on_a_cloud_without_the_route_removes_the_model_connection(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("DELETE", f"{_PROVIDERS}/openai"): _MISSING,
            ("GET", _CONNECTIONS): httpx.Response(
                200, json={"items": [_connection("openai", "team-openai")]}
            ),
            ("DELETE", f"{_CONNECTIONS}/team-openai"): httpx.Response(204),
        }
    )

    code, output = _run(["remove", "openai"], capsys)

    assert code == 0
    assert output["result"] == {"provider": "openai", "removed": True}
    assert _paths(fake)[-1] == ("DELETE", f"{_CONNECTIONS}/team-openai")


def test_a_coded_not_found_never_falls_back(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    refused = {
        "detail": {"code": "provider_not_found", "message": "You have no own openai account."}
    }
    fake = cloud({("DELETE", f"{_PROVIDERS}/openai"): httpx.Response(404, json=refused)})

    code, output = _run(["remove", "openai"], capsys)

    assert code == 2
    assert output["error"]["code"] == "provider_not_found"
    assert _paths(fake) == [("DELETE", f"{_PROVIDERS}/openai")]


def test_cayu_is_never_removed(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _run(["remove", "cayu"], capsys)

    assert code == 2
    assert "providers off cayu" in output["error"]["message"]
    assert fake.requests == []


@pytest.mark.parametrize("older", [False, True])
def test_sign_in_starts_the_sign_in_again_and_waits(
    cloud, capsys: pytest.CaptureFixture[str], pauses: list[float], older: bool
) -> None:
    kind = "openai-subscription"
    name = "openai-subscription-0a1b2c3d"
    started = {"authorization_url": _LINK, "completion": "poll", "state": _STATE}
    ready = _connection(kind, name)
    routes: dict[tuple[str, str], Any] = {
        _COMPLETE: httpx.Response(200, json={**ready, "sign_in": "completed"}),
        ("GET", _PROVIDERS): _read([_account(kind)]),
    }
    if older:
        routes[("POST", f"{_PROVIDERS}/{kind}/authorize")] = _MISSING
        routes[("GET", _CONNECTIONS)] = httpx.Response(200, json={"items": [ready]})
        routes[("POST", f"{_CONNECTIONS}/{name}/authorize")] = httpx.Response(
            200, json={**ready, "status": "pending", **started}
        )
    else:
        routes[("POST", f"{_PROVIDERS}/{kind}/authorize")] = httpx.Response(
            200, json={**_account(kind, "pending"), **started}
        )
    fake = cloud(routes)

    code, output = _run(["sign-in", kind, "--no-browser"], capsys)

    assert code == 0
    assert output["operation"] == "gateway.providers.sign-in"
    assert output["result"] == _account(kind)
    assert pauses == [1]
    authorized = f"{_CONNECTIONS}/{name}/authorize" if older else f"{_PROVIDERS}/{kind}/authorize"
    assert ("POST", authorized) in _paths(fake)


# Switches


def test_on_turns_one_switch_at_the_revision_read(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rule = {"schema_version": 1, "provider": "cayu", "enabled": False, "disabled_models": []}
    settings = {"revision": 3, "changed_by": "usr_1", "rules": [rule]}
    turned = {"schema_version": 1, "provider": "openai", "enabled": True, "disabled_models": []}

    def saved(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "schema_version": 1,
            "expected_revision": 3,
            "rules": [rule, turned],
        }
        return httpx.Response(200, json={**settings, "revision": 4, "rules": [rule, turned]})

    cloud(
        {
            ("GET", _PROVIDERS): _read([]),
            _SETTINGS: httpx.Response(200, json=settings),
            _SET: saved,
        }
    )

    code, output = _run(["on", "openai"], capsys)

    assert code == 0, output
    assert output["result"] == {"provider": "openai", "enabled": True, "revision": 4}


_PIN = {"agent_id": "my-agent", "model": "gpt-a", "provider": "openai"}


@pytest.mark.parametrize(
    ("fallback_to_cayu", "pins"), [(True, [_PIN]), (False, [])], ids=["pin", "backup-veto"]
)
def test_off_keeps_a_pin_or_a_backup_veto_it_replaces(
    cloud, capsys: pytest.CaptureFixture[str], fallback_to_cayu: bool, pins: list[Any]
) -> None:
    rule = {
        "schema_version": 1,
        "provider": "openai",
        "enabled": True,
        "disabled_models": ["gpt-b"],
        "fallback_to_cayu": fallback_to_cayu,
    }
    settings = {"revision": 7, "rules": [rule], "pins": pins}
    sent: list[dict[str, Any]] = []

    def saved(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={**settings, "revision": 8, "rules": sent[0]["rules"]})

    cloud(
        {("GET", _PROVIDERS): _read([]), _SETTINGS: httpx.Response(200, json=settings), _SET: saved}
    )

    code, output = _run(["off", "openai"], capsys)

    assert code == 0, output
    assert sent == [
        {
            "schema_version": 1,
            "expected_revision": 7,
            "rules": [{**rule, "enabled": False}],
            "pins": pins,
            "edit_fallback": True,
        }
    ]


def test_a_write_cloud_does_not_confirm_is_reported(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = {"revision": 3, "rules": []}
    cloud(
        {
            ("GET", _PROVIDERS): _read([]),
            _SETTINGS: httpx.Response(200, json=settings),
            _SET: httpx.Response(200, json={"revision": 5, "rules": []}),
        }
    )

    code, output = _run(["off", "cayu"], capsys)

    assert code == 2
    assert "Could not confirm" in output["error"]["message"]


def test_a_kind_without_a_switch_is_refused(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("GET", _PROVIDERS): _read([_account("anthropic")])})

    code, output = _run(["off", "anthropic"], capsys)

    assert code == 2
    assert output["error"]["message"] == (
        "anthropic has no switch: only these providers turn on and off: openai, bedrock-role, cayu."
    )
    assert _paths(fake) == [("GET", _PROVIDERS)]


# `connections add`


@pytest.mark.parametrize(
    "given",
    [["--name", "team-anthropic", "--key-file"], ["--key-file"], []],
    ids=["named", "unnamed", "bare"],
)
def test_connections_add_refuses_a_model_provider_with_the_command_to_use(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, given: list[str]
) -> None:
    fake = cloud({_CONNECTORS: _catalog(anthropic="model")})
    if given and given[-1] == "--key-file":
        given = [*given, _key_file(tmp_path)]

    code = main(["cloud", "connections", "add", "anthropic", *given])

    assert code == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "invalid_input"
    assert "`cayu cloud gateway providers add anthropic`" in error["message"]
    assert _paths(fake) == [_CONNECTORS]
