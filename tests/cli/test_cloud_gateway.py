"""`cayu cloud gateway keys|models|limits|usage` over Cayu Cloud's Gateway management API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import main
from cayu.cli._cloud_gateway import ADMIN_REQUIRED

cloud = _cloud

_KEYS = "/v1/gateway/keys"
_ME = "/v1/me"
_APPS = "/v1/applications?lifecycle=all"
_AGENTS = {"items": [{"id": "my-agent", "name": "My agent"}]}
_READ = "/v1/gateway/policies/read"
_EDIT = "/v1/gateway/policies/edit"
_ALERTS_READ = "/v1/gateway/alerts/configurations/read"
_ALERTS = "/v1/gateway/alerts/configurations"
_TOKEN = "cayu_gw_key1.secret-token-value"
_ALLOWANCE = "/v1/gateway/delegations/mine"
_PERSONAL = "gateway_personal_keys_available"
_IDENTITY = {
    "organization_id": "org_1",
    "gateway_keys_available": True,
    "gateway_policy_available": True,
    "gateway_usage_available": True,
    "gateway_catalog_available": True,
}
_MAXIMUM = "max_key_lifetime_limit_nano_usd"
_ALLOWED = {
    "organization_id": "org_1",
    "member_id": "user_1",
    "revision": 1,
    "membership_generation": "om_1",
    "enabled": True,
    "allowed_models": ["claude-sonnet", "claude-haiku"],
    "allowed_agents": [],
    "allow_unbound": True,
    "scopes": ["inference"],
    "expires_at": "2030-01-01T00:00:00Z",
    _MAXIMUM: 25_000_000_000,
    "max_active_keys": 2,
}
# An install offering personal keys and enforcing their limits, and the caller's allowance
# there, at most $25 per key.
_PERSONAL_ROUTES = {
    ("GET", _ME): httpx.Response(
        200, json={**_IDENTITY, _PERSONAL: True, "gateway_personal_key_limits": True}
    ),
    ("GET", _ALLOWANCE): httpx.Response(200, json={"delegation": _ALLOWED}),
}


def _key(**changes: object) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "key_id": "key1",
        "name": "ci-evals",
        "organization_id": "org_1",
        "agent_id": None,
        "owner_kind": "service",
        "owner_id": "org_1",
        "scopes": ["inference"],
        "allowed_models": ["claude-sonnet", "claude-haiku"],
        "expires_at": "2027-01-31T00:00:00Z",
        "revision": 3,
        "revoked": False,
        **changes,
    }


def _refusal(status: int, code: str, message: str, **fields: object) -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"code": code, "message": message, "retryable": False, **fields}}
    )


def _policy(
    scope: str,
    scope_id: str,
    policy_id: str,
    *,
    models: list[str],
    default: str | None = None,
    caps: list[tuple[str, int]] = (),  # type: ignore[assignment]
    lock: bool = False,
) -> dict[str, Any]:
    rules: dict[str, Any] = {
        "schema_version": 1,
        "allowed_models": models,
        "default_model": default,
        "hard_limits": [
            {"schema_version": 1, "period": period, "ceiling_nano_usd": amount}
            for period, amount in caps
        ],
    }
    if lock:
        rules["model_lock"] = True
    return {
        "schema_version": 1,
        "binding": {
            "schema_version": 1,
            "policy_id": policy_id,
            "revision": 1,
            "scope": scope,
            "scope_id": scope_id,
            "window_id": None,
        },
        "rules": rules,
    }


def _row(scope: str, scope_id: str, *policies: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "principal": {
            "schema_version": 1,
            "scope": scope,
            "scope_id": scope_id,
            "principal_id": f"{scope}:{scope_id}",
        },
        "policies": list(policies),
    }


_SCHEDULE = {"schema_version": 1, "expected": {"organization_id": "org_1"}, "windows": []}
_ORG_POLICY = _policy(
    "organization",
    "org_1",
    "org-default",
    models=["claude-sonnet", "claude-haiku"],
    default="claude-sonnet",
    caps=[("monthly", 500_000_000_000)],
)


def _configuration(*rows: dict[str, Any] | None, schedule: object = _SCHEDULE) -> dict[str, Any]:
    keys = [
        [row["principal"]["scope"], row["principal"]["scope_id"]]
        if row is not None
        else ["agent", "my-agent"]
        for row in rows
    ]
    return {
        "schema_version": 1,
        "organization_id": "org_1",
        "keys": keys,
        "schedule": schedule,
        "rows": list(rows),
    }


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "gateway", *arguments])
    return code, json.loads(capsys.readouterr().out)


def _body(request: httpx.Request) -> Any:
    return json.loads(request.content)


# Keys


def test_create_prints_the_token_once_and_sends_the_key_shape(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _KEYS): httpx.Response(
                201, json={"key": _key(agent_id="my-agent"), "secret": _TOKEN}
            ),
        }
    )

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "ci-evals",
            "--model",
            "claude-sonnet",
            "--model",
            "claude-haiku",
            "--model",
            "claude-sonnet",
            "--expires",
            "2027-01-31T00:00:00Z",
            "--application",
            "My agent",
            "--scope",
            "inference",
            "--scope",
            "receipts",
        ],
        capsys,
    )

    assert code == 0
    (create,) = [request for request in fake.requests if request.method == "POST"]
    assert _body(create) == {
        "name": "ci-evals",
        "owner_kind": "service",
        "agent_id": "my-agent",
        "expires_at": "2027-01-31T00:00:00+00:00",
        "allowed_models": ["claude-sonnet", "claude-haiku"],
        "scopes": ["inference", "receipts"],
    }
    assert output["operation"] == "gateway.keys.create"
    assert output["result"]["token"] == _TOKEN
    assert output["result"]["key"]["key_id"] == "key1"
    assert output["organization"]["id"] == "org_test"


def test_create_writes_the_token_to_a_new_private_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): httpx.Response(
                201,
                json={"key": _key(), "secret": _TOKEN, "lifetime_limit_nano_usd": 1_000_000_000},
            ),
        }
    )
    key_file = tmp_path / "gateway-token"

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "ci-evals",
            "--model",
            "claude-sonnet",
            "--expires",
            "2027-01-31T00:00:00Z",
            "--personal",
            "--lifetime-cap",
            "1",
            "--key-file",
            str(key_file),
        ],
        capsys,
    )

    assert code == 0
    assert key_file.read_text() == _TOKEN + "\n"
    assert key_file.stat().st_mode & 0o777 == 0o600
    assert output["result"]["key_file"] == str(key_file)
    assert _TOKEN not in json.dumps(output)


def test_create_refuses_an_existing_key_file_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({})
    key_file = tmp_path / "gateway-token"
    key_file.write_text("keep me\n")

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "n",
            "--model",
            "m",
            "--expires",
            "1d",
            "--key-file",
            str(key_file),
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "already exists" in output["error"]["message"]
    assert key_file.read_text() == "keep me\n"
    assert fake.requests == []


def test_a_refused_personal_key_removes_the_key_file_and_says_personal_keys_are_off(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # A Cloud whose `/v1/me` doesn't say (an older one) is asked, and its refusal explained.
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("GET", _ALLOWANCE): httpx.Response(404, json={"detail": "Not Found"}),
            ("POST", _KEYS): _refusal(
                403,
                "personal_keys_unavailable",
                "Personal keys aren't available on this install yet.",
            ),
        }
    )
    key_file = tmp_path / "gateway-token"

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "mine",
            "--model",
            "m",
            "--expires",
            "1d",
            "--personal",
            "--lifetime-cap",
            "1",
            "--key-file",
            str(key_file),
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["code"] == "personal_keys_unavailable"
    assert "aren't available on this install yet" in output["error"]["message"]
    assert "admin can create a key for an Agent" in output["error"]["message"]
    assert "Only an Organization admin" not in output["error"]["message"]
    assert not key_file.exists()


@pytest.mark.parametrize(
    "arguments",
    [
        [
            "keys",
            "create",
            "--name",
            "n",
            "--model",
            "m",
            "--expires",
            "1d",
            "--personal",
            "--lifetime-cap",
            "1",
        ],
        ["keys", "list", "--mine", "--json"],
        ["keys", "allowance"],
    ],
)
def test_personal_key_commands_are_refused_where_the_install_offers_none(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    fake = cloud({("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: False})})

    code, output = _run(arguments, capsys)

    assert code == 2
    assert output["error"]["category"] == "personal_keys_unavailable"
    assert [request.url.path for request in fake.requests] == [_ME]


def test_allowance_on_an_install_without_delegations_says_personal_keys_are_not_offered(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            **_PERSONAL_ROUTES,
            ("GET", _ALLOWANCE): httpx.Response(404, json={"detail": "Not Found"}),
        }
    )

    code, output = _run(["keys", "allowance"], capsys)

    assert code == 2
    assert output["error"]["category"] == "personal_keys_unavailable"
    assert "HTTP 404" not in output["error"]["message"]


def test_a_refusal_without_a_gateway_code_says_who_manages_the_gateway(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _KEYS): _refusal(
                403,
                "forbidden",
                "The requested inference operation is not permitted.",
                request_id="key-management",
            )
        }
    )

    code, output = _run(["keys", "list", "--json"], capsys)

    assert code == 2
    assert output["error"]["code"] == "forbidden"
    assert "Only an Organization admin manages the Gateway" in output["error"]["message"]


@pytest.mark.parametrize(
    "refusal",
    [
        httpx.Response(403, json={"detail": "A signed-in Cayu Cloud user is required."}),
        httpx.Response(403, text="Forbidden"),
        httpx.Response(403, json={"error": {"code": "Not Allowed"}}),
    ],
    ids=["sign-in-check", "no-body", "malformed-code"],
)
def test_a_refusal_naming_no_code_says_who_manages_the_gateway(
    cloud, capsys: pytest.CaptureFixture[str], refusal: httpx.Response
) -> None:
    # Cloud's sign-in check refuses an API key with a sentence alone, as an older Cloud may.
    cloud({("GET", _KEYS): refusal})

    code, output = _run(["keys", "list", "--json"], capsys)

    assert code == 2
    assert output["error"]["message"] == ADMIN_REQUIRED


def test_a_refusal_with_a_code_this_cli_does_not_know_keeps_clouds_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    said = "The key's Organization is suspended, so its keys are refused."
    cloud({("GET", _KEYS): _refusal(403, "organization_suspended", said)})

    code, output = _run(["keys", "list", "--json"], capsys)

    assert code == 2
    message = output["error"]["message"]
    assert message.endswith(f"(organization_suspended): {said}")
    assert "Only an Organization admin manages" not in message


def test_a_not_found_with_a_code_this_cli_does_not_know_is_not_a_missing_route(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    said = "That key belongs to an Organization being deleted."
    fake = cloud({("GET", f"{_KEYS}/key9"): _refusal(404, "organization_deleting", said)})

    code, output = _run(["keys", "show", "key9"], capsys)

    assert code == 2
    assert output["error"]["message"].endswith(f"(organization_deleting): {said}")
    assert all(request.url.path != _ME for request in fake.requests)


def test_a_refused_key_by_id_is_reported_as_not_found_or_not_allowed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_KEYS}/key9"): _refusal(
                403,
                "forbidden",
                "The requested inference operation is not permitted.",
                request_id="key-management",
            )
        }
    )

    code, output = _run(["keys", "show", "key9"], capsys)

    assert code == 2
    assert "Key key9 wasn't found, or you aren't allowed to manage it" in output["error"]["message"]
    assert "Only an Organization admin manages" not in output["error"]["message"]


def test_keys_show_prints_the_key(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key())})

    code, output = _run(["keys", "show", "key1"], capsys)

    assert (code, output["operation"], output["result"]) == (0, "gateway.keys.show", _key())


@pytest.mark.parametrize(
    ("answer", "code", "said"),
    [
        (
            httpx.Response(
                503,
                headers={"Retry-After": "5"},
                json={
                    "error": {
                        "code": "not_enrolled",
                        "message": "This Agent isn't enrolled in the Gateway yet. Retry in a "
                        "few seconds.",
                        "scope": "agent",
                        "retryable": True,
                    }
                },
            ),
            "not_enrolled",
            "Retry in a few seconds. Nothing was changed.",
        ),
        (
            _refusal(
                409, "no_models", "This Organization allows no models. Choose its models first."
            ),
            "no_models",
            "cayu cloud gateway models set --model MODEL",
        ),
    ],
)
def test_create_explains_a_scope_the_gateway_has_not_enrolled(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response, code: str, said: str
) -> None:
    cloud({("GET", _APPS): httpx.Response(200, json=_AGENTS), ("POST", _KEYS): answer})

    exit_code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "n",
            "--model",
            "m",
            "--expires",
            "1d",
            "--application",
            "my-agent",
        ],
        capsys,
    )

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert said in output["error"]["message"]
    assert "may have created" not in output["error"]["message"]


def test_a_lost_create_answer_says_the_key_may_exist(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("POST", _KEYS): httpx.Response(500, json={"detail": "boom"})})

    code, output = _run(
        ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"], capsys
    )

    assert code == 2
    assert "may have created the key 'n'" in output["error"]["message"]
    assert "keys list" in output["error"]["message"]


def test_create_refuses_periodic_caps_on_a_personal_key_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "n",
            "--model",
            "m",
            "--expires",
            "1d",
            "--personal",
            "--cap",
            "monthly=25",
        ],
        capsys,
    )

    assert code == 2
    assert "--lifetime-cap" in output["error"]["message"]
    assert fake.requests == []


def test_create_with_caps_sets_the_new_keys_own_policy(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    configuration = _configuration(_row("key", "key1"), _row("organization", "org_1", _ORG_POLICY))
    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1, "change": {}}),
        }
    )

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "ci-evals",
            "--model",
            "claude-sonnet",
            "--expires",
            "1d",
            "--cap",
            "monthly=25",
            "--cap",
            "daily=0.5",
            "--key-file",
            str(tmp_path / "token"),
        ],
        capsys,
    )

    assert code == 0
    read, edit = (
        request for request in fake.requests if request.url.path.startswith("/v1/gateway/p")
    )
    assert _body(read) == {"keys": [["key", "key1"], ["organization", "org_1"]]}
    body = _body(edit)
    assert body["before"] == {
        "schema_version": 1,
        "schedule": _SCHEDULE,
        "scopes": configuration["rows"],
    }
    (change,) = body["changes"]
    assert change["scope"] == "key"
    assert change["scope_id"] == "key1"
    assert change["before"] is None
    assert change["policy_id"] == f"cli-{body['operation_id']}"
    assert change["rules"]["allowed_models"] == ["claude-sonnet", "claude-haiku"]
    assert change["rules"]["hard_limits"] == [
        {"schema_version": 1, "period": "daily", "ceiling_nano_usd": 500_000_000},
        {"schema_version": 1, "period": "monthly", "ceiling_nano_usd": 25_000_000_000},
    ]
    assert output["result"]["limits"] == {"schema_version": 1, "change": {}}


def test_list_shows_a_table_or_the_page_and_reads_an_agents_keys(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    page = {"items": [_key(agent_id="my-agent")], "next_cursor": "key1"}
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_KEYS}?limit=1&after=key0&agent=my-agent"): httpx.Response(200, json=page),
            **_PERSONAL_ROUTES,
            ("GET", f"{_KEYS}/mine"): httpx.Response(200, json={"items": [], "next_cursor": None}),
        }
    )

    arguments = ["keys", "list", "--application", "my-agent", "--limit", "1"]
    assert main(["cloud", "gateway", *arguments, "--cursor", "key0"]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[0].split() == ["KEY", "NAME", "OWNER", "AGENT", "MODELS", "EXPIRES", "REVOKED"]
    assert table[1].split()[:4] == ["key1", "ci-evals", "service", "my-agent"]
    assert table[-1] == "More: --cursor key1"

    code, output = _run(["keys", "list", "--mine", "--json"], capsys)
    assert code == 0
    assert output == {
        "ok": True,
        "operation": "gateway.keys.list",
        "result": {"items": [], "next_cursor": None},
    }
    assert fake.requests[-1].url.path == f"{_KEYS}/mine"


def test_rotate_starts_from_the_current_revision_and_prints_the_new_token(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/rotate"): httpx.Response(
                200, json={"key": _key(key_id="key2", revision=1), "secret": _TOKEN}
            ),
        }
    )

    code, output = _run(["keys", "rotate", "key1"], capsys)

    assert code == 0
    assert _body(fake.requests[-1]) == {"expected_revision": 3}
    assert output["result"] == {
        "key": _key(key_id="key2", revision=1),
        "token": _TOKEN,
        "replaced_key_id": "key1",
    }


def test_restrict_keeps_what_is_not_given_and_revoke_sends_the_revision(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("PATCH", f"{_KEYS}/key1"): httpx.Response(200, json=_key(revision=4)),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(["keys", "restrict", "key1", "--model", "claude-haiku"], capsys)
    assert code == 0
    assert _body(fake.requests[-1]) == {
        "expected_revision": 3,
        "allowed_models": ["claude-haiku"],
        "scopes": ["inference"],
        "expires_at": "2027-01-31T00:00:00Z",
    }
    assert output["operation"] == "gateway.keys.restrict"

    code, output = _run(["keys", "revoke", "key1"], capsys)
    assert code == 0
    assert _body(fake.requests[-1]) == {"expected_revision": 3}
    assert output["result"]["revoked"] is True


def test_restrict_needs_something_to_narrow(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _run(["keys", "restrict", "key1"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


def test_a_key_conflict_says_to_run_the_command_again(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/revoke"): _refusal(
                409, "key_conflict", "Reload key metadata and retry."
            ),
        }
    )

    code, output = _run(["keys", "revoke", "key1"], capsys)

    assert code == 2
    assert output["error"]["code"] == "key_conflict"
    assert "Run the command again" in output["error"]["message"]


def test_audit_pages_by_revision_and_allowance_reads_your_own(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_KEYS}/key1/audit?after=4"): httpx.Response(
                200, json={"items": [], "next_cursor": None}
            ),
            **_PERSONAL_ROUTES,
            ("GET", _ALLOWANCE): httpx.Response(200, json={"delegation": None}),
        }
    )

    assert _run(["keys", "audit", "key1", "--cursor", "4"], capsys)[0] == 0
    code, output = _run(["keys", "allowance"], capsys)
    assert code == 0
    assert output["result"] == {
        "delegation": None,
        "max_key_lifetime_limit_usd": None,
        "active_keys": None,
    }
    assert len(fake.requests) == 3


@pytest.mark.parametrize(
    ("identity", "category", "said"),
    [
        ({**_IDENTITY, "gateway_keys_available": False}, "gateway_management_off", "turns it on"),
        (
            {**_IDENTITY, "gateway_catalog_available": False},
            "gateway_management_off",
            "not its model catalog",
        ),
        ({"organization_id": "org_1"}, "gateway_management_unavailable", "older"),
    ],
)
def test_a_cloud_without_gateway_management_says_so(
    cloud, capsys: pytest.CaptureFixture[str], identity: dict[str, Any], category: str, said: str
) -> None:
    cloud(
        {
            ("GET", "/v1/gateway/catalog"): httpx.Response(404, json={"detail": "Not Found"}),
            ("GET", _ME): httpx.Response(200, json=identity),
        }
    )

    code, output = _run(["models", "catalog"], capsys)

    assert code == 2
    assert output["error"]["category"] == category
    assert said in output["error"]["message"]


def test_restrict_refuses_what_would_widen_the_key_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key())})

    code, output = _run(["keys", "restrict", "key1", "--model", "claude-opus"], capsys)
    assert code == 2
    assert output["error"]["category"] == "gateway_key_widening"
    assert "not claude-opus" in output["error"]["message"]

    code, output = _run(["keys", "restrict", "key1", "--expires", "2027-06-01T00:00:00Z"], capsys)
    assert code == 2
    assert output["error"]["category"] == "gateway_key_widening"
    assert "earlier --expires" in output["error"]["message"]

    code, output = _run(["keys", "restrict", "key1", "--scope", "receipts"], capsys)
    assert code == 2
    assert "not receipts" in output["error"]["message"]
    assert {request.method for request in fake.requests} == {"GET"}


def test_a_revoked_key_is_revoked_once_and_not_changed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key(revoked=True))})

    code, output = _run(["keys", "revoke", "key1"], capsys)
    assert code == 0
    assert output["result"]["already_revoked"] is True

    for arguments in (["restrict", "key1", "--model", "claude-haiku"], ["rotate", "key1"]):
        code, output = _run(["keys", *arguments], capsys)
        assert code == 2
        assert output["error"]["category"] == "gateway_key_revoked"
    assert {request.method for request in fake.requests} == {"GET"}


def test_an_unknown_rotation_outcome_names_the_key_and_the_old_token(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/rotate"): _refusal(
                409,
                "key_publication_unknown",
                "Inspect and revoke this key before issuing a replacement.",
                key_id="key2",
            ),
        }
    )
    key_file = tmp_path / "token"

    code, output = _run(["keys", "rotate", "key1", "--key-file", str(key_file)], capsys)

    assert code == 2
    message = output["error"]["message"]
    assert output["error"]["code"] == "key_publication_unknown"
    assert "keys audit key2" in message
    assert "keys revoke key2" in message
    assert "Key key1's old token may already have stopped working" in message
    assert not key_file.exists()


def test_a_key_file_that_cannot_be_written_says_to_revoke_the_key_by_its_id(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli import _cloud_gateway

    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    def full(_descriptor: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_cloud_gateway.os, "fsync", full)
    key_file = tmp_path / "token"

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "n",
            "--model",
            "m",
            "--expires",
            "1d",
            "--key-file",
            str(key_file),
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "local_state_unavailable"
    assert "Key key1 was revoked" in output["error"]["message"]
    assert fake.requests[-1].url.path == f"{_KEYS}/key1/revoke"
    assert _TOKEN not in json.dumps(output)
    assert _key_files(tmp_path) == []


def test_an_interrupted_create_removes_the_key_file_and_says_the_key_may_exist(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def interrupted(_request: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt

    cloud({("POST", _KEYS): interrupted})
    key_file = tmp_path / "token"

    with pytest.raises(KeyboardInterrupt):
        main(
            [
                "cloud",
                "gateway",
                "keys",
                "create",
                "--name",
                "n",
                "--model",
                "m",
                "--expires",
                "1d",
                "--key-file",
                str(key_file),
            ]
        )

    assert "may have created the key 'n'" in capsys.readouterr().err
    assert not key_file.exists()


def _key_files(directory: Path) -> list[str]:
    """The token files and partial writes in ``directory``."""

    return sorted(
        path.name
        for path in directory.iterdir()
        if "token" in path.name or path.name.startswith(".cayu-key-")
    )


def _personal_create(*extra: str) -> list[str]:
    cap = [] if "--lifetime-cap" in extra else ["--lifetime-cap", "1"]
    return [
        "keys",
        "create",
        "--name",
        "laptop",
        "--model",
        "claude-sonnet",
        "--expires",
        "2027-01-31T00:00:00Z",
        "--personal",
        *cap,
        *extra,
    ]


def _issued(**answer: object) -> httpx.Response:
    owned = _key(owner_kind="personal", owner_id="user_1", membership_generation="om_1")
    return httpx.Response(201, json={"key": owned, "secret": _TOKEN, **answer})


@pytest.mark.parametrize(
    "answer",
    [{}, {"lifetime_limit_nano_usd": 25_000_000_000}],
    ids=["cloud names no cap", "cloud names the same cap"],
)
def test_create_sends_the_lifetime_cap_with_the_key_and_writes_the_token(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, answer: dict[str, object]
) -> None:
    # Cloud refuses a cap it can't enforce, so a key it issued for the request carries it.
    fake = cloud({**_PERSONAL_ROUTES, ("POST", _KEYS): _issued(**answer)})
    key_file = tmp_path / "gateway-token"

    code, output = _run(
        _personal_create("--lifetime-cap", "25", "--key-file", str(key_file)), capsys
    )

    assert code == 0
    # One request issues the key with its cap; nothing caps it afterwards.
    (create,) = [request for request in fake.requests if request.method == "POST"]
    assert _body(create)["lifetime_limit_nano_usd"] == 25_000_000_000
    assert _body(create)["owner_kind"] == "personal"
    assert key_file.read_text() == _TOKEN + "\n"
    assert key_file.stat().st_mode & 0o777 == 0o600
    assert _key_files(tmp_path) == ["gateway-token"]
    assert _TOKEN not in json.dumps(output) + capsys.readouterr().err


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ({"lifetime_limit_nano_usd": 50_000_000_000}, "answered a lifetime cap of $50.00"),
        ({"lifetime_limit_nano_usd": None}, "answered a lifetime cap of -"),
    ],
)
def test_a_key_issued_with_another_lifetime_cap_is_revoked_and_keeps_no_token(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    answer: dict[str, object],
    said: str,
) -> None:
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): _issued(**answer),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )
    key_file = tmp_path / "gateway-token"

    code, output = _run(
        _personal_create("--lifetime-cap", "25", "--key-file", str(key_file)), capsys
    )

    assert code == 2
    assert output["error"]["category"] == "gateway_key_cap_unconfirmed"
    assert said in output["error"]["message"]
    assert "Key key1 was revoked" in output["error"]["message"]
    revoke = fake.requests[-1]
    assert (revoke.url.path, _body(revoke)) == (f"{_KEYS}/key1/revoke", {"expected_revision": 3})
    assert _key_files(tmp_path) == []
    assert _TOKEN not in json.dumps(output) + capsys.readouterr().err


def test_a_key_issued_with_a_later_expiry_than_asked_is_revoked(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    later = _key(expires_at="2027-03-01T00:00:00Z")
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): httpx.Response(201, json={"key": later, "secret": _TOKEN}),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(_personal_create("--lifetime-cap", "1"), capsys)

    assert code == 2
    assert output["error"]["category"] == "gateway_key_cap_unconfirmed"
    assert "to expire at 2027-03-01T00:00:00Z" in output["error"]["message"]
    assert fake.requests[-1].url.path == f"{_KEYS}/key1/revoke"
    assert _TOKEN not in json.dumps(output)


def test_an_unconfirmed_cap_whose_revocation_fails_names_the_key_to_revoke(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): _issued(lifetime_limit_nano_usd=2),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(503, json={"detail": "down"}),
        }
    )

    code, output = _run(_personal_create("--lifetime-cap", "1"), capsys)

    assert code == 2
    message = output["error"]["message"]
    assert "Revoking it failed too" in message
    assert "keys revoke key1" in message
    assert "No one holds its token" in message
    assert _TOKEN not in json.dumps(output)


def test_a_cloud_that_refuses_the_lifetime_cap_issues_no_key_and_nothing_uncapped(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # An older Cloud refuses the unknown field; one without native issuance refuses it too.
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): _refusal(400, "unsupported_request", "Unsupported request."),
        }
    )
    key_file = tmp_path / "gateway-token"

    code, output = _run(
        _personal_create("--lifetime-cap", "1", "--key-file", str(key_file)), capsys
    )

    assert code == 2
    assert output["error"]["code"] == "unsupported_request"
    # Asked once, with the cap; never again without it.
    (create,) = [request for request in fake.requests if request.method == "POST"]
    assert _body(create)["lifetime_limit_nano_usd"] == 1_000_000_000
    assert _key_files(tmp_path) == []


def test_a_cloud_that_requires_a_lifetime_cap_says_to_give_one(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): _refusal(
                400,
                "lifetime_limit_required",
                "A personal key needs lifetime_limit_nano_usd: its spend limit for its whole life.",
            ),
        }
    )
    key_file = tmp_path / "gateway-token"

    code, output = _run(_personal_create("--key-file", str(key_file)), capsys)

    assert code == 2
    assert output["error"]["code"] == "lifetime_limit_required"
    assert "--lifetime-cap USD" in output["error"]["message"]
    assert "nothing was created" in output["error"]["message"]
    assert [request.method for request in fake.requests].count("POST") == 1
    assert _key_files(tmp_path) == []


def test_a_personal_key_needs_a_lifetime_cap_and_there_is_no_default(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    without_cap = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]

    code, output = _run([*without_cap, "--personal"], capsys)

    assert code == 2
    assert "needs --lifetime-cap" in output["error"]["message"]
    assert "no default" in output["error"]["message"]
    assert fake.requests == []


def test_a_lifetime_cap_above_the_allowance_maximum_is_refused_before_any_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(dict(_PERSONAL_ROUTES))

    code, output = _run(_personal_create("--lifetime-cap", "25.000000001"), capsys)

    assert code == 2
    assert output["error"]["category"] == "gateway_key_cap_above_maximum"
    assert "$25.00" in output["error"]["message"]
    assert [request.method for request in fake.requests] == ["GET", "GET"]


@pytest.mark.parametrize(
    "allowance",
    [
        httpx.Response(
            200, json={"delegation": {k: v for k, v in _ALLOWED.items() if k != _MAXIMUM}}
        ),
        httpx.Response(404, json={"detail": "Not Found"}),
        httpx.Response(503, json={"detail": "down"}),
    ],
)
def test_a_cap_cloud_alone_can_judge_is_sent_and_its_refusal_explained(
    cloud, capsys: pytest.CaptureFixture[str], allowance: httpx.Response
) -> None:
    # No maximum known here (an allowance from before maximums, an older Cloud, a failed read):
    # Cloud decides, and its one refusal names the maximum among what it checks.
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("GET", _ALLOWANCE): allowance,
            ("POST", _KEYS): _refusal(
                403, "forbidden", "Not permitted.", request_id="key-delegation"
            ),
        }
    )

    code, output = _run(_personal_create("--lifetime-cap", "100"), capsys)

    assert code == 2
    message = output["error"]["message"]
    assert "Your allowance doesn't cover this personal key" in message
    (create,) = [request for request in fake.requests if request.method == "POST"]
    assert _body(create)["lifetime_limit_nano_usd"] == 100_000_000_000


@pytest.mark.parametrize(
    "said",
    [
        "lifetime_limit_nano_usd must be from 1 to your delegation's maximum, 1000000000 "
        "(max_key_lifetime_limit_nano_usd: an Organization admin sets it)",
        "you have 2 active personal keys, the most your delegation allows; revoke one or let "
        "one expire (max_active_keys: an Organization admin sets it)",
        "your delegation sets no max_key_lifetime_limit_nano_usd or no max_active_keys; an "
        "Organization admin must set both before you make a personal key",
    ],
)
def test_a_personal_key_cloud_refuses_for_its_limits_keeps_clouds_words(
    cloud, capsys: pytest.CaptureFixture[str], said: str
) -> None:
    cloud(
        {
            **_PERSONAL_ROUTES,
            ("GET", _ALLOWANCE): httpx.Response(404, json={"detail": "Not Found"}),
            ("POST", _KEYS): _refusal(403, "personal_key_limit", said),
        }
    )

    code, output = _run(_personal_create("--lifetime-cap", "2"), capsys)

    assert code == 2
    error = output["error"]
    assert error["code"] == "personal_key_limit"
    assert said in error["message"]
    assert "Nothing was created" in error["message"]
    assert "keys allowance" in error["message"]
    assert "Only an Organization admin manages" not in error["message"]


def _allowance_with(active_keys: object) -> httpx.Response:
    return httpx.Response(200, json={"delegation": _ALLOWED, "active_keys": active_keys})


def test_a_personal_key_past_the_active_key_limit_cloud_counts_is_refused_before_any_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({**_PERSONAL_ROUTES, ("GET", _ALLOWANCE): _allowance_with(2)})

    code, output = _run(_personal_create("--lifetime-cap", "1"), capsys)

    assert code == 2
    assert output["error"]["category"] == "gateway_active_keys_at_limit"
    message = output["error"]["message"]
    assert "hold 2 active personal keys" in message
    # Rotating keeps the key's place, so it comes before revoking one.
    assert 0 <= message.index("keys rotate KEY_ID") < message.index("keys revoke KEY_ID")
    assert "company (OIDC) sign-in" in message
    assert [request.method for request in fake.requests] == ["GET", "GET"]


@pytest.mark.parametrize("active_keys", [1, None, "2", -1])
def test_a_personal_key_below_or_without_a_count_is_asked_for(
    cloud, capsys: pytest.CaptureFixture[str], active_keys: object
) -> None:
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("GET", _ALLOWANCE): _allowance_with(active_keys),
            ("POST", _KEYS): _issued(lifetime_limit_nano_usd=1_000_000_000),
        }
    )

    code, _ = _run(_personal_create("--lifetime-cap", "1"), capsys)

    assert code == 0
    assert [request.method for request in fake.requests].count("POST") == 1


def test_allowance_shows_the_active_keys_cloud_counts(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({**_PERSONAL_ROUTES, ("GET", _ALLOWANCE): _allowance_with(1)})

    code, output = _run(["keys", "allowance"], capsys)

    assert code == 0
    assert output["result"]["active_keys"] == 1
    assert output["result"]["delegation"]["max_active_keys"] == 2


def _ended_sign_in(_request: httpx.Request) -> httpx.Response:
    from cayu.cli._cloud_auth import CloudAuthError

    raise CloudAuthError("login_expired", "The Cayu Cloud sign-in ended; sign in again.")


def _capped_create(tmp_path: Path) -> list[str]:
    """`keys create` with a daily cap, its token to a key file in ``tmp_path``."""

    create = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]
    return [*create, "--cap", "daily=1", "--key-file", str(tmp_path / "gateway-token")]


def test_an_ended_sign_in_while_capping_a_new_key_still_revokes_it(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("GET", _ME): _ended_sign_in,
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(
        _capped_create(tmp_path),
        capsys,
    )

    assert code == 2
    message = output["error"]["message"]
    assert output["error"]["category"] == "gateway_key_caps_not_set"
    assert "sign-in ended" in message
    assert "Key key1 was revoked" in message
    assert fake.requests[-1].url.path == f"{_KEYS}/key1/revoke"
    assert _TOKEN not in json.dumps(output)


def test_an_ended_sign_in_while_revoking_names_the_key_to_revoke(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): _issued(lifetime_limit_nano_usd=2),
            ("POST", f"{_KEYS}/key1/revoke"): _ended_sign_in,
        }
    )

    code, output = _run(_personal_create("--lifetime-cap", "1"), capsys)

    assert code == 2
    message = output["error"]["message"]
    assert output["error"]["category"] == "gateway_key_cap_unconfirmed"
    assert "keys revoke key1" in message
    assert "signing in again" in message
    assert _TOKEN not in json.dumps(output)


def test_an_unexpected_failure_checking_an_issued_key_revokes_it(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def unexpected(_request: httpx.Request) -> httpx.Response:
        raise KeyError("rules")

    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): unexpected,
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )
    code = main(["cloud", "gateway", *_capped_create(tmp_path)])

    captured = capsys.readouterr()
    assert code == 2
    assert "Key key1 was revoked" in captured.err
    assert [r.url.path for r in fake.requests].count(f"{_KEYS}/key1/revoke") == 1
    assert _TOKEN not in captured.out + captured.err


@pytest.mark.parametrize("command", ["create", "rotate"])
def test_a_key_file_folder_without_hard_links_is_refused_before_any_key(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    from cayu.cli import _cloud_gateway

    sources: list[str] = []

    def unsupported(source: object, _target: object) -> None:
        sources.append(str(source))
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(_cloud_gateway.os, "link", unsupported)
    fake = cloud({})
    key_file = tmp_path / "gateway-token"
    arguments = (
        ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]
        if command == "create"
        else ["keys", "rotate", "key1"]
    )
    if command == "rotate":
        fake.routes[("GET", f"{_KEYS}/key1")] = httpx.Response(200, json=_key())

    code, output = _run([*arguments, "--key-file", str(key_file)], capsys)

    assert code == 2
    assert "hard link" in output["error"]["message"]
    assert [request.method for request in fake.requests if request.method == "POST"] == []
    # The probe links a closed file of its own, never the open partial file, and leaves none.
    assert [Path(source).suffix for source in sources] == [".probe"]
    assert list(tmp_path.iterdir()) == []


def _signed_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The command's client signs in with a saved login, not an Organization API key."""

    from cayu.cli import cloud as cloud_cli
    from cayu.cli._cloud_api import CloudApiClient, CloudLogin

    login = CloudLogin(path=tmp_path / "auth.json", user_id="user_1", organization_id="org_1")
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kwargs: CloudApiClient(
            api_url="https://cloud.example", api_key="login-token", login=login
        ),
    )


@pytest.mark.parametrize("chosen", [[], ["--organization", "org_test"]])
def test_whoami_with_a_refused_login_is_login_required(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    chosen: list[str],
) -> None:
    cloud({("GET", _ME): _refusal(401, "unauthenticated", "Sign in again.")})
    _signed_in(monkeypatch, tmp_path)

    assert main(["cloud", *chosen, "whoami"]) == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"]["category"] == "login_required"
    assert "Gateway's public address" in output["error"]["message"]
    assert "cayu cloud login --api-url https://cloud.example" in output["error"]["message"]
    assert "gateway" not in output


@pytest.mark.parametrize("chosen", [[], ["--organization", "org_test"]])
def test_whoami_with_a_refused_api_key_says_to_replace_the_key(
    cloud, capsys: pytest.CaptureFixture[str], chosen: list[str]
) -> None:
    # The fixture's client holds a credential without a saved login: an Organization API key.
    cloud({("GET", _ME): _refusal(401, "unauthenticated", "Sign in again.")})

    assert main(["cloud", *chosen, "whoami"]) == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"]["category"] == "api_request_rejected"
    message = output["error"]["message"]
    assert "refused this Organization API key" in message
    assert "check the API URL" in message
    assert "api-keys create" in message
    assert "cayu cloud login" not in message


@pytest.mark.parametrize(
    ("lookup", "said"),
    [
        (httpx.Response(200, json=_key()), "Key key1 was revoked"),
        (httpx.Response(503, json={"detail": "down"}), "keys revoke key1"),
    ],
)
def test_an_issued_key_without_a_revision_is_still_revoked_or_named(
    cloud, capsys: pytest.CaptureFixture[str], lookup: httpx.Response, said: str
) -> None:
    owned = _key(owner_kind="personal", owner_id="user_1", membership_generation="om_1")
    del owned["revision"]
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): httpx.Response(
                201, json={"key": owned, "secret": _TOKEN, "lifetime_limit_nano_usd": 2}
            ),
            ("GET", f"{_KEYS}/key1"): lookup,
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(_personal_create("--lifetime-cap", "1"), capsys)

    assert code == 2
    assert said in output["error"]["message"]
    revokes = [r for r in fake.requests if r.url.path.endswith("/revoke")]
    assert [_body(r) for r in revokes] == (
        [{"expected_revision": 3}] if lookup.status_code == 200 else []
    )
    assert _TOKEN not in json.dumps(output)


def test_a_platform_key_refusal_keeps_its_own_guidance(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/rotate"): _refusal(
                403, "forbidden", "Not permitted.", request_id="platform-key"
            ),
        }
    )

    code, output = _run(["keys", "rotate", "key1"], capsys)

    assert code == 2
    message = output["error"]["message"]
    assert "Cayu Cloud keeps this key for an Agent" in message
    assert "keys allowance" not in message


@pytest.mark.parametrize("cap", ["9007199.254740992", "0"])
def test_a_lifetime_cap_outside_what_cloud_takes_is_refused_locally(
    cloud, capsys: pytest.CaptureFixture[str], cap: str
) -> None:
    fake = cloud({})

    code, output = _run(_personal_create("--lifetime-cap", cap), capsys)

    assert code == 2
    assert "more than zero and at most 9007199.254740991" in output["error"]["message"]
    assert fake.requests == []


def test_a_failed_cap_is_revoked_even_when_explaining_it_fails(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from cayu.cli._cloud_auth import CloudAuthError

    reads = iter([httpx.Response(200, json=_IDENTITY)])

    def identity(_request: httpx.Request) -> httpx.Response:
        # The first read names the Organization; explaining the failure then meets an ended
        # sign-in.
        for answer in reads:
            return answer
        raise CloudAuthError("login_expired", "The Cayu Cloud sign-in ended; sign in again.")

    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("GET", _ME): identity,
            ("POST", _READ): httpx.Response(404, json={"detail": "Not Found"}),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(
        _capped_create(tmp_path),
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "gateway_key_caps_not_set"
    assert "Key key1 was revoked" in output["error"]["message"]
    assert [r.url.path for r in fake.requests].count(f"{_KEYS}/key1/revoke") == 1


def test_a_refusal_naming_no_text_check_is_explained_without_failing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/rotate"): _refusal(
                403, "forbidden", "Not permitted.", request_id={"check": "odd"}
            ),
        }
    )

    code, output = _run(["keys", "rotate", "key1"], capsys)

    assert code == 2
    assert output["error"]["code"] == "forbidden"


def test_an_interrupted_reservation_leaves_no_hidden_file(
    cloud, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli import _cloud_gateway

    def interrupted(_source: object, _target: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(_cloud_gateway.os, "link", interrupted)
    fake = cloud({})

    with pytest.raises(KeyboardInterrupt):
        create = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]
        main(["cloud", "gateway", *create, "--key-file", str(tmp_path / "gateway-token")])

    assert _key_files(tmp_path) == []
    assert fake.requests == []


def test_allowance_takes_a_maximum_answered_as_null_as_none(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    allowed = {**_ALLOWED, _MAXIMUM: None, "max_active_keys": None}
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("GET", _ALLOWANCE): httpx.Response(
                200, json={"delegation": allowed, "active_keys": 5}
            ),
            ("POST", _KEYS): _issued(),
        }
    )

    code, output = _run(["keys", "allowance"], capsys)
    assert (code, output["result"]["max_key_lifetime_limit_usd"]) == (0, None)
    # The delegation shown names no null limit either.
    assert _MAXIMUM not in output["result"]["delegation"]
    assert "max_active_keys" not in output["result"]["delegation"]

    # Null limits limit nothing here: Cloud decides the key.
    code, _ = _run(_personal_create("--lifetime-cap", "100"), capsys)
    assert code == 0
    assert [request.method for request in fake.requests].count("POST") == 1


@pytest.mark.parametrize("identity", [{"gateway_personal_key_limits": False}, {}])
def test_limits_cloud_does_not_enforce_are_not_checked_here(
    cloud, capsys: pytest.CaptureFixture[str], identity: dict[str, object]
) -> None:
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: True, **identity}),
            ("GET", _ALLOWANCE): _allowance_with(5),
            ("POST", _KEYS): _issued(),
        }
    )

    # Above the allowance's maximum and past its active-key limit: Cloud decides.
    code, _ = _run(_personal_create("--lifetime-cap", "100"), capsys)

    assert code == 0
    assert [r.url.path for r in fake.requests].count(_ALLOWANCE) == 0


def test_a_personal_key_reads_who_it_acts_as_once(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({**_PERSONAL_ROUTES, ("POST", _KEYS): _issued()})

    code, _ = _run(_personal_create("--lifetime-cap", "1"), capsys)

    assert code == 0
    assert [r.url.path for r in fake.requests].count(_ME) == 1


def test_a_probe_that_cannot_be_removed_is_refused_as_a_key_file_error(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unlink = Path.unlink

    def stuck(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".probe") and not missing_ok:
            raise OSError(1, "Operation not permitted")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stuck)
    fake = cloud({})
    create = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]

    code, output = _run([*create, "--key-file", str(tmp_path / "gateway-token")], capsys)

    assert code == 2
    assert "Can't write the key file" in output["error"]["message"]
    assert fake.requests == []
    assert _key_files(tmp_path) == []


def test_a_cap_without_a_key_file_is_refused_before_any_request(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(
        ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d", "--cap", "daily=1"],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "--cap needs --key-file" in output["error"]["message"]
    assert fake.requests == []


def test_capping_a_service_key_reads_who_it_acts_as_once(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(404, json={"detail": "Not Found"}),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(
        _capped_create(tmp_path),
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "gateway_key_caps_not_set"
    # The Organization's id and the explanation of the refusal share one read.
    assert [r.url.path for r in fake.requests].count(_ME) == 1


def test_allowance_shows_the_maximum_per_key(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(dict(_PERSONAL_ROUTES))

    code, output = _run(["keys", "allowance"], capsys)

    assert code == 0
    assert output["result"]["delegation"][_MAXIMUM] == 25_000_000_000
    # As --lifetime-cap takes it back.
    assert output["result"]["max_key_lifetime_limit_usd"] == "25.00"


def test_periodic_caps_cloud_refuses_revoke_the_new_key_and_keep_no_token(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    configuration = _configuration(_row("key", "key1"), _row("organization", "org_1", _ORG_POLICY))
    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
            ("POST", _EDIT): _refusal(403, "forbidden", "Not permitted."),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )
    key_file = tmp_path / "token"

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "ci-evals",
            "--model",
            "claude-sonnet",
            "--expires",
            "1d",
            "--cap",
            "monthly=25",
            "--key-file",
            str(key_file),
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "gateway_key_caps_not_set"
    assert "Key key1 was revoked" in output["error"]["message"]
    assert fake.requests[-1].url.path == f"{_KEYS}/key1/revoke"
    assert _key_files(tmp_path) == []
    assert _TOKEN not in json.dumps(output)


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_create_never_writes_over_or_through_an_existing_path(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, kind: str
) -> None:
    fake = cloud({})
    target = tmp_path / "elsewhere"
    key_file = tmp_path / "gateway-token"
    if kind == "file":
        key_file.write_text("keep me\n")
    else:
        key_file.symlink_to(target)

    fake.routes.update(_PERSONAL_ROUTES)

    code, output = _run(_personal_create("--key-file", str(key_file)), capsys)

    assert code == 2
    assert "already exists" in output["error"]["message"]
    assert [request.method for request in fake.requests] == ["GET", "GET"]
    assert not target.exists()


def test_a_key_file_made_while_cloud_issued_the_key_is_kept_and_the_key_named(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    key_file = tmp_path / "gateway-token"

    def issue(_request: httpx.Request) -> httpx.Response:
        key_file.write_text("someone else's\n")
        return _issued(lifetime_limit_nano_usd=1_000_000_000)

    cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): issue,
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(
        _personal_create("--lifetime-cap", "1", "--key-file", str(key_file)), capsys
    )

    assert code == 2
    assert "Key key1 was revoked" in output["error"]["message"]
    assert key_file.read_text() == "someone else's\n"
    assert _key_files(tmp_path) == ["gateway-token"]
    assert _TOKEN not in json.dumps(output)


def test_an_interrupted_token_write_leaves_no_file_and_names_the_key(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli import _cloud_gateway

    cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): _issued(lifetime_limit_nano_usd=1_000_000_000),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    def interrupted(_descriptor: int) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(_cloud_gateway.os, "fsync", interrupted)
    key_file = tmp_path / "gateway-token"

    with pytest.raises(KeyboardInterrupt):
        main(
            [
                "cloud",
                "gateway",
                *_personal_create("--lifetime-cap", "1", "--key-file", str(key_file)),
            ]
        )

    captured = capsys.readouterr()
    assert "Key key1 was revoked" in captured.err
    assert _TOKEN not in captured.out + captured.err
    assert _key_files(tmp_path) == []


def test_a_lost_personal_key_answer_says_where_to_find_the_key(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): httpx.Response(502, json={"detail": "lost"}),
        }
    )
    key_file = tmp_path / "gateway-token"

    code, output = _run(
        _personal_create("--lifetime-cap", "1", "--key-file", str(key_file)), capsys
    )

    assert code == 2
    assert "keys list --mine" in output["error"]["message"]
    assert "revoke it by its id" in output["error"]["message"]
    assert _key_files(tmp_path) == []


def test_a_change_says_where_it_acts_and_refuses_another_organization(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    assert main(["cloud", "gateway", "keys", "revoke", "key1"]) == 0
    captured = capsys.readouterr()
    assert "acting in Organization Test Organization (org_test)" in captured.err
    assert json.loads(captured.out)["organization"]["id"] == "org_test"

    code, output = _run(["keys", "revoke", "key1", "--organization", "org_other"], capsys)
    assert code == 2
    assert "org_other" in output["error"]["message"]
    assert len(fake.requests) == 2


def test_a_refusal_with_its_own_code_keeps_the_gateways_message(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("POST", _KEYS): _refusal(
                403,
                "model_not_allowed",
                "The requested model is not allowed by a model policy; choose an allowed model "
                "or ask an administrator to allow it.",
                request_id="key-management",
                scope="key",
            )
        }
    )

    code, output = _run(
        ["keys", "create", "--name", "n", "--model", "claude-opus", "--expires", "1d"], capsys
    )

    assert code == 2
    message = output["error"]["message"]
    assert output["error"]["code"] == "model_not_allowed"
    assert "not allowed by a model policy" in message
    assert "cayu cloud gateway models show" in message
    assert "Only an Organization admin" not in message
    assert "wasn't found" not in message


# Model policy


def test_models_show_gives_the_models_an_agent_may_use(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = _policy("agent", "my-agent", "a1", models=["claude-haiku"], default="claude-haiku")
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent", agent),
                    _row("organization", "org_1", _ORG_POLICY),
                ),
            ),
        }
    )

    code, output = _run(["models", "show", "--application", "my-agent", "--json"], capsys)
    assert code == 0
    assert output["result"]["allowed_models"] == ["claude-haiku"]
    assert output["result"]["default_model"] == "claude-haiku"
    assert output["result"]["locked_to"] is None

    assert main(["cloud", "gateway", "models", "show", "--application", "my-agent"]) == 0
    text = capsys.readouterr().out
    assert "Models it may use: claude-haiku" in text
    assert "Default model: claude-haiku" in text


def test_models_set_replaces_the_organizations_models_and_default(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(
        [
            "models",
            "set",
            "--model",
            "claude-haiku",
            "--model",
            "claude-opus",
            "--default",
            "claude-opus",
            "--lock",
        ],
        capsys,
    )

    assert code == 0
    assert _body(fake.requests[1]) == {"keys": [["organization", "org_1"]]}
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["policy_id"] == "org-default"
    assert change["before"] == _ORG_POLICY
    assert change["rules"] == {
        **_ORG_POLICY["rules"],
        "allowed_models": ["claude-haiku", "claude-opus"],
        "default_model": "claude-opus",
        "model_lock": True,
    }
    assert output["operation"] == "gateway.models.set"


def test_models_set_checks_the_default_and_the_lock_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
        }
    )

    code, output = _run(["models", "set", "--default", "claude-opus"], capsys)
    assert code == 2
    assert "isn't among its models" in output["error"]["message"]

    code, output = _run(["models", "set", "--key", "key1", "--lock"], capsys)
    assert code == 2
    assert all(request.url.path != _EDIT for request in fake.requests)


def test_models_set_on_an_agent_the_gateway_has_not_enrolled_says_why(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(None, _row("organization", "org_1"))
            ),
        }
    )

    code, output = _run(
        ["models", "set", "--application", "my-agent", "--default", "claude-haiku"], capsys
    )

    assert code == 2
    assert output["error"]["category"] == "gateway_no_models"
    assert "models set --model" in output["error"]["message"]
    assert all(request.url.path != _EDIT for request in fake.requests)


def test_models_catalog_lists_the_gateways_models(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = {"schema_version": 1, "object": "list", "data": [{"id": "claude-haiku"}]}
    cloud({("GET", "/v1/gateway/catalog"): httpx.Response(200, json=catalog)})

    code, output = _run(["models", "catalog"], capsys)

    assert (code, output["operation"], output["result"]) == (0, "gateway.models.catalog", catalog)


def test_a_missing_route_whose_check_fails_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", "/v1/gateway/catalog"): httpx.Response(404, json={"detail": "Not Found"}),
            ("GET", _ME): httpx.Response(502, json={"detail": "bad gateway"}),
        }
    )

    code, output = _run(["models", "catalog"], capsys)

    assert code == 2
    assert output["error"]["category"] == "gateway_management_unknown"
    assert "older" not in output["error"]["message"]


def test_models_show_for_a_key_keeps_to_the_keys_own_models(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # The key has no policy of its own: the Organization's allows both models, the key one.
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("key", "key1"), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("GET", f"{_KEYS}/key1"): httpx.Response(
                200, json=_key(allowed_models=["claude-haiku"])
            ),
        }
    )

    code, output = _run(["models", "show", "--key", "key1", "--json"], capsys)

    assert code == 0
    assert output["result"]["allowed_models"] == ["claude-haiku"]


_CATALOG = "/v1/gateway/catalog"
_SERVED = {
    "schema_version": 1,
    "object": "list",
    "data": [{"id": "claude-haiku"}, {"id": "claude-opus"}, {"id": "claude-sonnet"}],
}


def _following(default: str | None = "claude-sonnet") -> dict[str, Any]:
    """The Organization's policy that follows the catalog, as Cloud sends it."""

    policy = _policy("organization", "org_1", "org-default", models=[], default=default)
    policy["rules"]["follows_catalog"] = True
    return policy


def test_models_show_reads_the_catalog_an_organization_follows(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    configuration = _configuration(_row("organization", "org_1", _following()))
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
            ("GET", _CATALOG): httpx.Response(200, json=_SERVED),
        }
    )

    code, output = _run(["models", "show", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert (result["follows_catalog"], result["allowed_models"]) == (True, [])
    assert result["admitted_models"] == ["claude-haiku", "claude-opus", "claude-sonnet"]
    assert result["default_model"] == "claude-sonnet"

    assert main(["cloud", "gateway", "models", "show"]) == 0
    text = capsys.readouterr().out
    assert "Models it may use: claude-haiku, claude-opus, claude-sonnet" in text
    assert "The Organization follows the catalog" in text
    assert "(the catalog)" in text


def test_models_show_keeps_an_agent_s_list_within_the_catalog_it_follows(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = _policy("agent", "my-agent", "a1", models=["claude-haiku", "retired-model"])
    configuration = _configuration(
        _row("agent", "my-agent", agent), _row("organization", "org_1", _following())
    )
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
            ("GET", _CATALOG): httpx.Response(200, json=_SERVED),
        }
    )

    code, output = _run(["models", "show", "--application", "my-agent", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert result["follows_catalog"] is True
    assert result["allowed_models"] == ["claude-haiku", "retired-model"]
    assert result["admitted_models"] == ["claude-haiku"]


def test_models_show_of_a_listed_policy_does_not_read_the_catalog(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
        }
    )

    code, output = _run(["models", "show", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert result["follows_catalog"] is False
    assert (
        result["allowed_models"] == result["admitted_models"] == ["claude-sonnet", "claude-haiku"]
    )
    assert all(request.url.path != _CATALOG for request in fake.requests)


def test_models_set_follow_catalog_drops_the_organization_s_list(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(["models", "set", "--follow-catalog"], capsys)

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"] == {
        **_ORG_POLICY["rules"],
        "allowed_models": [],
        "follows_catalog": True,
    }


def test_models_set_narrows_and_sets_defaults_on_an_organization_following_the_catalog(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    following = _following()
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", following))
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    # A default outside any list: Cloud decides, so it is asked.
    code, output = _run(["models", "set", "--default", "claude-opus"], capsys)
    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"] == {**following["rules"], "default_model": "claude-opus"}

    code, output = _run(["models", "set", "--model", "claude-sonnet"], capsys)
    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert "follows_catalog" not in change["rules"]
    assert change["rules"]["allowed_models"] == ["claude-sonnet"]


def test_models_set_follow_catalog_and_a_model_list_are_refused_together(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _ME): httpx.Response(200, json=_IDENTITY)})

    code, output = _run(["models", "set", "--follow-catalog", "--model", "claude-haiku"], capsys)
    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert all(request.url.path not in {_READ, _EDIT} for request in fake.requests)


def _agent_following(**changes: object) -> dict[str, Any]:
    """An Agent's policy that follows the catalog, naming no models of its own."""

    policy = _policy("agent", "my-agent", "a1", models=[], caps=[("daily", 10_000_000_000)])
    policy["rules"].update(follows_catalog=True, **changes)
    return policy


def test_models_set_follow_catalog_lets_an_agent_follow_its_organization_s_models(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = _policy(
        "agent", "my-agent", "a1", models=["claude-haiku"], caps=[("daily", 10_000_000_000)]
    )
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent", listed), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(["models", "set", "--application", "my-agent", "--follow-catalog"], capsys)

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert (change["scope"], change["policy_id"]) == ("agent", "a1")
    # Its cap stays; its own list goes, so the Organization's models are its models.
    assert change["rules"] == {**listed["rules"], "allowed_models": [], "follows_catalog": True}
    assert all(request.url.path != _CATALOG for request in fake.requests)


def test_models_set_follow_catalog_gives_an_agent_without_a_policy_one_naming_no_models(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent"), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(["models", "set", "--application", "my-agent", "--follow-catalog"], capsys)

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["before"] is None
    assert change["rules"] == {
        "schema_version": 1,
        "allowed_models": [],
        "default_model": None,
        "hard_limits": [],
        "follows_catalog": True,
    }


def test_models_set_follow_catalog_for_an_agent_says_why_an_install_refuses_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent"), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("POST", _EDIT): _refusal(
                400,
                "unsupported_request",
                "Refused: this install doesn't let a policy follow the catalog.",
            ),
        }
    )

    code, output = _run(["models", "set", "--application", "my-agent", "--follow-catalog"], capsys)

    assert code == 2
    assert output["error"]["code"] == "unsupported_request"
    message = output["error"]["message"]
    # Cloud's reason stays, followed by what it means and what to do instead.
    assert "this install doesn't let a policy follow the catalog" in message
    assert "this Agent's models follow its Organization's" in message
    assert "nothing was changed" in message
    assert "a Cayu Cloud from before Agent policies could follow refuses it" in message
    assert "operator" not in message
    assert "--model" in message


def test_models_show_of_an_agent_following_its_organization_s_models(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    configuration = _configuration(
        _row("agent", "my-agent", _agent_following()), _row("organization", "org_1", _ORG_POLICY)
    )
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
        }
    )

    code, output = _run(["models", "show", "--application", "my-agent", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert (result["follows_organization"], result["follows_catalog"]) == (True, False)
    assert (
        result["allowed_models"] == result["admitted_models"] == ["claude-sonnet", "claude-haiku"]
    )
    # The Organization's list decides, so the catalog isn't read.
    assert all(request.url.path != _CATALOG for request in fake.requests)

    assert main(["cloud", "gateway", "models", "show", "--application", "my-agent"]) == 0
    text = capsys.readouterr().out
    assert "Models it may use: claude-sonnet, claude-haiku" in text
    assert "The Agent follows the catalog" in text
    assert "The Organization follows the catalog" not in text
    assert "(the Organization's)" in text


def test_models_show_of_an_agent_following_an_organization_that_follows_the_catalog(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    configuration = _configuration(
        _row("agent", "my-agent", _agent_following()), _row("organization", "org_1", _following())
    )
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
            ("GET", _CATALOG): httpx.Response(200, json=_SERVED),
        }
    )

    code, output = _run(["models", "show", "--application", "my-agent", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert (result["follows_organization"], result["follows_catalog"]) == (True, True)
    assert result["allowed_models"] == []
    assert result["admitted_models"] == ["claude-haiku", "claude-opus", "claude-sonnet"]


def test_models_show_of_an_agent_with_another_listed_policy_does_not_follow_its_organization(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = _policy("agent", "my-agent", "a2", models=["claude-haiku"])
    configuration = _configuration(
        _row("agent", "my-agent", _agent_following(), listed),
        _row("organization", "org_1", _ORG_POLICY),
    )
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
        }
    )

    code, output = _run(["models", "show", "--application", "my-agent", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert result["follows_organization"] is False
    assert result["admitted_models"] == ["claude-haiku"]


def test_models_show_of_the_organization_does_not_say_it_follows_its_own_models(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    configuration = _configuration(_row("organization", "org_1", _ORG_POLICY))
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=configuration),
        }
    )

    code, output = _run(["models", "show", "--json"], capsys)

    assert code == 0
    assert output["result"]["follows_organization"] is False


def test_models_set_follow_catalog_refused_by_cloud_keeps_its_code(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _EDIT): _refusal(
                400, "unsupported_request", "The request is not supported by this route."
            ),
        }
    )

    code, output = _run(["models", "set", "--follow-catalog"], capsys)

    assert code == 2
    assert output["error"]["code"] == "unsupported_request"
    message = output["error"]["message"]
    assert "not supported by this route" in message
    assert "follow the catalog" in message
    assert "nothing was changed" in message


def test_models_set_default_on_an_agent_without_a_policy_follows_its_organization(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent"), _row("organization", "org_1", _following())
                ),
            ),
            ("GET", _CATALOG): httpx.Response(200, json=_SERVED),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(
        ["models", "set", "--application", "my-agent", "--default", "claude-haiku"], capsys
    )

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["scope"] == "agent"
    assert change["rules"]["follows_catalog"] is True
    assert change["rules"]["allowed_models"] == []
    assert change["rules"]["default_model"] == "claude-haiku"


def test_models_set_default_on_an_agent_without_a_policy_must_be_its_organization_s(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent"), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
        }
    )

    code, output = _run(
        ["models", "set", "--application", "my-agent", "--default", "claude-opus"], capsys
    )

    # Cloud would take it and refuse only the Agent's requests, so it's refused here.
    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "claude-opus isn't among its Organization's models" in output["error"]["message"]
    assert all(request.url.path not in (_EDIT, _CATALOG) for request in fake.requests)


@pytest.mark.parametrize(("default", "sent"), [("claude-opus", False), ("claude-haiku", True)])
def test_models_set_default_on_the_following_policy_a_cap_created_must_be_its_organization_s(
    cloud, capsys: pytest.CaptureFixture[str], default: str, sent: bool
) -> None:
    organization = _row(
        "organization", "org_1", _policy("organization", "org_1", "o1", models=["claude-haiku"])
    )
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("agent", "my-agent"), organization)
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )
    code, output = _run(
        ["limits", "set", "--application", "my-agent", "--cap", "weekly=10"], capsys
    )
    assert code == 0, output
    (created,) = _body(fake.requests[-1])["changes"]
    following = _policy("agent", "my-agent", created["policy_id"], models=[])
    following["rules"] = created["rules"]
    fake.routes[("POST", _READ)] = httpx.Response(
        200, json=_configuration(_row("agent", "my-agent", following), organization)
    )
    edits = [request.url.path for request in fake.requests].count(_EDIT)

    code, output = _run(
        ["models", "set", "--application", "my-agent", "--default", default], capsys
    )

    assert [request.url.path for request in fake.requests].count(_EDIT) == edits + sent
    if sent:
        assert code == 0, output
        (change,) = _body(fake.requests[-1])["changes"]
        assert change["rules"] == {**created["rules"], "default_model": default}
    else:
        # Cloud would take it and refuse only the Agent's requests, so it's refused here.
        assert code == 2
        assert output["error"]["category"] == "invalid_input"
        assert f"{default} isn't among its Organization's models" in output["error"]["message"]


def test_models_set_follow_catalog_with_a_default_outside_the_organization_s_is_refused(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = _policy("agent", "my-agent", "a1", models=["claude-haiku"])
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent", listed), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
        }
    )

    code, output = _run(
        [
            "models",
            "set",
            "--application",
            "my-agent",
            "--follow-catalog",
            "--default",
            "claude-opus",
        ],
        capsys,
    )

    assert code == 2
    assert "claude-opus isn't among its Organization's models" in output["error"]["message"]
    assert all(request.url.path != _EDIT for request in fake.requests)


def test_models_set_models_on_an_agent_without_a_policy_sends_just_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent"), _row("organization", "org_1", _following())
                ),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(
        ["models", "set", "--application", "my-agent", "--model", "claude-haiku"], capsys
    )

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["before"] is None
    assert change["rules"]["allowed_models"] == ["claude-haiku"]
    assert "follows_catalog" not in change["rules"]
    assert all(request.url.path != _CATALOG for request in fake.requests)


# Limits


def test_limits_set_creates_an_agent_policy_that_follows_its_organization(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent"), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, _ = _run(["limits", "set", "--application", "my-agent", "--cap", "weekly=10"], capsys)

    assert code == 0
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["scope"] == "agent"
    assert change["before"] is None
    # A copy of today's models would keep the Agent from models the Organization gains later.
    assert change["rules"] == {
        "schema_version": 1,
        "allowed_models": [],
        "follows_catalog": True,
        "default_model": None,
        "hard_limits": [
            {"schema_version": 1, "period": "weekly", "ceiling_nano_usd": 10_000_000_000}
        ],
    }


def test_limits_set_on_an_agent_says_what_to_do_when_cloud_refuses_following(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent"), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("POST", _EDIT): _refusal(
                400, "unsupported_request", "The request is not supported by this route."
            ),
        }
    )

    code, output = _run(
        ["limits", "set", "--application", "my-agent", "--cap", "weekly=10"], capsys
    )

    assert code == 2
    assert output["error"]["code"] == "unsupported_request"
    message = output["error"]["message"]
    assert "not supported by this route" in message
    assert "doesn't take an Agent policy that follows its Organization's models" in message
    assert "models set --application my-agent --model MODEL" in message
    # Refused, not retried with a copy.
    assert [request.url.path for request in fake.requests].count(_EDIT) == 1


def test_limits_set_keeps_the_models_of_an_agent_s_policy_and_other_periods(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = _policy(
        "agent", "my-agent", "a1", models=["claude-haiku"], caps=[("daily", 1_000_000_000)]
    )
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("agent", "my-agent", listed), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, _ = _run(["limits", "set", "--application", "my-agent", "--cap", "weekly=10"], capsys)

    assert code == 0
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["policy_id"] == "a1"
    assert change["before"] == listed
    assert change["rules"] == {
        **listed["rules"],
        "hard_limits": [
            {"schema_version": 1, "period": "daily", "ceiling_nano_usd": 1_000_000_000},
            {"schema_version": 1, "period": "weekly", "ceiling_nano_usd": 10_000_000_000},
        ],
    }


def test_limits_set_creates_a_key_policy_that_copies_the_models_above_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("key", "key1"), _row("organization", "org_1", _ORG_POLICY)
                ),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(["limits", "set", "--key", "key1", "--cap", "monthly=25"], capsys)

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert (change["scope"], change["before"]) == ("key", None)
    # A key's policy can't follow, so it holds the models allowed above it.
    assert change["rules"]["allowed_models"] == ["claude-sonnet", "claude-haiku"]
    assert "follows_catalog" not in change["rules"]


def test_limits_set_sends_a_large_cap_and_shows_clouds_refusal_in_its_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"detail": [{"loc": ["body", "changes"], "msg": "Too large", "type": "invalid"}]}
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _EDIT): httpx.Response(422, json=refusal),
        }
    )

    code, output = _run(["limits", "set", "--cap", "monthly=9007199.254740991"], capsys)

    assert code == 2
    assert output["error"]["message"].endswith("(changes): Too large")
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"]["hard_limits"][0]["ceiling_nano_usd"] == 2**53 - 1


@pytest.mark.parametrize(
    ("arguments", "sent"),
    [
        (["--cap", "daily=0"], True),
        (["--cap", "daily=9007199.254740992"], False),
        (["--key", "key1", "--lifetime-cap", "9007199.254740992"], False),
    ],
)
def test_a_cap_cloud_can_take_is_sent_and_one_past_it_refused_here(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], sent: bool
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(["limits", "set", *arguments], capsys)

    if sent:
        assert code == 0, output
    else:
        assert code == 2
        assert "at most 9007199.254740991" in output["error"]["message"]
        assert fake.requests == []


def test_limits_set_removes_a_cap_and_keeps_a_held_lifetime_cap(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    lifetime = _policy("key", "key1", "eval", models=["m"], caps=[("lifetime", 5)])
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )
    code, _ = _run(["limits", "set", "--remove-cap", "monthly"], capsys)
    assert code == 0
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"]["hard_limits"] == []

    fake.routes[("POST", _READ)] = httpx.Response(
        200,
        json=_configuration(_row("key", "key1", lifetime), _row("organization", "org_1")),
    )
    code, output = _run(["limits", "set", "--key", "key1", "--cap", "daily=1"], capsys)
    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"]["hard_limits"] == [
        {"schema_version": 1, "period": "daily", "ceiling_nano_usd": 1_000_000_000},
        {"schema_version": 1, "period": "lifetime", "ceiling_nano_usd": 5},
    ]
    code, output = _run(["limits", "set", "--key", "key1", "--lifetime-cap", "9"], capsys)
    assert code == 2
    assert "set once" in output["error"]["message"]


def test_limits_set_gives_a_key_its_first_lifetime_cap(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    daily = _policy("key", "key1", "daily", models=["m"], caps=[("daily", 1)])
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(_row("key", "key1", daily), _row("organization", "org_1")),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(["limits", "set", "--key", "key1", "--lifetime-cap", "2.5"], capsys)

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"]["hard_limits"] == [
        {"schema_version": 1, "period": "daily", "ceiling_nano_usd": 1},
        {"schema_version": 1, "period": "lifetime", "ceiling_nano_usd": 2_500_000_000},
    ]
    code, output = _run(["limits", "set", "--lifetime-cap", "5"], capsys)
    assert code == 2
    assert "--key" in output["error"]["message"]


@pytest.mark.parametrize(("cap", "ceiling"), [("0", 0), ("9007199.254740991", 2**53 - 1)])
def test_limits_set_takes_a_lifetime_cap_from_zero_to_what_cloud_takes(
    cloud, capsys: pytest.CaptureFixture[str], cap: str, ceiling: int
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200,
                json=_configuration(
                    _row("key", "key1", _policy("key", "key1", "k", models=["m"])),
                    _row("organization", "org_1"),
                ),
            ),
            ("POST", _EDIT): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, output = _run(["limits", "set", "--key", "key1", "--lifetime-cap", cap], capsys)

    assert code == 0, output
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"]["hard_limits"][-1]["ceiling_nano_usd"] == ceiling


def test_an_unknown_policy_outcome_names_the_operation(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _EDIT): _refusal(
                409,
                "outcome_unknown",
                "Request outcome requires reconciliation; do not redispatch.",
            ),
        }
    )

    code, output = _run(["limits", "set", "--cap", "daily=1"], capsys)

    assert code == 2
    operation = _body(fake.requests[-1])["operation_id"]
    assert f"operation {operation}" in output["error"]["message"]
    assert "may have been applied" in output["error"]["message"]


def test_limits_alerts_sets_a_keys_budgets_under_its_owner(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {
        "schema_version": 1,
        "organization_id": "org_1",
        "scope": "key",
        "scope_id": "key:key1",
        "revision": 2,
        "rules": {
            "schema_version": 1,
            "budgets": [
                {
                    "schema_version": 1,
                    "period": "daily",
                    "amount_nano_usd": 1,
                    "thresholds_basis_points": [10000],
                },
                {
                    "schema_version": 1,
                    "period": "weekly",
                    "amount_nano_usd": 2,
                    "thresholds_basis_points": [9000],
                },
            ],
        },
    }
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _ALERTS_READ): httpx.Response(
                200, json={"configuration": before, "key_id": "key1", "scope_id": "key:key1"}
            ),
            ("POST", _ALERTS): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, _ = _run(
        [
            "limits",
            "alerts",
            "--key",
            "key1",
            "--budget",
            "monthly=100",
            "--remove-budget",
            "daily",
            "--thresholds",
            "80,50",
        ],
        capsys,
    )

    assert code == 0
    assert _body(fake.requests[1]) == {"scope": "key", "scope_id": "key1"}
    body = _body(fake.requests[-1])
    assert body["key_id"] == "key1"
    assert body["before"] == before
    assert body["after"]["scope_id"] == "key:key1"
    assert body["after"]["revision"] == 3
    assert body["after"]["rules"]["budgets"] == [
        before["rules"]["budgets"][1],
        {
            "schema_version": 1,
            "period": "monthly",
            "amount_nano_usd": 100_000_000_000,
            "thresholds_basis_points": [5000, 8000],
        },
    ]


def test_limits_show_lists_caps_and_alert_budgets(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(
                200, json=_configuration(_row("organization", "org_1", _ORG_POLICY))
            ),
            ("POST", _ALERTS_READ): httpx.Response(200, json={"configuration": None}),
        }
    )

    assert main(["cloud", "gateway", "limits", "show"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[2].split() == ["SCOPE", "POLICY", "PERIOD", "CAP"]
    assert lines[3].split() == ["organization", "org-default", "monthly", "$500.00"]
    assert lines[-1] == "Alert budgets: none"


def test_remove_budget_keeps_the_other_budgets(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    budget = {
        "schema_version": 1,
        "period": "daily",
        "amount_nano_usd": 1,
        "thresholds_basis_points": [10000],
    }
    before = {
        "schema_version": 1,
        "organization_id": "org_1",
        "scope": "organization",
        "scope_id": "org_1",
        "revision": 1,
        "rules": {
            "schema_version": 1,
            "budgets": [budget, {**budget, "period": "monthly", "amount_nano_usd": 9}],
        },
    }
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _ALERTS_READ): httpx.Response(200, json={"configuration": before}),
            ("POST", _ALERTS): httpx.Response(200, json={"schema_version": 1}),
        }
    )

    code, _ = _run(["limits", "alerts", "--remove-budget", "daily"], capsys)

    assert code == 0
    body = _body(fake.requests[-1])
    assert "key_id" not in body
    assert body["after"]["rules"]["budgets"] == [
        {**budget, "period": "monthly", "amount_nano_usd": 9}
    ]


# Usage


def _usage_page(items: list[dict[str, Any]], cursor: str | None) -> dict[str, Any]:
    return {
        "organization_id": "org_1",
        "agent_id": "my-agent",
        "items": items,
        "next_cursor": cursor,
        "complete": cursor is None,
        "by_model": [
            {
                "key": "claude-haiku",
                "requests": len(items),
                "customer_cost_nano_usd": 3 * len(items),
            }
        ],
        "by_level": [],
        "by_slot": [],
        "by_evaluation": [{"key": "eval-1", "requests": 1, "customer_cost_nano_usd": 5}],
    }


def _usage(request_id: str, at: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "model_id": "claude-haiku",
        "requested_at": at,
        "execution_status": "succeeded",
        "customer_cost_nano_usd": 3,
        "currency": "USD",
        "measurements": None,
        "model_level": "agent",
        "model_slot": None,
    }


def test_usage_agent_reads_every_page_and_totals_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    path = "/v1/gateway/agents/my-agent/usage"
    cursor = "a" * 64
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", path): httpx.Response(
                200, json=_usage_page([_usage("r2", "2026-11-20T00:00:00Z")], cursor)
            ),
            ("GET", f"{path}?cursor={cursor}"): httpx.Response(
                200, json=_usage_page([_usage("r1", "2026-11-01T00:00:00Z")], None)
            ),
        }
    )

    code, output = _run(["usage", "agent", "--application", "my-agent", "--all", "--json"], capsys)
    assert code == 0
    result = output["result"]
    assert [item["request_id"] for item in result["items"]] == ["r2", "r1"]
    assert result["by_model"] == [
        {"key": "claude-haiku", "requests": 2, "customer_cost_nano_usd": 6}
    ]
    assert result["complete"] is True
    assert result["pages"] == 2


_USAGE_PATH = "/v1/gateway/agents/my-agent/usage"
# The Agent's requests, newest first, as Cloud lists them.
_HISTORY = [
    ("r8", "2026-11-25T00:00:00Z"),
    ("r7", "2026-11-20T00:00:00Z"),
    ("r6", "2026-11-15T00:00:00Z"),
    ("r5", "2026-11-10T00:00:00Z"),
    ("r4", "2026-11-05T00:00:00Z"),
    ("r3", "2026-11-01T00:00:00Z"),
    ("r2", "2026-10-28T00:00:00Z"),
    ("r1", "2026-10-20T00:00:00Z"),
    ("r0", "2026-10-12T00:00:00Z"),
]


class _UsageRoutes(dict[tuple[str, str], Any]):
    """Answers the Agent's usage pages, two requests a page, as a Cloud that keeps the window
    (`honours`), one that lists every page whatever the query says (`ignores`), or one older than
    the window, which refuses `since` and `until` (`refuses`)."""

    def __init__(self, window: str) -> None:
        super().__init__({("GET", _APPS): httpx.Response(200, json=_AGENTS)})
        self.window = window
        self.queries: list[dict[str, str]] = []

    def __missing__(self, key: tuple[str, str]) -> Any:
        method, raw = key
        if method != "GET" or not (raw == _USAGE_PATH or raw.startswith(_USAGE_PATH + "?")):
            raise KeyError(key)
        return self.page

    def page(self, request: httpx.Request) -> httpx.Response:
        from datetime import datetime

        query = dict(request.url.params)
        self.queries.append(query)
        if self.window == "refuses" and {"since", "until"} & set(query):
            return _refusal(400, "unsupported_request", "The request is not supported.")
        history = _HISTORY
        if self.window == "honours":
            since = datetime.fromisoformat(query.get("since", "0001-01-01T00:00:00+00:00"))
            until = datetime.fromisoformat(query.get("until", "9999-01-01T00:00:00+00:00"))
            history = [
                (name, at) for name, at in history if since <= datetime.fromisoformat(at) < until
            ]
        start = int(query.get("cursor", "0"))
        listed = history[start : start + 2]
        cursor = str(start + 2) if start + 2 < len(history) else None
        return httpx.Response(
            200, json=_usage_page([_usage(name, at) for name, at in listed], cursor)
        )


_WINDOW = ["--since", "2026-11-03T00:00:00Z", "--until", "2026-11-18T00:00:00Z"]


@pytest.mark.parametrize(
    ("window", "pages", "evaluations_windowed"),
    [
        # Cloud seeks to the window: r6 and r5 are its first page, and r4 the last.
        ("honours", 2, True),
        # Every page from the newest, up to [r2, r1], the first all before the window; the
        # oldest, [r0, ...], isn't read.
        ("ignores", 4, False),
        ("refuses", 4, False),
    ],
)
def test_usage_agent_lets_cloud_keep_the_window(
    cloud,
    capsys: pytest.CaptureFixture[str],
    window: str,
    pages: int,
    evaluations_windowed: bool,
) -> None:
    routes = _UsageRoutes(window)
    cloud(routes)

    code, output = _run(["usage", "agent", "--application", "my-agent", *_WINDOW, "--json"], capsys)

    assert code == 0, output
    result = output["result"]
    assert [item["request_id"] for item in result["items"]] == ["r6", "r5", "r4"]
    assert (result["requests"], result["customer_cost_nano_usd"]) == (3, 9)
    assert result["by_model"] == [
        {"key": "claude-haiku", "requests": 3, "customer_cost_nano_usd": 9}
    ]
    assert result["by_level"] == [{"key": "agent", "requests": 3, "customer_cost_nano_usd": 9}]
    # An evaluation's requests are summed over every page read.
    assert result["by_evaluation"] == [
        {"key": "eval-1", "requests": pages, "customer_cost_nano_usd": 5 * pages}
    ]
    assert (result["complete"], result["next_cursor"], result["pages"]) == (True, None, pages)
    assert result["evaluations_windowed"] is evaluations_windowed
    sent = {"since": "2026-11-03T00:00:00+00:00", "until": "2026-11-18T00:00:00+00:00"}
    first = routes.queries[0]
    assert {name: first.get(name) for name in sent} == sent
    if window == "refuses":
        # The first page again without the window, then the rest of the pages read.
        assert len(routes.queries) == pages + 1
        assert all("since" not in query for query in routes.queries[1:])
    else:
        assert len(routes.queries) == pages

    assert main(["cloud", "gateway", "usage", "agent", "--application", "my-agent", *_WINDOW]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "Total: 3 settled requests, $0.000000009" in lines
    assert not any(line.startswith("Stopped") or line.startswith("More") for line in lines)


@pytest.mark.parametrize("window", ["honours", "ignores", "refuses"])
def test_usage_agent_keeps_requests_until_a_time(
    cloud, capsys: pytest.CaptureFixture[str], window: str
) -> None:
    routes = _UsageRoutes(window)
    cloud(routes)

    code, output = _run(
        [
            "usage",
            "agent",
            "--application",
            "my-agent",
            "--until",
            "2026-11-01T00:00:00Z",
            "--json",
        ],
        capsys,
    )

    assert code == 0, output
    result = output["result"]
    assert [item["request_id"] for item in result["items"]] == ["r2", "r1", "r0"]
    assert result["complete"] is True
    assert routes.queries[0]["until"] == "2026-11-01T00:00:00+00:00"
    assert "since" not in routes.queries[0]


def test_usage_agent_refuses_a_window_that_ends_before_it_starts(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    routes = _UsageRoutes("honours")
    cloud(routes)

    code, output = _run(
        [
            "usage",
            "agent",
            "--application",
            "my-agent",
            "--since",
            "2026-11-18T00:00:00Z",
            "--until",
            "2026-11-03T00:00:00Z",
            "--json",
        ],
        capsys,
    )

    assert code != 0
    assert output["error"]["category"] == "invalid_input"
    assert "--since must be earlier than --until" in output["error"]["message"]
    assert routes.queries == []


class _RefusingRoutes(_UsageRoutes):
    """A Cloud that refuses every usage query, such as a cursor from an earlier order."""

    def page(self, request: httpx.Request) -> httpx.Response:
        self.queries.append(dict(request.url.params))
        return _refusal(400, "unsupported_request", "This cursor is too old.")


def test_usage_agent_keeps_clouds_refusal_of_another_query(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    routes = _RefusingRoutes("honours")
    cloud(routes)

    code, output = _run(
        [
            "usage",
            "agent",
            "--application",
            "my-agent",
            "--cursor",
            "old",
            "--since",
            "2026-11-03T00:00:00Z",
            "--json",
        ],
        capsys,
    )

    assert code != 0
    assert output["error"]["code"] == "unsupported_request"
    assert "too old" in output["error"]["message"]
    # Once with the window, then once without it, as for a Cloud older than the window.
    assert [sorted(query) for query in routes.queries] == [
        ["cursor", "since"],
        ["cursor"],
    ]


def test_usage_agent_prints_one_page_as_text(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", "/v1/gateway/agents/my-agent/usage"): httpx.Response(
                200, json=_usage_page([_usage("r1", "2026-11-01T00:00:00Z")], "b" * 64)
            ),
        }
    )

    assert main(["cloud", "gateway", "usage", "agent", "--application", "my-agent"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["REQUESTED", "REQUEST", "MODEL", "STATUS", "COST"]
    assert "Total so far: 1 settled requests, $0.000000003" in lines
    assert lines[-1] == f"More: --cursor {'b' * 64}"


def test_usage_request_and_model_status_read_their_routes(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", "/v1/gateway/requests/req_1/evidence"): httpx.Response(200, json={"a": 1}),
            ("GET", "/v1/gateway/agents/my-agent/replicas?limit=5"): httpx.Response(
                200, json={"items": []}
            ),
        }
    )

    code, output = _run(["usage", "request", "req_1", "--evidence"], capsys)
    assert (code, output["result"]) == (0, {"a": 1})
    code, output = _run(["models", "status", "--application", "my-agent", "--limit", "5"], capsys)
    assert (code, output["operation"]) == (0, "gateway.models.status")
    assert len(fake.requests) == 3


def test_usage_month_reads_the_organizations_monthly_report(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {
        "month": "2026-10",
        "organization_id": "org_1",
        "currency": "USD",
        "rows": [{"model_id": "claude-sonnet", "requests": 3, "cost_usd": "0.42"}],
        "total": {"requests": 3, "cost_nano_usd": 420_000_000, "cost_usd": "0.42"},
        "reconciliation": "not_verified",
        "scope": "gateway_requests",
    }
    fake = cloud({("GET", "/v1/billing/usage?month=2026-10"): httpx.Response(200, json=report)})

    code, output = _run(["usage", "month", "2026-10"], capsys)

    assert (code, output["operation"], output["result"]) == (0, "gateway.usage.month", report)
    # Billing's report: nothing asks whether Gateway management is served.
    assert [request.url.raw_path.decode() for request in fake.requests] == [
        "/v1/billing/usage?month=2026-10"
    ]


def test_usage_month_defaults_to_the_current_utc_month(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    from datetime import UTC, datetime

    month = datetime.now(UTC).strftime("%Y-%m")
    fake = cloud(
        {("GET", f"/v1/billing/usage?month={month}"): httpx.Response(200, json={"rows": []})}
    )

    code, output = _run(["usage", "month"], capsys)

    assert code == 0, output
    assert len(fake.requests) == 1


def test_usage_month_refuses_a_month_that_is_not_yyyy_mm(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["usage", "month", "2026-13"], capsys)

    assert code != 0
    assert output["error"]["category"] == "invalid_input"
    assert "YYYY-MM" in output["error"]["message"]
    assert fake.requests == []


def test_usage_month_reports_cloud_without_monthly_usage(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", "/v1/billing/usage?month=2026-10"): httpx.Response(
                503,
                json={
                    "detail": {
                        "code": "billing_usage_unavailable",
                        "message": "Monthly Gateway usage is not configured on this installation.",
                    }
                },
            ),
        }
    )

    code, output = _run(["usage", "month", "2026-10"], capsys)

    assert code != 0
    assert output["error"]["code"] == "billing_usage_unavailable"
    assert "not configured" in output["error"]["message"]


class _EmptyPageRoutes(_UsageRoutes):
    """A Cloud whose page is empty with more after it, as a page can be."""

    def page(self, request: httpx.Request) -> httpx.Response:
        self.queries.append(dict(request.url.params))
        return httpx.Response(200, json=_usage_page([], "c" * 64))


def test_usage_pages_that_repeat_a_cursor_stop_with_an_error(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    routes = _EmptyPageRoutes("honours")
    cloud(routes)

    code, output = _run(["usage", "agent", "--application", "my-agent", "--all", "--json"], capsys)

    assert (code, output["error"]["category"]) == (2, "api_response_invalid")
    assert "repeat a cursor" in output["error"]["message"]
    assert len(routes.queries) == 2


def test_usage_one_page_says_more_remain(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(_EmptyPageRoutes("honours"))

    assert main(["cloud", "gateway", "usage", "agent", "--application", "my-agent"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "Total so far: 0 settled requests, $0.00" in lines
    assert lines[-1] == f"More: --cursor {'c' * 64}"


_SUMMARY = "/v1/gateway/agents/my-agent/usage/summary"


def _summary(month: str = "2026-10", *, complete: bool = True) -> dict[str, Any]:
    return {
        "organization_id": "org_1",
        "agent_id": "my-agent",
        "month": month,
        "requests": 3,
        "customer_cost_nano_usd": 420_000_000,
        "currency": "USD",
        "by_day": [
            {"day": "2026-10-02", "requests": 1, "customer_cost_nano_usd": 20_000_000},
            {"day": "2026-10-05", "requests": 2, "customer_cost_nano_usd": 400_000_000},
        ],
        "by_model": [
            {"model_id": "claude-haiku", "requests": 3, "customer_cost_nano_usd": 420_000_000}
        ],
        "complete": complete,
    }


def test_usage_agent_month_reads_the_agents_month_summary(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_SUMMARY}?month=2026-10"): httpx.Response(200, json=_summary()),
        }
    )

    code, output = _run(
        ["usage", "agent-month", "--application", "my-agent", "2026-10", "--json"], capsys
    )

    assert (code, output["operation"], output["result"]) == (
        0,
        "gateway.usage.agent-month",
        _summary(),
    )
    assert fake.requests[-1].url.raw_path.decode() == f"{_SUMMARY}?month=2026-10"

    arguments = ["cloud", "gateway", "usage", "agent-month", "--application", "my-agent"]
    assert main([*arguments, "2026-10"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Agent my-agent, 2026-10 (UTC): 3 settled requests, $0.42"
    assert not any(line.startswith("Partial") for line in lines)
    assert lines[2].split() == ["DAY", "REQUESTS", "COST"]
    assert lines[3].split() == ["2026-10-02", "1", "$0.02"]
    assert ["MODEL", "REQUESTS", "COST"] in [line.split() for line in lines]
    assert lines[-1].split() == ["claude-haiku", "3", "$0.42"]
    assert len(fake.requests) == 4


def test_usage_agent_month_defaults_to_the_current_utc_month(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    from datetime import UTC, datetime

    month = datetime.now(UTC).strftime("%Y-%m")
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_SUMMARY}?month={month}"): httpx.Response(200, json=_summary(month)),
        }
    )

    code, output = _run(["usage", "agent-month", "--application", "my-agent", "--json"], capsys)

    assert code == 0, output
    assert output["result"]["month"] == month
    assert len(fake.requests) == 2


def test_usage_agent_month_refuses_a_month_that_is_not_yyyy_mm(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["usage", "agent-month", "--application", "my-agent", "2026-13"], capsys)

    assert code != 0
    assert output["error"]["category"] == "invalid_input"
    assert "YYYY-MM" in output["error"]["message"]
    assert fake.requests == []


def test_usage_agent_month_says_when_the_summary_is_partial(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_SUMMARY}?month=2026-10"): httpx.Response(
                200, json=_summary(complete=False)
            ),
        }
    )

    arguments = ["cloud", "gateway", "usage", "agent-month", "--application", "my-agent"]
    assert main([*arguments, "2026-10"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("Partial: the Agent has more settled requests this month")


@pytest.mark.parametrize(
    ("identity", "category"),
    [
        (_IDENTITY, "gateway_usage_summary_unavailable"),
        ({**_IDENTITY, "gateway_keys_available": False}, "gateway_management_off"),
        ({"organization_id": "org_1"}, "gateway_management_unavailable"),
    ],
)
def test_usage_agent_month_on_an_install_without_the_summary_says_so(
    cloud, capsys: pytest.CaptureFixture[str], identity: dict[str, Any], category: str
) -> None:
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_SUMMARY}?month=2026-10"): httpx.Response(404, json={"detail": "Not Found"}),
            ("GET", _ME): httpx.Response(200, json=identity),
        }
    )

    code, output = _run(["usage", "agent-month", "--application", "my-agent", "2026-10"], capsys)

    assert code == 2
    assert output["error"]["category"] == category
    assert "HTTP 404" not in output["error"]["message"]


def test_usage_agent_month_keeps_clouds_refusal_for_an_agent_it_wont_show(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_SUMMARY}?month=2026-10"): _refusal(
                403, "forbidden", "The requested inference operation is not permitted."
            ),
        }
    )

    code, output = _run(["usage", "agent-month", "--application", "my-agent", "2026-10"], capsys)

    assert code != 0
    assert output["error"]["code"] == "forbidden"
    assert "Organization admin" in output["error"]["message"]


def test_an_amount_has_no_ceiling_of_the_clis_own() -> None:
    from cayu.cli._cloud_gateway_amounts import dollars_to_nano

    assert dollars_to_nano("123456789012.5") == 123456789012_500_000_000
    for amount in ("abc", "-1", "1.0000000001", "01"):
        with pytest.raises(argparse.ArgumentTypeError):
            dollars_to_nano(amount)


def test_create_sends_many_models_and_a_long_expiry_and_shows_clouds_refusal(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"detail": [{"loc": ["body", "allowed_models"], "msg": "Too many", "type": "x"}]}
    fake = cloud(
        {
            **_PERSONAL_ROUTES,
            ("POST", _KEYS): httpx.Response(422, json=refusal),
        }
    )
    models = [item for index in range(300) for item in ("--model", f"model-{index}")]

    code, output = _run(
        [
            "keys",
            "create",
            "--name",
            "n",
            *models,
            "--expires",
            "999999d",
            "--personal",
            "--lifetime-cap",
            "1",
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["message"].endswith("(allowed_models): Too many")
    assert len(_body(fake.requests[-1])["allowed_models"]) == 300


@pytest.mark.parametrize("expires", ["0d", "-1h", "10x", "9999999999d"])
def test_create_refuses_an_expiry_it_cant_write(
    expires: str, cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(
        ["keys", "create", "--name", "n", "--model", "m", "--expires", expires], capsys
    )

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert fake.requests == []


def test_page_size_is_sent_as_given_and_help_states_no_bound(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", f"{_KEYS}?limit=5000"): httpx.Response(200, json={"items": []})})

    code, _ = _run(["keys", "list", "--limit", "5000", "--json"], capsys)
    assert code == 0 and fake.requests[-1].url.params["limit"] == "5000"

    with pytest.raises(SystemExit):
        main(["cloud", "gateway", "keys", "list", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Cayu Cloud decides when it is left out" in help_text
    assert "1 to 100" not in help_text


# Discovery


_PUBLIC = "gateway_public_base_url"


_HOST_250 = ".".join(["a" * 49] * 5) + "b"


@pytest.mark.parametrize(
    ("answer", "state", "origin"),
    [
        ({}, "unavailable", None),
        ({_PUBLIC: None}, "disabled", None),
        ({_PUBLIC: "https://gateway.example.com"}, "configured", "https://gateway.example.com"),
        ({_PUBLIC: "http://gateway.example.com"}, "invalid", None),
        ({_PUBLIC: "https://gateway.example.com/v1"}, "invalid", None),
        ({_PUBLIC: "https://gateway.example.com:8443"}, "invalid", None),
        ({_PUBLIC: "https://Gateway.Example.com"}, "invalid", None),
        ({_PUBLIC: "https://user@gateway.example.com"}, "invalid", None),
        ({_PUBLIC: 7}, "invalid", None),
        # The host is at most 253 characters, whatever the scheme adds.
        ({_PUBLIC: f"https://{_HOST_250}"}, "configured", f"https://{_HOST_250}"),
        ({_PUBLIC: f"https://{_HOST_250}abcd"}, "invalid", None),
    ],
)
def test_whoami_says_where_the_gateway_is_called_from_outside_without_guessing(
    cloud,
    capsys: pytest.CaptureFixture[str],
    answer: dict[str, object],
    state: str,
    origin: str | None,
) -> None:
    identity = {**_IDENTITY, "authentication": "workos", _PERSONAL: True, **answer}
    fake = cloud({("GET", _ME): httpx.Response(200, json=identity)})

    assert main(["cloud", "whoami"]) == 0

    output = json.loads(capsys.readouterr().out)
    # Cloud's own answer is printed as it was.
    assert output["result"] == identity
    assert output["gateway"] == {
        "public_base_url_state": state,
        "public_base_url": origin,
        "openai_base_url": None if origin is None else f"{origin}/v1",
        "personal_keys": "available",
        "personal_key_limits": False,
    }
    # Discovery reads Cloud only; the login's token goes nowhere else.
    assert [str(request.url) for request in fake.requests] == ["https://cloud.example/v1/me"]


@pytest.mark.parametrize(
    ("answer", "limits"),
    [
        ({}, False),
        ({"gateway_personal_key_limits": False}, False),
        ({"gateway_personal_key_limits": True}, True),
    ],
    ids=["older cloud", "limits off", "limits on"],
)
def test_whoami_says_whether_cloud_enforces_personal_key_limits(
    cloud, capsys: pytest.CaptureFixture[str], answer: dict[str, object], limits: bool
) -> None:
    cloud({("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: True, **answer})})

    assert main(["cloud", "whoami"]) == 0

    assert json.loads(capsys.readouterr().out)["gateway"]["personal_key_limits"] is limits


@pytest.mark.parametrize(
    ("answer", "personal"),
    [
        ({"authentication": "workos", _PERSONAL: False}, "unavailable"),
        ({"authentication": "workos"}, "unknown"),
        ({"authentication": "api_key", _PERSONAL: True}, "needs_sign_in"),
    ],
)
def test_whoami_keeps_personal_keys_apart_from_the_public_address(
    cloud, capsys: pytest.CaptureFixture[str], answer: dict[str, object], personal: str
) -> None:
    identity = {**_IDENTITY, **answer, _PUBLIC: "https://gateway.example.com"}
    cloud({("GET", _ME): httpx.Response(200, json=identity)})

    assert main(["cloud", "whoami"]) == 0

    gateway = json.loads(capsys.readouterr().out)["gateway"]
    assert (gateway["public_base_url_state"], gateway["personal_keys"]) == (
        "configured",
        personal,
    )


def test_an_unexpected_failure_asking_for_a_key_leaves_no_key_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def unexpected(_request: httpx.Request) -> httpx.Response:
        raise RuntimeError("unexpected")

    cloud({("POST", _KEYS): unexpected})
    create = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]

    with pytest.raises(RuntimeError):
        main(["cloud", "gateway", *create, "--key-file", str(tmp_path / "gateway-token")])

    assert _key_files(tmp_path) == []


def test_an_issued_key_without_its_token_is_revoked(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": ""}),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )

    code, output = _run(
        ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"], capsys
    )

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"
    assert "Key key1 was revoked" in output["error"]["message"]
    assert fake.requests[-1].url.path == f"{_KEYS}/key1/revoke"


def test_a_rotated_key_whose_token_cannot_be_written_is_not_revoked(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli import _cloud_gateway

    def full(_descriptor: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_cloud_gateway.os, "fsync", full)
    fake = cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/rotate"): httpx.Response(
                200, json={"key": _key(key_id="key2"), "secret": _TOKEN}
            ),
        }
    )

    code, output = _run(
        ["keys", "rotate", "key1", "--key-file", str(tmp_path / "gateway-token")], capsys
    )

    assert code == 2
    assert "Rotate key key2 again" in output["error"]["message"]
    assert all(not r.url.path.endswith("/revoke") for r in fake.requests)


def test_a_key_file_name_its_folder_refuses_revokes_a_new_key(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )
    create = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]

    code, output = _run([*create, "--key-file", str(tmp_path / ("t" * 300))], capsys)

    assert code == 2
    assert "Key key1 was revoked" in output["error"]["message"]
    assert [r.url.path for r in fake.requests].count(f"{_KEYS}/key1/revoke") == 1
    assert list(tmp_path.iterdir()) == []


def test_a_rotated_key_whose_file_name_is_refused_keeps_its_token_in_the_partial_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(
        {
            ("GET", f"{_KEYS}/key1"): httpx.Response(200, json=_key()),
            ("POST", f"{_KEYS}/key1/rotate"): httpx.Response(
                200, json={"key": _key(key_id="key2"), "secret": _TOKEN}
            ),
        }
    )

    code, output = _run(
        ["keys", "rotate", "key1", "--key-file", str(tmp_path / ("t" * 300))], capsys
    )

    assert code == 2
    (partial,) = tmp_path.iterdir()
    assert partial.name.endswith(".partial")
    assert partial.read_text() == _TOKEN + "\n"
    assert partial.stat().st_mode & 0o777 == 0o600
    assert f"the new token is in {partial}" in output["error"]["message"]
    assert all(not r.url.path.endswith("/revoke") for r in fake.requests)


def test_a_cleanup_that_fails_still_revokes_the_new_key(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli._cloud_gateway import PendingPrivateFile

    def stuck(_self: PendingPrivateFile) -> None:
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(PendingPrivateFile, "discard", stuck)
    fake = cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": ""}),
            ("POST", f"{_KEYS}/key1/revoke"): httpx.Response(200, json=_key(revoked=True)),
        }
    )
    create = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]

    code, output = _run([*create, "--key-file", str(tmp_path / "gateway-token")], capsys)

    assert code == 2
    assert "Key key1 was revoked" in output["error"]["message"]
    assert [r.url.path for r in fake.requests].count(f"{_KEYS}/key1/revoke") == 1


def test_an_interrupted_revoke_still_names_the_issued_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(_request: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt

    cloud(
        {
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": ""}),
            ("POST", f"{_KEYS}/key1/revoke"): interrupted,
        }
    )

    with pytest.raises(KeyboardInterrupt):
        main(
            ["cloud", "gateway", "keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]
        )

    assert "keys revoke key1" in capsys.readouterr().err


def test_a_partial_key_file_that_cannot_be_removed_still_delivers_the_token(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unlink = Path.unlink

    def stuck(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".partial"):
            raise OSError(1, "Operation not permitted")
        unlink(self, missing_ok=missing_ok)

    fake = cloud({("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN})})
    key_file = tmp_path / "gateway-token"
    create = ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d"]
    monkeypatch.setattr(Path, "unlink", stuck)

    code, output = _run([*create, "--key-file", str(key_file)], capsys)

    assert code == 0, output
    assert key_file.read_text() == _TOKEN + "\n"
    assert all(not r.url.path.endswith("/revoke") for r in fake.requests)


def test_a_time_past_what_utc_holds_is_refused_as_an_argument() -> None:
    from cayu.cli._cloud_gateway import instant

    with pytest.raises(argparse.ArgumentTypeError, match="with its offset"):
        instant("9999-12-31T23:59:59-01:00")


def test_provider_preview_uses_the_gateways_order(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = {
        "schema_version": 1,
        "revision": 2,
        "models": {"example/model": ["bedrock-role", "cayu"]},
    }
    cloud({("POST", "/v1/gateway/policies/preview-providers"): httpx.Response(200, json=plan)})
    assert main(["cloud", "gateway", "models", "providers"]) == 0
    assert "Bedrock, then Cayu" in capsys.readouterr().out


@pytest.mark.parametrize(
    "action", ["fallback", "on", "pin", "auto", "stale", "ignored-pin", "ignored-fallback"]
)
def test_provider_settings_preserve_the_other_controls_and_verify_the_write(
    cloud, capsys: pytest.CaptureFixture[str], action: str
) -> None:
    rules = [{"provider": "openai", "enabled": False, "disabled_models": ["other/model"]}]
    pin = {"agent_id": "my-agent", "model": "example/model", "provider": "openai"}
    old = {"revision": 3, "rules": rules, "pins": [pin]}
    new = {**old, "revision": 4}
    switch = action in ("fallback", "on", "stale", "ignored-fallback")
    if switch:
        command = ["fallback", "openai", "on" if action == "on" else "off"]
        if action == "on":
            old["rules"] = [{**rules[0], "fallback_to_cayu": False}]
        elif action != "ignored-fallback":
            new["rules"] = [{**rules[0], "fallback_to_cayu": False}]
    else:
        command = [
            "pin",
            "--application",
            "my-agent",
            "--model",
            "example/model",
            "--provider",
            "auto" if action == "auto" else "cayu",
        ]
        if action == "auto":
            del new["pins"]
        elif action != "ignored-pin":
            new["pins"] = [{**pin, "provider": "cayu"}]
    reads = iter([old, old if action == "stale" else new])

    if switch:
        endpoint = "set-fallback"
        choice = {"provider": "openai", "fallback_to_cayu": action == "on"}
    else:
        endpoint = "set-pin"
        choice = {**pin, "provider": None if action == "auto" else "cayu"}

    def save(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"expected_revision": 3, **choice}
        return httpx.Response(200, json=new)

    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", "/v1/gateway/policies/providers"): lambda _: httpx.Response(
                200, json=next(reads)
            ),
            ("POST", f"/v1/gateway/policies/{endpoint}"): save,
        }
    )
    code, output = _run(["models", *command], capsys)
    if action == "stale" or action.startswith("ignored-"):
        assert code == 2 and "Could not confirm" in output["error"]["message"]
    else:
        assert code == 0, output
        assert output["result"] == new


_PROVIDERS_READ = "/v1/gateway/policies/providers"
_PIN = ["pin", "--application", "my-agent", "--model", "example/model", "--provider"]
_PIN_ANTHROPIC = [*_PIN, "anthropic"]


@pytest.mark.parametrize("command", [["fallback", "anthropic", "off"], _PIN_ANTHROPIC])
def test_provider_settings_send_a_provider_this_cli_does_not_list(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    pinning = command[0] == "pin"
    old = {"revision": 3, "rules": [], "pins": []}
    if pinning:
        choice = {"agent_id": "my-agent", "model": "example/model", "provider": "anthropic"}
        new = {**old, "revision": 4, "pins": [choice]}
    else:
        choice = {"provider": "anthropic", "fallback_to_cayu": False}
        new = {**old, "revision": 4, "rules": [choice]}
    reads = iter([old, new])
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _PROVIDERS_READ): lambda _: httpx.Response(200, json=next(reads)),
            ("POST", f"/v1/gateway/policies/set-{command[0]}"): httpx.Response(200, json=new),
        }
    )

    code, output = _run(["models", *command, "--json"], capsys)

    assert code == 0, output
    sent = next(r for r in fake.requests if r.url.path.endswith(f"/set-{command[0]}"))
    assert _body(sent) == {"expected_revision": 3, **choice}


@pytest.mark.parametrize("command", [["fallback", "anthropic", "on"], _PIN_ANTHROPIC])
def test_clouds_refusal_of_a_provider_keeps_its_code_and_names_the_provider(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _PROVIDERS_READ): httpx.Response(
                200, json={"revision": 3, "rules": [], "pins": []}
            ),
            ("POST", f"/v1/gateway/policies/set-{command[0]}"): _refusal(
                400, "unsupported_request", "The request is not supported by this route."
            ),
        }
    )

    code, output = _run(["models", *command, "--json"], capsys)

    assert code == 2
    assert output["error"]["code"] == "unsupported_request"
    message = output["error"]["message"]
    assert "not supported by this route" in message
    assert "refused provider anthropic, and nothing was changed" in message


@pytest.mark.parametrize("provider", ["", "OpenAI", "-openai", "open_ai", "openai "])
def test_provider_settings_refuse_a_malformed_provider_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str], provider: str
) -> None:
    fake = cloud({})

    for command in (
        ["fallback", provider, "on"],
        ["pin", "--application", "my-agent", "--model", "m", "--provider", provider],
    ):
        code, output = _run(["models", *command, "--json"], capsys)
        assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert fake.requests == []


@pytest.mark.parametrize(
    ("provider", "status", "code", "message"),
    [
        (
            "openai",
            400,
            "unsupported_request",
            "The request is not supported by this route. Refused: Choose a model listed for "
            "that provider in the Gateway catalog.",
        ),
        ("auto", 400, "unsupported_request", "The request is not supported by this route."),
        ("openai", 409, "outcome_unknown", "Read the providers before trying again."),
        ("openai", 403, "forbidden", "Forbidden."),
    ],
    ids=["reasoned", "auto", "conflict", "forbidden"],
)
def test_a_pin_refusal_cloud_explains_or_that_names_no_provider_keeps_its_message(
    cloud, capsys: pytest.CaptureFixture[str], provider: str, status: int, code: str, message: str
) -> None:
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _PROVIDERS_READ): httpx.Response(
                200, json={"revision": 3, "rules": [], "pins": []}
            ),
            ("POST", "/v1/gateway/policies/set-pin"): _refusal(status, code, message),
        }
    )

    exit_code, output = _run(["models", *_PIN, provider, "--json"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert "refused provider" not in output["error"]["message"]
    if code != "forbidden":
        # The CLI words a bare `forbidden` itself; every other message is Cloud's own.
        assert output["error"]["message"].endswith(message)


def test_a_pin_to_cayu_the_plan_leaves_out_names_the_plan_not_admin_rights(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    said = (
        "This Organization's plan doesn't include Cayu's models; add the Organization's own "
        "model provider, or ask the install's operator to change its plan."
    )
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _PROVIDERS_READ): httpx.Response(
                200, json={"revision": 3, "rules": [], "pins": []}
            ),
            ("POST", "/v1/gateway/policies/set-pin"): _refusal(
                403, "cayu_models_not_in_plan", said, request_id="policy-management"
            ),
        }
    )

    exit_code, output = _run(["models", *_PIN, "cayu", "--json"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == "cayu_models_not_in_plan"
    message = output["error"]["message"]
    assert said in message
    assert "`cayu cloud gateway providers add KIND` and pin the Agent to it." in message
    assert "Only an Organization admin manages" not in message


@pytest.mark.parametrize("provider", ["cayu", "auto"])
def test_fallback_refuses_a_provider_with_no_backup_switch_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str], provider: str
) -> None:
    fake = cloud({})

    code, output = _run(["models", "fallback", provider, "off", "--json"], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert f"{provider} has no backup switch" in output["error"]["message"]
    assert fake.requests == []
