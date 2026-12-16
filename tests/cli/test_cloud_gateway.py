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
            ("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: True}),
            ("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN}),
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
            "30d",
            "--personal",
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
        ["keys", "create", "--name", "n", "--model", "m", "--expires", "1d", "--personal"],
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
            ("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: True}),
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


def test_create_with_caps_needs_a_key_file(cloud, capsys: pytest.CaptureFixture[str]) -> None:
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
            "--cap",
            "monthly=25",
        ],
        capsys,
    )

    assert code == 2
    assert "--key-file" in output["error"]["message"]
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
            ("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: True}),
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
            ("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: True}),
            ("GET", _ALLOWANCE): httpx.Response(200, json={"delegation": None}),
        }
    )

    assert _run(["keys", "audit", "key1", "--cursor", "4"], capsys)[0] == 0
    code, output = _run(["keys", "allowance"], capsys)
    assert code == 0
    assert output["result"] == {"delegation": None}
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


def test_a_key_file_that_cannot_be_written_says_to_rotate(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli import _cloud_api_keys

    cloud({("POST", _KEYS): httpx.Response(201, json={"key": _key(), "secret": _TOKEN})})

    def full(descriptor: int, mode: str) -> Any:
        import os

        os.close(descriptor)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_cloud_api_keys.os, "fdopen", full)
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
    assert "rotate the key" in output["error"]["message"]
    assert _TOKEN not in json.dumps(output)
    assert not key_file.exists()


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
    assert "its operator turns on following the catalog" in message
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


def test_models_set_on_an_agent_inherits_the_catalog_its_organization_follows(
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
    assert change["rules"]["allowed_models"] == ["claude-haiku", "claude-opus", "claude-sonnet"]
    assert change["rules"]["default_model"] == "claude-haiku"


# Limits


def test_limits_set_keeps_other_periods_and_creates_an_agent_policy(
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
    assert change["rules"]["allowed_models"] == ["claude-sonnet", "claude-haiku"]
    assert change["rules"]["hard_limits"] == [
        {"schema_version": 1, "period": "weekly", "ceiling_nano_usd": 10_000_000_000}
    ]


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

    code, output = _run(["limits", "set", "--cap", "monthly=123456789012"], capsys)

    assert code == 2
    assert output["error"]["message"].endswith("(changes): Too large")
    (change,) = _body(fake.requests[-1])["changes"]
    assert change["rules"]["hard_limits"][0]["ceiling_nano_usd"] == 123456789012 * 10**9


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
    from cayu.cli._cloud_gateway import dollars_to_nano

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
            ("GET", _ME): httpx.Response(200, json={**_IDENTITY, _PERSONAL: True}),
            ("POST", _KEYS): httpx.Response(422, json=refusal),
        }
    )
    models = [item for index in range(300) for item in ("--model", f"model-{index}")]

    code, output = _run(
        ["keys", "create", "--name", "n", *models, "--expires", "999999d", "--personal"], capsys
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
