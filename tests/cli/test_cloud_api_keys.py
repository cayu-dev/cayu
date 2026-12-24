"""`cayu cloud api-keys create|list|revoke` over Cloud's Organization API key routes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, _cloud_api_keys, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_KEYS = "/v1/organization/api-keys"


def _key(**changes: object) -> dict[str, Any]:
    return {
        "id": "key_1",
        "tenant_id": "org_1",
        "name": "github-actions",
        "scopes": ["deploy", "read"],
        "scoped": True,
        "active": True,
        "created_at": "2026-10-31T12:00:00+00:00",
        **changes,
    }


_Answer = httpx.Response | Callable[[httpx.Request], httpx.Response]


class _Cloud:
    def __init__(self, routes: dict[tuple[str, str], _Answer]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes[(request.method, request.url.raw_path.decode())]
        return answer if isinstance(answer, httpx.Response) else answer(request)


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str], _Answer]], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

    def install(routes: dict[tuple[str, str], _Answer]) -> _Cloud:
        fake = _Cloud(routes)
        real_client = httpx.Client
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        return fake

    return install


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "api-keys", *arguments])
    return code, json.loads(capsys.readouterr().out)


def test_create_writes_a_private_key_file_and_sends_only_its_digest(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({("POST", _KEYS): httpx.Response(201, json=_key())})
    key_file = tmp_path / "ci-key"

    code, output = _run(
        ["create", "--name", "github-actions", "--purpose", "ci", "--key-file", str(key_file)],
        capsys,
    )

    assert code == 0
    token = key_file.read_text().strip()
    assert token.startswith("cayu_")
    assert key_file.stat().st_mode & 0o777 == 0o600
    (request,) = fake.requests
    assert json.loads(request.content) == {
        "name": "github-actions",
        "purpose": "ci",
        "api_key_digest": hashlib.sha256(token.encode()).hexdigest(),
    }
    assert request.headers["authorization"] == "Bearer login-token"
    assert output["operation"] == "api-keys.create"
    assert output["result"]["id"] == "key_1"
    assert output["result"]["key_file"] == str(key_file)
    printed = json.dumps(output)
    assert token not in printed
    assert hashlib.sha256(token.encode()).hexdigest() not in printed


def test_create_names_scopes_instead_of_a_purpose(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({("POST", _KEYS): httpx.Response(201, json=_key(scopes=["read"]))})

    code, _ = _run(
        [
            "create",
            "--name",
            "reader",
            "--scope",
            "read",
            "--scope",
            "report",
            "--key-file",
            str(tmp_path / "reader-key"),
        ],
        capsys,
    )

    assert code == 0
    body = json.loads(fake.requests[0].content)
    assert body["scopes"] == ["read", "report"]
    assert "purpose" not in body


def test_create_refuses_an_existing_key_file_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({})
    key_file = tmp_path / "ci-key"
    key_file.write_text("keep me\n")

    code, output = _run(
        ["create", "--name", "ci", "--purpose", "ci", "--key-file", str(key_file)], capsys
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "already exists" in output["error"]["message"]
    assert key_file.read_text() == "keep me\n"
    assert fake.requests == []


def test_a_refused_create_removes_the_key_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cloud(
        {
            ("POST", _KEYS): httpx.Response(
                403,
                json={
                    "detail": {
                        "code": "admin_required",
                        "message": "Only an organization admin can do this.",
                    }
                },
            )
        }
    )
    key_file = tmp_path / "ci-key"

    code, output = _run(
        ["create", "--name", "ci", "--purpose", "ci", "--key-file", str(key_file)], capsys
    )

    assert code == 2
    assert output["ok"] is False
    assert not key_file.exists()


def _lost_answer(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("no answer", request=request)


@pytest.mark.parametrize(
    "answer",
    [_lost_answer, httpx.Response(500, json={"detail": "boom"}), httpx.Response(201, text="{")],
    ids=["lost", "server-error", "unreadable"],
)
def test_a_create_whose_answer_may_follow_a_kept_key_keeps_the_key_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, answer: _Answer
) -> None:
    stored: list[str] = []

    def route(request: httpx.Request) -> httpx.Response:
        # Cloud keeps the digest before its answer goes missing.
        stored.append(json.loads(request.content)["api_key_digest"])
        return answer if isinstance(answer, httpx.Response) else answer(request)

    cloud({("POST", _KEYS): route})
    key_file = tmp_path / "ci-key"

    code, output = _run(
        ["create", "--name", "ci", "--purpose", "ci", "--key-file", str(key_file)], capsys
    )

    assert code == 2
    token = key_file.read_text().strip()
    assert stored == [hashlib.sha256(token.encode()).hexdigest()]
    assert "--retry" in output["error"]["message"]
    assert token not in json.dumps(output)


def test_retry_sends_the_kept_key_again(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({("POST", _KEYS): httpx.Response(201, json=_key())})
    key_file = tmp_path / "ci-key"
    key_file.write_text("cayu_kept-token\n")

    code, output = _run(
        ["create", "--name", "ci", "--purpose", "ci", "--key-file", str(key_file), "--retry"],
        capsys,
    )

    assert code == 0
    assert json.loads(fake.requests[0].content)["api_key_digest"] == (
        hashlib.sha256(b"cayu_kept-token").hexdigest()
    )
    assert output["result"]["id"] == "key_1"
    assert key_file.read_text() == "cayu_kept-token\n"


def test_a_refused_retry_keeps_the_key_file_and_a_bad_one_is_refused(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({("POST", _KEYS): httpx.Response(409, json={"detail": {"code": "x"}})})
    key_file = tmp_path / "ci-key"
    key_file.write_text("cayu_kept-token\n")
    retry = ["create", "--name", "ci", "--purpose", "ci", "--key-file", str(key_file), "--retry"]

    code, _ = _run(retry, capsys)
    assert code == 2
    assert key_file.exists()

    key_file.write_text("not a key\n")
    code, output = _run(retry, capsys)
    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert len(fake.requests) == 1


def test_create_sends_the_sandboxes_scope(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({("POST", _KEYS): httpx.Response(201, json=_key(scopes=["read", "sandboxes"]))})
    key_file = ["--key-file", str(tmp_path / "key")]

    code, output = _run(
        ["create", "--name", "check", "--scope", "sandboxes", "--scope", "read", *key_file],
        capsys,
    )

    assert code == 0
    assert json.loads(fake.requests[0].content)["scopes"] == ["read", "sandboxes"]
    assert output["result"]["scopes"] == ["read", "sandboxes"]


def test_create_shows_clouds_refusal_of_a_scope_it_does_not_know(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    message = "Unknown API key scope raed; choose from deploy, read."
    refusal = {"detail": {"code": "api_key_invalid", "message": message}}
    fake = cloud({("POST", _KEYS): httpx.Response(422, json=refusal)})
    key_file = tmp_path / "key"

    code, output = _run(
        ["create", "--name", "check", "--scope", "raed", "--key-file", str(key_file)], capsys
    )

    assert code != 0
    assert json.loads(fake.requests[0].content)["scopes"] == ["raed"]
    assert message in output["error"]["message"]
    # Cloud created no key, so its file goes.
    assert not key_file.exists()


def test_create_needs_a_purpose_or_scopes_not_both(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({})
    key_file = tmp_path / "k"
    for use in ([], ["--purpose", "ci", "--scope", "read"]):
        code, output = _run(["create", "--name", "ci", *use, "--key-file", str(key_file)], capsys)
        assert code == 2
        assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []
    assert not key_file.exists()


@pytest.mark.parametrize(
    ("expires_at", "sent"),
    [
        ("2027-01-31", "2027-01-31"),
        ("2027-01-31T18:00:00Z", "2027-01-31T18:00:00+00:00"),
        ("20270131", "2027-01-31"),
        ("2027-W05-1", "2027-02-01"),
        ("2027-01-31T18:00:00,5+06:00", "2027-01-31T18:00:00.500000+06:00"),
    ],
)
def test_create_sends_an_expiry(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, expires_at: str, sent: str
) -> None:
    fake = cloud({("POST", _KEYS): httpx.Response(201, json=_key())})

    code, _ = _run(
        [
            "create",
            "--name",
            "ci",
            "--purpose",
            "ci",
            "--key-file",
            str(tmp_path / "ci-key"),
            "--expires-at",
            expires_at,
        ],
        capsys,
    )

    assert code == 0
    assert json.loads(fake.requests[0].content)["expires_at"] == sent


@pytest.mark.parametrize(
    "expires_at", ["next week", "2027-01-31T18:00:00", "2027-13-01", "9999-12-31"]
)
def test_create_refuses_a_malformed_expiry_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, expires_at: str
) -> None:
    fake = cloud({})
    key_file = tmp_path / "ci-key"

    code, output = _run(
        [
            "create",
            "--name",
            "ci",
            "--purpose",
            "ci",
            "--key-file",
            str(key_file),
            "--expires-at",
            expires_at,
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "--expires-at" in output["error"]["message"]
    assert fake.requests == []
    assert not key_file.exists()


@pytest.mark.parametrize(
    ("code_name", "message", "shown"),
    [
        (
            "api_key_expiry_held",
            "Cloud sets an API key's expiry from its next release.",
            "doesn't allow key expiries yet",
        ),
        (
            "api_key_invalid",
            "An API key's expiry must be in the future.",
            "An API key's expiry must be in the future.",
        ),
    ],
)
def test_cloud_refusing_an_expiry_is_reported_cleanly(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    code_name: str,
    message: str,
    shown: str,
) -> None:
    cloud(
        {
            ("POST", _KEYS): httpx.Response(
                422, json={"detail": {"code": code_name, "message": message}}
            )
        }
    )
    key_file = tmp_path / "ci-key"

    code = main(
        [
            "cloud",
            "api-keys",
            "create",
            "--name",
            "ci",
            "--purpose",
            "ci",
            "--key-file",
            str(key_file),
            "--expires-at",
            "2027-01-31",
        ]
    )
    captured = capsys.readouterr()

    assert code == 2
    output = json.loads(captured.out)
    assert output["error"]["code"] == code_name
    assert shown in output["error"]["message"]
    assert "Traceback" not in captured.out + captured.err
    assert not key_file.exists()


def test_a_cloud_without_expiries_refuses_one_cleanly(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # A Cloud from before key expiries forbids the field it doesn't know.
    unknown = {
        "type": "extra_forbidden",
        "loc": ["body", "expires_at"],
        "msg": "Extra inputs are not permitted",
        "input": "2027-01-31",
    }
    cloud({("POST", _KEYS): httpx.Response(422, json={"detail": [unknown]})})
    key_file = tmp_path / "ci-key"

    code, output = _run(
        [
            "create",
            "--name",
            "ci",
            "--purpose",
            "ci",
            "--key-file",
            str(key_file),
            "--expires-at",
            "2027-01-31",
        ],
        capsys,
    )

    assert code != 0
    assert output["error"]["category"] == "api_key_expiry_unsupported"
    assert "doesn't know key expiries" in output["error"]["message"]
    assert not key_file.exists()


def test_list_and_revoke(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("GET", _KEYS): httpx.Response(200, json={"items": [_key()]}),
            ("DELETE", f"{_KEYS}/key_1"): httpx.Response(200, json=_key(active=False)),
        }
    )

    code, listed = _run(["list", "--json"], capsys)
    assert code == 0
    assert listed == {"ok": True, "operation": "api-keys.list", "result": {"items": [_key()]}}

    code, revoked = _run(["revoke", "key_1"], capsys)
    assert code == 0
    assert revoked["operation"] == "api-keys.revoke"
    assert revoked["result"]["active"] is False
    assert [request.method for request in fake.requests] == ["GET", "DELETE"]


def test_list_prints_a_table_with_issuer_expiry_last_use_and_state(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_cloud_api_keys, "_now", lambda: datetime(2026, 12, 17, tzinfo=UTC))
    cloud(
        {
            ("GET", _KEYS): httpx.Response(
                200,
                json={
                    "items": [
                        _key(
                            issued_by="user:user_1",
                            expires_at="2027-01-31T23:59:59.999999+00:00",
                            last_used_on="2026-12-01",
                        ),
                        _key(
                            id="key_2",
                            name="compass",
                            scopes=["read", "report"],
                            active=False,
                            issued_by="operator",
                            expires_at=None,
                            last_used_on=None,
                        ),
                    ]
                },
            )
        }
    )

    assert main(["cloud", "api-keys", "list"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "KEY    NAME            SCOPES        ISSUED BY    CREATED            EXPIRES            "
        "LAST USED   STATE",
        "key_1  github-actions  deploy, read  user:user_1  2026-10-31 12:00Z  2027-01-31 23:59Z  "
        "2026-12-01  active",
        "key_2  compass         read, report  operator     2026-10-31 12:00Z  never              "
        "never       revoked",
    ]


def test_list_shows_a_key_past_its_expiry_as_expired_unless_revoked(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_cloud_api_keys, "_now", lambda: datetime(2027, 2, 1, tzinfo=UTC))
    past = "2027-01-31T23:59:59Z"
    cloud(
        {
            ("GET", _KEYS): httpx.Response(
                200,
                json={
                    "items": [
                        _key(expires_at=past, last_used_on=None, issued_by="operator"),
                        _key(
                            id="key_2",
                            active=False,
                            expires_at=past,
                            last_used_on=None,
                            issued_by="operator",
                        ),
                        _key(
                            id="key_3",
                            expires_at="2027-02-01T00:00:01+00:00",
                            last_used_on=None,
                            issued_by="operator",
                        ),
                    ]
                },
            )
        }
    )

    assert main(["cloud", "api-keys", "list"]) == 0
    states = [row.split()[-1] for row in capsys.readouterr().out.splitlines()[1:]]
    assert states == ["expired", "revoked", "active"]


def test_list_shows_a_dash_for_what_an_older_cloud_does_not_send(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # A Cloud from before issuers, expiries and last use were recorded.
    cloud({("GET", _KEYS): httpx.Response(200, json={"items": [_key()]})})

    assert main(["cloud", "api-keys", "list"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "KEY    NAME            SCOPES        ISSUED BY  CREATED            EXPIRES  LAST USED  "
        "STATE",
        "key_1  github-actions  deploy, read  -          2026-10-31 12:00Z  -        -          "
        "active",
    ]


def test_list_shortens_a_long_name_and_escapes_control_characters(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _KEYS): httpx.Response(200, json={"items": [_key(name="a" * 99 + "\x1b")]})})

    assert main(["cloud", "api-keys", "list"]) == 0
    row = capsys.readouterr().out.splitlines()[1]
    assert row.startswith("key_1  " + "a" * 57 + "...  deploy, read")
    assert "\x1b" not in row


def test_list_says_when_there_are_no_keys(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _KEYS): httpx.Response(200, json={"items": []})})

    assert main(["cloud", "api-keys", "list"]) == 0
    assert capsys.readouterr().out == "No API keys.\n"
