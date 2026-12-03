"""`cayu cloud login` on an install with its own identity provider: the CLI signs in through the
portal, and keeps Cloud's token in a file of its own that an older CLI reads as no login."""

from __future__ import annotations

import json
import stat
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from cayu.cli import _cloud_cli_sign_in as cli_sign_in
from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_auth import (
    CloudAuthCredentials,
    CloudAuthError,
    CloudAuthStore,
    DeviceAuthorization,
    WorkOSDeviceAuthClient,
)
from cayu.cli._cloud_cli_sign_in import CliSessionStore

# Fake values, built from pieces so none of them reads like a real credential.
_TOKEN = "".join(("cayu_cli_", "fake-", "session-", "value"))
_WORKOS_TOKEN = "".join(("workos-", "access-", "value"))
_DEVICE_CODE = "-".join(("device", "code", "for", "tests"))
_USER_CODE = "BCDF-GHJK"
_ENDED = "This CLI sign-in ended. Run `cayu cloud login` again."
_SESSION_ID = "cli_" + "0" * 32
_CLI_SIGN_IN = {
    "device_path": "/v1/auth/cli/device",
    "token_path": "/v1/auth/cli/token",
    "logout_path": "/v1/auth/cli/logout",
}
_IDENTITY = {
    "authentication": "oidc",
    "organization_id": "org_test",
    "role": "member",
    "user_id": "user_test",
}


@dataclass
class FakeCloud:
    """An install with its own identity provider, answering the CLI's sign-in."""

    portal_config: dict[str, Any] = field(
        default_factory=lambda: {"authentication": "oidc", "cli_sign_in": _CLI_SIGN_IN}
    )
    token_answers: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    logout_status: int = 204
    me_status: int = 200
    #: Who signs people in, as `/v1/me` names it for the portal sign-in's token.
    identity_provider: str = "oidc"
    requests: list[tuple[str, str, str | None]] = field(default_factory=list)
    bodies: list[dict[str, Any]] = field(default_factory=list)
    url: str = ""


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in (
        "CAYU_CLOUD_API_KEY",
        "CAYU_CLOUD_API_KEY_FILE",
        "CAYU_CLOUD_API_URL",
        "CAYU_CLOUD_AUTH",
        "CAYU_CLOUD_CONTEXT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cayu-cloud" / "config.json"))
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", "https://cloud.example.test")
    monkeypatch.setattr(cloud_cli, "device_name", lambda: "test-laptop")
    return tmp_path / "cayu-cloud"


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeCloud]:
    fake = FakeCloud()

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, status_code: int, payload: dict[str, Any] | None) -> None:
            encoded = b"" if payload is None else json.dumps(payload).encode()
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            fake.requests.append(("GET", self.path, self.headers.get("Authorization")))
            if self.path == "/v1/portal-config":
                self._answer(200, fake.portal_config)
            elif self.path == "/v1/me":
                if fake.me_status == 401:
                    self._answer(401, {"detail": _ENDED})
                elif fake.me_status != 200:
                    self._answer(fake.me_status, {"detail": "Unavailable."})
                elif self.headers.get("Authorization") == f"Bearer {_TOKEN}":
                    self._answer(200, {**_IDENTITY, "authentication": fake.identity_provider})
                elif self.headers.get("Authorization") == f"Bearer {_WORKOS_TOKEN}":
                    self._answer(200, {**_IDENTITY, "authentication": "workos"})
                else:
                    self._answer(401, {"detail": "Run `cayu cloud login` again."})
            else:
                self._answer(404, {"detail": "Not Found"})

        def do_POST(self) -> None:
            fake.requests.append(("POST", self.path, self.headers.get("Authorization")))
            length = int(self.headers.get("Content-Length", "0"))
            fake.bodies.append(json.loads(self.rfile.read(length) or b"{}"))
            if self.path == _CLI_SIGN_IN["device_path"]:
                self._answer(
                    200,
                    {
                        "device_code": _DEVICE_CODE,
                        "user_code": _USER_CODE,
                        "verification_uri": f"{fake.url}/cli",
                        "expires_in": 600,
                        "interval": 5,
                    },
                )
            elif self.path == _CLI_SIGN_IN["token_path"]:
                self._answer(*fake.token_answers.pop(0))
            elif self.path == _CLI_SIGN_IN["logout_path"]:
                self._answer(fake.logout_status, None)
            else:
                self._answer(404, {"detail": "Not Found"})

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    fake.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield fake
    finally:
        server.shutdown()
        thread.join()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []
    monkeypatch.setattr(cli_sign_in.time, "sleep", waited.append)
    return waited


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    opened: list[str] = []
    monkeypatch.setattr(cloud_cli.webbrowser, "open", opened.append)
    return opened


def _approved() -> tuple[int, dict[str, Any]]:
    return (
        200,
        {
            "access_token": _TOKEN,
            "token_type": "Bearer",
            "expires_in": 2_592_000,
            "session_id": _SESSION_ID,
        },
    )


def _pending(error: str) -> tuple[int, dict[str, Any]]:
    answer: dict[str, Any] = {"error": error, "error_description": "A sentence for a person."}
    if error == "slow_down":
        answer["interval"] = 5
    return 400, answer


def _login(cloud: FakeCloud, *options: str) -> int:
    return main(["cloud", "login", "--api-url", cloud.url, *options])


def test_login_signs_in_through_the_portal_and_commands_send_its_token(
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_pending("authorization_pending"), _pending("slow_down"), _approved()]

    assert _login(cloud) == 0

    streams = capsys.readouterr()
    result = json.loads(streams.out)["result"]
    assert streams.err == f"Open {cloud.url}/cli and enter code: {_USER_CODE}\n"
    # The person types the code: the page opens without it.
    assert browser == [f"{cloud.url}/cli"]
    # Every `interval`, and five seconds more once Cloud says to slow down (RFC 8628).
    assert sleeps == [5.0, 10.0]
    assert cloud.bodies[0] == {"client_name": "test-laptop"}
    assert cloud.bodies[1:] == [{"device_code": _DEVICE_CODE}] * 3
    assert {key: result[key] for key in ("authentication", "organization_id", "user_id")} == {
        "authentication": "oidc",
        "organization_id": "org_test",
        "user_id": "user_test",
    }
    context = Path(result["context"])
    assert json.loads(context.read_text()) == {
        "api_url": cloud.url,
        "cli_session_file": "cli-session.json",
        "login_file": "auth.json",
        "schema_version": 1,
        "status": "ready",
    }
    session_file = context.parent / "cli-session.json"
    assert stat.S_IMODE(session_file.stat().st_mode) == 0o600
    assert json.loads(session_file.read_text())["kind"] == "cli_session"
    assert _TOKEN not in streams.out + streams.err

    assert main(["cloud", "whoami"]) == 0
    streams = capsys.readouterr()
    assert json.loads(streams.out)["result"]["user_id"] == "user_test"
    assert _TOKEN not in streams.out + streams.err
    assert cloud.requests[-1] == ("GET", "/v1/me", f"Bearer {_TOKEN}")
    assert main(["cloud", "context", "show"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["authentication"] == "oidc"


def test_an_older_cli_reads_the_portal_sign_in_as_no_login(
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_approved()]
    assert _login(cloud, "--no-browser") == 0
    context_path = Path(json.loads(capsys.readouterr().out)["result"]["context"])
    assert browser == []

    # What a CLI that doesn't know `cli_session_file` does: read the context, then the login
    # file it names, which holds no login.
    context = json.loads(context_path.read_text())
    assert [key for key in ("api_key_file", "login_file") if key in context] == ["login_file"]
    assert CloudAuthStore(context_path.parent / context["login_file"]).load() is None
    # And the new file isn't one an older reader of `auth.json` would take for a login.
    with pytest.raises(cloud_cli.CloudAuthError):
        CloudAuthStore(context_path.parent / "cli-session.json").load()


@pytest.mark.parametrize(
    ("error", "category"),
    [("expired_token", "login_expired"), ("access_denied", "login_denied")],
)
def test_an_expired_or_refused_sign_in_saves_nothing(
    error: str,
    category: str,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_pending("authorization_pending"), _pending(error)]

    assert _login(cloud) == 2

    streams = capsys.readouterr()
    assert json.loads(streams.out)["error"]["category"] == category
    assert _DEVICE_CODE not in streams.out + streams.err
    assert not (config / "installs").exists()


def test_an_identity_provider_install_without_cli_sign_in_refuses_clearly(
    capsys: pytest.CaptureFixture[str], config: Path, cloud: FakeCloud, browser: list[str]
) -> None:
    cloud.portal_config = {"authentication": "oidc", "cli_sign_in": None}

    assert _login(cloud) == 2

    assert json.loads(capsys.readouterr().out)["error"] == {
        "category": "cli_sign_in_unavailable",
        "message": (
            "This Cayu Cloud signs people in with its own identity provider (oidc) but doesn't "
            "sign the CLI in yet; update Cayu Cloud, or use an Organization API key."
        ),
    }
    assert [request[1] for request in cloud.requests] == ["/v1/portal-config"]
    assert browser == []


_WORKOS_CONFIG = {
    "authentication": "workos",
    "workos_api_hostname": "api.workos.example.test",
    "workos_client_id": "client_test",
}


def test_a_workos_install_without_cli_sign_in_keeps_workos_s_device_sign_in(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
) -> None:
    cloud.portal_config = {**_WORKOS_CONFIG, "cli_sign_in": None}
    authorized: list[tuple[str, str]] = []

    def authorize_device(
        _client: WorkOSDeviceAuthClient, *, client_id: str, api_hostname: str
    ) -> DeviceAuthorization:
        authorized.append((client_id, api_hostname))
        raise cloud_cli.CloudAuthError("device_authorization_refused", "Stop here.")

    monkeypatch.setattr(WorkOSDeviceAuthClient, "authorize_device", authorize_device)

    assert _login(cloud, "--no-browser") == 2

    assert json.loads(capsys.readouterr().out)["error"]["category"] == (
        "device_authorization_refused"
    )
    assert authorized == [("client_test", "api.workos.example.test")]
    assert [request[1] for request in cloud.requests] == ["/v1/portal-config"]


def test_a_workos_install_offering_cli_sign_in_signs_in_through_the_portal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.portal_config = {**_WORKOS_CONFIG, "cli_sign_in": _CLI_SIGN_IN}
    cloud.identity_provider = "workos"
    cloud.token_answers = [_approved()]

    def authorize_device(*_args: object, **_kwargs: object) -> DeviceAuthorization:
        raise AssertionError("WorkOS's device sign-in isn't used where Cloud offers its own.")

    monkeypatch.setattr(WorkOSDeviceAuthClient, "authorize_device", authorize_device)

    assert _login(cloud) == 0

    result = json.loads(capsys.readouterr().out)["result"]
    assert result["authentication"] == "workos"
    assert browser == [f"{cloud.url}/cli"]
    assert Path(result["context"]).with_name("cli-session.json").exists()
    assert main(["cloud", "whoami"]) == 0
    capsys.readouterr()
    assert cloud.requests[-1] == ("GET", "/v1/me", f"Bearer {_TOKEN}")


@pytest.mark.parametrize("logout_status", [204, 401])
def test_logout_ends_the_sign_in_at_cloud_and_deletes_it(
    logout_status: int,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_approved()]
    assert _login(cloud) == 0
    session_file = Path(json.loads(capsys.readouterr().out)["result"]["context"]).with_name(
        "cli-session.json"
    )
    cloud.logout_status = logout_status

    assert main(["cloud", "logout"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["result"] == {
        "api_url": cloud.url,
        "login": str(session_file),
        "signed_out": True,
        "status": "signed_out",
    }
    # 401: Cloud had already ended it, so there's nothing to warn about.
    assert "warnings" not in output
    assert cloud.requests[-1] == ("POST", "/v1/auth/cli/logout", f"Bearer {_TOKEN}")
    assert not session_file.exists()
    assert main(["cloud", "whoami"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "login_required"


def test_logout_says_when_cloud_could_not_end_the_sign_in(
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_approved()]
    assert _login(cloud) == 0
    capsys.readouterr()
    cloud.logout_status = 502

    assert main(["cloud", "logout"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["result"]["signed_out"] is True
    assert output["warnings"] == [
        f"{cloud.url} couldn't end this CLI sign-in, so it was only removed here; it ends after "
        "7 days without use, or revoke it on the portal's /cli page."
    ]


def _logged_out(cloud: FakeCloud) -> bool:
    return ("POST", "/v1/auth/cli/logout", f"Bearer {_TOKEN}") in cloud.requests


def test_a_failed_identity_check_ends_the_new_sign_in_at_cloud(
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_approved()]
    cloud.me_status = 503

    assert _login(cloud) == 2

    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert _logged_out(cloud)
    assert not list((config / "installs").glob("*/cli-session.json"))


def test_a_failed_save_ends_the_new_sign_in_at_cloud(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_approved()]

    def save(_store: CliSessionStore, _session: object) -> None:
        raise CloudAuthError("cloud_auth_unavailable", "Could not save the local sign-in.")

    monkeypatch.setattr(CliSessionStore, "save", save)

    assert _login(cloud) == 2

    assert json.loads(capsys.readouterr().out)["error"]["category"] == "cloud_auth_unavailable"
    assert _logged_out(cloud)


def test_a_workos_login_ends_and_deletes_the_install_s_cli_sign_in(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_approved()]
    assert _login(cloud) == 0
    context = Path(json.loads(capsys.readouterr().out)["result"]["context"])
    session_file = context.with_name("cli-session.json")
    assert session_file.exists()
    cloud.portal_config = {
        "authentication": "workos",
        "workos_api_hostname": "api.workos.example.test",
        "workos_client_id": "client_test",
    }
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "authorize_device",
        lambda _client, **_kwargs: DeviceAuthorization(
            device_code=_DEVICE_CODE,
            user_code=_USER_CODE,
            verification_uri="https://auth.example.test/device",
            verification_uri_complete=f"https://auth.example.test/device?user_code={_USER_CODE}",
            expires_in=300,
            interval=1,
        ),
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "poll_for_credentials",
        lambda client, *_args, **_kwargs: CloudAuthCredentials(
            api_url=client.api_url,
            workos_api_hostname="api.workos.example.test",
            workos_client_id="client_test",
            access_token=_WORKOS_TOKEN,
            refresh_token="-".join(("refresh", "for", "tests")),
            expires_at=4_000_000_000,
            organization_id="org_test",
            user_id="user_test",
        ),
    )

    assert _login(cloud, "--no-browser") == 0

    output = json.loads(capsys.readouterr().out)
    assert output["result"]["authentication"] == "workos"
    assert "warnings" not in output
    assert _logged_out(cloud)
    assert not session_file.exists()
    assert "cli_session_file" not in json.loads(context.read_text())


def test_a_sign_in_cloud_ended_says_so_and_is_forgotten(
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    cloud.token_answers = [_approved()]
    assert _login(cloud) == 0
    session_file = Path(json.loads(capsys.readouterr().out)["result"]["context"]).with_name(
        "cli-session.json"
    )
    # The person left the provider's group: Cloud's refresh is refused and the sign-in ends.
    cloud.me_status = 401

    assert main(["cloud", "whoami"]) == 2

    streams = capsys.readouterr()
    assert json.loads(streams.out)["error"] == {
        "category": "login_required",
        "message": (
            f"Cayu Cloud ended this CLI sign-in. {_ENDED} Sign in again with "
            f"`cayu cloud login --api-url {cloud.url}`."
        ),
    }
    assert _TOKEN not in streams.out + streams.err
    assert not session_file.exists()

    assert main(["cloud", "whoami"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error == {
        "category": "login_required",
        "message": f"Sign in first with `cayu cloud login --api-url {cloud.url}`.",
    }


def _save_default_workos_login(api_url: str) -> CloudAuthStore:
    """A WorkOS login to the default install, in the default login file."""

    default = CloudAuthStore()
    default.save(
        CloudAuthCredentials(
            api_url=api_url,
            workos_api_hostname="api.workos.example.test",
            workos_client_id="client_test",
            access_token=_WORKOS_TOKEN,
            refresh_token="-".join(("refresh", "for", "tests")),
            expires_at=4_000_000_000,
            organization_id="org_test",
            user_id="user_test",
        )
    )
    return default


def test_a_portal_sign_in_to_the_default_install_retires_its_workos_login(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", cloud.url)
    default = _save_default_workos_login(cloud.url)
    organizations = default.path.with_name(f"{default.path.stem}-organizations")
    organizations.mkdir()
    (organizations / "org_other.json").write_text("{}")
    cloud.portal_config = {**_WORKOS_CONFIG, "cli_sign_in": _CLI_SIGN_IN}
    cloud.token_answers = [_approved()]

    assert main(["cloud", "login"]) == 0
    capsys.readouterr()

    assert default.load() is None
    assert not organizations.exists()
    assert main(["cloud", "logout"]) == 0
    assert main(["cloud", "context", "clear"]) == 0
    capsys.readouterr()
    assert main(["cloud", "whoami"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "login_required"
    # The old default-install login was never sent again.
    assert ("GET", "/v1/me", f"Bearer {_WORKOS_TOKEN}") not in cloud.requests


def test_a_portal_sign_in_to_another_install_keeps_the_default_login(
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    default = _save_default_workos_login("https://cloud.example.test")
    before = default.load()
    cloud.token_answers = [_approved()]

    assert _login(cloud) == 0

    assert default.load() == before


@pytest.mark.parametrize("error", ["access_denied", "expired_token"])
def test_a_failed_portal_sign_in_to_the_default_install_keeps_its_login(
    error: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    cloud: FakeCloud,
    sleeps: list[float],
    browser: list[str],
) -> None:
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", cloud.url)
    default = _save_default_workos_login(cloud.url)
    before = default.load()
    cloud.portal_config = {**_WORKOS_CONFIG, "cli_sign_in": _CLI_SIGN_IN}
    cloud.token_answers = [_pending(error)]

    assert main(["cloud", "login"]) == 2

    capsys.readouterr()
    assert default.load() == before
