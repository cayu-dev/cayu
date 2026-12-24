from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import ssl
import stat
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest

from cayu.cli import _cloud_auth as cloud_auth
from cayu.cli import _cloud_private_state as cloud_private_state
from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_api import CloudApiClient
from cayu.cli._cloud_auth import (
    CloudAuthCredentials,
    CloudAuthError,
    CloudAuthStore,
    DeviceAuthorization,
    PortalSignIn,
    WorkOSDeviceAuthClient,
)

# The real Organization lookup, before `tests/cli/conftest.py` answers it for every test.
_ACTING_ORGANIZATION = cloud_cli._acting_organization


def _jwt(*, expires_at: float, marker: str) -> str:
    def encode(value: dict[str, object]) -> str:
        payload = json.dumps(value, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(payload).rstrip(b"=").decode()

    return ".".join(
        (
            encode({"alg": "RS256", "typ": "JWT"}),
            encode(
                {
                    "exp": int(expires_at),
                    "org_id": "org_test",
                    "sub": "user_test",
                    "marker": marker,
                }
            ),
            "signature",
        )
    )


def _private_json_staging_paths(directory: Path) -> list[Path]:
    return [
        path
        for path in directory.iterdir()
        if path.name.startswith(
            (
                cloud_private_state._PRIVATE_JSON_STAGING_PREFIX,
                cloud_auth._AUTH_REFRESH_STAGING_PREFIX,
            )
        )
    ]


def _start_authentication_server(
    responses: list[tuple[int, dict[str, object]]],
) -> tuple[ThreadingHTTPServer, threading.Thread, list[dict[str, list[str]]]]:
    forms: list[dict[str, list[str]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            forms.append(parse_qs(self.rfile.read(length).decode()))
            status_code, payload = responses.pop(0)
            encoded = json.dumps(payload).encode()
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, forms


def _start_refresh_and_deployment_server(
    refresh_responses: list[tuple[int, dict[str, object]]],
) -> tuple[
    ThreadingHTTPServer,
    threading.Thread,
    list[dict[str, list[str]]],
    list[str | None],
]:
    forms: list[dict[str, list[str]]] = []
    deployment_authorizations: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            deployment_authorizations.append(self.headers.get("Authorization"))
            payload = json.dumps({"id": "dep_running", "status": "image_built"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            forms.append(parse_qs(self.rfile.read(length).decode()))
            status_code, payload_value = refresh_responses.pop(0)
            payload = json.dumps(payload_value).encode()
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, forms, deployment_authorizations


def _configure_saved_workos_login(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    api_url: str,
    expires_at: float,
) -> tuple[CloudAuthStore, CloudAuthCredentials]:
    credentials = CloudAuthCredentials(
        api_url=api_url,
        workos_api_hostname=api_url.removeprefix("http://"),
        workos_client_id="client_test",
        access_token=_jwt(expires_at=expires_at, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=expires_at,
        organization_id="org_test",
        user_id="user_test",
    )
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    store.save(credentials)
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(store.path))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", api_url)
    return store, credentials


def _device_authorization(*, expires_in: float = 300) -> DeviceAuthorization:
    return DeviceAuthorization(
        device_code="private-device-code",
        user_code="CAYU-TEST",
        verification_uri="https://auth.example.test/device",
        verification_uri_complete="https://auth.example.test/device?user_code=CAYU-TEST",
        expires_in=expires_in,
        interval=2,
    )


def test_cloud_help_exposes_workos_session_commands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "login" in help_text
    assert "logout" in help_text
    assert "whoami" in help_text


def test_cloud_login_uses_production_despite_environment_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(tmp_path / "missing-auth.json"))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing-config.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://staging-cloud.example.test")
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

    selected_api_urls: list[str] = []

    def sign_in(client: WorkOSDeviceAuthClient) -> PortalSignIn:
        selected_api_urls.append(client.api_url)
        raise CloudAuthError("login_unavailable", "Cayu Cloud login is unavailable.")

    monkeypatch.setattr(WorkOSDeviceAuthClient, "sign_in", sign_in)

    assert main(["cloud", "login", "--no-browser"]) == 2

    streams = capsys.readouterr()
    assert streams.err == ""
    assert selected_api_urls == ["https://cloud.cayu.ai"]
    assert json.loads(streams.out) == {
        "error": {
            "category": "login_unavailable",
            "message": "Cayu Cloud login is unavailable.",
        },
        "ok": False,
    }


def test_cloud_login_without_endpoint_configuration_ignores_saved_nonproduction_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    auth_path = tmp_path / "cloud-auth.json"
    CloudAuthStore(auth_path).save(
        CloudAuthCredentials(
            api_url="https://staging-cloud.example.test",
            workos_api_hostname="auth.example.test",
            workos_client_id="client_test",
            access_token=_jwt(expires_at=time.time() + 3600, marker="staging"),
            refresh_token="private-refresh-token",
            expires_at=time.time() + 3600,
            organization_id="org_test",
            user_id="user_test",
        )
    )
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing-config.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://staging-cloud.example.test")
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

    selected_api_urls: list[str] = []

    def sign_in(client: WorkOSDeviceAuthClient) -> PortalSignIn:
        selected_api_urls.append(client.api_url)
        raise CloudAuthError("login_unavailable", "Cayu Cloud login is unavailable.")

    monkeypatch.setattr(WorkOSDeviceAuthClient, "sign_in", sign_in)

    assert main(["cloud", "login", "--no-browser"]) == 2

    assert selected_api_urls == ["https://cloud.cayu.ai"]
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "login_unavailable"


def test_cloud_deploy_does_not_follow_saved_nonproduction_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    auth_path = tmp_path / "cloud-auth.json"
    expiring_credentials = CloudAuthCredentials(
        api_url="https://staging-cloud.example.test",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=time.time() + 30, marker="staging"),
        refresh_token="private-refresh-token",
        expires_at=time.time() + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    CloudAuthStore(auth_path).save(expiring_credentials)
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing-config.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://staging-cloud.example.test")
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    deployments: list[str] = []
    refreshes: list[str] = []

    def deploy(
        _arguments: object,
        *,
        client: CloudApiClient,
        recorder: object,
        project: object,
        deploy_check: object,
    ) -> dict[str, object]:
        del recorder, project
        assert deploy_check is None
        deployments.append(client.api_url)
        return {"operation": "deploy", "result": {}}

    project = SimpleNamespace(
        root=None, manifest=SimpleNamespace(application="demo-agent", name="Demo Agent")
    )
    monkeypatch.setattr(cloud_cli, "resolve_project", lambda *_args, **_kwargs: project)
    monkeypatch.setattr(cloud_cli, "_deploy", deploy)
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, credentials: refreshes.append(credentials.api_url) or credentials,
    )

    assert (
        main(
            [
                "cloud",
                "--evidence-dir",
                str(tmp_path / "evidence"),
                "deploy",
                "--no-wait",
            ]
        )
        == 2
    )

    assert deployments == []
    assert refreshes == []
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "category": "login_api_mismatch",
            "message": (
                "The saved login belongs to another Cayu Cloud; run "
                "`cayu cloud login` to sign in to production."
            ),
        },
        "ok": False,
    }


def test_cloud_deploy_refuses_an_environment_endpoint_the_login_is_not_for(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    auth_path = tmp_path / "cloud-auth.json"
    CloudAuthStore(auth_path).save(
        CloudAuthCredentials(
            api_url="https://cloud.cayu.ai",
            workos_api_hostname="auth.example.test",
            workos_client_id="client_test",
            access_token=_jwt(expires_at=time.time() + 3600, marker="production"),
            refresh_token="private-refresh-token",
            expires_at=time.time() + 3600,
            organization_id="org_test",
            user_id="user_test",
        )
    )
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing-config.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://staging-cloud.example.test")
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    deployments: list[str] = []

    def deploy(
        _arguments: object,
        *,
        client: CloudApiClient,
        recorder: object,
        project: object,
        deploy_check: object,
    ) -> dict[str, object]:
        del recorder, project
        assert deploy_check is None
        deployments.append(client.api_url)
        return {"operation": "deploy", "result": {}}

    project = SimpleNamespace(
        root=None, manifest=SimpleNamespace(application="demo-agent", name="Demo Agent")
    )
    monkeypatch.setattr(cloud_cli, "resolve_project", lambda *_args, **_kwargs: project)
    monkeypatch.setattr(cloud_cli, "_deploy", deploy)

    assert (
        main(
            [
                "cloud",
                "--evidence-dir",
                str(tmp_path / "evidence"),
                "deploy",
                "--no-wait",
            ]
        )
        == 2
    )

    assert deployments == []
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "context_api_mismatch"
    assert error["message"].startswith(
        "CAYU_CLOUD_API_URL names https://staging-cloud.example.test, but the saved login is "
        f"for {cloud_cli._PRODUCTION_API_URL}."
    )


def test_workos_login_refresh_and_logout_power_normal_cloud_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    access_one = _jwt(expires_at=time.time() + 30, marker="first")
    access_two = _jwt(expires_at=time.time() + 3600, marker="second")
    refresh_one = "refresh-token-one"
    refresh_two = "refresh-token-two"
    device_code = "private-device-code"
    requests: list[tuple[str, str, str | None]] = []
    authentication_forms: list[dict[str, list[str]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            authorization = self.headers.get("Authorization")
            requests.append(("GET", self.path, authorization))
            if self.path == "/v1/portal-config":
                payload = {
                    "authentication": "workos",
                    "workos_api_hostname": f"127.0.0.1:{self.server.server_port}",
                    "workos_client_id": "client_test",
                }
            elif self.path == "/v1/me":
                payload = {
                    "authentication": "workos",
                    "organization_id": "org_test",
                    "permissions": [],
                    "role": "member",
                    "user_id": "user_test",
                }
            elif self.path == "/v1/applications":
                payload = {"items": []}
            else:
                self.send_error(404)
                return
            encoded = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            form = parse_qs(self.rfile.read(length).decode())
            requests.append(("POST", self.path, self.headers.get("Authorization")))
            if self.path == "/user_management/authorize/device":
                payload = {
                    "device_code": device_code,
                    "expires_in": 300,
                    "interval": 0.01,
                    "user_code": "CAYU-TEST",
                    "verification_uri": "https://auth.example.test/device",
                    "verification_uri_complete": (
                        "https://auth.example.test/device?user_code=CAYU-TEST"
                    ),
                }
            elif self.path == "/user_management/authenticate":
                authentication_forms.append(form)
                if form["grant_type"] == ["urn:ietf:params:oauth:grant-type:device_code"]:
                    payload = {
                        "access_token": access_one,
                        "organization_id": "org_test",
                        "refresh_token": refresh_one,
                        "user": {"id": "user_test"},
                    }
                else:
                    payload = {
                        "access_token": access_two,
                        "organization_id": "org_test",
                        "refresh_token": refresh_two,
                        "user": {"id": "user_test"},
                    }
            else:
                self.send_error(404)
                return
            encoded = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    api_url = f"http://127.0.0.1:{server.server_port}"
    auth_path = tmp_path / "cloud-auth.json"
    config_path = tmp_path / "cloud-config.json"
    config_path.write_text(
        json.dumps(
            {
                "active_context": str(tmp_path / "obsolete-context.json"),
                "schema_version": 1,
            }
        )
    )
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(config_path))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", api_url)
    try:
        assert main(["cloud", "login", "--no-browser"]) == 0
        login_streams = capsys.readouterr()
        login = json.loads(login_streams.out)
        assert login["operation"] == "login"
        production_context = cloud_cli._install_directory(api_url) / "context.json"
        assert login["result"] == {
            "api_url": api_url,
            "authentication": "workos",
            # Production's login selects no context, but writes one a command can name.
            "context": None,
            "context_file": str(production_context),
            "organization_id": "org_test",
            "status": "signed_in",
            "user_id": "user_test",
        }
        assert production_context.parent.parent.parent == tmp_path
        assert json.loads(production_context.read_text()) == {
            "api_url": api_url,
            "login_file": str(auth_path.resolve()),
            "schema_version": 1,
            "status": "ready",
        }
        assert stat.S_IMODE(production_context.stat().st_mode) == 0o600
        assert "CAYU-TEST" in login_streams.err
        assert "https://auth.example.test/device" in login_streams.err
        assert device_code not in login_streams.err
        assert access_one not in login_streams.out + login_streams.err
        assert refresh_one not in login_streams.out + login_streams.err
        assert not config_path.exists()

        persisted = json.loads(auth_path.read_text())
        assert persisted["access_token"] == access_one
        assert persisted["refresh_token"] == refresh_one
        assert stat.S_IMODE(auth_path.stat().st_mode) == 0o600

        assert main(["cloud", "applications", "list"]) == 0
        applications = json.loads(capsys.readouterr().out)
        assert applications["operation"] == "applications.list"
        assert json.loads(auth_path.read_text())["refresh_token"] == refresh_two

        assert main(["cloud", "whoami"]) == 0
        identity = json.loads(capsys.readouterr().out)
        assert identity["result"]["organization_id"] == "org_test"
        assert identity["result"]["user_id"] == "user_test"

        # Naming production's context acts with the same login, and still selects nothing.
        assert main(["cloud", "--context", str(production_context), "whoami"]) == 0
        named = json.loads(capsys.readouterr().out)
        assert named["result"]["organization_id"] == "org_test"
        assert named["result"]["user_id"] == "user_test"
        assert not config_path.exists()

        context_key = tmp_path / "context-api-key"
        context_key.write_text("context-credential\n")
        context_path = tmp_path / "cloud-context.json"
        context_path.write_text(
            json.dumps(
                {
                    "api_key_file": str(context_key),
                    "api_url": api_url,
                    "deployment_id": "context-test",
                    "region": "us-west-2",
                    "schema_version": 1,
                    "status": "ready",
                }
            )
        )
        assert main(["cloud", "context", "use", str(context_path)]) == 0
        capsys.readouterr()
        assert main(["cloud", "applications", "list"]) == 0
        capsys.readouterr()
        assert requests[-1] == (
            "GET",
            "/v1/applications",
            "Bearer context-credential",
        )

        assert main(["cloud", "context", "clear"]) == 0
        capsys.readouterr()
        assert main(["cloud", "applications", "list"]) == 0
        capsys.readouterr()
        assert requests[-1] == (
            "GET",
            "/v1/applications",
            f"Bearer {access_two}",
        )

        assert main(["cloud", "logout"]) == 0
        logout = json.loads(capsys.readouterr().out)
        assert logout["result"] == {
            "api_url": cloud_cli._PRODUCTION_API_URL,
            "login": str(auth_path),
            "signed_out": True,
            "status": "signed_out",
        }
        assert not auth_path.exists()
    finally:
        server.shutdown()
        thread.join()

    assert authentication_forms == [
        {
            "client_id": ["client_test"],
            "device_code": [device_code],
            "grant_type": ["urn:ietf:params:oauth:grant-type:device_code"],
        },
        {
            "client_id": ["client_test"],
            "grant_type": ["refresh_token"],
            # Every refresh names the login's own Organization.
            "organization_id": ["org_test"],
            "refresh_token": [refresh_one],
        },
    ]
    assert ("GET", "/v1/me", f"Bearer {access_one}") in requests
    assert ("GET", "/v1/applications", f"Bearer {access_two}") in requests
    assert ("GET", "/v1/me", f"Bearer {access_two}") in requests


def test_workos_cloud_client_refreshes_credentials_during_one_long_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    access_one = _jwt(expires_at=time.time() + 3600, marker="first")
    access_two = _jwt(expires_at=time.time() + 7200, marker="second")
    credentials_one = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=access_one,
        refresh_token="refresh-token-one",
        expires_at=time.time() + 3600,
        organization_id="org_test",
        user_id="user_test",
    )
    credentials_two = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=access_two,
        refresh_token="refresh-token-two",
        expires_at=time.time() + 7200,
        organization_id="org_test",
        user_id="user_test",
    )
    authorization_headers: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            authorization_headers.append(self.headers.get("Authorization"))
            payload = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    api_url = f"http://127.0.0.1:{server.server_port}"
    credentials_one = replace(credentials_one, api_url=api_url)
    credentials_two = replace(credentials_two, api_url=api_url)
    auth_path = tmp_path / "cloud-auth.json"
    CloudAuthStore(auth_path).save(credentials_one)
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.setattr(
        cloud_cli,
        "_PRODUCTION_API_URL",
        api_url,
    )
    refreshed = iter((credentials_one, credentials_one, credentials_two))
    monkeypatch.setattr(
        cloud_cli,
        "fresh_cloud_credentials",
        lambda *_args, **_kwargs: next(refreshed),
    )
    try:
        client = cloud_cli._cloud_client(
            SimpleNamespace(api_key_file=None, context=None, timeout_seconds=30.0),
            context={},
            context_path=None,
        )
        client.request("GET", "/first")
        client.request("GET", "/second")
    finally:
        server.shutdown()
        thread.join()

    assert authorization_headers == [
        f"Bearer {access_one}",
        f"Bearer {access_two}",
    ]


@pytest.mark.parametrize("transient_status", [None, 429, 503], ids=["network", "429", "503"])
def test_workos_transient_refresh_failure_preserves_running_deployment_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transient_status: int | None,
) -> None:
    server, thread, forms, deployment_authorizations = _start_refresh_and_deployment_server([])
    api_url = f"http://127.0.0.1:{server.server_port}"
    now = time.time()
    store, credentials = _configure_saved_workos_login(
        monkeypatch,
        tmp_path,
        api_url=api_url,
        expires_at=now + 3600,
    )
    client = cloud_cli._cloud_client(
        SimpleNamespace(api_key_file=None, context=None, timeout_seconds=30.0),
        context={},
        context_path=None,
    )
    refresh_attempts: list[tuple[str, dict[str, str] | None]] = []

    def unavailable_request(
        _client: WorkOSDeviceAuthClient,
        _method: str,
        url: str,
        *,
        form: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
        total_timeout_seconds: float | None = None,
    ) -> httpx.Response:
        del timeout_seconds, total_timeout_seconds
        refresh_attempts.append((url, form))
        if transient_status is None:
            raise CloudAuthError(
                "login_unavailable",
                "Cayu Cloud authentication service is unavailable.",
            )
        return httpx.Response(transient_status, json={"error": "temporary"})

    # Retry/fallback semantics must not depend on HTTP client startup fitting
    # a one-second attempt deadline. Real HTTP refresh/rotation and absolute
    # attempt cancellation have separate integration coverage below.
    monkeypatch.setattr(WorkOSDeviceAuthClient, "_request", unavailable_request)
    sleeps: list[float] = []
    monkeypatch.setattr(cloud_auth.time, "sleep", sleeps.append)
    monkeypatch.setattr(cloud_auth.time, "time", lambda: now + 3570)
    times = iter((0.0, 10.0))
    try:
        with pytest.raises(cloud_cli._CloudDeploymentStillRunningError) as raised:
            cloud_cli._wait_for_deployment(
                client,
                application_id="outbound-agent",
                deployment_id="dep_running",
                poll_seconds=0.01,
                wait_seconds=1.0,
                sleep=lambda _seconds: None,
                monotonic=lambda: next(times),
            )
    finally:
        server.shutdown()
        thread.join()

    assert raised.value.category == "deployment_still_running"
    assert raised.value.public_details()["deployment_id"] == "dep_running"
    assert sleeps == list(cloud_auth._REFRESH_RETRY_DELAYS_SECONDS)
    assert (
        refresh_attempts
        == [
            (
                f"{api_url}/user_management/authenticate",
                {
                    "client_id": credentials.workos_client_id,
                    "grant_type": "refresh_token",
                    "organization_id": credentials.organization_id,
                    "refresh_token": credentials.refresh_token,
                },
            )
        ]
        * 3
    )
    assert forms == []
    assert deployment_authorizations == [f"Bearer {credentials.access_token}"]
    assert store.load() == credentials


def test_workos_transient_refresh_retries_and_persists_rotated_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    refreshed_access_token = _jwt(expires_at=now + 7200, marker="refreshed")
    server, thread, forms, deployment_authorizations = _start_refresh_and_deployment_server(
        [
            (503, {"error": "temporarily_unavailable"}),
            (
                200,
                {
                    "access_token": refreshed_access_token,
                    "organization_id": "org_test",
                    "refresh_token": "refresh-token-refreshed",
                    "user": {"id": "user_test"},
                },
            ),
        ]
    )
    api_url = f"http://127.0.0.1:{server.server_port}"
    store, _ = _configure_saved_workos_login(
        monkeypatch,
        tmp_path,
        api_url=api_url,
        expires_at=now + 3600,
    )
    client = cloud_cli._cloud_client(
        SimpleNamespace(api_key_file=None, context=None, timeout_seconds=1.0),
        context={},
        context_path=None,
    )
    sleeps: list[float] = []
    monkeypatch.setattr(cloud_auth.time, "sleep", sleeps.append)
    monkeypatch.setattr(cloud_auth.time, "time", lambda: now + 3570)
    times = iter((0.0, 10.0))
    try:
        with pytest.raises(cloud_cli._CloudDeploymentStillRunningError):
            cloud_cli._wait_for_deployment(
                client,
                application_id="outbound-agent",
                deployment_id="dep_running",
                poll_seconds=0.01,
                wait_seconds=1.0,
                sleep=lambda _seconds: None,
                monotonic=lambda: next(times),
            )
    finally:
        server.shutdown()
        thread.join()

    assert len(forms) == 2
    assert sleeps == [cloud_auth._REFRESH_RETRY_DELAYS_SECONDS[0]]
    assert deployment_authorizations == [f"Bearer {refreshed_access_token}"]
    persisted = store.load()
    assert persisted is not None
    assert persisted.access_token == refreshed_access_token
    assert persisted.refresh_token == "refresh-token-refreshed"


def test_workos_refresh_works_inside_an_async_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    refreshed_access_token = _jwt(expires_at=now + 7200, marker="refreshed")
    server, thread, forms, _ = _start_refresh_and_deployment_server(
        [
            (
                200,
                {
                    "access_token": refreshed_access_token,
                    "organization_id": "org_test",
                    "refresh_token": "refresh-token-refreshed",
                    "user": {"id": "user_test"},
                },
            ),
        ]
    )
    store, _ = _configure_saved_workos_login(
        monkeypatch,
        tmp_path,
        api_url=f"http://127.0.0.1:{server.server_port}",
        expires_at=now + 3600,
    )
    monkeypatch.setattr(cloud_auth.time, "time", lambda: now + 3570)

    async def command() -> CloudApiClient:
        # As `cayu inbox --application` does: the client is built in the command's loop.
        return cloud_cli.cloud_client(context=None, timeout_seconds=1.0)

    try:
        asyncio.run(command())
    finally:
        server.shutdown()
        thread.join()

    assert len(forms) == 1
    persisted = store.load()
    assert persisted is not None
    assert persisted.access_token == refreshed_access_token


@pytest.mark.parametrize(
    "failed_reservation_call",
    [1, 2],
    ids=["staging", "cow-headroom"],
)
def test_workos_refresh_storage_preflight_failure_precedes_token_rotation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failed_reservation_call: int,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    credentials = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    store.save(credentials)
    refresh_calls: list[str] = []

    def refresh(
        _client: WorkOSDeviceAuthClient,
        current: CloudAuthCredentials,
    ) -> CloudAuthCredentials:
        refresh_calls.append(current.refresh_token)
        return current

    real_overwrite = cloud_private_state._overwrite_payload
    reservation_calls = 0

    def fail_storage_reservation(descriptor: int, payload: bytes) -> None:
        nonlocal reservation_calls
        reservation_calls += 1
        if reservation_calls == failed_reservation_call:
            raise OSError("injected capacity failure")
        real_overwrite(descriptor, payload)

    monkeypatch.setattr(WorkOSDeviceAuthClient, "refresh", refresh)
    monkeypatch.setattr(
        cloud_private_state,
        "_overwrite_payload",
        fail_storage_reservation,
    )

    with pytest.raises(CloudAuthError) as raised:
        cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert raised.value.category == "cloud_auth_unavailable"
    assert refresh_calls == []
    assert store.load() == credentials
    assert _private_json_staging_paths(tmp_path) == []


@pytest.mark.skipif(not hasattr(os, "pathconf"), reason="requires POSIX NAME_MAX")
def test_workos_refresh_supports_auth_filename_near_name_max(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    name_max = os.pathconf(tmp_path, "PC_NAME_MAX")
    auth_path = tmp_path / ("a" * (name_max - 15))
    store = CloudAuthStore(auth_path)
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert selected == replacement
    assert store.load() == replacement
    assert set(tmp_path.iterdir()) == {auth_path}


def test_workos_refresh_lock_teardown_failure_releases_staging_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    credentials = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    store.save(credentials)
    staged_descriptors: list[int] = []
    real_prepare = cloud_auth.prepare_private_json

    @contextmanager
    def recording_prepare(
        path: Path,
        payload: dict[str, object],
        *,
        staging_prefix: str,
    ):
        with real_prepare(path, payload, staging_prefix=staging_prefix) as prepared:
            assert prepared.headroom is not None
            staged_descriptors.extend([prepared.descriptor, prepared.headroom.fileno()])
            yield prepared

    @contextmanager
    def fail_lock_teardown():
        yield
        raise CloudAuthError(
            "cloud_auth_unavailable",
            "Could not update the local Cayu Cloud login.",
        )

    monkeypatch.setattr(cloud_auth, "prepare_private_json", recording_prepare)
    monkeypatch.setattr(store, "_exclusive_lock", fail_lock_teardown)

    with pytest.raises(CloudAuthError), store.prepare_refresh(credentials):
        pytest.fail("lock teardown should fail before refresh starts")

    assert len(staged_descriptors) == 2
    for descriptor in staged_descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    assert _private_json_staging_paths(tmp_path) == []


def test_private_json_windows_replacement_requests_write_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path, Path, int]] = []
    source = Path("private-staging.json")
    destination = Path("private-auth.json")

    monkeypatch.setattr(cloud_private_state.os, "name", "nt")
    monkeypatch.setattr(
        cloud_private_state,
        "_move_file_ex_windows",
        lambda source, destination, *, flags: calls.append((source, destination, flags)),
    )

    cloud_private_state._replace_private_json(source, destination)

    assert calls == [
        (
            source,
            destination,
            cloud_private_state._WINDOWS_MOVEFILE_REPLACE_EXISTING
            | cloud_private_state._WINDOWS_MOVEFILE_WRITE_THROUGH,
        )
    ]


def test_workos_refresh_releases_staging_descriptor_before_replacement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    staging_descriptors: list[int] = []
    real_prepare = cloud_auth.prepare_private_json
    real_replace = cloud_private_state._replace_private_json

    @contextmanager
    def recording_prepare(
        path: Path,
        payload: dict[str, object],
        *,
        staging_prefix: str,
    ):
        with real_prepare(path, payload, staging_prefix=staging_prefix) as prepared:
            assert prepared.headroom is not None
            staging_descriptors.extend([prepared.descriptor, prepared.headroom.fileno()])
            yield prepared

    def replace_after_asserting_descriptor_closed(source: Path, destination: Path) -> None:
        assert len(staging_descriptors) == 2
        for descriptor in staging_descriptors:
            with pytest.raises(OSError):
                os.fstat(descriptor)
        real_replace(source, destination)

    monkeypatch.setattr(cloud_auth, "prepare_private_json", recording_prepare)
    monkeypatch.setattr(
        cloud_private_state,
        "_replace_private_json",
        replace_after_asserting_descriptor_closed,
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert selected == replacement
    assert store.load() == replacement
    assert _private_json_staging_paths(tmp_path) == []


def test_workos_refresh_releases_anonymous_cow_headroom_before_rotated_token_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    prepared_writes: list[cloud_private_state.PreparedPrivateJsonWrite] = []
    headroom_descriptors: list[int] = []
    cow_headroom_bytes: list[int] = []
    real_prepare = cloud_auth.prepare_private_json
    real_overwrite_reserved = cloud_private_state._overwrite_reserved_payload

    @contextmanager
    def recording_prepare(
        path: Path,
        payload: dict[str, object],
        *,
        staging_prefix: str,
    ):
        with real_prepare(path, payload, staging_prefix=staging_prefix) as prepared:
            prepared_writes.append(prepared)
            yield prepared

    def cow_sensitive_overwrite(
        descriptor: int,
        payload: bytes,
        *,
        reserved_bytes: int,
    ) -> None:
        assert len(prepared_writes) == 1
        prepared = prepared_writes[0]
        assert prepared.headroom_released
        assert prepared.headroom is None
        assert len(headroom_descriptors) == 1
        with pytest.raises(OSError):
            os.fstat(headroom_descriptors[0])
        assert cow_headroom_bytes == [
            reserved_bytes + cloud_private_state._PRIVATE_JSON_COW_METADATA_HEADROOM_BYTES
        ]
        real_overwrite_reserved(
            descriptor,
            payload,
            reserved_bytes=reserved_bytes,
        )

    def refresh(
        _client: WorkOSDeviceAuthClient,
        current: CloudAuthCredentials,
    ) -> CloudAuthCredentials:
        assert current == original
        assert len(prepared_writes) == 1
        prepared = prepared_writes[0]
        assert prepared.headroom is not None
        headroom_descriptor = prepared.headroom.fileno()
        headroom_descriptors.append(headroom_descriptor)
        cow_headroom_bytes.append(os.fstat(headroom_descriptor).st_size)
        return replacement

    monkeypatch.setattr(cloud_auth, "prepare_private_json", recording_prepare)
    monkeypatch.setattr(
        cloud_private_state,
        "_overwrite_reserved_payload",
        cow_sensitive_overwrite,
    )
    monkeypatch.setattr(WorkOSDeviceAuthClient, "refresh", refresh)

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert selected == replacement
    assert store.load() == replacement
    assert len(prepared_writes) == 1
    assert prepared_writes[0].published
    assert _private_json_staging_paths(tmp_path) == []


@pytest.mark.parametrize("failure_point", ["write", "fsync"])
@pytest.mark.parametrize("persistent", [False, True])
def test_workos_refresh_retries_rotated_payload_preparation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_point: str,
    persistent: bool,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    prepared_descriptor: list[int] = []
    preparation_failures: list[OSError] = []
    real_prepare = cloud_auth.prepare_private_json
    real_overwrite = cloud_private_state._overwrite_reserved_payload
    real_fsync = cloud_private_state.os.fsync

    @contextmanager
    def recording_prepare(
        path: Path,
        payload: dict[str, object],
        *,
        staging_prefix: str,
    ):
        with real_prepare(path, payload, staging_prefix=staging_prefix) as prepared:
            prepared_descriptor.append(prepared.descriptor)
            yield prepared

    def should_fail(descriptor: int) -> bool:
        return prepared_descriptor == [descriptor] and (persistent or not preparation_failures)

    def fail_payload_write(
        descriptor: int,
        payload: bytes,
        *,
        reserved_bytes: int,
    ) -> None:
        if failure_point == "write" and should_fail(descriptor):
            failure = OSError(
                f"injected rotated payload write failure {len(preparation_failures) + 1}"
            )
            preparation_failures.append(failure)
            raise failure
        real_overwrite(descriptor, payload, reserved_bytes=reserved_bytes)

    def fail_payload_fsync(descriptor: int) -> None:
        if failure_point == "fsync" and should_fail(descriptor):
            failure = OSError(
                f"injected rotated payload fsync failure {len(preparation_failures) + 1}"
            )
            preparation_failures.append(failure)
            raise failure
        real_fsync(descriptor)

    monkeypatch.setattr(cloud_auth, "prepare_private_json", recording_prepare)
    monkeypatch.setattr(
        cloud_private_state,
        "_overwrite_reserved_payload",
        fail_payload_write,
    )
    monkeypatch.setattr(cloud_private_state.os, "fsync", fail_payload_fsync)
    monkeypatch.setattr(cloud_private_state.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    if persistent:
        with pytest.raises(CloudAuthError) as raised:
            cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)
        assert raised.value.category == "cloud_auth_unavailable"
        cause = raised.value.__cause__
        assert isinstance(cause, ExceptionGroup)
        assert list(cause.exceptions) == preparation_failures
        assert store.load() == original
    else:
        selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)
        assert selected == replacement
        assert store.load() == replacement

    assert len(preparation_failures) == (2 if persistent else 1)
    assert _private_json_staging_paths(tmp_path) == []


def test_workos_refresh_retries_post_replacement_sync_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    sync_calls: list[Path] = []

    real_sync = cloud_private_state._sync_private_json_directory

    def fail_once_post_replacement_directory_sync(path: Path) -> None:
        sync_calls.append(path)
        assert CloudAuthStore(path).load() == replacement
        if len(sync_calls) == 1:
            raise OSError("injected post-replacement sync failure")
        real_sync(path)

    monkeypatch.setattr(
        cloud_private_state,
        "_sync_private_json_directory",
        fail_once_post_replacement_directory_sync,
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert selected == replacement
    assert sync_calls == [store.path, store.path]
    assert store.load() == replacement
    assert _private_json_staging_paths(tmp_path) == []


def test_workos_refresh_reconciles_replacement_commit_then_raise(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    real_replace = cloud_private_state._replace_private_json
    replace_calls: list[tuple[Path, Path]] = []

    def replace_then_raise(source: Path, destination: Path) -> None:
        replace_calls.append((source, destination))
        real_replace(source, destination)
        raise OSError("injected replacement acknowledgement loss")

    monkeypatch.setattr(
        cloud_private_state,
        "_replace_private_json",
        replace_then_raise,
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert selected == replacement
    assert len(replace_calls) == 1
    assert store.load() == replacement
    assert _private_json_staging_paths(tmp_path) == []


def test_workos_refresh_retries_replacement_failure_before_commit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    real_replace = cloud_private_state._replace_private_json
    replace_calls: list[tuple[Path, Path]] = []
    retry_delays: list[float] = []

    def fail_once_before_replacement(source: Path, destination: Path) -> None:
        replace_calls.append((source, destination))
        if len(replace_calls) == 1:
            raise OSError("injected transient replacement failure")
        real_replace(source, destination)

    monkeypatch.setattr(
        cloud_private_state,
        "_replace_private_json",
        fail_once_before_replacement,
    )
    monkeypatch.setattr(cloud_private_state.time, "sleep", retry_delays.append)
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert selected == replacement
    assert len(replace_calls) == 2
    assert retry_delays == [cloud_private_state._PRIVATE_JSON_PUBLICATION_RETRY_DELAY_SECONDS]
    assert store.load() == replacement
    assert _private_json_staging_paths(tmp_path) == []


def test_workos_refresh_preserves_both_persistent_replacement_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    replace_calls: list[OSError] = []

    def fail_replacement(_source: Path, _destination: Path) -> None:
        failure = OSError(f"injected replacement failure {len(replace_calls) + 1}")
        replace_calls.append(failure)
        raise failure

    monkeypatch.setattr(
        cloud_private_state,
        "_replace_private_json",
        fail_replacement,
    )
    monkeypatch.setattr(cloud_private_state.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    with pytest.raises(CloudAuthError) as raised:
        cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert raised.value.category == "cloud_auth_unavailable"
    cause = raised.value.__cause__
    assert isinstance(cause, ExceptionGroup)
    assert cause.exceptions == tuple(replace_calls)
    assert replace_calls[1].__context__ is None
    assert store.load() == original
    assert _private_json_staging_paths(tmp_path) == []


def test_workos_logout_reclaims_rotated_credentials_after_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    replacement_failures: list[OSError] = []
    cleanup_failures: list[OSError] = []
    fail_cleanup = True
    real_unlink = Path.unlink
    staging_prefix = cloud_auth._auth_refresh_staging_prefix(store.path)

    def fail_replacement(_source: Path, _destination: Path) -> None:
        failure = OSError(f"injected replacement failure {len(replacement_failures) + 1}")
        replacement_failures.append(failure)
        raise failure

    def fail_staging_cleanup(path: Path, *, missing_ok: bool = False) -> None:
        if fail_cleanup and path.name.startswith(staging_prefix):
            failure = OSError("injected credential staging cleanup failure")
            cleanup_failures.append(failure)
            raise failure
        real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(
        cloud_private_state,
        "_replace_private_json",
        fail_replacement,
    )
    monkeypatch.setattr(cloud_private_state.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(Path, "unlink", fail_staging_cleanup)
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    with pytest.raises(CloudAuthError) as raised:
        cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert raised.value.category == "cloud_auth_unavailable"
    cause = raised.value.__cause__
    assert isinstance(cause, BaseExceptionGroup)
    assert list(cause.exceptions[0].exceptions) == replacement_failures
    assert cause.exceptions[1] is cleanup_failures[0]
    staging_paths = _private_json_staging_paths(tmp_path)
    assert len(staging_paths) == 1
    assert replacement.refresh_token in staging_paths[0].read_text()
    assert stat.S_IMODE(staging_paths[0].stat().st_mode) == 0o600

    fail_cleanup = False
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(store.path))
    assert main(["cloud", "logout"]) == 0

    logout = json.loads(capsys.readouterr().out)
    assert logout["result"] == {
        "api_url": "https://cloud.cayu.ai",
        "login": str(store.path),
        "signed_out": True,
        "status": "signed_out",
    }
    assert not store.path.exists()
    assert _private_json_staging_paths(tmp_path) == []


@pytest.mark.skipif(os.name == "nt", reason="symlink creation is privilege-dependent on Windows")
def test_workos_logout_does_not_follow_auth_staging_symlinks(
    tmp_path: Path,
) -> None:
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    target = tmp_path / "credential-canary"
    target.write_text("must-remain")
    staging = tmp_path / f"{cloud_auth._auth_refresh_staging_prefix(store.path)}canary"
    staging.symlink_to(target)

    with pytest.raises(CloudAuthError) as raised:
        store.delete()

    assert raised.value.category == "cloud_auth_unavailable"
    assert target.read_text() == "must-remain"
    assert staging.is_symlink()


@pytest.mark.parametrize("home_variable", ["HOME", "XDG_CONFIG_HOME"])
def test_a_test_s_logout_never_reaches_the_context_selected_in_the_home_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    home_variable: str,
) -> None:
    """A test that names only its own login signs out of that login, never the one whoever runs
    the tests selected in their own config directory."""

    home = tmp_path / "home"
    config_home = home / ".config" if home_variable == "HOME" else home
    install = config_home / "cayu-cloud" / "installs" / "example"
    install.mkdir(parents=True)
    selected_login = install / "auth.json"
    selected_login.write_text("the person's own login")
    (install / "context.json").write_text(
        json.dumps(
            {
                "api_url": "https://cloud.example.com",
                "login_file": str(selected_login),
                "schema_version": 1,
                "status": "ready",
            }
        )
    )
    (config_home / "cayu-cloud" / "config.json").write_text(
        json.dumps({"active_context": str(install / "context.json"), "schema_version": 1})
    )
    if home_variable == "HOME":
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv(home_variable, str(home))
    before = {path: path.read_bytes() for path in home.rglob("*") if path.is_file()}
    own_login = tmp_path / "cloud-auth.json"
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(own_login))

    assert main(["cloud", "logout"]) == 0

    result = json.loads(capsys.readouterr().out)["result"]
    assert result["login"] == str(own_login.resolve())
    assert {path: path.read_bytes() for path in home.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("disappearance_phase", ["inspection", "unlink"])
def test_workos_logout_accepts_concurrently_completed_staging_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    disappearance_phase: str,
) -> None:
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    staging = tmp_path / f"{cloud_auth._auth_refresh_staging_prefix(store.path)}canary"
    staging.write_text("private rotated credentials")
    staging.chmod(0o600)
    real_scandir = cloud_private_state.os.scandir
    cleanup_requested = threading.Event()
    cleanup_complete = threading.Event()

    def cleanup() -> None:
        assert cleanup_requested.wait(timeout=5)
        staging.unlink()
        cleanup_complete.set()

    cleanup_thread = threading.Thread(target=cleanup)
    cleanup_thread.start()

    class ConcurrentCleanupEntry:
        def __init__(self, entry: os.DirEntry[str]) -> None:
            self._entry = entry
            self.name = entry.name
            self.path = entry.path

        def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
            if disappearance_phase == "inspection":
                cleanup_requested.set()
                assert cleanup_complete.wait(timeout=5)
            evidence = self._entry.stat(follow_symlinks=follow_symlinks)
            if disappearance_phase == "unlink":
                cleanup_requested.set()
                assert cleanup_complete.wait(timeout=5)
            return evidence

    class ConcurrentCleanupScan:
        def __enter__(self) -> Iterator[ConcurrentCleanupEntry]:
            self._scan = real_scandir(tmp_path)
            return iter(ConcurrentCleanupEntry(entry) for entry in self._scan)

        def __exit__(self, *args: object) -> None:
            self._scan.close()

    monkeypatch.setattr(
        cloud_private_state.os,
        "scandir",
        lambda _directory: ConcurrentCleanupScan(),
    )

    try:
        assert store.delete()
    finally:
        cleanup_requested.set()
        cleanup_thread.join(timeout=5)

    assert not cleanup_thread.is_alive()
    assert not staging.exists()


def test_workos_refresh_reports_persistent_post_replacement_sync_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        original,
        access_token=_jwt(expires_at=now + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=now + 3600,
    )
    store.save(original)
    sync_calls: list[Path] = []

    def fail_post_replacement_directory_sync(path: Path) -> None:
        sync_calls.append(path)
        assert CloudAuthStore(path).load() == replacement
        raise OSError("injected persistent post-replacement sync failure")

    monkeypatch.setattr(
        cloud_private_state,
        "_sync_private_json_directory",
        fail_post_replacement_directory_sync,
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "refresh",
        lambda _client, current: replacement if current == original else current,
    )

    with pytest.raises(CloudAuthError) as raised:
        cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert raised.value.category == "cloud_auth_unavailable"
    assert sync_calls == [store.path, store.path]
    assert store.load() == replacement
    assert _private_json_staging_paths(tmp_path) == []


def test_workos_invalid_grant_stops_deployment_polling_with_relogin_guidance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server, thread, forms, deployment_authorizations = _start_refresh_and_deployment_server(
        [(400, {"error": "invalid_grant", "detail": "must-not-leak"})]
    )
    api_url = f"http://127.0.0.1:{server.server_port}"
    now = time.time()
    _, credentials = _configure_saved_workos_login(
        monkeypatch,
        tmp_path,
        api_url=api_url,
        expires_at=now + 3600,
    )
    client = cloud_cli._cloud_client(
        SimpleNamespace(api_key_file=None, context=None, timeout_seconds=1.0),
        context={},
        context_path=None,
    )
    monkeypatch.setattr(cloud_auth.time, "time", lambda: now + 3570)
    try:
        with pytest.raises(CloudAuthError) as raised:
            cloud_cli._wait_for_deployment(
                client,
                application_id="outbound-agent",
                deployment_id="dep_running",
                poll_seconds=0.01,
                wait_seconds=1.0,
                sleep=lambda _seconds: None,
                monotonic=lambda: 0.0,
            )
    finally:
        server.shutdown()
        thread.join()

    assert raised.value.category == "login_refresh_failed"
    assert "run `cayu cloud login` again" in str(raised.value)
    assert "must-not-leak" not in str(raised.value)
    assert credentials.refresh_token not in str(raised.value)
    assert len(forms) == 1
    assert deployment_authorizations == []


def test_workos_transient_refresh_does_not_reuse_an_expired_access_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = time.time()
    credentials = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now - 1, marker="expired"),
        refresh_token="refresh-token-current",
        expires_at=now - 1,
        organization_id="org_test",
        user_id="user_test",
    )
    attempts: list[int] = []

    def unavailable_request(*_args: object, **_kwargs: object) -> object:
        attempts.append(1)
        raise CloudAuthError(
            "login_unavailable",
            "Cayu Cloud authentication service is unavailable.",
        )

    monkeypatch.setattr(WorkOSDeviceAuthClient, "_request", unavailable_request)
    monkeypatch.setattr(cloud_auth.time, "sleep", lambda _seconds: None)

    with pytest.raises(CloudAuthError) as raised:
        WorkOSDeviceAuthClient(api_url=credentials.api_url).refresh(credentials)

    assert raised.value.category == "login_refresh_unavailable"
    assert "retry this command" in str(raised.value)
    assert "cloud login" not in str(raised.value)
    assert len(attempts) == 3


def test_workos_refresh_replays_a_lost_rotation_with_the_default_cloud_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    original = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    refreshed_access_token = _jwt(expires_at=now + 3600, marker="refreshed")
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    store.save(original)
    attempts: list[str] = []
    sleeps: list[float] = []
    request_timeouts: list[float | None] = []
    total_request_timeouts: list[float | None] = []
    monotonic_now = [0.0]
    wall_now = [now]

    def commit_then_timeout(
        _client: WorkOSDeviceAuthClient,
        _method: str,
        _url: str,
        *,
        form: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
        total_timeout_seconds: float | None = None,
    ) -> httpx.Response:
        del form
        request_timeouts.append(timeout_seconds)
        total_request_timeouts.append(total_timeout_seconds)
        if not attempts:
            attempts.append("externally_rotated_acknowledgement_lost")
            monotonic_now[0] += float(total_timeout_seconds or 0.0)
            wall_now[0] += float(total_timeout_seconds or 0.0)
            raise CloudAuthError(
                "login_unavailable",
                "Cayu Cloud authentication service is unavailable.",
            )
        attempts.append("replayed")
        return httpx.Response(
            200,
            json={
                "access_token": refreshed_access_token,
                "organization_id": original.organization_id,
                "refresh_token": "refresh-token-refreshed",
                "user": {"id": original.user_id},
            },
        )

    monkeypatch.setattr(WorkOSDeviceAuthClient, "_request", commit_then_timeout)
    monkeypatch.setattr(cloud_auth.time, "monotonic", lambda: monotonic_now[0])
    monkeypatch.setattr(cloud_auth.time, "time", lambda: wall_now[0])

    def advance_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        monotonic_now[0] += seconds
        wall_now[0] += seconds

    monkeypatch.setattr(cloud_auth.time, "sleep", advance_sleep)

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=30.0)

    assert selected is not None
    assert selected.access_token == refreshed_access_token
    assert selected.refresh_token == "refresh-token-refreshed"
    assert store.load() == selected
    assert attempts == ["externally_rotated_acknowledgement_lost", "replayed"]
    assert request_timeouts == [
        cloud_auth._REFRESH_HTTP_ATTEMPT_TIMEOUT_SECONDS,
        cloud_auth._REFRESH_HTTP_ATTEMPT_TIMEOUT_SECONDS,
    ]
    assert total_request_timeouts == [
        cloud_auth._REFRESH_HTTP_ATTEMPT_TIMEOUT_SECONDS,
        cloud_auth._REFRESH_HTTP_ATTEMPT_TIMEOUT_SECONDS,
    ]
    assert sleeps == [cloud_auth._REFRESH_RETRY_DELAYS_SECONDS[0]]
    assert monotonic_now[0] < cloud_auth._REFRESH_RETRY_WINDOW_SECONDS


def test_workos_refresh_request_has_an_absolute_attempt_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_started = threading.Event()
    request_cancelled = threading.Event()
    client_exited = threading.Event()
    client_options: list[tuple[bool, float]] = []
    requests: list[tuple[str, str, dict[str, str] | None]] = []

    class BlockingAsyncClient:
        def __init__(self, *, follow_redirects: bool, timeout: float) -> None:
            client_options.append((follow_redirects, timeout))

        async def __aenter__(self) -> BlockingAsyncClient:
            return self

        async def __aexit__(
            self,
            exc_type: object,
            exc_value: object,
            traceback: object,
        ) -> None:
            client_exited.set()

        async def request(
            self,
            method: str,
            url: str,
            *,
            data: dict[str, str] | None,
        ) -> httpx.Response:
            requests.append((method, url, data))
            request_started.set()
            try:
                await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                request_cancelled.set()
                raise
            return httpx.Response(200)

    monkeypatch.setattr(cloud_auth.httpx, "AsyncClient", BlockingAsyncClient)

    with pytest.raises(CloudAuthError) as raised:
        WorkOSDeviceAuthClient(api_url="https://cloud.cayu.ai")._request(
            "POST",
            "https://auth.example.test/user_management/authenticate",
            form={"refresh_token": "refresh-token-current"},
            timeout_seconds=1.0,
            total_timeout_seconds=0.05,
        )

    assert raised.value.category == "login_unavailable"
    assert request_started.is_set()
    assert request_cancelled.is_set()
    assert client_exited.is_set()
    assert client_options == [(False, 1.0)]
    assert requests == [
        (
            "POST",
            "https://auth.example.test/user_management/authenticate",
            {"refresh_token": "refresh-token-current"},
        )
    ]


def test_workos_refresh_rechecks_the_replay_window_after_system_suspension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monotonic_now = [0.0]
    wall_now = [1_000.0]
    credentials = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=wall_now[0] + 3600, marker="current"),
        refresh_token="refresh-token-current",
        expires_at=wall_now[0] + 3600,
        organization_id="org_test",
        user_id="user_test",
    )
    attempts: list[int] = []

    def unavailable_request(*_args: object, **_kwargs: object) -> object:
        attempts.append(1)
        raise CloudAuthError(
            "login_unavailable",
            "Cayu Cloud authentication service is unavailable.",
        )

    def suspended_sleep(delay: float) -> None:
        monotonic_now[0] += delay
        wall_now[0] += cloud_auth._REFRESH_RETRY_WINDOW_SECONDS + 1.0

    monkeypatch.setattr(WorkOSDeviceAuthClient, "_request", unavailable_request)
    monkeypatch.setattr(cloud_auth.time, "monotonic", lambda: monotonic_now[0])
    monkeypatch.setattr(cloud_auth.time, "time", lambda: wall_now[0])
    monkeypatch.setattr(cloud_auth.time, "sleep", suspended_sleep)

    selected = WorkOSDeviceAuthClient(api_url=credentials.api_url).refresh(credentials)

    assert selected is credentials
    assert attempts == [1]


def test_workos_transient_refresh_fallback_preserves_a_concurrent_login(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = time.time()
    initial = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="initial"),
        refresh_token="refresh-token-initial",
        expires_at=now + 30,
        organization_id="org_initial",
        user_id="user_initial",
    )
    replacement = replace(
        initial,
        access_token=_jwt(expires_at=now + 3600, marker="replacement"),
        refresh_token="refresh-token-replacement",
        expires_at=now + 3600,
        organization_id="org_replacement",
        user_id="user_replacement",
    )
    store = CloudAuthStore(tmp_path / "cloud-auth.json")
    store.save(initial)

    def refresh(
        _client: WorkOSDeviceAuthClient,
        credentials: CloudAuthCredentials,
    ) -> CloudAuthCredentials:
        assert credentials == initial
        store.save(replacement)
        return credentials

    monkeypatch.setattr(WorkOSDeviceAuthClient, "refresh", refresh)

    selected = cloud_auth.fresh_cloud_credentials(store, timeout_seconds=1.0)

    assert selected == replacement
    assert store.load() == replacement


@pytest.mark.parametrize(
    "category",
    ["login_refresh_unavailable", "login_refresh_failed"],
)
def test_workos_refresh_error_uses_a_concurrent_same_authority_replacement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    category: str,
) -> None:
    now = time.time()
    api_url = "https://cloud.example.test"
    initial = CloudAuthCredentials(
        api_url=api_url,
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="initial"),
        refresh_token="refresh-token-initial",
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        initial,
        access_token=_jwt(expires_at=now + 3600, marker="replacement"),
        refresh_token="refresh-token-replacement",
        expires_at=now + 3600,
    )
    auth_path = tmp_path / "cloud-auth.json"
    store = CloudAuthStore(auth_path)
    store.save(initial)
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", api_url)

    def refresh(
        _client: WorkOSDeviceAuthClient,
        credentials: CloudAuthCredentials,
    ) -> CloudAuthCredentials:
        assert credentials == initial
        store.save(replacement)
        raise CloudAuthError(category, "Refresh did not return credentials.")

    monkeypatch.setattr(WorkOSDeviceAuthClient, "refresh", refresh)

    client = cloud_cli._cloud_client(
        SimpleNamespace(api_key_file=None, context=None, timeout_seconds=1.0),
        context={},
        context_path=None,
    )

    assert client.api_key == replacement.access_token
    assert store.load() == replacement


def test_workos_refresh_reconciliation_handles_non_ascii_stored_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    now = time.time()
    api_url = "https://cloud.example.test"
    refresh_token = "réfresh-token-canary"
    credentials = CloudAuthCredentials(
        api_url=api_url,
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now + 30, marker="current"),
        refresh_token=refresh_token,
        expires_at=now + 30,
        organization_id="org_test",
        user_id="user_test",
    )
    auth_path = tmp_path / "cloud-auth.json"
    CloudAuthStore(auth_path).save(credentials)
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", api_url)

    def fail_refresh(
        _client: WorkOSDeviceAuthClient,
        _credentials: CloudAuthCredentials,
    ) -> CloudAuthCredentials:
        raise CloudAuthError(
            "login_refresh_unavailable",
            "The Cayu Cloud login could not refresh temporarily; retry this command.",
        )

    monkeypatch.setattr(WorkOSDeviceAuthClient, "refresh", fail_refresh)

    assert main(["cloud", "whoami"]) == 2

    streams = capsys.readouterr()
    assert streams.err == ""
    assert json.loads(streams.out) == {
        "error": {
            "category": "login_refresh_unavailable",
            "message": ("The Cayu Cloud login could not refresh temporarily; retry this command."),
        },
        "ok": False,
    }
    assert refresh_token not in streams.out + streams.err


@pytest.mark.parametrize("authority_change", ["cloud", "principal"])
def test_workos_cloud_client_fences_changed_refresh_authority_before_transmission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    authority_change: str,
) -> None:
    access_one = _jwt(expires_at=time.time() + 3600, marker="first")
    access_replacement = _jwt(expires_at=time.time() + 7200, marker="replacement")
    authorization_headers: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            authorization_headers.append(self.headers.get("Authorization"))
            payload = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    api_url = f"http://127.0.0.1:{server.server_port}"
    initial = CloudAuthCredentials(
        api_url=api_url,
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=access_one,
        refresh_token="refresh-token-one",
        expires_at=time.time() + 3600,
        organization_id="org_test",
        user_id="user_test",
    )
    replacement = replace(
        initial,
        access_token=access_replacement,
        refresh_token="refresh-token-replacement",
        expires_at=time.time() + 7200,
        **(
            {"api_url": "https://other-cloud.example.test"}
            if authority_change == "cloud"
            else {"organization_id": "org_replacement", "user_id": "user_replacement"}
        ),
    )
    auth_path = tmp_path / "cloud-auth.json"
    CloudAuthStore(auth_path).save(initial)
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", api_url)
    refreshed = iter((initial, replacement))
    monkeypatch.setattr(
        cloud_cli,
        "fresh_cloud_credentials",
        lambda *_args, **_kwargs: next(refreshed),
    )
    try:
        client = cloud_cli._cloud_client(
            SimpleNamespace(api_key_file=None, context=None, timeout_seconds=30.0),
            context={},
            context_path=None,
        )
        with pytest.raises(CloudAuthError, match="login authority changed") as exc_info:
            client.request("GET", "/must-not-run")
    finally:
        server.shutdown()
        thread.join()

    assert exc_info.value.category == "login_authority_changed"
    assert authorization_headers == []
    assert access_replacement not in str(exc_info.value)


def test_workos_cloud_client_preserves_concurrent_login_during_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api_url = "https://cloud.example.test"
    initial = CloudAuthCredentials(
        api_url=api_url,
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=time.time() + 30, marker="initial"),
        refresh_token="refresh-token-initial",
        expires_at=time.time() + 30,
        organization_id="org_initial",
        user_id="user_initial",
    )
    refreshed = replace(
        initial,
        access_token=_jwt(expires_at=time.time() + 3600, marker="refreshed"),
        refresh_token="refresh-token-refreshed",
        expires_at=time.time() + 3600,
    )
    replacement = replace(
        initial,
        access_token=_jwt(expires_at=time.time() + 7200, marker="replacement"),
        refresh_token="refresh-token-replacement",
        expires_at=time.time() + 7200,
        organization_id="org_replacement",
        user_id="user_replacement",
    )
    auth_path = tmp_path / "cloud-auth.json"
    store = CloudAuthStore(auth_path)
    store.save(initial)
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(auth_path))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.setattr(cloud_cli, "_PRODUCTION_API_URL", api_url)

    def refresh(
        _client: WorkOSDeviceAuthClient,
        credentials: CloudAuthCredentials,
    ) -> CloudAuthCredentials:
        assert credentials == initial
        CloudAuthStore(auth_path).save(replacement)
        return refreshed

    monkeypatch.setattr(WorkOSDeviceAuthClient, "refresh", refresh)

    with pytest.raises(CloudAuthError, match="login authority changed") as exc_info:
        cloud_cli._cloud_client(
            SimpleNamespace(api_key_file=None, context=None, timeout_seconds=30.0),
            context={},
            context_path=None,
        )

    assert exc_info.value.category == "login_authority_changed"
    assert store.load() == replacement
    assert refreshed.access_token not in str(exc_info.value)
    assert replacement.access_token not in str(exc_info.value)


def test_cloud_login_uses_explicit_context_and_rejects_a_portal_without_workos(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = json.dumps({"authentication": "api_key"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(tmp_path / "cloud-auth.json"))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    api_key_file = tmp_path / "api-key"
    api_key_file.write_text("customer-secret-material\n")
    context_path = tmp_path / "cloud-context.json"
    context_path.write_text(
        json.dumps(
            {
                "api_key_file": str(api_key_file),
                "api_url": f"http://127.0.0.1:{server.server_port}",
                "deployment_id": "cloud-test",
                "region": "us-west-2",
                "schema_version": 1,
                "status": "ready",
            }
        )
    )
    try:
        result = main(["cloud", "--context", str(context_path), "login", "--no-browser"])
    finally:
        server.shutdown()
        thread.join()

    assert result == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error == {
        "category": "workos_unavailable",
        "message": "This Cayu Cloud does not offer WorkOS CLI authentication.",
    }


def test_workos_device_polling_respects_pending_and_slow_down(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    responses = [
        (400, {"error": "authorization_pending"}),
        (400, {"error": "slow_down"}),
        (
            200,
            {
                "access_token": _jwt(expires_at=time.time() + 3600, marker="poll"),
                "organization_id": "org_test",
                "refresh_token": "private-refresh-token",
                "user": {"id": "user_test"},
            },
        ),
    ]
    server, thread, forms = _start_authentication_server(responses)
    sleeps: list[float] = []
    monkeypatch.setattr(cloud_auth.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(cloud_auth.time, "sleep", sleeps.append)
    try:
        credentials = WorkOSDeviceAuthClient(
            api_url=f"http://127.0.0.1:{server.server_port}"
        ).poll_for_credentials(
            _device_authorization(),
            client_id="client_test",
            api_hostname=f"127.0.0.1:{server.server_port}",
        )
    finally:
        server.shutdown()
        thread.join()

    assert credentials.organization_id == "org_test"
    assert sleeps == [2, 3]
    assert [form["grant_type"] for form in forms] == [
        ["urn:ietf:params:oauth:grant-type:device_code"],
        ["urn:ietf:params:oauth:grant-type:device_code"],
        ["urn:ietf:params:oauth:grant-type:device_code"],
    ]
    streams = capsys.readouterr()
    assert streams.out == ""
    assert streams.err == ""


@pytest.mark.parametrize(
    ("workos_error", "category"),
    [("access_denied", "login_denied"), ("expired_token", "login_expired")],
)
def test_workos_device_polling_stops_on_terminal_errors(
    workos_error: str,
    category: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server, thread, _ = _start_authentication_server(
        [(400, {"error": workos_error, "device_code": "must-not-leak"})]
    )
    try:
        with pytest.raises(CloudAuthError) as raised:
            WorkOSDeviceAuthClient(
                api_url=f"http://127.0.0.1:{server.server_port}"
            ).poll_for_credentials(
                _device_authorization(),
                client_id="client_test",
                api_hostname=f"127.0.0.1:{server.server_port}",
            )
    finally:
        server.shutdown()
        thread.join()

    assert raised.value.category == category
    assert "must-not-leak" not in str(raised.value)
    streams = capsys.readouterr()
    assert "must-not-leak" not in streams.out + streams.err


def test_workos_device_polling_stops_at_authorization_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, thread, _ = _start_authentication_server([(400, {"error": "authorization_pending"})])
    monotonic_values = iter((0.0, 0.0, 301.0))
    monkeypatch.setattr(cloud_auth.time, "monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr(cloud_auth.time, "sleep", lambda _seconds: None)
    try:
        with pytest.raises(CloudAuthError) as raised:
            WorkOSDeviceAuthClient(
                api_url=f"http://127.0.0.1:{server.server_port}"
            ).poll_for_credentials(
                _device_authorization(),
                client_id="client_test",
                api_hostname=f"127.0.0.1:{server.server_port}",
            )
    finally:
        server.shutdown()
        thread.join()

    assert raised.value.category == "login_expired"


def _fake_workos_and_cloud(monkeypatch, *, organizations, refused=None):
    """WorkOS's refresh grant and Cloud's `/v1/me`, answering for the requested Organization."""

    forms: list[dict[str, str]] = []

    def request(
        _client, _method, url, *, form=None, timeout_seconds=None, total_timeout_seconds=None
    ):
        del timeout_seconds, total_timeout_seconds
        forms.append(dict(form or {}))
        organization = (form or {}).get("organization_id", "org_test")
        if refused is not None and organization == refused:
            return httpx.Response(403, json={"error": "organization_membership_required"})
        token = _jwt(expires_at=time.time() + 3600, marker=organization)
        return httpx.Response(
            200,
            json={
                "access_token": token,
                "refresh_token": f"refresh-{organization}",
                "organization_id": organization,
                "user": {"id": "user_test"},
            },
        )

    def cloud_request(client, method, path, **_options):
        encoded = client.api_key.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
        # The saved login's token is marked "current"; refreshed ones name their Organization.
        organization = {"current": "org_test"}.get(claims["marker"], claims["marker"])
        if path == "/v1/me":
            return {
                "authentication": "workos",
                "organization_id": organization,
                "role": "admin",
                "user_id": "user_test",
            }
        assert path == "/v1/me/organizations"
        return {
            "items": [{**item, "current": item["id"] == organization} for item in organizations]
        }

    monkeypatch.setattr(WorkOSDeviceAuthClient, "_request", request)
    monkeypatch.setattr(CloudApiClient, "request", cloud_request)
    return forms


def test_a_person_lists_their_organizations_and_switches_without_a_browser(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`cayu cloud organizations` and `organizations use`."""

    store, _credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    organizations = [
        {"id": "org_demo", "name": "Cayu Demo", "role": "admin"},
        {"id": "org_test", "name": "Cayu", "role": "developer"},
    ]
    forms = _fake_workos_and_cloud(monkeypatch, organizations=organizations)

    assert main(["cloud", "organizations"]) == 0
    listed = json.loads(capsys.readouterr().out)["result"]
    assert listed["current_organization_id"] == "org_test"
    assert [item["id"] for item in listed["items"] if item["current"]] == ["org_test"]

    assert main(["cloud", "organizations", "use", "org_demo"]) == 0
    switched = json.loads(capsys.readouterr().out)["result"]
    assert (switched["organization_id"], switched["status"]) == ("org_demo", "switched")
    # The refresh token asked WorkOS for the other Organization, and the rotated login is saved.
    assert forms[-1]["organization_id"] == "org_demo"
    saved = store.load()
    assert saved is not None
    assert (saved.organization_id, saved.refresh_token) == ("org_demo", "refresh-org_demo")

    assert main(["cloud", "organizations"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["current_organization_id"] == "org_demo"
    # Choosing the current one changes nothing.
    calls = len(forms)
    assert main(["cloud", "organizations", "use", "org_demo"]) == 0
    capsys.readouterr()
    assert len(forms) == calls


def test_an_organization_the_person_isnt_in_is_refused_and_the_login_kept(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store, credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    _fake_workos_and_cloud(monkeypatch, organizations=[], refused="org_other")

    assert main(["cloud", "organizations", "use", "org_other"]) != 0
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "organization_unavailable"
    assert store.load() == credentials


def test_switching_needs_a_login(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_AUTH", str(tmp_path / "missing.json"))
    assert main(["cloud", "organizations", "use", "org_demo"]) != 0
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "login_required"


def test_a_switch_never_spends_a_refresh_token_another_command_rotated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store, credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    spent: list[str] = []
    _fake_workos_and_cloud(monkeypatch, organizations=[])
    real_request = WorkOSDeviceAuthClient._request

    def spending(client, method, url, *, form=None, **options):
        spent.append((form or {}).get("refresh_token", ""))
        return real_request(client, method, url, form=form, **options)

    monkeypatch.setattr(WorkOSDeviceAuthClient, "_request", spending)
    rotated = replace(credentials, refresh_token="refresh-rotated-by-other")
    real_prepare = CloudAuthStore.prepare_refresh

    @contextmanager
    def rotate_first(self, expected):
        # Another command refreshes the login between the switch's read and its reservation.
        self.save(rotated)
        with real_prepare(self, expected) as publication:
            yield publication

    monkeypatch.setattr(CloudAuthStore, "prepare_refresh", rotate_first)

    with pytest.raises(CloudAuthError) as refused:
        cloud_auth.switch_cloud_organization(store, "org_demo", timeout_seconds=5)

    assert refused.value.category == "cloud_auth_unavailable"
    assert spent == []
    assert store.load() == rotated


def test_switching_to_the_current_organization_refreshes_an_expired_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store, _credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() - 10
    )
    _fake_workos_and_cloud(monkeypatch, organizations=[])

    switched = cloud_auth.switch_cloud_organization(store, "org_test", timeout_seconds=5)

    assert switched.expires_at > time.time()
    assert store.load() == switched


def test_switching_clears_a_selected_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    _fake_workos_and_cloud(monkeypatch, organizations=[])
    cleared: list[bool] = []
    monkeypatch.setattr(cloud_cli, "_clear_active_context", lambda: cleared.append(True) or {})

    assert main(["cloud", "organizations", "use", "org_demo"]) == 0
    capsys.readouterr()
    assert cleared == [True]


def _browser_signs_in_to(monkeypatch, credentials, organization_id):
    """The device login completes in ``organization_id`` (the browser's choice)."""

    signed_in = replace(
        credentials,
        access_token=_jwt(expires_at=time.time() + 3600, marker=organization_id),
        organization_id=organization_id,
        refresh_token=f"refresh-{organization_id}",
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient,
        "sign_in",
        lambda _self: PortalSignIn("workos", ("client_test", "127.0.0.1:9"), None),
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient, "authorize_device", lambda _self, **_kw: _device_authorization()
    )
    monkeypatch.setattr(
        WorkOSDeviceAuthClient, "poll_for_credentials", lambda _self, *_a, **_kw: signed_in
    )


def test_login_into_a_refused_organization_keeps_the_previous_login_and_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    _fake_workos_and_cloud(monkeypatch, organizations=[], refused="org_sso")
    _browser_signs_in_to(monkeypatch, credentials, "org_browser")
    cleared: list[bool] = []
    monkeypatch.setattr(cloud_cli, "_clear_active_context", lambda: cleared.append(True) or {})

    assert main(["cloud", "login", "--no-browser", "--organization", "org_sso"]) != 0
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "organization_unavailable"
    # Neither the browser's Organization nor a cleared context: the old login still acts.
    assert store.load() == credentials
    assert cleared == []


def test_login_into_another_organization_saves_only_that_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    forms = _fake_workos_and_cloud(monkeypatch, organizations=[])
    _browser_signs_in_to(monkeypatch, credentials, "org_browser")

    assert main(["cloud", "login", "--no-browser", "--organization", "org_demo"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert (result["organization_id"], result["status"]) == ("org_demo", "signed_in")
    assert forms[-1] == {
        "client_id": credentials.workos_client_id,
        "grant_type": "refresh_token",
        "organization_id": "org_demo",
        "refresh_token": "refresh-org_browser",
    }
    saved = store.load()
    assert saved is not None
    assert (saved.organization_id, saved.refresh_token) == ("org_demo", "refresh-org_demo")


_MEMBER_ORGANIZATIONS = [
    {"id": "org_demo", "name": "Cayu Demo", "role": "admin"},
    {"id": "org_test", "name": "Cayu", "role": "developer"},
]


def _whoami(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, dict, str]:
    code = main(["cloud", *arguments, "whoami"])
    streams = capsys.readouterr()
    return code, json.loads(streams.out), streams.err


@pytest.fixture
def per_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A saved login in org_test, a member of org_demo too, with Cloud asked where it acts."""

    monkeypatch.setattr(cloud_cli, "_acting_organization", _ACTING_ORGANIZATION)
    store, credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    forms = _fake_workos_and_cloud(
        monkeypatch, organizations=_MEMBER_ORGANIZATIONS, refused="org_stranger"
    )
    return store, credentials, forms


def test_organization_acts_there_for_one_command_and_keeps_the_saved_login(
    per_command, capsys: pytest.CaptureFixture[str]
) -> None:
    store, credentials, forms = per_command

    code, output, err = _whoami(capsys, "--organization", "org_demo")

    assert code == 0
    assert output["result"]["organization_id"] == "org_demo"
    assert output["organization"]["id"] == "org_demo"
    assert err == "cayu cloud: acting in Organization Cayu Demo (org_demo) on http://127.0.0.1:9\n"
    # WorkOS issued a token for org_demo from the refresh token...
    assert forms == [
        {
            "client_id": "client_test",
            "grant_type": "refresh_token",
            "organization_id": "org_demo",
            "refresh_token": "refresh-token-current",
        }
    ]
    # ...and the saved login still acts in its own Organization, with its own access token;
    # only the spent refresh token was replaced.
    assert store.load() == replace(credentials, refresh_token="refresh-org_demo")

    # The default is untouched afterwards.
    code, output, err = _whoami(capsys)
    assert (code, output["result"]["organization_id"]) == (0, "org_test")
    assert "acting in" not in err

    # The next command in org_demo reuses its token, spending nothing.
    code, output, _err = _whoami(capsys, "--organization", "org_demo")
    assert (code, output["result"]["organization_id"]) == (0, "org_demo")
    assert len(forms) == 1
    # Naming the login's own Organization needs no exchange at all.
    code, output, _err = _whoami(capsys, "--organization", "org_test")
    assert (code, output["result"]["organization_id"]) == (0, "org_test")
    assert len(forms) == 1


def test_the_saved_login_refreshes_in_its_own_organization_after_acting_in_another(
    per_command, capsys: pytest.CaptureFixture[str]
) -> None:
    store, _credentials, forms = per_command
    assert _whoami(capsys, "--organization", "org_demo")[0] == 0
    saved = store.load()
    assert saved is not None
    # The saved access token expires; its refresh token came from the exchange into org_demo.
    store.save(replace(saved, expires_at=time.time() - 10))

    code, output, _err = _whoami(capsys)

    assert (code, output["result"]["organization_id"]) == (0, "org_test")
    assert forms[-1]["organization_id"] == "org_test"
    refreshed = store.load()
    assert refreshed is not None
    assert refreshed.organization_id == "org_test"


def test_the_organization_variable_chooses_and_the_flag_wins(
    per_command, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, credentials, forms = per_command
    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "org_demo")

    code, output, err = _whoami(capsys)
    assert (code, output["result"]["organization_id"]) == (0, "org_demo")
    assert err.startswith("cayu cloud: acting in Organization Cayu Demo (org_demo)")

    code, output, err = _whoami(capsys, "--organization", "org_test")
    assert (code, output["result"]["organization_id"]) == (0, "org_test")
    assert err.startswith("cayu cloud: acting in Organization Cayu (org_test)")

    # Commands about the login itself ignore the variable.
    assert main(["cloud", "organizations"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["current_organization_id"] == "org_test"
    assert len(forms) == 1
    assert store.load() == replace(credentials, refresh_token="refresh-org_demo")


def test_the_organization_variable_chooses_for_commands_outside_cayu_cloud(
    per_command, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store, _credentials, forms = per_command

    assert cloud_cli.cloud_client().request("GET", "/v1/me")["organization_id"] == "org_test"
    assert forms == []

    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "org_demo")
    assert cloud_cli.cloud_client().request("GET", "/v1/me")["organization_id"] == "org_demo"

    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "")
    with pytest.raises(cloud_cli.CloudCommandError, match="CAYU_CLOUD_ORGANIZATION"):
        cloud_cli.cloud_client()


@pytest.mark.parametrize("value", ["", "  ", "org demo"])
def test_an_organization_variable_that_names_none_is_refused(
    per_command, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    _store, _credentials, forms = per_command
    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", value)

    code, output, _err = _whoami(capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "CAYU_CLOUD_ORGANIZATION" in output["error"]["message"]
    assert forms == []


def test_an_organization_the_login_isnt_in_is_refused_naming_its_own(
    per_command, capsys: pytest.CaptureFixture[str]
) -> None:
    store, credentials, forms = per_command

    code, output, _err = _whoami(capsys, "--organization", "org_stranger")

    assert code == 2
    error = output["error"]
    assert error["category"] == "organization_unavailable"
    assert error["message"] == (
        "This login isn't a member of Organization org_stranger on http://127.0.0.1:9, so it "
        "can't act there. It can act in: Cayu Demo (org_demo), Cayu (org_test)."
    )
    assert [item["id"] for item in error["member_organizations"]] == ["org_demo", "org_test"]
    # Refused before the refresh token was spent; the login is as it was.
    assert forms == []
    assert store.load() == credentials


def test_logout_forgets_the_tokens_kept_for_other_organizations(
    per_command, capsys: pytest.CaptureFixture[str]
) -> None:
    store, _credentials, _forms = per_command
    assert _whoami(capsys, "--organization", "org_demo")[0] == 0
    kept = store.path.with_name(f"{store.path.stem}-organizations")
    assert [path.name for path in kept.iterdir()] == ["org_demo.json"]
    assert stat.S_IMODE((kept / "org_demo.json").stat().st_mode) == 0o600
    # A kept token is never a refresh token.
    assert "refresh-org_demo" not in (kept / "org_demo.json").read_text()

    assert main(["cloud", "logout"]) == 0
    capsys.readouterr()

    assert not store.path.exists()
    assert not kept.exists()


def test_commands_exchanging_for_the_same_organization_at_once_all_get_a_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two commands in org_demo with no kept token: neither fails because the other saved the
    login first, and the saved login still acts in its own Organization."""

    store, credentials = _configure_saved_workos_login(
        monkeypatch, tmp_path, api_url="http://127.0.0.1:9", expires_at=time.time() + 3600
    )
    exchanges: list[str] = []
    both_started = threading.Barrier(2, timeout=5)

    def refresh(_client, current, *, organization_id=None):
        exchanges.append(current.refresh_token)
        both_started.wait()
        number = len(exchanges)
        return replace(
            current,
            access_token=_jwt(expires_at=time.time() + 3600, marker=f"demo-{number}"),
            refresh_token=f"refresh-demo-{number}",
            expires_at=time.time() + 3600,
            organization_id=organization_id or current.organization_id,
        )

    monkeypatch.setattr(WorkOSDeviceAuthClient, "refresh", refresh)
    results: dict[int, object] = {}

    def run(index: int) -> None:
        try:
            results[index] = cloud_auth.cloud_credentials_in_organization(
                store, "org_demo", timeout_seconds=5
            )
        except CloudAuthError as exc:
            results[index] = exc

    threads = [threading.Thread(target=run, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert all(isinstance(result, CloudAuthCredentials) for result in results.values()), results
    assert {result.organization_id for result in results.values()} == {"org_demo"}
    saved = store.load()
    assert saved is not None
    assert (saved.organization_id, saved.access_token) == ("org_test", credentials.access_token)
    assert saved.refresh_token in {"refresh-demo-1", "refresh-demo-2"}


def test_a_command_carries_on_with_the_token_another_command_kept_meanwhile(
    per_command, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When another command saves the login while this one reserves it, this one starts over
    and finds that command's token for the Organization instead of failing."""

    store, credentials, forms = per_command
    real_prepare = CloudAuthStore.prepare_refresh
    raced: list[bool] = []

    @contextmanager
    def another_command_first(self, expected):
        if not raced:
            raced.append(True)
            cloud_auth.cloud_credentials_in_organization(self, "org_demo", timeout_seconds=5)
        with real_prepare(self, expected) as publication:
            yield publication

    monkeypatch.setattr(CloudAuthStore, "prepare_refresh", another_command_first)

    got = cloud_auth.cloud_credentials_in_organization(store, "org_demo", timeout_seconds=5)

    assert got.organization_id == "org_demo"
    # One exchange in all: the other command's, whose kept token this one reused.
    assert len(forms) == 1
    assert store.load() == replace(credentials, refresh_token="refresh-org_demo")


def _closed_local_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_a_login_request_that_cannot_connect_names_the_host_and_the_failure() -> None:
    port = _closed_local_port()

    with pytest.raises(CloudAuthError) as raised:
        WorkOSDeviceAuthClient(api_url="https://cloud.cayu.ai")._request(
            "POST",
            f"http://127.0.0.1:{port}/user_management/authorize/device",
            form={"client_id": "client_test"},
        )

    assert raised.value.category == "login_unavailable"
    assert str(raised.value) == (
        f"Couldn't connect to 127.0.0.1:{port} (connection refused). "
        "If you're behind a proxy or a sandbox allowlist, allow that host."
    )


def _caused_by(error: Exception, cause: BaseException) -> Exception:
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx.ConnectTimeout("slow"), "timed out"),
        (httpx.ReadTimeout("slow"), "timed out"),
        (TimeoutError(), "timed out"),
        (httpx.ProxyError("403 Forbidden"), "the proxy refused the connection"),
        (
            _caused_by(httpx.ConnectError("tls"), ssl.SSLCertVerificationError("bad")),
            "TLS handshake failed",
        ),
        (
            _caused_by(httpx.ConnectError("dns"), socket.gaierror(-2, "unknown")),
            "DNS lookup failed",
        ),
        (
            _caused_by(
                httpx.ConnectError("refused"),
                _caused_by(OSError("all attempts failed"), ConnectionRefusedError()),
            ),
            "connection refused",
        ),
        (
            _caused_by(httpx.ReadError("reset"), ConnectionResetError()),
            "connection reset",
        ),
        (httpx.ReadError("broken"), "connection failed"),
    ],
)
def test_a_login_connection_failure_says_what_kind_it_was(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: str
) -> None:
    class FailingClient:
        def __init__(self, **_options: object) -> None:
            pass

        def __enter__(self) -> FailingClient:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def request(self, *_args: object, **_kwargs: object) -> httpx.Response:
            raise error

    monkeypatch.setattr(cloud_auth.httpx, "Client", FailingClient)

    with pytest.raises(CloudAuthError) as raised:
        WorkOSDeviceAuthClient(api_url="https://cloud.cayu.ai")._request(
            "POST", "https://user:secret@auth.example.test/user_management/authorize/device"
        )

    assert str(raised.value) == (
        f"Couldn't connect to auth.example.test ({expected}). "
        "If you're behind a proxy or a sandbox allowlist, allow that host."
    )


@pytest.mark.parametrize(
    ("transient_status", "expected"),
    [
        (
            None,
            "Couldn't connect to auth.example.test (timed out). "
            "If you're behind a proxy or a sandbox allowlist, allow that host.",
        ),
        (503, "auth.example.test answered HTTP 503."),
    ],
)
def test_an_expired_login_that_cannot_refresh_says_what_stopped_it(
    monkeypatch: pytest.MonkeyPatch, transient_status: int | None, expected: str
) -> None:
    now = time.time()
    credentials = CloudAuthCredentials(
        api_url="https://cloud.cayu.ai",
        workos_api_hostname="auth.example.test",
        workos_client_id="client_test",
        access_token=_jwt(expires_at=now - 1, marker="expired"),
        refresh_token="refresh-token-current",
        expires_at=now - 1,
        organization_id="org_test",
        user_id="user_test",
    )

    async def answer(self: object, _method: str, _url: str, **_kwargs: object) -> httpx.Response:
        if transient_status is None:
            raise httpx.ConnectTimeout("slow")
        return httpx.Response(transient_status, json={"error": "temporary"})

    monkeypatch.setattr(cloud_auth.httpx.AsyncClient, "request", answer)
    monkeypatch.setattr(cloud_auth.time, "sleep", lambda _seconds: None)

    with pytest.raises(CloudAuthError) as raised:
        WorkOSDeviceAuthClient(api_url=credentials.api_url).refresh(credentials)

    assert raised.value.category == "login_refresh_unavailable"
    assert str(raised.value) == (
        f"The Cayu Cloud login could not refresh temporarily; retry this command. {expected}"
    )
