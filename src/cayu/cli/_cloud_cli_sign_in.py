"""Signing the CLI in through Cayu Cloud's portal, on an install with its own identity provider.

Cloud runs a device-style sign-in (after RFC 8628; Cloud's CLI sign-in contract v1): the CLI shows
a code, the person types it on the portal's ``/cli`` page and approves, and the CLI receives an
opaque Cloud token (``cayu_cli_...``) it sends as its bearer. Nothing at the identity provider
reaches the laptop. A WorkOS install keeps WorkOS's own device sign-in (`_cloud_auth`).

The token is kept in a file of its own beside the install's context (``cli-session.json``, private
to the user), never in the WorkOS login file the context names: an older CLI, which reads only
that file, finds no login there instead of one it can't parse.
"""

from __future__ import annotations

import hmac
import json
import math
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from cayu.cli._cloud_auth import (
    CLI_SIGN_IN_PATH,
    CliSignInPaths,
    CloudAuthError,
    _canonical_http_url,
    _connection_failure,
    _url_host,
)
from cayu.cli._cloud_private_state import write_private_json

#: The file beside an install's context that keeps its CLI sign-in.
CLI_SESSION_FILE = "cli-session.json"
_SCHEMA_VERSION = 1
_KIND = "cli_session"
_TOKEN_PREFIX = "cayu_cli_"
_TEXT_MAX_BYTES = 4096
# RFC 8628, 3.5: after `slow_down` every later request waits five seconds more.
_SLOW_DOWN_STEP_SECONDS = 5.0
# Cloud drops a reported device name longer than this, or one that isn't one printable line.
_CLIENT_NAME_MAX_CHARACTERS = 64


@dataclass(frozen=True, slots=True)
class CliDeviceSignIn:
    """A started sign-in: the person types ``user_code`` at ``verification_uri``."""

    device_code: str = field(repr=False)
    user_code: str
    verification_uri: str
    expires_in: float
    interval: float


@dataclass(frozen=True, slots=True)
class CliToken:
    """The token Cloud gave once the sign-in was approved."""

    access_token: str = field(repr=False)
    session_id: str
    expires_in: float


@dataclass(frozen=True, slots=True)
class CliSession:
    """A saved CLI sign-in: the token, and who Cloud answered it as when it was saved."""

    api_url: str
    access_token: str = field(repr=False)
    session_id: str
    expires_at: float
    logout_path: str
    #: The person's identity provider kind, as ``GET /v1/me`` named it (``oidc``).
    authentication: str
    organization_id: str
    user_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "api_url", _canonical_http_url(self.api_url, "API URL"))
        if not _plain_text(self.access_token) or not self.access_token.startswith(_TOKEN_PREFIX):
            raise ValueError("Cayu Cloud CLI token is invalid.")
        for name in ("session_id", "authentication", "organization_id", "user_id"):
            if not _plain_text(getattr(self, name)):
                raise ValueError(f"Cayu Cloud CLI sign-in {name} is invalid.")
        if not isinstance(self.logout_path, str) or not CLI_SIGN_IN_PATH.fullmatch(
            self.logout_path
        ):
            raise ValueError("Cayu Cloud CLI sign-out path is invalid.")
        if (
            isinstance(self.expires_at, bool)
            or not isinstance(self.expires_at, int | float)
            or not math.isfinite(self.expires_at)
            or self.expires_at <= 0
        ):
            raise ValueError("Cayu Cloud CLI sign-in expiry is invalid.")
        object.__setattr__(self, "expires_at", float(self.expires_at))


class CliSessionStore:
    """The private file one install's CLI sign-in is kept in."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> CliSession | None:
        try:
            payload = json.loads(self.path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise CloudAuthError(
                "cloud_auth_unavailable", "Could not read the local Cayu Cloud sign-in."
            ) from exc
        try:
            if (
                not isinstance(payload, dict)
                or payload.get("schema_version") != _SCHEMA_VERSION
                or payload.get("kind") != _KIND
            ):
                raise ValueError
            return CliSession(
                api_url=payload["api_url"],
                access_token=payload["access_token"],
                session_id=payload["session_id"],
                expires_at=payload["expires_at"],
                logout_path=payload["logout_path"],
                authentication=payload["authentication"],
                organization_id=payload["organization_id"],
                user_id=payload["user_id"],
            )
        except (KeyError, TypeError, ValueError):
            raise CloudAuthError(
                "cloud_auth_unavailable",
                "The local Cayu Cloud sign-in is invalid; run `cayu cloud login` again.",
            ) from None

    def save(self, session: CliSession) -> None:
        try:
            write_private_json(
                self.path,
                {
                    "access_token": session.access_token,
                    "api_url": session.api_url,
                    "authentication": session.authentication,
                    "expires_at": session.expires_at,
                    "kind": _KIND,
                    "logout_path": session.logout_path,
                    "organization_id": session.organization_id,
                    "schema_version": _SCHEMA_VERSION,
                    "session_id": session.session_id,
                    "user_id": session.user_id,
                },
            )
        except OSError as exc:
            raise CloudAuthError(
                "cloud_auth_unavailable", "Could not save the local Cayu Cloud sign-in."
            ) from exc

    def holds(self, session: CliSession) -> bool:
        """Whether the file still holds ``session``'s token, not one a later login saved."""

        current = self.load()
        return current is not None and hmac.compare_digest(
            current.access_token.encode(), session.access_token.encode()
        )

    def delete(self) -> bool:
        try:
            self.path.unlink()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise CloudAuthError(
                "cloud_auth_unavailable", "Could not remove the local Cayu Cloud sign-in."
            ) from exc
        return True


class CloudCliSignInClient:
    """Cloud's CLI sign-in routes on the install at ``api_url`` (its portal address)."""

    def __init__(self, *, api_url: str, timeout_seconds: float = 30.0) -> None:
        self.api_url = _canonical_http_url(api_url, "API URL")
        if timeout_seconds <= 0:
            raise ValueError("API timeout must be positive.")
        self.timeout_seconds = timeout_seconds

    def start(self, paths: CliSignInPaths, *, client_name: str | None) -> CliDeviceSignIn:
        """Start a sign-in, naming the device the CLI runs on when it has a plain name."""

        response = self._post(
            paths.device_path, body={} if client_name is None else {"client_name": client_name}
        )
        if response.status_code == 429:
            retry = response.headers.get("Retry-After", "")
            when = f"in {retry} seconds" if retry.isdigit() else "in a minute"
            raise CloudAuthError(
                "cli_sign_in_rate_limited",
                f"{self.api_url} is starting too many CLI sign-ins; try again {when}.",
            )
        if response.status_code == 503:
            raise CloudAuthError(
                "cli_sign_ins_busy",
                f"Too many CLI sign-ins are waiting at {self.api_url}; try again in a few minutes.",
            )
        if not 200 <= response.status_code < 300:
            raise CloudAuthError(
                "cli_sign_in_refused",
                f"{self.api_url} refused to start a CLI sign-in (HTTP {response.status_code}).",
            )
        payload = _json_object(response)
        try:
            verification_uri = _canonical_http_url(
                _required_text(payload, "verification_uri"), "sign-in page"
            )
        except ValueError:
            raise _invalid_answer() from None
        return CliDeviceSignIn(
            device_code=_required_text(payload, "device_code"),
            user_code=_required_text(payload, "user_code"),
            verification_uri=verification_uri,
            expires_in=_required_positive_number(payload, "expires_in"),
            interval=_required_positive_number(payload, "interval"),
        )

    def wait_for_token(self, paths: CliSignInPaths, sign_in: CliDeviceSignIn) -> CliToken:
        """Ask for the token every ``interval`` seconds until the sign-in is approved, refused
        or ends."""

        deadline = time.monotonic() + sign_in.expires_in
        interval = sign_in.interval
        while time.monotonic() < deadline:
            response = self._post(paths.token_path, body={"device_code": sign_in.device_code})
            if 200 <= response.status_code < 300:
                return _token(_json_object(response))
            if response.status_code == 429 or response.status_code >= 500:
                # A proxy or replica briefly unavailable; the sign-in itself still waits.
                time.sleep(interval)
                continue
            payload = _json_object(response)
            error = payload.get("error")
            if error == "authorization_pending":
                time.sleep(interval)
                continue
            if error == "slow_down":
                answered = payload.get("interval")
                interval = max(
                    interval + _SLOW_DOWN_STEP_SECONDS,
                    float(answered)
                    if isinstance(answered, int | float) and not isinstance(answered, bool)
                    else 0.0,
                )
                time.sleep(interval)
                continue
            if error == "access_denied":
                raise CloudAuthError(
                    "login_denied",
                    "Cayu Cloud refused this CLI sign-in; the person who approves it in the "
                    "portal must also finish signing in there.",
                )
            if error == "expired_token":
                raise CloudAuthError(
                    "login_expired", "The CLI sign-in code expired; run the login again."
                )
            raise CloudAuthError(
                "login_failed",
                f"Cayu Cloud refused the CLI sign-in (HTTP {response.status_code}).",
            )
        raise CloudAuthError("login_expired", "The CLI sign-in code expired; run the login again.")

    def logout(self, *, access_token: str, logout_path: str) -> bool:
        """End the sign-in ``access_token`` signs in at Cloud: whether Cloud says it has ended
        (it may have already)."""

        response = self._post(logout_path, token=access_token)
        # 401: Cloud no longer knows the token, so nothing is left to end.
        return 200 <= response.status_code < 300 or response.status_code == 401

    def _post(
        self, path: str, *, body: dict[str, str] | None = None, token: str | None = None
    ) -> httpx.Response:
        url = f"{self.api_url}{path}"
        headers = {} if token is None else {"Authorization": f"Bearer {token}"}
        try:
            with httpx.Client(follow_redirects=False, timeout=self.timeout_seconds) as client:
                return client.post(url, json=body, headers=headers)
        except httpx.RequestError as exc:
            raise CloudAuthError(
                "login_unavailable",
                f"Couldn't connect to {_url_host(url)} ({_connection_failure(exc)}). "
                "If you're behind a proxy or a sandbox allowlist, allow that host.",
            ) from None


def device_name() -> str | None:
    """This machine's name, for the person approving the sign-in to recognise it; None when it
    isn't one short printable line, which Cloud would drop anyway."""

    name = socket.gethostname().strip()
    if not name or len(name) > _CLIENT_NAME_MAX_CHARACTERS or not name.isprintable():
        return None
    return name


def _token(payload: dict[str, Any]) -> CliToken:
    access_token = _required_text(payload, "access_token")
    if not access_token.startswith(_TOKEN_PREFIX) or payload.get("token_type") != "Bearer":
        raise _invalid_answer()
    return CliToken(
        access_token=access_token,
        session_id=_required_text(payload, "session_id"),
        expires_in=_required_positive_number(payload, "expires_in"),
    )


def _plain_text(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and len(value.encode()) <= _TEXT_MAX_BYTES
        and not any(character.isspace() for character in value)
        and value.isprintable()
    )


def _invalid_answer() -> CloudAuthError:
    return CloudAuthError("login_failed", "Cayu Cloud's CLI sign-in answer is invalid.")


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        raise _invalid_answer() from None
    if not isinstance(payload, dict):
        raise _invalid_answer()
    return payload


def _required_text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not _plain_text(value):
        raise _invalid_answer()
    return str(value)


def _required_positive_number(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _invalid_answer()
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise _invalid_answer()
    return number
