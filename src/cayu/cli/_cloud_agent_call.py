"""`cayu cloud agent call`: call an Agent's own routes as the person signed in to Cayu Cloud.

An Agent's own routes (a generated web app's ``/app`` routes, or any it serves) know people by the
identity Cayu Cloud's sign-in gives them. A browser gets it by signing in at the Agent's address;
this command gets the same one for the person signed in to ``cayu cloud``:

1. it asks Cloud for a short session on the Agent's host for that person
   (``POST /v1/applications/{id}/sign-in/session``): two minutes, for that one Agent and host;
2. it sends the call to the Agent's address with that session as the sign-in cookie, so Cloud's
   router adds the person's identity, with their role for the Agent, exactly as for their browser;
3. it ends the session at the router's sign-out once the Agent has answered, whatever it answered.

The session is sent only to the address Cloud names for it, never to Cloud's API, never printed,
and never kept. An Organization API key can't do this: only a person signs in to an Agent. This
needs a Cayu Cloud that opens these sessions and an Agent on Cloud sign-in.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urlsplit

import httpx

from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_reference import APPLICATION_HELP

if TYPE_CHECKING:
    from cayu.cli._cloud_api import CloudApiClient

METHODS = ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE")
_BODYLESS = frozenset({"GET", "HEAD"})
#: The router's own sign-in paths on every Agent host, which a call never addresses.
_ROUTER_PATHS = "/.cayu/"
_SIGN_OUT_PATH = "/.cayu/sign-out"
_SESSION_COOKIE = "__Host-cayu-agent-session"
#: A session value as Cloud issues one: URL-safe base64.
_SESSION_VALUE = re.compile(r"[A-Za-z0-9_-]{32,256}")
_MAX_PATH = 2048
#: Cloud's refusals of the sign-in, in this command's words.
_SIGN_IN_REFUSALS = {
    "person_required": (
        "Only a person signs in to an Agent: sign in with `cayu cloud login` rather than an "
        "Organization API key."
    ),
    "agent_not_yours": "You aren't one of this Agent's people, so you can't sign in to it.",
    "agent_sign_in_required": (
        'The Agent uses its own sign-in. Turn on Cloud sign-in with `[sign_in] mode = "cloud"` '
        "in its cayu-cloud.toml and deploy it again."
    ),
    "agent_not_serving": "The Agent serves no web address to call.",
    "agent_sign_in_unavailable": "This Cayu Cloud doesn't sign people in to Agents.",
    "organization_directory_unavailable": (
        "Cayu Cloud can't confirm your membership right now; nothing was sent. Try again."
    ),
    "agent_sign_in_rate_limited": "Too many Agent sign-ins in a minute; try again shortly.",
}
#: The most of the Agent's answer the command reads.
MAX_ANSWER_BYTES = 16 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 60.0
#: How long a session Cloud opens for a person's own client lives, whatever is done with it.
SESSION_SECONDS = 120.0
#: A session with less than this left is replaced before a request, so none expires mid-way.
_RENEW_MARGIN_SECONDS = 30.0
#: How long ending the session may take; it ends by itself within two minutes anyway.
_SIGN_OUT_TIMEOUT_SECONDS = 10.0
#: The clock a session's remaining life is measured on.
_monotonic = time.monotonic


def add_agent_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    agent = commands.add_parser(
        "agent",
        help="List and call an Agent's own routes as you.",
        description=(
            "List and call an Agent's own routes, such as its web app's /app routes, as the "
            "person signed in to Cayu Cloud, with the same identity and role your browser "
            "gets there."
        ),
    )
    actions = agent.add_subparsers(dest="agent_command", required=True)
    call = actions.add_parser(
        "call",
        help="Send one request to an Agent's own route as you.",
        description=(
            "Send one request to a route of the Agent's own, at its address, as you. Cayu Cloud "
            "opens a two-minute sign-in for you on that one Agent, the call carries it, and the "
            "command ends it once the Agent answers. Prints the Agent's answer; exits 1 when it "
            "isn't a success. Needs a person's sign-in (`cayu cloud login`), not an API key, "
            'and an Agent on Cloud sign-in (`[sign_in] mode = "cloud"` in its cayu-cloud.toml).'
        ),
    )
    call.add_argument("--application", required=True, help=APPLICATION_HELP)
    call.add_argument("method", type=_method, metavar="METHOD", help=", ".join(METHODS) + ".")
    call.add_argument(
        "path",
        type=_path,
        metavar="PATH",
        help="The route's path on the Agent's address, with any query, such as /app/runs/7/retry.",
    )
    call.add_argument(
        "--json",
        dest="body",
        metavar="BODY",
        help="A JSON request body, or @FILE to read it from a file.",
    )
    call.add_argument(
        "--timeout-seconds",
        # Its own dest: `cayu cloud --timeout-seconds` bounds the Cloud API requests.
        dest="call_timeout_seconds",
        type=_timeout,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"How long to wait for the Agent's answer (default: {DEFAULT_TIMEOUT_SECONDS:g}).",
    )
    call.add_argument(
        "--envelope",
        action="store_true",
        help="Print the JSON envelope (status, content type and answer) instead of the answer.",
    )
    call.set_defaults(_cloud_render=render_call)
    from cayu.cli._cloud_agent_routes import add_routes_parser

    add_routes_parser(actions)


def _method(value: str) -> str:
    method = value.upper()
    if method not in METHODS:
        raise argparse.ArgumentTypeError(f"must be one of {', '.join(METHODS)}")
    return method


def _path(value: str) -> str:
    """A path (and query) on the Agent's own host: never another host, a dot segment, or the
    router's own sign-in paths."""

    if (
        not value.startswith("/")
        or value.startswith("//")
        or len(value) > _MAX_PATH
        or any(not 0x21 <= ord(character) <= 0x7E for character in value)
        or "#" in value
        or "\\" in value
    ):
        raise argparse.ArgumentTypeError(
            "must be a path on the Agent's address, starting with one /, such as /app/runs"
        )
    path = value.split("?", 1)[0]
    decoded = unquote(path)
    if any(segment in {".", ".."} for segment in decoded.split("/")) or "\\" in decoded:
        raise argparse.ArgumentTypeError("must not have a . or .. segment")
    if decoded.startswith(_ROUTER_PATHS) or decoded == _ROUTER_PATHS.rstrip("/"):
        raise argparse.ArgumentTypeError(
            "must name one of the Agent's own routes, not the router's sign-in paths"
        )
    return value


def _timeout(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if not 0 < seconds <= 600:
        raise argparse.ArgumentTypeError("must be more than 0 and at most 600 seconds")
    return seconds


def agent_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    """Run ``cayu cloud agent call`` or ``routes`` on the Agent ``application_id``."""

    if arguments.agent_command == "routes":
        from cayu.cli._cloud_agent_routes import routes_command

        return routes_command(client=client, application_id=application_id)
    body = _body(arguments.method, arguments.body)
    session = _open_session(client, application_id)
    try:
        answer = _call(
            session,
            method=arguments.method,
            path=arguments.path,
            body=body,
            timeout_seconds=arguments.call_timeout_seconds,
        )
    finally:
        _end_session(session)
    result = {
        "operation": "agent.call",
        "application_id": application_id,
        "method": arguments.method,
        "path": arguments.path,
        "result": answer,
        "role": session.role,
        "_envelope": bool(arguments.envelope),
    }
    if not 200 <= answer["status"] < 300:
        result["_exit_status"] = 1
    return result


def render_call(outcome: dict[str, Any]) -> str | None:
    """The Agent's answer as it gave it (JSON indented); the envelope with ``--envelope``."""

    if outcome.pop("_envelope", False):
        return None
    answer = outcome["result"]
    if not 200 <= answer["status"] < 300:
        print(
            f"cayu cloud: {outcome['application_id']} answered HTTP {answer['status']} to "
            f"{outcome['method']} {outcome['path']}.",
            file=sys.stderr,
        )
    if "json" in answer:
        return json.dumps(answer["json"], indent=2, sort_keys=True)
    return answer.get("text", "")


class _Session:
    def __init__(self, *, url: str, value: str, role: str) -> None:
        self.url = url
        self.value = value
        self.role = role
        # Two minutes from when Cloud answered, on this machine's monotonic clock: never from
        # Cloud's `expires_at`, which only this machine's wall clock could compare, and which
        # one running ahead of Cloud's would make look already over.
        self.ends_at = _monotonic() + SESSION_SECONDS

    def __repr__(self) -> str:
        # Never the value.
        return f"_Session(url={self.url!r}, role={self.role!r})"

    @property
    def cookie(self) -> str:
        return f"{_SESSION_COOKIE}={self.value}"


def _body(method: str, raw: str | None) -> bytes | None:
    if raw is None:
        return None
    if method in _BODYLESS:
        raise ValueError(f"{method} sends no body; leave out --json.")
    try:
        text = Path(raw[1:]).read_text(encoding="utf-8") if raw.startswith("@") else raw
    except (OSError, UnicodeDecodeError):
        raise ValueError(f"--json couldn't read {raw[1:]} as UTF-8 text.") from None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--json isn't JSON: {exc.msg} at line {exc.lineno}.") from None
    return json.dumps(parsed, separators=(",", ":")).encode()


def _open_session(client: CloudApiClient, application_id: str) -> _Session:
    try:
        answer = client.request(
            "POST", f"/v1/applications/{quote(application_id, safe='')}/sign-in/session"
        )
    except CloudApiError as exc:
        if exc.status_code == 404 and exc.code is None:
            raise CloudApiError(
                "agent_call_unsupported",
                "Cayu Cloud didn't open a sign-in for you on this Agent: it answered 404. This "
                "needs a Cayu Cloud that opens Agent sign-ins for a person's own client.",
                status_code=404,
            ) from None
        message = _SIGN_IN_REFUSALS.get(exc.code or "")
        if message is None:
            raise
        raise CloudApiError(
            exc.category,
            message,
            status_code=exc.status_code,
            code=exc.code,
            retry_after=exc.retry_after,
        ) from None
    return _checked_session(answer)


def agent_address(client: CloudApiClient, application_id: str) -> str:
    """The address Cloud serves the Agent at (``https://HOST``). Cloud names it only in the
    sign-in it opens for the person on that Agent, so this opens one and ends it at once."""

    session = _open_session(client, application_id)
    _end_session(session)
    return session.url


def _checked_session(answer: Mapping[str, Any]) -> _Session:
    """The session Cloud answered, sent only where it says: an https Agent origin, with the
    router's own cookie and sign-out there."""

    url, value, cookie = answer.get("url"), answer.get("session"), answer.get("cookie")
    sign_out, role = answer.get("sign_out_url"), answer.get("role")
    parsed = urlsplit(url) if isinstance(url, str) else None
    if (
        parsed is None
        or parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or cookie != _SESSION_COOKIE
        or not isinstance(value, str)
        or not _SESSION_VALUE.fullmatch(value)
        or sign_out != f"https://{parsed.netloc}{_SIGN_OUT_PATH}"
        or not isinstance(role, str)
    ):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud's answer to the Agent sign-in isn't usable."
        )
    return _Session(url=f"https://{parsed.netloc}", value=value, role=role)


def _call(
    session: _Session,
    *,
    method: str,
    path: str,
    body: bytes | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    headers = {"Accept": "application/json, text/plain;q=0.9, */*;q=0.1", "Cookie": session.cookie}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request_name = f"{method} {path.split('?', 1)[0]}"
    try:
        with (
            httpx.Client(timeout=timeout_seconds, follow_redirects=False) as http,
            http.stream(method, session.url + path, headers=headers, content=body) as response,
        ):
            content = _read_bounded(response)
    except httpx.RequestError as exc:
        raise CloudApiError(
            "agent_unreachable",
            f"The Agent couldn't be reached for {request_name} ({type(exc).__name__}).",
        ) from None
    if response.has_redirect_location and _to_sign_in(response, session):
        raise CloudApiError(
            "agent_call_not_signed_in",
            "The Agent's address sent the call to sign in, so it didn't carry your sign-in. "
            "Check that the Agent's serving Release is on Cloud sign-in, then try again.",
            status_code=response.status_code,
        )
    return _answer(response, content)


def _read_bounded(response: httpx.Response) -> bytes:
    chunks, size = [], 0
    for chunk in response.iter_bytes():
        size += len(chunk)
        if size > MAX_ANSWER_BYTES:
            raise CloudApiError(
                "agent_answer_too_large",
                f"The Agent's answer is larger than {MAX_ANSWER_BYTES // (1024 * 1024)} MiB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _to_sign_in(response: httpx.Response, session: _Session) -> bool:
    """Whether a redirect goes away from the Agent's own routes: to sign in, or elsewhere."""

    location = urlsplit(response.headers.get("location", ""))
    if location.netloc and f"https://{location.netloc}" != session.url:
        return True
    return location.path.startswith(_ROUTER_PATHS)


def _answer(response: httpx.Response, content: bytes) -> dict[str, Any]:
    content_type = response.headers.get("content-type", "")
    answer: dict[str, Any] = {"status": response.status_code, "content_type": content_type}
    if not content:
        return answer
    if content_type.split(";", 1)[0].strip().lower().endswith(("/json", "+json")):
        try:
            answer["json"] = json.loads(content)
            return answer
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    answer["text"] = content.decode("utf-8", errors="replace")
    return answer


def _end_session(session: _Session) -> None:
    """End the session at the router's sign-out; it ends by itself within two minutes if this
    can't, so a failure is only said."""

    try:
        with httpx.Client(timeout=_SIGN_OUT_TIMEOUT_SECONDS, follow_redirects=False) as http:
            ended = http.post(session.url + _SIGN_OUT_PATH, headers={"Cookie": session.cookie})
        if ended.status_code < 400:
            return
    except httpx.RequestError:
        pass
    print(
        "cayu cloud: couldn't end the Agent sign-in now; it ends by itself within two minutes.",
        file=sys.stderr,
    )


#: Cloud's answers that mean the person can't sign in to the Agent from their own client at all,
#: whoever they are, and why, for a command that then reaches the Agent another way.
_SIGN_IN_NOT_OFFERED = {
    "agent_sign_in_required": "the Agent doesn't take Cayu Cloud's sign-in",
    "person_required": "an Organization API key signs no person in to an Agent",
    "agent_sign_in_unavailable": "this Cayu Cloud doesn't sign people in to Agents",
}


def sign_in_not_offered(error: CloudApiError) -> str | None:
    """Why Cloud opened no sign-in for the person on the Agent, when the reason is the Agent's,
    the credential's or the install's rather than this person's (``None`` otherwise): an Agent
    on its own sign-in, an API key, or a Cloud that doesn't open these sessions."""

    reason = _SIGN_IN_NOT_OFFERED.get(error.code or "")
    if reason is not None:
        return reason
    if error.category == "agent_call_unsupported" or (
        error.status_code == 405 and error.code is None
    ):
        return "this Cayu Cloud doesn't open Agent sign-ins for a person's own client"
    return None


class AgentSignIn:
    """The signed-in person's sign-in on one Agent, for a command that makes several requests.

    Each session Cloud opens lives two minutes whatever is done with it, so ``cookie`` opens a
    fresh one when the current one is about to end (or ``renew`` asks for it after the Agent
    refused it) and ends the one it replaces. A request already sent keeps the identity the
    router gave it at the start. ``close`` ends the last one. The value is sent only to
    ``url``, the Agent address Cloud named for it.
    """

    def __init__(self, client: CloudApiClient, application_id: str) -> None:
        self._client = client
        self._application_id = application_id
        self._session: _Session | None = _open_session(client, application_id)

    @property
    def url(self) -> str:
        assert self._session is not None
        return self._session.url

    @property
    def role(self) -> str:
        assert self._session is not None
        return self._session.role

    def __repr__(self) -> str:
        return f"AgentSignIn({self._session!r})"

    def cookie(self, *, renew: bool = False) -> str:
        """The ``Cookie`` header value for the next request to ``url``."""

        current = self._session
        if current is None:
            raise RuntimeError("The Agent sign-in was closed.")
        left = current.ends_at - _monotonic()
        if renew or left < _RENEW_MARGIN_SECONDS:
            fresh = _open_session(self._client, self._application_id)
            if fresh.url != current.url:
                _end_session(fresh)
                raise CloudApiError(
                    "api_response_invalid",
                    "Cayu Cloud named another address for the Agent's sign-in than before.",
                )
            self._session = fresh
            if left > 0:
                _end_session(current)
            current = fresh
        return current.cookie

    def close(self) -> None:
        session, self._session = self._session, None
        if session is not None and session.ends_at > _monotonic():
            _end_session(session)
