"""`cayu cloud agent call`: call an Agent's own routes as the person signed in to Cayu Cloud.

An Agent's own routes (a generated web app's ``/app`` routes, or any it serves) know people by the
identity Cayu Cloud's sign-in gives them. A browser gets it by signing in at the Agent's address;
this command gets the same one for the person signed in to ``cayu cloud``:

1. it asks Cloud for a short session on the Agent's host for that person
   (``POST /v1/applications/{id}/sign-in/session``): two minutes, for that one Agent and host;
2. it sends the call to the Agent's address with that session as the sign-in cookie, so Cloud's
   router adds the person's identity, with their role for the Agent, exactly as for their browser;
3. it keeps the session beside the CLI's login (``_cloud_agent_sign_ins``), so later calls reuse
   it until it ends instead of paying for a new one; ``cayu cloud logout`` ends it at the
   router's sign-out. ``--batch`` sends many requests in one command over one connection.

The session is sent only to the address Cloud names for it, never to Cloud's API, and never
printed. An Organization API key can't do this: only a person signs in to an Agent. This needs a
Cayu Cloud that opens these sessions and an Agent on Cloud sign-in.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO
from urllib.parse import quote, unquote, urlsplit

import httpx

from cayu.cli import _cloud_agent_sign_ins
from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_auth import CloudAuthError
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._output import note_output_kind

if TYPE_CHECKING:
    from cayu.cli._cloud_api import CloudApiClient

METHODS = ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE")
_BODYLESS = frozenset({"GET", "HEAD"})
#: The router's own sign-in paths on every Agent host, which a call never addresses.
_ROUTER_PATHS = "/.cayu/"
_SIGN_OUT_PATH = "/.cayu/sign-out"
_SESSION_COOKIE = "__Host-cayu-agent-session"
#: The router's header on its refusal of a session that ended.
_SIGN_IN_HEADER = "x-cayu-sign-in"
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
#: Failures of one request in a batch, which go on to the next; any other stops the batch.
_ONE_REQUESTS_ERRORS = frozenset({"agent_unreachable", "agent_answer_too_large"})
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
        help="Send requests to an Agent's own routes as you.",
        description=(
            "Send a request to a route of the Agent's own, at its address, as you. Cayu Cloud "
            "opens a two-minute sign-in for you on that one Agent, which the call carries; it is "
            "kept beside your login and reused by later calls until it ends, and ended on "
            "`cayu cloud logout`. Prints the Agent's answer; exits 1 when it isn't a success. "
            "--json sends a JSON body; --file and --form send a form instead, such as to an "
            "upload route, each file read from disk as it is sent. "
            "With --batch, reads one request per line from standard input and prints one JSON "
            "answer per line. Needs a person's sign-in (`cayu cloud login`), not an API key, "
            'and an Agent on Cloud sign-in (`[sign_in] mode = "cloud"` in its cayu-cloud.toml).'
        ),
    )
    call.add_argument("--application", required=True, help=APPLICATION_HELP)
    call.add_argument(
        "method", nargs="?", type=_method, metavar="METHOD", help=", ".join(METHODS) + "."
    )
    call.add_argument(
        "path",
        nargs="?",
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
        "--file",
        dest="files",
        action="append",
        type=_file_part,
        default=[],
        metavar="FIELD=PATH",
        help=(
            "Send the file at PATH as the form part FIELD, read from disk as it is sent, with "
            "its file name and a content type guessed from that name "
            "(application/octet-stream when it says nothing). Repeat it for several. "
            "Sends a multipart/form-data body; not with --json."
        ),
    )
    call.add_argument(
        "--form",
        action="append",
        type=_form_field,
        default=[],
        metavar="NAME=VALUE",
        help=(
            "A plain form field beside the --file parts. Repeat it for several. Not with --json; "
            "without --file the form is sent URL-encoded, as a browser sends one."
        ),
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
        "--batch",
        action="store_true",
        help=(
            "Read requests from standard input instead, one per line as METHOD PATH [JSON "
            "body], and print each answer as a JSON line (line, method, path, status, "
            "content_type, json or text, role; or error) as it comes back."
        ),
    )
    call.add_argument(
        "--envelope",
        action="store_true",
        help="Print the JSON envelope (status, content type and answer) instead of the answer.",
    )
    call.set_defaults(_cloud_render=render_call, _cloud_preflight=_preflight_call)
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


def _file_part(value: str) -> tuple[str, Path]:
    """``FIELD=PATH``: a regular file this user can read, checked before anything is sent."""

    field, separator, raw = value.partition("=")
    if not separator or not field or not raw:
        raise argparse.ArgumentTypeError("must be FIELD=PATH, such as file=./report.pdf")
    path = Path(raw)
    try:
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"{raw} isn't a regular file")
        with path.open("rb"):
            pass
    except OSError as exc:
        raise argparse.ArgumentTypeError(f"{raw} can't be read ({exc.strerror})") from None
    return field, path


def _form_field(value: str) -> tuple[str, str]:
    name, separator, field = value.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError("must be NAME=VALUE, such as title=March")
    return name, field


def _preflight_call(arguments: argparse.Namespace) -> None:
    """Refuse a form beside a JSON body, in a batch, or on a method that sends no body,
    before anything is sent to Cloud or the Agent."""

    if not (arguments.files or arguments.form):
        return
    if arguments.body is not None:
        raise ValueError(
            "--json sends a JSON body, and --file and --form send a form: give one or the other."
        )
    if arguments.batch:
        raise ValueError("--batch reads each request from standard input; give no other.")
    if arguments.method in _BODYLESS:
        raise ValueError(f"{arguments.method} sends no body; leave out --file and --form.")


class _Form:
    """A form body: the plain fields, then each file part, read from disk as it is sent.

    Each send opens the files again, so a request sent once more after the router refused the
    sign-in carries them whole. httpx streams each file in chunks with its length known up
    front, and guesses a part's content type from its file name (``mimetypes``).
    """

    def __init__(self, fields: list[tuple[str, str]], files: list[tuple[str, Path]]) -> None:
        self.fields = fields
        self.files = files

    def __repr__(self) -> str:
        # Names only, never what is sent.
        return f"_Form(fields={[name for name, _ in self.fields]!r}, files={self.files!r})"

    def request(
        self, opened: ExitStack
    ) -> tuple[dict[str, list[str]], list[tuple[str, tuple[str, BinaryIO]]]]:
        """The ``data`` and ``files`` of an httpx request, with the files open in ``opened``."""

        data: dict[str, list[str]] = {}
        for name, value in self.fields:
            data.setdefault(name, []).append(value)
        files: list[tuple[str, tuple[str, BinaryIO]]] = []
        for field, path in self.files:
            try:
                handle = opened.enter_context(path.open("rb"))
            except OSError as exc:
                raise ValueError(f"--file couldn't read {path} ({exc.strerror}).") from None
            files.append((field, (path.name, handle)))
        return data, files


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
    if arguments.batch:
        if arguments.method is not None or arguments.body is not None or arguments.envelope:
            raise ValueError("--batch reads each request from standard input; give no other.")
        return _batch(arguments, client=client, application_id=application_id)
    if arguments.method is None or arguments.path is None:
        raise ValueError("Give METHOD and PATH, or --batch to read requests from standard input.")
    body = (
        _Form(arguments.form, arguments.files)
        if arguments.files or arguments.form
        else _body(arguments.method, arguments.body)
    )
    sign_in = _KeptSignIn(client, application_id)
    try:
        with _agent_http(arguments) as http:
            answer, role = sign_in.send(
                http, method=arguments.method, path=arguments.path, body=body
            )
    finally:
        sign_in.close()
    result = {
        "operation": "agent.call",
        "application_id": application_id,
        "method": arguments.method,
        "path": arguments.path,
        "result": answer,
        "role": role,
        "_envelope": bool(arguments.envelope),
    }
    if not 200 <= answer["status"] < 300:
        result["_exit_status"] = 1
    return result


def _agent_http(arguments: argparse.Namespace) -> httpx.Client:
    """One client for every request of the command, so they share a connection to the Agent."""

    return httpx.Client(timeout=arguments.call_timeout_seconds, follow_redirects=False)


def _batch(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    """Send each request read from standard input, one per line (``METHOD PATH [JSON body]``,
    blank and ``#`` lines skipped), and print one JSON answer per line as each comes back. A
    line that can't be sent, or the Agent couldn't answer, is printed as its ``error``; the
    batch stops only when Cloud won't sign the person in."""

    sign_in = _KeptSignIn(client, application_id)
    sent = failed = 0
    try:
        with _agent_http(arguments) as http:
            for number, line in enumerate(sys.stdin, start=1):
                request = line.strip()
                if not request or request.startswith("#"):
                    continue
                sent += 1
                printed: dict[str, Any] = {"line": number}
                try:
                    method, path, body = _request_line(request)
                    printed.update(method=method, path=path)
                    answer, role = sign_in.send(http, method=method, path=path, body=body)
                except (argparse.ArgumentTypeError, ValueError) as exc:
                    printed["error"] = {"category": "invalid_input", "message": str(exc)}
                except CloudApiError as exc:
                    if exc.category not in _ONE_REQUESTS_ERRORS:
                        raise
                    printed["error"] = {"category": exc.category, "message": str(exc)}
                else:
                    printed.update(answer, role=role)
                if "error" in printed or not 200 <= printed["status"] < 300:
                    failed += 1
                note_output_kind("jsonl")
                print(json.dumps(printed, sort_keys=True), flush=True)
    finally:
        sign_in.close()
    result: dict[str, Any] = {
        "operation": "agent.call",
        "application_id": application_id,
        "result": {"requests": sent, "failed": failed},
        "_batch": True,
    }
    if failed:
        result["_exit_status"] = 1
    return result


def _request_line(line: str) -> tuple[str, str, bytes | None]:
    parts = line.split(None, 2)
    if len(parts) < 2:
        raise ValueError("A request line is METHOD PATH [JSON body].")
    method, path = _method(parts[0]), _path(parts[1])
    return method, path, _body(method, parts[2] if len(parts) == 3 else None)


def render_call(outcome: dict[str, Any]) -> str | None:
    """The Agent's answer as it gave it (JSON indented); the envelope with ``--envelope``."""

    if outcome.pop("_batch", False):
        # Each answer was printed as it came back.
        return ""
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
    def __init__(self, *, url: str, value: str, role: str, ends_at: float | None = None) -> None:
        self.url = url
        self.value = value
        self.role = role
        # Two minutes from when it was asked for, on this machine's monotonic clock: never from
        # Cloud's `expires_at`, which only this machine's wall clock could compare, and which
        # one running ahead of Cloud's would make look already over.
        self.ends_at = _monotonic() + SESSION_SECONDS if ends_at is None else ends_at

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
    # Its two minutes are counted from before the request, so it never outlives the estimate.
    asked_at = _monotonic()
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
    return _checked_session(answer, ends_at=asked_at + SESSION_SECONDS)


def agent_address(client: CloudApiClient, application_id: str) -> str:
    """The address Cloud serves the Agent at (``https://HOST``). Cloud names it only in the
    sign-in it opens for the person on that Agent, so this opens one and ends it at once."""

    session = _open_session(client, application_id)
    _end_session(session)
    return session.url


def _checked_session(answer: Mapping[str, Any], *, ends_at: float | None = None) -> _Session:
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
    return _Session(url=f"https://{parsed.netloc}", value=value, role=role, ends_at=ends_at)


def _call(
    http: httpx.Client,
    session: _Session,
    *,
    method: str,
    path: str,
    body: bytes | _Form | None,
    refusable: bool = False,
) -> dict[str, Any]:
    """The Agent's answer; with ``refusable``, raises ``_SignInRefused`` when the router refused
    the session instead of sending the request on."""

    headers = {"Accept": "application/json, text/plain;q=0.9, */*;q=0.1", "Cookie": session.cookie}
    if isinstance(body, bytes):
        headers["Content-Type"] = "application/json"
    request_name = f"{method} {path.split('?', 1)[0]}"
    try:
        with ExitStack() as opened:
            # A form sets its own Content-Type, with the multipart boundary.
            if isinstance(body, _Form):
                data, files = body.request(opened)
                stream = http.stream(
                    method, session.url + path, headers=headers, data=data, files=files
                )
            else:
                stream = http.stream(method, session.url + path, headers=headers, content=body)
            with stream as response:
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
    if refusable and _refused_sign_in(response):
        raise _SignInRefused
    return _answer(response, content)


class _SignInRefused(Exception):
    """The Agent's router refused the session (it ended, or the person may not open the Agent
    any more) and sent nothing to the Agent."""


def _refused_sign_in(response: httpx.Response) -> bool:
    """Whether the answer is the router's own refusal of the session: 401 with its
    ``X-Cayu-Sign-In: required``. A 401 the Agent gives on a route of its own keeps the
    session, so a route that wants other credentials never costs a sign-in per call."""

    return response.status_code == 401 and response.headers.get(_SIGN_IN_HEADER) == "required"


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


def _end_session(session: _Session, *, quiet: bool = False) -> None:
    """End the session at the router's sign-out; it ends by itself within two minutes if this
    can't, so a failure is only said (unless ``quiet``: one the router already refused)."""

    try:
        with httpx.Client(timeout=_SIGN_OUT_TIMEOUT_SECONDS, follow_redirects=False) as http:
            ended = http.post(session.url + _SIGN_OUT_PATH, headers={"Cookie": session.cookie})
        if ended.status_code < 400:
            return
    except httpx.RequestError:
        pass
    if quiet:
        return
    print(
        "cayu cloud: couldn't end the Agent sign-in now; it ends by itself within two minutes.",
        file=sys.stderr,
    )


def end_kept_entry(entry: Mapping[str, Any]) -> None:
    """End a sign-in kept beside the login (``_cloud_agent_sign_ins``) at its router, when it is
    still one Cloud could have issued; one that isn't is never sent anywhere."""

    try:
        session = _kept_session(entry)
    except CloudApiError:
        return
    _end_session(session)


def _kept_session(entry: Mapping[str, Any]) -> _Session:
    """A kept entry checked as Cloud's answer is, its end moved onto the monotonic clock."""

    url = entry.get("url")
    return _checked_session(
        {
            "url": url,
            "cookie": _SESSION_COOKIE,
            "session": entry.get("session"),
            "sign_out_url": f"{url}{_SIGN_OUT_PATH}",
            "role": entry.get("role"),
        },
        ends_at=_monotonic() + (float(entry["ends_at"]) - _cloud_agent_sign_ins._clock()),
    )


class _KeptSignIn:
    """The person's sign-in on one Agent for ``agent call``, reused across calls while it lives.

    It is the one kept beside the login (``_cloud_agent_sign_ins``) when there is one, else one
    Cloud opens now, kept there unless another process kept one first. The router refusing it
    (401: it ended, or the person was taken off the Agent) forgets it and sends the request once
    more with the one another process kept meanwhile or a new one; the router sent the refused
    request nowhere, so sending it again does nothing twice. ``close``
    ends only the ones this command opened and couldn't keep; a kept one lives on to its end.
    Without a saved login (an API key) nothing is kept and every one is ended, as before.
    """

    def __init__(self, client: CloudApiClient, application_id: str) -> None:
        self._client = client
        self._application_id = application_id
        login = client.login
        self._kept = (
            None
            if login is None
            else _cloud_agent_sign_ins.KeptSignIns(login, client.api_url.rstrip("/"))
        )
        self._session: _Session | None = None
        self._own: list[_Session] = []

    def __repr__(self) -> str:
        return f"_KeptSignIn({self._session!r})"

    def send(
        self, http: httpx.Client, *, method: str, path: str, body: bytes | _Form | None
    ) -> tuple[dict[str, Any], str]:
        """The Agent's answer to one request, and the role it was sent with."""

        session = self._current()
        login = self._client.login
        if login is not None and not _cloud_agent_sign_ins.login_is_current(login):
            # Signed out (or in as someone else) while this command runs: nothing more is sent
            # as the person, not even with a sign-in still in hand.
            raise CloudAuthError(
                "login_required", "The Cayu Cloud login this command started with is gone."
            )
        try:
            answer = _call(http, session, method=method, path=path, body=body, refusable=True)
        except _SignInRefused:
            session = self._replace(session)
            answer = _call(http, session, method=method, path=path, body=body)
        return answer, session.role

    def close(self) -> None:
        own, self._own, self._session = self._own, [], None
        for session in own:
            if session.ends_at > _monotonic():
                _end_session(session)

    def _current(self) -> _Session:
        session = self._session
        if session is not None and session.ends_at > _monotonic():
            return session
        if self._kept is not None:
            entry = self._kept.live(self._application_id)
            if entry is not None:
                try:
                    self._session = _kept_session(entry)
                    return self._session
                except (CloudApiError, ValueError):
                    self._kept.forget(self._application_id, str(entry.get("session")))
        return self._open()

    def _replace(self, refused: _Session) -> _Session:
        self._session = None
        if refused in self._own:
            self._own.remove(refused)
        _end_session(refused, quiet=True)
        if self._kept is not None:
            newer = self._kept.forget(self._application_id, refused.value)
            if newer is not None:
                try:
                    self._session = _kept_session(newer)
                    return self._session
                except (CloudApiError, ValueError):
                    self._kept.forget(self._application_id, str(newer.get("session")))
        return self._open()

    def _open(self) -> _Session:
        session = _open_session(self._client, self._application_id)
        self._session = session
        left = session.ends_at - _monotonic()
        if self._kept is None or not self._kept.keep(
            self._application_id,
            {
                "url": session.url,
                "session": session.value,
                "role": session.role,
                "ends_at": _cloud_agent_sign_ins._clock() + left,
            },
        ):
            self._own.append(session)
        return session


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
