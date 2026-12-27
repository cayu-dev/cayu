"""Read a Cayu server's own API, and find a Cayu Cloud Agent's with the CLI's Cloud login.

Read commands that inspect durable state (`cayu task`) open a local store, or, with
`--application NAME`, read the Agent on Cayu Cloud. For the Agent they read the same
authenticated API its Developer dashboard uses, at the Agent's own address: the CLI signs
in to Cayu Cloud as `cayu cloud` does (`cayu cloud login`, `--context` or
`CAYU_CLOUD_API_KEY`), asks Cloud for the Agent's Cayu address (`cayu cloud service
status`) and its Developer dashboard login (`cayu cloud service credentials`), and sends
that login to the Agent. Nothing is written locally.

`CayuApi` is the part that knows nothing about Cayu Cloud: a Cayu server's API under a
mount URL, with an optional `Authorization` value. `open_cloud_agent_api` is how Cayu
Cloud supplies both.
"""

from __future__ import annotations

import argparse
import base64
import ipaddress
import math
import re
import sys
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

import httpx

from cayu.cli._cloud_diagnostics import safe_text

if TYPE_CHECKING:
    from cayu.cli._cloud_agent_call import AgentSignIn
    from cayu.cli._cloud_api import CloudApiClient

# FastAPI's answer for a path no route serves, as opposed to a route's own "not found".
_ROUTE_NOT_FOUND = "Not Found"
# Cayu Cloud's refusal codes for a read it forwards to an Agent (`agent-read`), by the category
# they are reported as. Only a plain route-not-found 404 means Cloud has no such route.
_FORWARDED_READ_CODES = {
    "agent_read_not_served": "not_served",
    "agent_read_path_not_allowed": "unsupported",
    "credentials_rejected": "credentials_rejected",
    "identity_refused": "credentials_rejected",
    "agent_start_failed": "not_serving",
    "agent_not_serving": "no_address",
    "too_large": "too_large",
    "agent_answer_invalid": "not_cayu",
    "agent_answer_refused": "unsafe_response",
}
# The most bytes one answer may carry; a full page of session events with payloads fits.
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_MAX_DETAIL_CHARS = 512
# A refusal code worth repeating: a short identifier, like `role_forbidden`.
_REFUSAL_CODE = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
# The answers a Cayu route gives for success: 200 for a read, 201 for a created resource (an
# imported eval corpus) and 202 for accepted asynchronous work (an eval run admitted or
# cancelled).
_SUCCESS_STATUSES = frozenset({200, 201, 202})
# Agent states in which its web process can't answer; Cloud wakes a sleeping one.
_NOT_SERVING_STATUSES = frozenset({"stopping", "stopped", "deleting", "archived", "failed"})
#: How long a read waits for a sleeping Cloud Agent it woke (``--wake-timeout-seconds``).
DEFAULT_WAKE_TIMEOUT_SECONDS = 180.0
# Failures of one read that say nothing about the next: the Agent was waking, or the request
# timed out or could not connect.
_TRANSIENT_CATEGORIES = frozenset({"starting", "timeout", "unreachable"})


class CayuApiError(RuntimeError):
    """A Cayu API read that could not be answered, with a stable ``category``.

    ``detail`` is the route's own bounded reason for refusing the request, when it gave one,
    for callers that tell one refusal of a route from another, and ``code`` the machine code
    of a structured refusal (such as ``role_forbidden``).
    """

    def __init__(
        self,
        category: str,
        message: str,
        *,
        status_code: int | None = None,
        detail: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.detail = detail
        self.code = code

    @property
    def transient(self) -> bool:
        """Whether the same read may succeed later: the server was starting, slow, out of
        reach, or failed with a 5xx. A command that waits on the server reads again."""

        if self.category in _TRANSIENT_CATEGORIES:
            return True
        return self.category == "server_error" and (self.status_code or 0) >= 500


class CayuApiNotFound(CayuApiError):
    """The route answered that the requested resource does not exist."""

    def __init__(self, message: str) -> None:
        super().__init__("not_found", message, status_code=404, detail=message)


class CayuApi:
    """JSON client for one Cayu server's reads and explicit one-shot mutations.

    ``url`` is where the server mounts Cayu: an application that embeds it with
    ``mount_cayu(..., path="/cayu")`` serves the API at ``/cayu/api/``, and ``cayu serve``
    at ``/api/`` on the same origin. The first read tries the mount's ``api/`` and falls
    back to ``/api/`` only when no route answers there, as Cayu Cloud does.
    """

    def __init__(
        self,
        url: str,
        *,
        authorization: str | None = None,
        description: str = "The Cayu server",
        http: httpx.Client | None = None,
        timeout_seconds: float = 30.0,
        wake_timeout_seconds: float = DEFAULT_WAKE_TIMEOUT_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        notice: Callable[[str], None] | None = None,
        offers_wake_option: bool = False,
        root_fallback: bool = True,
        authorization_provider: Callable[[], str] | None = None,
        rejected_authorization: Callable[[str], str] | None = None,
        cookie_provider: Callable[[bool], str] | None = None,
    ) -> None:
        parts = urlsplit(url)
        if authorization_provider is not None:
            authorization = authorization_provider()
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise CayuApiError("invalid_url", f"{description}'s Cayu URL is not an HTTP(S) URL.")
        if cookie_provider is not None and (parts.scheme != "https" or authorization is not None):
            raise CayuApiError(
                "invalid_url",
                f"{description}'s sign-in cookie goes only to an HTTPS URL, and alone.",
            )
        if parts.scheme == "http" and authorization is not None and not _is_loopback(parts):
            raise CayuApiError(
                "invalid_url", f"{description}'s Cayu URL must use HTTPS to send credentials."
            )
        self._origin = f"{parts.scheme}://{parts.netloc}"
        mounted = parts.path.rstrip("/") + "/api"
        # Without ``root_fallback`` only the mount is read: a route that forwards to the
        # server (Cayu Cloud's ``agent-read``) has nothing at its origin's ``/api/``.
        self._candidates = tuple(dict.fromkeys((mounted, "/api") if root_fallback else (mounted,)))
        self._base: str | None = None
        self._headers = {"Accept": "application/json"}
        if authorization is not None:
            self._headers["Authorization"] = authorization
        self._credential_parts = _authorization_secrets(authorization)
        # A login that expires (a `cayu cloud login` token) is asked for before each request,
        # and replaced once when the server rejects it.
        self._authorization_provider = authorization_provider
        self._rejected_authorization = rejected_authorization
        # A person's sign-in on a Cloud Agent: a session cookie the router turns into their
        # identity, asked for before each request (``False``) and renewed once when the Agent
        # rejects it (``True``).
        self._cookie_provider = cookie_provider
        if cookie_provider is not None:
            self._set_cookie(cookie_provider(False))
        self.description = description
        self._http = http
        self._owns_http = http is None
        self._timeout = httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds))
        self._wake_timeout_seconds = wake_timeout_seconds
        # Whether the command reading through this API takes --wake-timeout-seconds, so an
        # Agent that is still starting can point at it.
        self._offers_wake_option = offers_wake_option
        self._notice = _stderr_notice if notice is None else notice
        self._told_waking = False
        self._sleep = sleep
        self._monotonic = monotonic

    @property
    def origin(self) -> str:
        """The server this API is on (scheme and host), as resolved for a Cloud Agent."""

        return self._origin

    def get(
        self,
        path: str,
        *,
        query: Mapping[str, str | Sequence[str]] | None = None,
        resource: str,
        any_size: bool = False,
    ) -> Any:
        """GET ``path`` under the API and return its JSON body.

        ``resource`` names what is read in messages, for example ``"tasks"``. A route the
        server doesn't serve raises ``CayuApiError("unsupported")``; a route's own 404
        raises ``CayuApiNotFound``. ``any_size`` reads an answer over ``MAX_RESPONSE_BYTES``
        too: one record that can be as large as its store holds, which no narrower request
        returns in parts.
        """

        return self._request("GET", path, query, None, resource, any_size)

    def post(
        self,
        path: str,
        body: Mapping[str, Any],
        *,
        query: Mapping[str, str | Sequence[str]] | None = None,
        resource: str,
    ) -> Any:
        """POST a JSON request that is safe to send again and return its answer.

        That is a read (such as a session rollup page) or a write the server deduplicates
        by its content (such as an eval corpus import). Errors are reported as for ``get``;
        a server that predates the route answers ``CayuApiError("unsupported")``.
        """

        return self._request("POST", path, query, body, resource)

    def mutate(
        self,
        path: str,
        body: Mapping[str, Any],
        *,
        resource: str,
        operation_id: str | None = None,
    ) -> Any:
        """Dispatch once to a discovered API; never retry a possibly committed write.

        Discovery is a read. A timeout, lost response or proxy error after POST is
        ambiguous; callers retain their original operation identity for explicit retry.
        """
        if self._base is None:
            self.get("/app", resource="agent")
        assert self._base is not None
        self._refresh_authorization()
        headers = dict(self._headers)
        if operation_id is not None:
            headers["Idempotency-Key"] = operation_id
        try:
            response = self._bounded_request(
                "POST",
                self._origin + self._base + path,
                None,
                body,
                resource,
                headers=headers,
            )
        except (httpx.HTTPError, CayuApiError) as exc:
            raise CayuApiError(
                "outcome_unknown",
                "The server did not confirm the mutation. It may have completed; inspect "
                "the result before retrying, using the same operation ID and request.",
            ) from exc
        if response.status_code >= 500:
            raise CayuApiError(
                "outcome_unknown",
                "The server did not confirm the mutation. It may have completed; inspect "
                "the result before retrying, using the same operation ID and request.",
                status_code=response.status_code,
            )
        try:
            return self._body(response, resource)
        except CayuApiError as exc:
            if response.status_code in _SUCCESS_STATUSES:
                raise CayuApiError(
                    "outcome_unknown",
                    "The mutation returned no readable receipt; inspect its result before retrying.",
                ) from exc
            raise

    def _request(
        self,
        method: str,
        path: str,
        query: Mapping[str, str | Sequence[str]] | None,
        body: Mapping[str, Any] | None,
        resource: str,
        any_size: bool = False,
    ) -> Any:
        if self._base is not None:
            return self._read(method, self._base, path, query, body, resource, any_size)
        missing: list[str] = []
        method_refused = False
        for base in self._candidates:
            try:
                answer = self._read(method, base, path, query, body, resource, any_size)
            except _RouteMissing as exc:
                missing.append(f"{base}/")
                method_refused = method_refused or exc.status_code == 405
                continue
            self._base = base
            return answer
        if method_refused:
            # A route matched the path but not the method: an older Cayu without this route.
            raise CayuApiError(
                "unsupported",
                f"{self.description} can't serve {resource}. Its Cayu may be older than this CLI.",
                status_code=405,
            )
        raise CayuApiError(
            "not_served",
            f"{self.description} does not serve Cayu's API at {' or '.join(missing)}.",
            status_code=404,
        )

    def close(self) -> None:
        if self._http is not None and self._owns_http:
            self._http.close()
            self._http = None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=self._timeout, follow_redirects=False)
        return self._http

    def _read(
        self,
        method: str,
        base: str,
        path: str,
        query: Mapping[str, str | Sequence[str]] | None,
        body: Mapping[str, Any] | None,
        resource: str,
        any_size: bool = False,
    ) -> Any:
        deadline = self._monotonic() + self._wake_timeout_seconds
        replaced = False
        while True:
            if not replaced:
                self._refresh_authorization()
            try:
                response = self._bounded_request(
                    method, self._origin + base + path, query, body, resource, any_size=any_size
                )
            except httpx.TimeoutException as exc:
                message = f"{self.description} did not answer in time."
                if any_size:
                    message += " A large record takes longer; wait for it with --timeout-seconds."
                raise CayuApiError("timeout", message) from exc
            except httpx.HTTPError as exc:
                raise CayuApiError(
                    "unreachable", f"Could not connect to {self.description.lower()}."
                ) from exc
            if response.status_code == 503 and (
                "retry-after" in response.headers or _starting(response)
            ):
                # Cayu Cloud is waking a sleeping Agent; this request did the waking.
                if self._monotonic() >= deadline:
                    raise CayuApiError("starting", self._starting_message(), status_code=503)
                if not self._told_waking:
                    self._told_waking = True
                    self._notice(
                        f"{self.description} is waking up; waiting up to "
                        f"{_duration(self._wake_timeout_seconds)}."
                    )
                self._sleep(_retry_after_seconds(response.headers.get("retry-after", "1")))
                continue
            if response.status_code == 401 and not replaced and self._replace_authorization():
                replaced = True
                continue
            return self._body(response, resource)

    def _set_authorization(self, authorization: str) -> None:
        self._headers["Authorization"] = authorization
        # Earlier values stay screened: an answer must never repeat any of them.
        self._credential_parts = tuple(
            dict.fromkeys((*self._credential_parts, *_authorization_secrets(authorization)))
        )

    def _set_cookie(self, cookie: str) -> None:
        self._headers["Cookie"] = cookie
        _, _, value = cookie.partition("=")
        self._credential_parts = tuple(
            dict.fromkeys((*self._credential_parts, *((value,) if value else ())))
        )

    def _refresh_authorization(self) -> None:
        if self._authorization_provider is not None:
            self._set_authorization(self._authorization_provider())
        if self._cookie_provider is not None:
            self._set_cookie(self._cookie_provider(False))

    def _replace_authorization(self) -> bool:
        """Ask for a replacement of the rejected login; whether there is a new one."""

        if self._cookie_provider is not None:
            current_cookie = self._headers.get("Cookie")
            try:
                replacement_cookie = self._cookie_provider(True)
            except Exception:
                return False
            if replacement_cookie == current_cookie:
                return False
            self._set_cookie(replacement_cookie)
            return True
        current = self._headers.get("Authorization")
        if self._rejected_authorization is None or current is None:
            return False
        try:
            replacement = self._rejected_authorization(current)
        except Exception:
            # No replacement could be had; the 401 is reported as it is.
            return False
        if replacement == current:
            return False
        self._set_authorization(replacement)
        return True

    def _starting_message(self) -> str:
        if self._wake_timeout_seconds <= 0:
            message = f"{self.description} is starting and could not answer yet; try again"
            hint = ", or wait for it with --wake-timeout-seconds."
        else:
            message = (
                f"{self.description} is starting and didn't answer within "
                f"{self._wake_timeout_seconds:g} seconds; try again"
            )
            hint = ", or wait longer with --wake-timeout-seconds."
        return message + (hint if self._offers_wake_option else ".")

    def _bounded_request(
        self,
        method: str,
        url: str,
        query: Mapping[str, str | Sequence[str]] | None,
        body: Mapping[str, Any] | None,
        resource: str,
        *,
        headers: Mapping[str, str] | None = None,
        any_size: bool = False,
    ) -> httpx.Response:
        """Send one request, reading at most ``MAX_RESPONSE_BYTES`` of its (decoded) answer,
        or with ``any_size`` all of it."""

        with self._client().stream(
            method,
            url,
            params=None if query is None else dict(query),
            json=None if body is None else dict(body),
            headers=self._headers if headers is None else headers,
        ) as response:
            limit = None if any_size else MAX_RESPONSE_BYTES
            return self._read_whole(response, resource, limit=limit)

    def _read_whole(
        self, response: httpx.Response, resource: str, *, limit: int | None
    ) -> httpx.Response:
        """The streamed ``response`` read into memory, at most ``limit`` bytes (``None``: all).

        Callers pass ``MAX_RESPONSE_BYTES`` as they run, so a patch of it reaches them.
        """

        received = bytearray()
        for chunk in response.iter_bytes():
            received.extend(chunk)
            if limit is not None and len(received) > limit:
                raise CayuApiError(
                    "too_large",
                    f"{self.description}'s answer for {resource} is larger than the CLI "
                    "reads at once; narrow the request.",
                    status_code=response.status_code,
                )
        # `iter_bytes` already decoded any Content-Encoding, so the rebuilt answer must not
        # claim to be encoded.
        return httpx.Response(
            response.status_code,
            headers=[
                (key, value)
                for key, value in response.headers.multi_items()
                if key.lower() not in {"content-encoding", "content-length"}
            ],
            content=bytes(received),
        )

    def post_event_stream(
        self,
        path: str,
        body: Mapping[str, Any],
        *,
        resource: str,
        headers: Mapping[str, str] | None = None,
    ) -> Generator[dict[str, Any] | None]:
        """POST once to a route that answers with Server-Sent Events, and yield each event.

        Like ``mutate``: finding the API is a read (it wakes a sleeping Cloud Agent), the POST
        is sent once and never retried, and a failure that may follow an admitted request
        raises ``CayuApiError("outcome_unknown")``. A refusal raises as ``get`` does. Each
        event is yielded as ``{"event": NAME, "data": JSON}`` (``NAME`` is ``message`` unless
        the frame names one), and a heartbeat comment as ``None``, so a caller can stop on
        its own deadline. Once an event arrived, a lost connection raises
        ``CayuApiError("stream_lost")``. Closing the iterator closes the connection; a Cayu
        server goes on with the work.
        """

        if self._base is None:
            self.get("/app", resource="agent")
        assert self._base is not None
        self._refresh_authorization()
        request_headers = {**self._headers, "Accept": "text/event-stream", **(headers or {})}
        unknown = (
            "The server did not confirm the request. It may have been admitted; inspect the "
            "result before sending it again."
        )
        started = False
        try:
            with self._client().stream(
                "POST",
                self._origin + self._base + path,
                json=dict(body),
                headers=request_headers,
            ) as response:
                if response.status_code >= 500:
                    raise CayuApiError("outcome_unknown", unknown, status_code=response.status_code)
                if response.status_code not in _SUCCESS_STATUSES:
                    refusal = self._read_whole(response, resource, limit=MAX_RESPONSE_BYTES)
                    self._body(refusal, resource)
                    raise CayuApiError(  # `_body` raises for every status but a success.
                        "server_error",
                        f"{self.description} answered HTTP {response.status_code} for {resource}.",
                        status_code=response.status_code,
                    )
                content_type = response.headers.get("content-type", "")
                if not content_type.startswith("text/event-stream"):
                    raise CayuApiError(
                        "outcome_unknown",
                        f"{self.description} did not answer {resource} with an event stream. "
                        "It may have been admitted; inspect the result before sending it again.",
                        status_code=response.status_code,
                    )
                for frame in _sse_frames(response.iter_lines()):
                    if frame is not None:
                        self.ensure_safe_output(frame)
                        started = True
                    yield frame
        except httpx.ConnectError as exc:
            # Nothing was sent.
            raise CayuApiError(
                "unreachable", f"Could not connect to {self.description.lower()}."
            ) from exc
        except httpx.HTTPError as exc:
            if started:
                raise CayuApiError(
                    "stream_lost", f"{self.description} stopped answering {resource}."
                ) from exc
            raise CayuApiError("outcome_unknown", unknown) from exc

    def ensure_safe_output(self, value: Any) -> None:
        """Refuse publication of the active credential, including JSON object keys."""
        if not self._credential_parts:
            return
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                if any(secret in item for secret in self._credential_parts):
                    raise CayuApiError(
                        "unsafe_response", "The server returned credential-bearing content."
                    )
            elif isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)

    def _body(self, response: httpx.Response, resource: str) -> Any:
        established = self._base is not None
        status = response.status_code
        # Inspect decoded JSON before error details or successful bodies reach consumers.
        # Field-name heuristics cannot recognize opaque tokens or Basic credentials.
        try:
            body = response.json()
        except ValueError:
            body, valid_json = None, False
            self.ensure_safe_output(response.text)
        else:
            valid_json = True
            self.ensure_safe_output(body)
        detail = _detail(body)
        if status == 401:
            raise CayuApiError(
                "credentials_rejected",
                f"{self.description} did not accept the credentials for reading {resource}.",
                status_code=status,
            )
        if status == 403:
            # The credentials were accepted, but this caller may not do this: the role, an
            # access scope or another rule refused it. Keep the route's own reason.
            code = _code(body)
            raise CayuApiError(
                "forbidden",
                f"{self.description} refused the {resource} request"
                + (f": {detail}" if detail else ".")
                + (f" ({code})" if code else ""),
                status_code=status,
                detail=detail,
                code=code,
            )
        code = _code(body) if status not in _SUCCESS_STATUSES else None
        category = _FORWARDED_READ_CODES.get(code) if code is not None else None
        if category is not None:
            # Cayu Cloud's own answer for a read it forwards (`agent-read`), not the Agent's.
            raise CayuApiError(
                category,
                f"{self.description} couldn't be read for {resource}"
                + (f": {detail}" if detail else ".")
                + f" ({code})",
                status_code=status,
                detail=detail,
                code=code,
            )
        if status == 404:
            if detail is None or detail == _ROUTE_NOT_FOUND:
                if not established:
                    raise _RouteMissing
                raise CayuApiError(
                    "unsupported",
                    f"{self.description} runs a Cayu that doesn't serve {resource} yet; "
                    "deploy it with a newer Cayu.",
                    status_code=404,
                )
            raise CayuApiNotFound(detail)
        if status == 405 and not established:
            # Another app's route at this base (such as a page served for any GET), or an
            # older Cayu's; the next base, or the caller, tells which.
            raise _RouteMissing(405)
        if status in {405, 501}:
            raise CayuApiError(
                "unsupported",
                f"{self.description} can't serve {resource}"
                + (f": {detail}" if detail else ".")
                + ("" if detail else " Its Cayu may be older than this CLI."),
                status_code=status,
            )
        if status in {400, 409, 413, 414, 422}:
            raise CayuApiError(
                "request_rejected",
                f"{self.description} rejected the {resource} request"
                + (f": {detail}" if detail else f" (HTTP {status})."),
                status_code=status,
                detail=detail,
                code=code,
            )
        if status not in _SUCCESS_STATUSES:
            raise CayuApiError(
                "server_error",
                f"{self.description} answered HTTP {status} for {resource}.",
                status_code=status,
                code=code,
            )
        if not valid_json:
            if not established:
                raise _RouteMissing
            raise CayuApiError("not_cayu", f"{self.description} did not answer {resource} as Cayu.")
        return body


class DeferredCayuApi(CayuApi):
    """A `CayuApi` opened by ``open_api`` on its first request, so readers that are never
    used never sign in. ``description`` names the server in messages until then."""

    def __init__(self, open_api: Callable[[], CayuApi], *, description: str) -> None:
        # Deliberately not `CayuApi.__init__`: every request goes to the opened API.
        self.description = description
        self._open_api = open_api
        self._opened: CayuApi | None = None

    def _api(self) -> CayuApi:
        if self._opened is None:
            self._opened = self._open_api()
            self.description = self._opened.description
        return self._opened

    @property
    def origin(self) -> str:
        return self._api().origin

    def get(
        self,
        path: str,
        *,
        query: Mapping[str, str | Sequence[str]] | None = None,
        resource: str,
        any_size: bool = False,
    ) -> Any:
        return self._api().get(path, query=query, resource=resource, any_size=any_size)

    def post(
        self,
        path: str,
        body: Mapping[str, Any],
        *,
        query: Mapping[str, str | Sequence[str]] | None = None,
        resource: str,
    ) -> Any:
        return self._api().post(path, body, query=query, resource=resource)

    def mutate(
        self,
        path: str,
        body: Mapping[str, Any],
        *,
        resource: str,
        operation_id: str | None = None,
    ) -> Any:
        return self._api().mutate(path, body, resource=resource, operation_id=operation_id)

    def post_event_stream(
        self,
        path: str,
        body: Mapping[str, Any],
        *,
        resource: str,
        headers: Mapping[str, str] | None = None,
    ) -> Generator[dict[str, Any] | None]:
        return self._api().post_event_stream(path, body, resource=resource, headers=headers)

    def ensure_safe_output(self, value: Any) -> None:
        if self._opened is not None:
            self._opened.ensure_safe_output(value)

    def close(self) -> None:
        if self._opened is not None:
            self._opened.close()


#: The most bytes one Server-Sent Event's data may hold; a Cayu server's own bound is lower.
MAX_EVENT_BYTES = 8 * 1024 * 1024


def _sse_frames(lines: Iterator[str]) -> Iterator[dict[str, Any] | None]:
    """Parse Server-Sent Events: each event's name and JSON data, ``None`` for a comment."""

    import json

    name: str | None = None
    data: list[str] = []
    size = 0
    for line in lines:
        if not line:
            if data:
                try:
                    parsed = json.loads("\n".join(data))
                except ValueError:
                    raise CayuApiError(
                        "not_cayu", "The server sent an event that isn't JSON."
                    ) from None
                yield {"event": name or "message", "data": parsed}
            name, data, size = None, [], 0
            continue
        if line.startswith(":"):
            yield None
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            name = value
        elif field == "data":
            size += len(value) + 1
            if size > MAX_EVENT_BYTES:
                raise CayuApiError(
                    "too_large", "The server sent an event larger than the CLI reads."
                )
            data.append(value)


class _RouteMissing(Exception):
    """No route served the path at this API base."""

    def __init__(self, status_code: int = 404) -> None:
        super().__init__(status_code)
        self.status_code = status_code


def _authorization_secrets(authorization: str | None) -> tuple[str, ...]:
    if not authorization:
        return ()
    secrets = {authorization}
    parts = authorization.split(maxsplit=1)
    if len(parts) == 2:
        scheme, payload = parts[0], parts[1].strip()
        secrets.add(payload)
        if scheme.lower() == "basic":
            try:
                decoded = base64.b64decode(payload, validate=True).decode("utf-8")
            except (ValueError, UnicodeError):
                pass
            else:
                secrets.add(decoded)
                _, separator, password = decoded.partition(":")
                if separator and password:
                    secrets.add(password)
    return tuple(secret for secret in secrets if secret)


def basic_authorization(username: str, password: str) -> str:
    """The ``Authorization`` value of a Cayu operator login."""

    credentials = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return f"Basic {credentials}"


def open_cloud_agent_api(
    application: str,
    *,
    context: Path | None = None,
    timeout_seconds: float = 30.0,
    wake_timeout_seconds: float = DEFAULT_WAKE_TIMEOUT_SECONDS,
    offers_wake_option: bool = False,
    http: httpx.Client | None = None,
) -> CayuApi:
    """The Cayu API of the Cayu Cloud Agent ``application`` (its slug or name).

    Signs in to Cayu Cloud the way `cayu cloud` does, with ``context`` standing for its
    ``--context``, then reads it as `cloud_agent_api` does.
    """

    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_auth import CloudAuthError
    from cayu.cli.cloud import CloudCommandError, cloud_client, resolve_application_id

    try:
        client = cloud_client(context=context, timeout_seconds=timeout_seconds)
        application_id = resolve_application_id(client, application)
    except (CloudApiError, CloudAuthError, CloudCommandError) as exc:
        raise CayuApiError(exc.category, str(exc)) from None
    return cloud_agent_api(
        client,
        application_id,
        timeout_seconds=timeout_seconds,
        wake_timeout_seconds=wake_timeout_seconds,
        offers_wake_option=offers_wake_option,
        http=http,
    )


def cloud_agent_api(
    client: CloudApiClient,
    application_id: str,
    *,
    timeout_seconds: float = 30.0,
    wake_timeout_seconds: float = DEFAULT_WAKE_TIMEOUT_SECONDS,
    offers_wake_option: bool = False,
    http: httpx.Client | None = None,
) -> CayuApi:
    """The Cayu API of the Agent ``application_id``, found with a signed-in ``client``.

    Raises ``CayuApiError`` with Cloud's category (and HTTP status) when Cloud refuses,
    ``"not_serving"`` when the Agent's service is stopped or failing, and ``"no_address"``
    when it serves no Cayu address (an Agent without a web process).
    """

    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_auth import CloudAuthError
    from cayu.cli.cloud import CloudCommandError, operator_credentials

    try:
        cayu_url = _serving_cayu_url(client, application_id)
        login = operator_credentials(client, application_id=application_id)
        authorization = basic_authorization(login["username"], login["password"])
    except CloudApiError as exc:
        raise CayuApiError(exc.category, str(exc), status_code=exc.status_code) from None
    except (CloudAuthError, CloudCommandError) as exc:
        raise CayuApiError(exc.category, str(exc)) from None
    return CayuApi(
        cayu_url,
        authorization=authorization,
        description=f"The Agent {application_id}",
        http=http,
        timeout_seconds=timeout_seconds,
        wake_timeout_seconds=wake_timeout_seconds,
        offers_wake_option=offers_wake_option,
    )


def cloud_agent_person_api(
    client: CloudApiClient,
    application_id: str,
    sign_in: AgentSignIn,
    *,
    timeout_seconds: float = 30.0,
    wake_timeout_seconds: float = DEFAULT_WAKE_TIMEOUT_SECONDS,
    offers_wake_option: bool = False,
    http: httpx.Client | None = None,
) -> CayuApi:
    """The Cayu API of the Agent ``application_id`` as the person ``sign_in`` signed in.

    Each request carries the person's Agent session as the router's cookie, at the address
    Cloud named for that session with the Agent's Cayu mount path, and nothing else: the
    router adds the person's identity and role, so the Agent records who asked. Raises as
    ``cloud_agent_api`` does when the Agent serves no Cayu address.
    """

    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_auth import CloudAuthError
    from cayu.cli.cloud import CloudCommandError

    try:
        cayu_url = _serving_cayu_url(client, application_id)
    except CloudApiError as exc:
        raise CayuApiError(exc.category, str(exc), status_code=exc.status_code) from None
    except (CloudAuthError, CloudCommandError) as exc:
        raise CayuApiError(exc.category, str(exc)) from None

    def cookie(renew: bool) -> str:
        # A renewal asks Cloud again with the CLI's login, which may have gone meanwhile (a
        # logout elsewhere, a refused refresh): reported like any other failed request.
        try:
            return sign_in.cookie(renew=renew)
        except CloudApiError as exc:
            raise CayuApiError(exc.category, str(exc), status_code=exc.status_code) from None
        except CloudAuthError as exc:
            raise CayuApiError(exc.category, str(exc)) from None

    return CayuApi(
        sign_in.url + urlsplit(cayu_url).path,
        cookie_provider=cookie,
        description=f"The Agent {application_id}",
        http=http,
        timeout_seconds=timeout_seconds,
        wake_timeout_seconds=wake_timeout_seconds,
        offers_wake_option=offers_wake_option,
    )


def _serving_cayu_url(client: CloudApiClient, application_id: str) -> str:
    """The Agent's Cayu URL from its service status; ``CayuApiError`` when it serves none."""

    service = client.request("GET", f"/v1/applications/{quote(application_id)}/service")
    status = service.get("status")
    cayu_url = service.get("cayu_url")
    if status in _NOT_SERVING_STATUSES:
        raise CayuApiError(
            "not_serving",
            f"The Agent {application_id}'s service is {status}, so it can't be read. "
            "`cayu cloud service status` shows why.",
        )
    if not isinstance(cayu_url, str) or not cayu_url:
        # For example a worker-only Agent, whose worker may still be running tasks.
        raise CayuApiError(
            "no_address",
            f"The Agent {application_id} serves no Cayu address, so its Cayu API can't be "
            "read; an Agent without a [web] process has none.",
        )
    return cayu_url


def cloud_agent_read_api(
    client: CloudApiClient,
    application_id: str,
    *,
    timeout_seconds: float = 30.0,
    wake_timeout_seconds: float = DEFAULT_WAKE_TIMEOUT_SECONDS,
    offers_wake_option: bool = False,
    http: httpx.Client | None = None,
) -> CayuApi:
    """The Agent's task reads through Cayu Cloud's ``agent-read`` route, with the caller's
    own Cloud login or API key (a ``read`` scope is enough).

    Cloud forwards only ``GET`` of ``api/tasks``, ``api/tasks/latest`` and
    ``api/tasks/{id}``, with the Agent's operator login added on Cloud's side, and answers
    with the Agent's status and body. A Cloud without the route answers its first read with
    a plain route-not-found 404, which raises ``CayuApiError("not_served")``.
    """

    def authorization() -> str:
        provider = client.api_key_provider
        return f"Bearer {client.api_key if provider is None else provider()}"

    def rejected(authorization: str) -> str:
        replace = client.rejected_api_key_provider
        if replace is None:
            return authorization
        return f"Bearer {replace(authorization.removeprefix('Bearer '))}"

    return CayuApi(
        f"{client.api_url.rstrip('/')}/v1/applications/{quote(application_id, safe='')}/agent-read",
        authorization_provider=authorization,
        rejected_authorization=rejected,
        description=f"The Agent {application_id}",
        http=http,
        timeout_seconds=timeout_seconds,
        wake_timeout_seconds=wake_timeout_seconds,
        offers_wake_option=offers_wake_option,
        root_fallback=False,
    )


def _starting(response: httpx.Response) -> bool:
    """Whether a 503 is Cayu Cloud's ``starting``: the Agent it woke is not serving yet."""

    try:
        return _code(response.json()) == "starting"
    except ValueError:
        return False


def _code(body: Any) -> str | None:
    """The machine code of a structured refusal (``{"detail": {"code": ...}}``), if plain."""

    detail = body.get("detail") if isinstance(body, dict) else None
    code = detail.get("code") if isinstance(detail, dict) else None
    if not isinstance(code, str) or not _REFUSAL_CODE.fullmatch(code):
        return None
    # Screened like the reason: an identifier can still look like a token.
    return safe_text(code, 64)


def _detail(body: Any) -> str | None:
    """The server's own bounded ``detail``, never a request value it echoes."""

    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        # A structured refusal, such as `{"code": "session_not_found", "message": ...}`.
        detail = detail.get("message")
    if isinstance(detail, list):
        # FastAPI request validation: name each rejected parameter and its rule.
        parts = []
        for item in detail[:10]:
            if not isinstance(item, dict):
                continue
            location = item.get("loc")
            name = (
                ".".join(str(part) for part in location[1:] or location)
                if isinstance(location, list) and location
                else None
            )
            message = item.get("msg")
            if isinstance(message, str):
                parts.append(f"{name}: {message}" if name else message)
        detail = "; ".join(parts) or None
    if not isinstance(detail, str) or not detail.strip():
        return None
    detail = " ".join(detail.split())
    # Never repeat a detail that looks like it carries a credential or control characters.
    if safe_text(detail, 64 * 1024) is None:
        return None
    return detail if len(detail) <= _MAX_DETAIL_CHARS else detail[: _MAX_DETAIL_CHARS - 1] + "…"


def add_wake_options(parser: argparse.ArgumentParser) -> None:
    """``--wake-timeout-seconds`` and ``--no-wait``, for a command that reads a Cloud Agent."""

    wait = parser.add_mutually_exclusive_group()
    wait.add_argument(
        "--wake-timeout-seconds",
        type=_wake_seconds,
        default=DEFAULT_WAKE_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "With --application: how long to wait for a sleeping Agent this command wakes "
            f"(default: {DEFAULT_WAKE_TIMEOUT_SECONDS:g})."
        ),
    )
    wait.add_argument(
        "--no-wait",
        dest="wake_timeout_seconds",
        action="store_const",
        const=0.0,
        help="With --application: fail at once if the Agent is asleep (its wake still starts).",
    )


def _wake_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number of seconds") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be zero or more seconds")
    return seconds


def _duration(seconds: float) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        minutes = int(seconds // 60)
        return f"{minutes} minute" + ("" if minutes == 1 else "s")
    return f"{seconds:g} seconds"


def _stderr_notice(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _retry_after_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        return 3.0
    return min(max(seconds, 1.0), 5.0)


def _is_loopback(parts: Any) -> bool:
    hostname = parts.hostname
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname or "").is_loopback
    except ValueError:
        return False
