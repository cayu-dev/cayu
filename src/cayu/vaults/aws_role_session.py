"""A vault that turns a base AWS access key into cached role sessions."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import SecretStr

from cayu._aws_sigv4 import (
    AWS_SIGNATURE_VALIDITY,
    AwsCredential,
    credential_value,
    parse_credential_value,
    sign_request,
)
from cayu._clock import normalize_utc_datetime, utc_clock
from cayu._validation import (
    copy_durable_json_object,
    copy_durable_metadata,
    require_durable_clean_nonblank,
)
from cayu.connections.client import kept_open
from cayu.vaults.base import (
    ResolvedSecret,
    SecretNotFound,
    SecretRef,
    SecretResolver,
    Vault,
    VaultError,
    copy_secret_ref,
    validate_secret_resolver,
)

logger = logging.getLogger("cayu.vaults.aws_role_session")

_HANDLE_PREFIX = "aws-role-session:"
_STS_VERSION = "2011-06-15"
# AssumeRole's bounds and formats, from the STS API reference
# (https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRole.html):
# DurationSeconds 900 to 43200 (the role's maximum session duration may be
# lower; STS refuses a longer request), RoleArn 20 to 2048 characters,
# RoleSessionName 2 to 64 of [\w+=,.@-], SourceIdentity 2 to 256 of the same
# and not starting with "aws:", ExternalId 2 to 1224 of [\w+=,.@:/-].
_MAX_DURATION_SECONDS = 43_200
_ROLE_SESSION_NAME = re.compile(r"[\w+=,.@-]{2,64}", re.ASCII)
_SOURCE_IDENTITY = re.compile(r"[\w+=,.@-]{2,256}", re.ASCII)
_EXTERNAL_ID = re.compile(r"[\w+=,.@:/-]{2,1224}", re.ASCII)
_REGION = re.compile(r"[a-z0-9-]+")
_HOST = re.compile(r"[A-Za-z0-9.-]+(:[0-9]+)?")
_ERROR_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_.]*")


@dataclass(frozen=True)
class AwsRoleSession:
    """How to assume one role with a base key the vault's ``base`` resolves.

    ``duration_seconds`` must be longer than ``AWS_SIGNATURE_VALIDITY`` (15
    minutes), the time a session is kept in hand for before it is refreshed;
    ``None`` leaves it to STS, whose default is 3600 seconds.
    """

    role_arn: str
    access_key_id: SecretRef
    secret_access_key: SecretRef
    role_session_name: str
    sts_region: str
    external_id: str | None = None
    source_identity: str | None = None
    duration_seconds: int | None = None
    sts_host: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role_arn, str) or not 20 <= len(self.role_arn) <= 2048:
            raise ValueError("role_arn must be an ARN of 20 to 2048 characters.")
        for name in ("access_key_id", "secret_access_key"):
            object.__setattr__(self, name, copy_secret_ref(getattr(self, name)))
        _require_match(_ROLE_SESSION_NAME, self.role_session_name, "role_session_name")
        _require_match(_REGION, self.sts_region, "sts_region")
        if self.external_id is not None:
            _require_match(_EXTERNAL_ID, self.external_id, "external_id")
        if self.source_identity is not None:
            _require_match(_SOURCE_IDENTITY, self.source_identity, "source_identity")
        if self.duration_seconds is not None:
            duration = self.duration_seconds
            minimum = int(AWS_SIGNATURE_VALIDITY.total_seconds())
            if type(duration) is not int or not minimum < duration <= _MAX_DURATION_SECONDS:
                raise ValueError(
                    f"duration_seconds must be more than {minimum} (the time a session is "
                    f"refreshed before it expires) and at most {_MAX_DURATION_SECONDS}."
                )
        if self.sts_host is not None:
            _require_match(_HOST, self.sts_host, "sts_host")

    @property
    def host(self) -> str:
        return self.sts_host or f"sts.{self.sts_region}.amazonaws.com"


@dataclass(frozen=True)
class _Session:
    credential: AwsCredential
    expires_at: datetime


class AwsRoleSessionVault(Vault):
    """Resolve role sessions by assuming each role through STS with a base key.

    Each resolved value is the compact JSON form the ``aws_sigv4`` credential
    kind reads (``access_key_id``, ``secret_access_key``, ``session_token``),
    with ``expires_at`` in its metadata. A session is reused while it has at
    least ``AWS_SIGNATURE_VALIDITY`` left and refreshed on the first resolve
    after that; concurrent resolves share one STS call per session name. The
    base key is resolved through ``base`` (with no scope, since one session
    serves every caller) on each refresh and not kept. Nothing runs on a
    timer.

    A failure raises ``VaultError`` naming the role and STS's error code and
    carrying no value or cause; while the cached session has not expired, a
    failed refresh keeps returning it. STS is called directly with httpx,
    signed with Cayu's own SigV4 signer, never through an SDK that logs
    response bodies.
    """

    def __init__(
        self,
        *,
        base: SecretResolver,
        sessions: Mapping[str, AwsRoleSession],
        clock: Callable[[], datetime] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        validate_secret_resolver(base, "base")
        if not isinstance(sessions, Mapping):
            raise TypeError("AwsRoleSessionVault sessions must be a mapping.")
        self._sessions: dict[str, AwsRoleSession] = {}
        for name, session in sessions.items():
            session_name = require_durable_clean_nonblank(name, "session name")
            if type(session) is not AwsRoleSession:
                raise TypeError("AwsRoleSessionVault sessions must be AwsRoleSession values.")
            self._sessions[session_name] = session
        self._base = base
        self._clock = utc_clock(clock)
        # The application owns its transport; each refresh's client leaves it open.
        self._transport = kept_open(transport)
        self._cache: dict[str, _Session] = {}
        self._refreshes: dict[str, asyncio.Task[_Session]] = {}

    async def get(self, name: str, *, scope: dict[str, Any] | None = None) -> SecretRef:
        session_name, session = self._target(name)
        return SecretRef(
            name=session_name,
            handle=f"{_HANDLE_PREFIX}{session_name}",
            metadata=self._metadata_for(session, scope),
        )

    async def resolve(
        self,
        ref: SecretRef,
        *,
        scope: dict[str, Any] | None = None,
    ) -> ResolvedSecret:
        if type(ref) is not SecretRef:
            raise TypeError("Vault refs must be SecretRef instances.")
        validated_ref = copy_secret_ref(ref)
        session_name, session = self._target(validated_ref.name)
        if (
            validated_ref.handle is not None
            and validated_ref.handle != f"{_HANDLE_PREFIX}{session_name}"
        ):
            raise VaultError(
                f"Secret reference handle does not match configured target: {session_name}"
            )
        metadata = self._metadata_for(session, scope)
        cached = self._cache.get(session_name)
        if cached is not None and cached.expires_at - self._clock() >= AWS_SIGNATURE_VALIDITY:
            return _resolved(session_name, cached, metadata)
        try:
            fresh = await asyncio.shield(self._refresh_task(session_name, session))
        except VaultError:
            cached = self._cache.get(session_name)
            if cached is not None and cached.expires_at > self._clock():
                return _resolved(session_name, cached, metadata)
            raise
        return _resolved(session_name, fresh, metadata)

    def _refresh_task(self, session_name: str, session: AwsRoleSession) -> asyncio.Task[_Session]:
        loop = asyncio.get_running_loop()
        task = self._refreshes.get(session_name)
        if task is not None and not task.done() and task.get_loop() is loop:
            return task
        task = loop.create_task(self._refresh(session_name, session))
        self._refreshes[session_name] = task
        task.add_done_callback(lambda done: self._refresh_done(session_name, done))
        return task

    def _refresh_done(self, session_name: str, task: asyncio.Task[_Session]) -> None:
        if self._refreshes.get(session_name) is task:
            del self._refreshes[session_name]
        if not task.cancelled():
            # Retrieved here so a failure no caller awaited isn't reported again.
            task.exception()

    async def _refresh(self, session_name: str, session: AwsRoleSession) -> _Session:
        # The call runs in a frame of its own, so the traceback of the error
        # raised here holds no signed headers or answer among its locals.
        outcome = await self._assume_role(session_name, session)
        if isinstance(outcome, _Session):
            self._cache[session_name] = outcome
            return outcome
        logger.warning("STS AssumeRole failed for role %s: %s", session.role_arn, outcome)
        raise VaultError(f"STS AssumeRole failed for role {session.role_arn}: {outcome}")

    async def _assume_role(self, session_name: str, session: AwsRoleSession) -> _Session | str:
        base = await self._base_credential(session_name, session)
        if isinstance(base, str):
            return base
        body = _form_body(session).encode("ascii")
        headers = sign_request(
            credential=base,
            region=session.sts_region,
            service="sts",
            method="POST",
            host=session.host,
            path="/",
            query="",
            headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
            body=body,
            now=self._clock(),
        )
        try:
            async with httpx.AsyncClient(transport=self._transport) as client:
                response = await client.post(
                    f"https://{session.host}/", headers=headers, content=body
                )
        except httpx.HTTPError as error:
            return f"network error ({type(error).__name__})"
        except Exception as error:
            # Anything else a client raises may carry the signed request in its args.
            return f"request failed ({type(error).__name__})"
        return _parse_answer(response.status_code, response.content)

    async def _base_credential(
        self, session_name: str, session: AwsRoleSession
    ) -> AwsCredential | str:
        try:
            key_id = await self._base.resolve(session.access_key_id)
            secret = await self._base.resolve(session.secret_access_key)
            credential = AwsCredential(
                key_id.value.get_secret_value(), secret.value.get_secret_value()
            )
        except Exception as error:
            return f"base key for {session_name} not resolved ({type(error).__name__})"
        unprintable = credential.unprintable_part()
        if unprintable is not None:
            return (
                f"base key for {session_name} has characters outside printable ASCII "
                f"in its {unprintable}"
            )
        return credential

    def _target(self, name: str) -> tuple[str, AwsRoleSession]:
        session_name = require_durable_clean_nonblank(name, "name")
        session = self._sessions.get(session_name)
        if session is None:
            raise SecretNotFound(f"Secret not found: {session_name}")
        return session_name, session

    def _metadata_for(
        self,
        session: AwsRoleSession,
        scope: dict[str, Any] | None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {"provider": "aws-role-session", "role_arn": session.role_arn}
        if scope:
            metadata["scope"] = copy_durable_json_object(scope, "scope")
        return copy_durable_metadata(metadata, "metadata")


def sign_aws_request(
    credential: ResolvedSecret,
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes,
    now: datetime,
    *,
    region: str,
    service: str,
) -> dict[str, str]:
    """Sign a request with an AWS credential and return the headers to send.

    ``credential`` is a resolved value in the ``aws_sigv4`` JSON form, as
    ``AwsRoleSessionVault`` returns it. ``url`` is the request URL as it will be
    sent (path and query percent-encoded). The returned headers replace
    ``Authorization``, ``Host``, ``X-Amz-Date`` and ``X-Amz-Security-Token`` and
    sign every header given except the hop-by-hop ones; send them unchanged.

    A credential that can't be read, or with a part that isn't printable ASCII
    (a key pasted with a non-breaking space, say), raises ``ValueError``, which
    names the part and never its value.
    """

    if type(credential) is not ResolvedSecret:
        raise TypeError("credential must be a ResolvedSecret.")
    parts = urlsplit(url)
    host = parts.netloc.rpartition("@")[2]
    return sign_request(
        credential=parse_credential_value(credential.value.get_secret_value()),
        region=region,
        service=service,
        method=method,
        host=host,
        path=parts.path,
        query=parts.query,
        headers=headers,
        body=body,
        now=now,
    )


def _resolved(session_name: str, session: _Session, metadata: dict[str, Any]) -> ResolvedSecret:
    metadata["expires_at"] = session.expires_at.isoformat()
    return ResolvedSecret(
        name=session_name,
        value=SecretStr(credential_value(session.credential)),
        metadata=metadata,
    )


def _form_body(session: AwsRoleSession) -> str:
    fields = [
        ("Action", "AssumeRole"),
        ("Version", _STS_VERSION),
        ("RoleArn", session.role_arn),
        ("RoleSessionName", session.role_session_name),
    ]
    if session.external_id is not None:
        fields.append(("ExternalId", session.external_id))
    if session.source_identity is not None:
        fields.append(("SourceIdentity", session.source_identity))
    if session.duration_seconds is not None:
        fields.append(("DurationSeconds", str(session.duration_seconds)))
    return "&".join(
        f"{quote(key, safe='-_.~')}={quote(value, safe='-_.~')}" for key, value in fields
    )


def _parse_answer(status: int, answer: bytes) -> _Session | str:
    """The session, or a description of the failure with no part of the answer's values."""

    root: ElementTree.Element | None = None
    # An unknown encoding declaration raises LookupError or ValueError, not ParseError.
    with contextlib.suppress(ElementTree.ParseError, LookupError, ValueError):
        root = ElementTree.fromstring(answer)
    if root is None:
        return f"unreadable answer (HTTP {status})"
    if status != 200:
        code = _child_text(root, "Error", "Code")
        if code is not None and _ERROR_CODE.fullmatch(code):
            return code
        return f"HTTP {status}"
    access_key_id = _child_text(root, "AssumeRoleResult", "Credentials", "AccessKeyId")
    secret_access_key = _child_text(root, "AssumeRoleResult", "Credentials", "SecretAccessKey")
    session_token = _child_text(root, "AssumeRoleResult", "Credentials", "SessionToken")
    expiration = _child_text(root, "AssumeRoleResult", "Credentials", "Expiration")
    if not (access_key_id and secret_access_key and session_token and expiration):
        return "unreadable answer (credentials missing)"
    try:
        expires_at = normalize_utc_datetime(datetime.fromisoformat(expiration), "Expiration")
    except ValueError:
        return "unreadable answer (expiration)"
    return _Session(
        credential=AwsCredential(access_key_id, secret_access_key, session_token),
        expires_at=expires_at,
    )


def _child_text(root: ElementTree.Element, *path: str) -> str | None:
    # STS answers in its namespace; match on local names.
    node: ElementTree.Element | None = root
    for name in path:
        if node is None:
            return None
        node = next((child for child in node if child.tag.rpartition("}")[2] == name), None)
    if node is None or node.text is None:
        return None
    return node.text.strip() or None


def _require_match(pattern: re.Pattern[str], value: object, field_name: str) -> None:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{field_name} does not match AWS's format {pattern.pattern}.")
