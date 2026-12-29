"""Authentication primitives for the Cayu server."""

from __future__ import annotations

import base64
import inspect
import os
import secrets
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Any, Self, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cayu.server._extra import reraise_missing_server_extra

try:
    from fastapi import Request  # noqa: TC002 - FastAPI inspects this annotation at runtime.
    from starlette.requests import (
        HTTPConnection,  # noqa: TC002 - Auth annotations are inspected at runtime.
    )
except ModuleNotFoundError as exc:
    reraise_missing_server_extra(exc)

from cayu._operator_credentials import (
    OPERATOR_PASSWORD_VARIABLE,
    OPERATOR_USERNAME_VARIABLE,
)
from cayu._validation import (
    copy_json_value,
    require_clean_nonblank,
    require_unicode_scalar_json,
    require_unicode_scalar_text,
)

AUTH_IDENTITY_MAX_CHARS = 512

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# What a browser sends for a request its page's own origin made, or one typed by hand.
_SAME_ORIGIN_FETCH_SITES = frozenset({"same-origin", "none"})


class AuthContext(BaseModel):
    """Authenticated caller identity and operator-action provenance.

    Authentication protects access to Cayu's server surfaces. ``tenant`` does
    not scope sessions, events, transcripts, tasks, knowledge, artifacts,
    usage, or dashboard/control-plane reads; applications must enforce any
    tenant authorization and storage isolation separately.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    subject: str = Field(
        max_length=AUTH_IDENTITY_MAX_CHARS,
        description="Verified identity of the authenticated caller.",
    )
    tenant: str | None = Field(
        default=None,
        max_length=AUTH_IDENTITY_MAX_CHARS,
        description=(
            "Optional verified tenant identity for actor provenance only. It is not a "
            "storage partition, authorization rule, row-level filter, or tenant-isolation "
            "primitive, and it does not scope Cayu data."
        ),
    )
    claims: dict[str, Any] = Field(
        default_factory=dict,
        description="Verified authentication claims available to trusted server code.",
    )

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, value: str, info) -> str:
        value = require_clean_nonblank(value, info.field_name)
        return require_unicode_scalar_text(value, info.field_name)

    @field_validator("tenant")
    @classmethod
    def validate_tenant(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        value = require_clean_nonblank(value, info.field_name)
        return require_unicode_scalar_text(value, info.field_name)

    @field_validator("claims", mode="before")
    @classmethod
    def copy_claims(cls, value: dict[str, Any]) -> dict[str, Any]:
        copied = copy_json_value(value, "claims")
        if type(copied) is not dict:
            raise ValueError("claims must be an object.")
        return copied


def _resolution_actor_claims(context: AuthContext) -> dict[str, Any]:
    """Keep proxy token refresh metadata out of immutable decision identity."""
    if context.claims.get("auth") != "proxy-identity":
        return context.claims
    return {
        name: value
        for name, value in context.claims.items()
        if name not in {"iat", "exp", "nbf", "jti"}
    }


AuthDependencyResult = AuthContext | Mapping[str, Any]
AuthDependency = Callable[[Any], AuthDependencyResult | Awaitable[AuthDependencyResult]]
_AUTH_CONTEXT_SCOPE_KEY = "cayu.auth_context.v1"


@dataclass(frozen=True, slots=True, repr=False)
class _CachedAuthContext:
    auth: AuthDependency
    context: AuthContext


def server_auth_dependency(auth: AuthDependency) -> Callable[[Request], Awaitable[AuthContext]]:
    """Wrap a user auth callable so routes receive a validated AuthContext.

    When ``auth`` has an ``authenticate`` method (``ProxyIdentityAuth``: who is calling,
    without its route rule), the wrapper has one too, returning a validated AuthContext,
    and the same ``control_plane_roles``, so a project's own routes can tell which roles
    the Developer dashboard admits.
    """

    async def dependency(request: Request) -> AuthContext:
        cached = request.scope.get(_AUTH_CONTEXT_SCOPE_KEY)
        if type(cached) is _CachedAuthContext and cached.auth is auth:
            context = cached.context
        else:
            context = await resolve_auth_context(auth, request)
            request.scope[_AUTH_CONTEXT_SCOPE_KEY] = _CachedAuthContext(auth=auth, context=context)
        # Configured role owners have the same decision-only body contract whether
        # authentication comes from proxy JWTs or a maintained custom dependency.
        # Unrelated claims without a configured policy do not establish a role.
        from cayu.server._decision_only import has_decision_overrides
        from cayu.server.proxy_identity import ControlPlaneRoles, _role_forbidden

        roles = getattr(auth, "control_plane_roles", None)
        if isinstance(roles, ControlPlaneRoles):
            role = context.claims.get(roles.role_claim)
            full_access = type(role) is str and role in roles.full_access
            if not full_access and await has_decision_overrides(request):
                raise _role_forbidden()
        return context.model_copy(deep=True)

    # A dependency that can say who is calling without its route rule
    # (`ProxyIdentityAuth.authenticate`) keeps saying so through the wrapper, so a project's
    # own routes given it by `cayu serve` can apply their own rule instead.
    identify = getattr(auth, "authenticate", None)
    if callable(identify):

        async def authenticate(request: Request) -> AuthContext:
            return await resolve_auth_context(identify, request)

        dependency.authenticate = authenticate  # ty: ignore[unresolved-attribute]
        dependency.control_plane_roles = getattr(auth, "control_plane_roles", None)  # ty: ignore[unresolved-attribute]

    return dependency


async def resolve_auth_context(auth: AuthDependency, request: HTTPConnection) -> AuthContext:
    """Resolve and validate a server auth dependency outside FastAPI injection."""

    result = auth(request)
    resolved: AuthDependencyResult
    if inspect.isawaitable(result):
        resolved = cast("AuthDependencyResult", await result)
    else:
        resolved = cast("AuthDependencyResult", result)
    return copy_auth_context(resolved)


def copy_auth_context(value: AuthContext | Mapping[str, Any]) -> AuthContext:
    if isinstance(value, AuthContext):
        return value.model_copy(deep=True)
    if isinstance(value, Mapping):
        return AuthContext.model_validate(dict(value))
    raise TypeError("Server auth dependencies must return AuthContext or a compatible mapping.")


class AuthConfigurationError(ValueError):
    """Server authentication cannot be assembled from its configured inputs.

    The message names the inputs to fix and never includes their values.
    """


class BasicAuth:
    """HTTP Basic authentication dependency for small self-hosted deployments.

    ``tenant``, when configured, is copied into ``AuthContext`` as authenticated
    actor provenance only. It does not scope or authorize access to Cayu data.

    A browser replays a saved Basic login on requests other sites make, so a write (any
    method but ``GET``, ``HEAD`` and ``OPTIONS``, and every WebSocket) with a valid login is
    refused with 403 when its ``Sec-Fetch-Site``, or without one its ``Origin``, names
    another origin. Clients that send neither, such as scripts, are unaffected. Pass
    ``same_origin_writes=False`` when pages on another origin write with this login on
    purpose, and something else decides which origins may.
    """

    @classmethod
    def from_environment(
        cls,
        username_variable: str = OPERATOR_USERNAME_VARIABLE,
        password_variable: str = OPERATOR_PASSWORD_VARIABLE,
        *,
        environ: Mapping[str, str] | None = None,
        realm: str = "Cayu",
        subject: str | None = None,
        tenant: str | None = None,
        claims: dict[str, Any] | None = None,
        same_origin_writes: bool = True,
    ) -> Self:
        """Build Basic authentication from two environment variables.

        The variables are read once, when this method is called. A variable that
        is unset, empty, or whitespace-only raises ``AuthConfigurationError``;
        there is no fallback to open access. Requests are checked exactly as by
        the ``BasicAuth`` constructor, including constant-time comparison.

        ``environ`` replaces ``os.environ`` as the source, for tests and for
        callers that resolve secrets into a mapping first.
        """

        names = (
            _require_variable_name(username_variable, "username_variable"),
            _require_variable_name(password_variable, "password_variable"),
        )
        if names[0] == names[1]:
            raise ValueError("username_variable and password_variable must differ.")
        source: Mapping[str, str] = os.environ if environ is None else environ
        values = tuple(source.get(name) for name in names)
        missing = [
            name
            for name, value in zip(names, values, strict=True)
            if not isinstance(value, str) or not value.strip()
        ]
        if missing:
            raise AuthConfigurationError(_missing_credentials_message(names, missing))
        username, password = cast("tuple[str, str]", values)
        try:
            _require_basic_auth_username(username)
        except ValueError as exc:
            raise AuthConfigurationError(
                f"{names[0]} cannot be used as a Basic auth username: {exc}"
            ) from None
        try:
            _require_basic_auth_text(password, "password")
        except ValueError as exc:
            raise AuthConfigurationError(
                f"{names[1]} cannot be used as a Basic auth password: {exc}"
            ) from None
        return cls(
            username=username,
            password=password,
            realm=realm,
            subject=subject,
            tenant=tenant,
            claims=claims,
            same_origin_writes=same_origin_writes,
        )

    def __init__(
        self,
        *,
        username: str,
        password: str,
        realm: str = "Cayu",
        subject: str | None = None,
        tenant: str | None = None,
        claims: dict[str, Any] | None = None,
        same_origin_writes: bool = True,
    ) -> None:
        self.username = _require_basic_auth_username(username)
        self.password = _require_basic_auth_text(password, "password")
        self.realm = _require_basic_auth_realm(realm)
        self.subject = _require_basic_auth_text(subject, "subject") if subject is not None else None
        self.tenant = _require_basic_auth_text(tenant, "tenant") if tenant is not None else None
        copied_claims = require_unicode_scalar_json(
            copy_json_value(claims or {}, "claims"),
            "claims",
        )
        if type(copied_claims) is not dict:
            raise ValueError("claims must be an object.")
        self.claims = copied_claims
        if type(same_origin_writes) is not bool:
            raise ValueError("`same_origin_writes` must be a boolean.")
        self.same_origin_writes = same_origin_writes

    async def __call__(self, request: Request) -> AuthContext:
        authorization = request.headers.get("authorization", "")
        scheme, separator, encoded = authorization.partition(" ")
        if separator != " " or scheme.lower() != "basic":
            raise self._unauthorized()
        try:
            decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
        except (UnicodeDecodeError, ValueError) as exc:
            raise self._unauthorized() from exc
        username, separator, password = decoded.partition(":")
        if separator != ":":
            raise self._unauthorized()

        username_matches = secrets.compare_digest(
            username.encode("utf-8"),
            self.username.encode("utf-8"),
        )
        password_matches = secrets.compare_digest(
            password.encode("utf-8"),
            self.password.encode("utf-8"),
        )
        if not (username_matches and password_matches):
            raise self._unauthorized()
        if self.same_origin_writes and _cross_site_write(request):
            from fastapi import HTTPException

            raise HTTPException(status_code=403, detail="Cross-origin request refused.")
        return AuthContext(
            subject=self.subject or self.username,
            tenant=self.tenant,
            claims=self.claims,
        )

    def _unauthorized(self) -> Exception:
        from fastapi import HTTPException

        return HTTPException(
            status_code=401,
            detail="Missing or invalid credentials.",
            headers={"WWW-Authenticate": f'Basic realm="{_quote_http_string(self.realm)}"'},
        )


class TrustedLocalAuth:
    """Admit only loopback clients that address the server by a loopback name.

    Used by ``OpenAccess(trusted_local_development=True)``. Both the client
    address and the ``Host`` header must be loopback, so a remote client, a
    same-host reverse proxy forwarding remote traffic (with proxy headers
    trusted), and DNS-rebinding pages are all rejected.
    """

    subject = "local-developer"

    def __call__(self, request: Request) -> AuthContext:
        client = request.client.host if request.client is not None else None
        if not (_is_loopback_host(client) and _is_loopback_host(request.url.hostname)):
            from fastapi import HTTPException

            raise HTTPException(
                status_code=403,
                detail="This local development surface accepts only loopback requests.",
            )
        return AuthContext(subject=self.subject)


def _cross_site_write(request: HTTPConnection) -> bool:
    """Whether a write came from another site, as far as the browser says.

    Fetch Metadata decides when the browser sends it. Otherwise an ``Origin`` must name this
    server's host: a browser without Fetch Metadata still sends one on a cross-origin write.
    Only the host is compared, because behind a proxy that ends TLS this server sees another
    scheme than the browser. A caller that sends neither, such as a script, isn't a browser
    whose saved sign-in another site could use. A WebSocket handshake counts as a write.
    """

    if request.scope["type"] == "http" and request.scope["method"] in _SAFE_METHODS:
        return False
    sites = request.headers.getlist("sec-fetch-site")
    if sites:
        return len(sites) != 1 or sites[0].strip().lower() not in _SAME_ORIGIN_FETCH_SITES
    origins = request.headers.getlist("origin")
    if not origins:
        return False
    if len(origins) != 1:
        return True
    host = request.headers.get("host", "").strip().lower()
    try:
        return not host or urlsplit(origins[0].strip()).netloc.lower() != host
    except ValueError:
        return True


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host.casefold() == "localhost":
        return True
    try:
        return ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _require_variable_name(value: str, field_name: str) -> str:
    if type(value) is not str or not value or value != value.strip() or "=" in value:
        raise ValueError(f"{field_name} must be a non-empty environment variable name.")
    return value


def _missing_credentials_message(names: tuple[str, str], missing: list[str]) -> str:
    unset = " and ".join(missing)
    verb = "is" if len(missing) == 1 else "are"
    message = (
        f"Basic authentication is not configured: {unset} {verb} unset or empty. "
        f"Set both {names[0]} and {names[1]} before starting the server; it does not "
        "fall back to open access. For trusted local development, run "
        "`cayu serve --dev` instead."
    )
    if names == (OPERATOR_USERNAME_VARIABLE, OPERATOR_PASSWORD_VARIABLE):
        message += (
            " On Cayu Cloud these are provided to each Agent as secrets; read them with "
            "`cayu cloud service credentials --application APP`, and make sure no "
            "Agent environment variable overrides them with an empty value."
        )
    return message


def _require_basic_auth_text(value: str, field_name: str) -> str:
    value = require_clean_nonblank(value, field_name)
    value = require_unicode_scalar_text(value, field_name)
    if field_name in {"username", "subject", "tenant"} and len(value) > AUTH_IDENTITY_MAX_CHARS:
        raise ValueError(
            f"`{field_name}` must contain at most {AUTH_IDENTITY_MAX_CHARS} characters."
        )
    return value


def _require_basic_auth_username(value: str) -> str:
    value = _require_basic_auth_text(value, "username")
    if ":" in value:
        raise ValueError("`username` must not contain a colon.")
    return value


def _require_basic_auth_realm(value: str) -> str:
    value = _require_basic_auth_text(value, "realm")
    if any(not 0x20 <= ord(character) < 0x7F for character in value):
        raise ValueError("`realm` must contain only visible ASCII characters.")
    return value


def _quote_http_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
