"""Bearer tokens an application issued itself, checked against their stored SHA-256 digests.

``BearerTokenAuth`` is for a machine that calls a few routes: a monitor, a report, another
service. The application stores only the digest of each token, so neither its configuration
nor its memory holds one. For tokens an identity provider issues, use ``OidcBearerAuth``.
"""

# No `from __future__ import annotations` here: FastAPI resolves a dependency's string
# annotations through its `__globals__`, which an instance with `__call__` doesn't have.

import logging
import os
from collections.abc import Iterable, Mapping
from typing import Any, Self

from cayu._validation import copy_json_value, require_unicode_scalar_json
from cayu.server._extra import reraise_missing_server_extra

try:
    from fastapi import HTTPException
    from starlette.requests import HTTPConnection
except ModuleNotFoundError as exc:
    reraise_missing_server_extra(exc)
from cayu.server._bearer_digests import (
    configured_digest,
    matching_value,
    presented_bearer_digest,
)
from cayu.server.auth import (
    AuthConfigurationError,
    AuthContext,
    AuthDependency,
    _quote_http_string,
    _require_basic_auth_realm,
    _require_basic_auth_text,
    _require_variable_name,
    resolve_auth_context,
)
from cayu.server.proxy_identity import ControlPlaneRoles, require_control_plane_role

__all__ = ["BearerTokenAuth"]

logger = logging.getLogger(__name__)


class BearerTokenAuth:
    """Check ``Authorization: Bearer <token>`` against SHA-256 digests of the tokens.

    A FastAPI dependency that gives an ``AuthContext`` with the ``subject`` you choose. Put it
    on the routes the token may call; it opens no other route::

        reader = BearerTokenAuth.from_environment("REPORT_READER_SHA256", subject="report-reader")

        @api.get("/report")
        async def report(caller: AuthContext = Depends(reader)): ...

    ``digests`` holds one entry for each accepted token: the 64 hexadecimal characters of its
    SHA-256, in either case. Give two while you replace a token. A malformed or repeated entry
    raises ``AuthConfigurationError`` with its position, never its value. With no digests no
    token is accepted, and a warning says so once, when this is constructed.

    A request without exactly one well-formed bearer credential, or with a token that matches
    no digest, gets 401 with ``WWW-Authenticate: Bearer``. A presented token is compared with
    every digest in constant time. Tokens and digests never appear in errors, logs, ``repr``
    or the ``AuthContext``.

    With ``fallback``, another server auth dependency such as ``BasicAuth``, every request
    this one would refuse goes to it instead, and it answers with its own ``AuthContext`` or
    refusal. Use it for a route that both the token and a signed-in person may read.

    The token is not read-only by itself: it may do what the routes behind this dependency do.
    The ``AuthContext`` has no ``tenant`` and no ``claims`` unless you pass them, but Cayu's own
    surfaces treat a caller without a role as an operator. So as the server's auth
    (``ServerConfig.protected``, ``AuthenticatedAccess``, ``[tool.cayu.serve].auth``), or given
    to ``operator_person_dependency``, the token is a full operator login, writes included.

    A ``fallback`` with role rules (``ProxyIdentityAuth``, or one wrapped in this class) keeps
    them: ``control_plane_roles`` and ``authenticate`` are the fallback's, so people are treated
    as without this wrapper. The same rules then apply to the token, so it needs one of their
    roles, such as ``claims={"role": "member"}``; without one this raises
    ``AuthConfigurationError``. An auth without role rules ignores the claim on Cayu's own API.
    ``ProxyIdentityAuth(fallback=BearerTokenAuth(...))`` is the other order: it gives the token
    its ``fallback_role``, ``admin`` by default, whatever ``claims`` says.

    A browser doesn't add a bearer token to another site's requests, so there is no
    cross-site write check here, unlike ``BasicAuth``; a ``fallback`` keeps its own.
    """

    def __init__(
        self,
        digests: Iterable[str],
        *,
        subject: str,
        tenant: str | None = None,
        claims: dict[str, Any] | None = None,
        realm: str = "Cayu",
        fallback: AuthDependency | None = None,
    ) -> None:
        if isinstance(digests, str | bytes):
            raise TypeError("`digests` must be an iterable of token digests, not one string.")
        self._configure(
            tuple(digests),
            "digests",
            subject=subject,
            tenant=tenant,
            claims=claims,
            realm=realm,
            fallback=fallback,
        )

    @classmethod
    def from_environment(
        cls,
        variable: str,
        *,
        subject: str,
        environ: Mapping[str, str] | None = None,
        tenant: str | None = None,
        claims: dict[str, Any] | None = None,
        realm: str = "Cayu",
        fallback: AuthDependency | None = None,
    ) -> Self:
        """Read the digests, separated by commas, from one environment variable.

        The variable is read once, when this method is called, so a new or withdrawn digest
        takes effect when the process restarts. To replace a token without a gap: add the new
        digest beside the old one and restart, move the caller to the new token, then remove
        the old digest and restart again.

        A malformed entry raises ``AuthConfigurationError`` naming the variable and the entry's
        position. An unset or blank variable accepts no token, and a warning names it.
        ``environ`` replaces ``os.environ``.
        """

        name = _require_variable_name(variable, "variable")
        raw = (os.environ if environ is None else environ).get(name)
        configured = isinstance(raw, str) and raw.strip()
        auth = cls.__new__(cls)
        auth._configure(
            tuple(entry.strip() for entry in raw.split(",")) if configured else (),
            name,
            subject=subject,
            tenant=tenant,
            claims=claims,
            realm=realm,
            fallback=fallback,
        )
        return auth

    def _configure(
        self,
        digests: tuple[object, ...],
        source: str,
        *,
        subject: str,
        tenant: str | None,
        claims: dict[str, Any] | None,
        realm: str,
        fallback: AuthDependency | None,
    ) -> None:
        self._entries = _token_entries(digests, source)
        self._context = AuthContext(
            subject=_require_basic_auth_text(subject, "subject"),
            tenant=None if tenant is None else _require_basic_auth_text(tenant, "tenant"),
            claims=require_unicode_scalar_json(copy_json_value(claims or {}, "claims"), "claims"),
        )
        self.realm = _require_basic_auth_realm(realm)
        if fallback is not None and not callable(fallback):
            raise ValueError("`fallback` must be a server auth dependency.")
        self.fallback = fallback
        roles = self.control_plane_roles
        if roles is not None:
            known = (*roles.full_access, *roles.read_and_decide)
            if self._context.claims.get(roles.role_claim) not in known:
                raise AuthConfigurationError(
                    "`fallback` has role rules, so the token needs a role under them: pass "
                    f"claims={{{roles.role_claim!r}: ...}} with one of {', '.join(known)}. For "
                    "routes of your own, pass operator_context_dependency(auth) as the fallback "
                    "instead."
                )
        if not self._entries:
            logger.warning(
                "%s holds no token digest, so no bearer token is accepted for %r.",
                source,
                self.subject,
            )

    @property
    def subject(self) -> str:
        """The name a caller with one of the tokens gets."""

        return self._context.subject

    @property
    def token_count(self) -> int:
        """How many tokens are accepted. 0 means none was configured."""

        return len(self._entries)

    @property
    def control_plane_roles(self) -> ControlPlaneRoles | None:
        """The fallback's role rules for Cayu's own routes, if it has any."""

        roles = getattr(self.fallback, "control_plane_roles", None)
        return roles if isinstance(roles, ControlPlaneRoles) else None

    def __repr__(self) -> str:
        return f"BearerTokenAuth(subject={self.subject!r}, tokens={self.token_count})"

    async def __call__(self, request: HTTPConnection) -> AuthContext:
        """Authenticate; the fallback's role rules, if it has any, apply to the token too."""

        presented = presented_bearer_digest(request)
        if self._accepts(presented):
            context = self._context.model_copy(deep=True)
            roles = self.control_plane_roles
            if roles is not None:
                await require_control_plane_role(roles, request, context)
            return context
        if self.fallback is not None:
            return await resolve_auth_context(self.fallback, request)
        raise self._unauthorized(presented)

    async def authenticate(self, request: HTTPConnection) -> AuthContext:
        """Who is calling; no route rule is applied, neither here nor by the fallback."""

        presented = presented_bearer_digest(request)
        if self._accepts(presented):
            return self._context.model_copy(deep=True)
        if self.fallback is not None:
            identify = getattr(self.fallback, "authenticate", None)
            return await resolve_auth_context(
                identify if callable(identify) else self.fallback, request
            )
        raise self._unauthorized(presented)

    def _accepts(self, presented: bytes | None) -> bool:
        return presented is not None and matching_value(presented, self._entries) is True

    def _unauthorized(self, presented: bytes | None) -> HTTPException:
        challenge = f'Bearer realm="{_quote_http_string(self.realm)}"'
        if presented is None:
            detail = "Bearer token required."
        else:
            detail = "Invalid bearer token."
            challenge += ', error="invalid_token"'
        return HTTPException(
            status_code=401, detail=detail, headers={"WWW-Authenticate": challenge}
        )


def _token_entries(values: tuple[object, ...], source: str) -> tuple[tuple[bytes, bool], ...]:
    digests: list[bytes] = []
    for position, value in enumerate(values, start=1):
        where = f"{source}: entry {position} of {len(values)}"
        digest = configured_digest(value.lower() if type(value) is str else value)
        if digest is None:
            raise AuthConfigurationError(
                f"{where} is not a token digest. Give the SHA-256 of the token as 64 "
                "hexadecimal characters, not the token itself."
            )
        if digest in digests:
            raise AuthConfigurationError(f"{where} repeats an earlier digest.")
        digests.append(digest)
    return tuple((digest, True) for digest in digests)
