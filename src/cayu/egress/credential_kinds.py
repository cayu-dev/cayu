from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Literal, TypeAlias, cast

_STRIPE_TEST_PREFIX = "sk_test_cayu_vc_"
_GENERIC_PREFIX = "cayu_vc_"
_VIRTUAL_VALUE_ENTROPY_BYTES = 24
_VIRTUAL_VALUE_TOKEN_HEX_CHARS = _VIRTUAL_VALUE_ENTROPY_BYTES * 2
_HEX_CHARS = frozenset("0123456789abcdef")

CredentialKind: TypeAlias = Literal[
    "stripe_bearer", "opaque_bearer", "opaque_token", "opaque_x_api_key", "opaque_x_goog_api_key"
]
AuthorizationScheme: TypeAlias = Literal["basic", "bearer", "token"]


# Request headers that carry a whole API key on their own, instead of in ``Authorization``:
# ``x-api-key`` (Anthropic's API and others) and ``x-goog-api-key`` (Google's Gemini API).
API_KEY_HEADERS: tuple[str, ...] = ("x-api-key", "x-goog-api-key")


@dataclass(frozen=True)
class PresentedCredential:
    """A credential value plus where it came from: the normalized HTTP authorization scheme
    for an ``Authorization`` header, or the API key header (``API_KEY_HEADERS``) that carried
    it, lowercased, with no scheme."""

    value: str
    authorization_scheme: AuthorizationScheme | None
    header: str = "authorization"


@dataclass(frozen=True)
class OutboundRequest:
    """The request exactly as the broker will send it upstream.

    ``headers`` are the broker's final wire headers (hop-by-hop headers removed,
    ``Host`` and ``Accept-Encoding: identity`` set), so a credential kind that signs
    the request covers what is actually sent. They are read-only."""

    method: str
    host: str
    path: str
    query: str
    headers: Mapping[str, str]
    body: bytes

    def __post_init__(self) -> None:
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))


@dataclass(frozen=True)
class AppliedCredential:
    """What a credential kind returns for one request.

    ``headers`` are the upstream request's complete headers. ``secrets`` holds every
    value response scrubbing must remove; it is never empty."""

    headers: dict[str, str]
    secrets: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.headers, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in self.headers.items()
        ):
            raise TypeError("AppliedCredential.headers must map strings to strings.")
        if (
            not isinstance(self.secrets, tuple)
            or not self.secrets
            or not all(isinstance(secret, str) and secret for secret in self.secrets)
        ):
            raise ValueError("AppliedCredential.secrets must hold at least one non-empty string.")


# Says why a request of an accepted scheme can't be brokered, or None. It sees no secret
# and runs before the secret is resolved.
CredentialRefusal = Callable[[OutboundRequest], str | None]
# Given the resolved secret, the outbound request and the broker's clock, returns the
# request's complete headers and every value response scrubbing must remove.
CredentialApplier = Callable[[str, OutboundRequest, datetime], AppliedCredential]


def _refuse_nothing(request: OutboundRequest) -> str | None:
    return None


@dataclass(frozen=True)
class CredentialKindDescriptor:
    """Virtual credential behavior for one provider/API credential shape."""

    credential_kind: str
    virtual_prefix: str
    accepted_authorization_schemes: tuple[AuthorizationScheme, ...]
    apply: CredentialApplier
    refuse: CredentialRefusal = _refuse_nothing
    test_mode_real_secret_prefixes: tuple[str, ...] = ()
    # The header the credential is presented and forwarded in; ``authorization`` uses
    # ``accepted_authorization_schemes``, an API key header carries the bare value.
    credential_header: str = "authorization"

    def accepts(self, presented: PresentedCredential) -> bool:
        if presented.header != self.credential_header:
            return False
        if self.credential_header != "authorization":
            return presented.authorization_scheme is None
        return presented.authorization_scheme in self.accepted_authorization_schemes

    def validate_presented_value(self, value: str) -> None:
        """Reject caller-supplied values outside Cayu's virtual namespace."""
        if not value.startswith(self.virtual_prefix):
            raise ValueError(
                "presented_value must use Cayu's virtual credential prefix for "
                f"{self.credential_kind!r}; refusing to register a raw provider credential."
            )
        suffix = value[len(self.virtual_prefix) :]
        if len(suffix) != _VIRTUAL_VALUE_TOKEN_HEX_CHARS or any(
            char not in _HEX_CHARS for char in suffix
        ):
            raise ValueError(
                "presented_value must be a Cayu virtual credential with a generated "
                "hex entropy suffix."
            )


def _without_header(headers: Mapping[str, str], name: str) -> dict[str, str]:
    lowered = name.lower()
    return {key: value for key, value in headers.items() if key.lower() != lowered}


def _header_applier(header: str, prefix: str = "") -> CredentialApplier:
    """Replace one header with the secret (after ``prefix``); the secret is the one value
    to scrub."""

    def apply(secret: str, request: OutboundRequest, now: datetime) -> AppliedCredential:
        headers = _without_header(request.headers, header)
        headers[header] = prefix + secret
        return AppliedCredential(headers=headers, secrets=(secret,))

    return apply


def extract_presented_credential(headers: Mapping[str, str]) -> PresentedCredential | None:
    """Extract one credential without losing where it was presented.

    ``Authorization`` comes first, with its scheme. An API key header (``API_KEY_HEADERS``)
    is taken only when it holds a value in Cayu's virtual credential namespace and
    ``Authorization`` doesn't: any other value there is the workload's own and is left
    untouched."""

    authorization = _extract_authorization(headers)
    if authorization is not None and uses_virtual_credential_namespace(authorization.value):
        return authorization
    for header in API_KEY_HEADERS:
        value = next(
            (item.strip() for name, item in headers.items() if name.lower() == header), None
        )
        if value and uses_virtual_credential_namespace(value):
            return PresentedCredential(value, None, header=header)
    return authorization


def _extract_authorization(headers: Mapping[str, str]) -> PresentedCredential | None:
    value = next(
        (header_value for name, header_value in headers.items() if name.lower() == "authorization"),
        None,
    )
    if value is None:
        return None
    value = value.strip()
    scheme, separator, credential = value.partition(" ")
    if not separator:
        return PresentedCredential(value, None) if value else None
    credential = credential.strip()
    if not credential:
        return None

    normalized_scheme = scheme.lower()
    if normalized_scheme == "bearer":
        return PresentedCredential(credential, "bearer")
    if normalized_scheme == "token":
        return PresentedCredential(credential, "token")
    if normalized_scheme == "basic":
        try:
            decoded = base64.b64decode(credential).decode("utf-8", "replace")
        except (ValueError, UnicodeDecodeError):
            return PresentedCredential(credential, "basic")
        # Stripe-style basic auth carries the key as the username.
        username = decoded.split(":", 1)[0]
        return PresentedCredential(username, "basic") if username else None
    return PresentedCredential(credential, None)


SUPPORTED_CREDENTIAL_KINDS: dict[str, CredentialKindDescriptor] = {
    "stripe_bearer": CredentialKindDescriptor(
        credential_kind="stripe_bearer",
        virtual_prefix=_STRIPE_TEST_PREFIX,
        accepted_authorization_schemes=("bearer", "basic"),
        apply=_header_applier("Authorization", "Bearer "),
        test_mode_real_secret_prefixes=("sk_test_", "rk_test_"),
    ),
    "opaque_bearer": CredentialKindDescriptor(
        credential_kind="opaque_bearer",
        virtual_prefix=_GENERIC_PREFIX,
        accepted_authorization_schemes=("bearer",),
        apply=_header_applier("Authorization", "Bearer "),
    ),
    "opaque_token": CredentialKindDescriptor(
        credential_kind="opaque_token",
        virtual_prefix=_GENERIC_PREFIX,
        accepted_authorization_schemes=("token",),
        apply=_header_applier("Authorization", "token "),
    ),
    "opaque_x_api_key": CredentialKindDescriptor(
        credential_kind="opaque_x_api_key",
        virtual_prefix=_GENERIC_PREFIX,
        accepted_authorization_schemes=(),
        apply=_header_applier("x-api-key"),
        credential_header="x-api-key",
    ),
    "opaque_x_goog_api_key": CredentialKindDescriptor(
        credential_kind="opaque_x_goog_api_key",
        virtual_prefix=_GENERIC_PREFIX,
        accepted_authorization_schemes=(),
        apply=_header_applier("x-goog-api-key"),
        credential_header="x-goog-api-key",
    ),
}


def virtual_credential_entropy_bytes() -> int:
    return _VIRTUAL_VALUE_ENTROPY_BYTES


def credential_kind_descriptor(credential_kind: str) -> CredentialKindDescriptor:
    """Return descriptor data for a supported virtual credential kind."""
    descriptor = SUPPORTED_CREDENTIAL_KINDS.get(credential_kind)
    if descriptor is not None:
        return descriptor
    raise ValueError(f"Unsupported credential kind {credential_kind!r}.")


def validate_credential_kind(credential_kind: str) -> CredentialKind:
    credential_kind_descriptor(credential_kind)
    return cast("CredentialKind", credential_kind)


def supported_credential_kind_descriptor(
    credential_kind: str,
) -> CredentialKindDescriptor | None:
    return SUPPORTED_CREDENTIAL_KINDS.get(credential_kind)


def uses_virtual_credential_namespace(value: str) -> bool:
    """Return whether a value claims any registered Cayu virtual prefix."""

    return any(
        value.startswith(descriptor.virtual_prefix)
        for descriptor in SUPPORTED_CREDENTIAL_KINDS.values()
    )


def validate_presented_value(credential_kind: str, value: str) -> None:
    credential_kind_descriptor(credential_kind).validate_presented_value(value)
