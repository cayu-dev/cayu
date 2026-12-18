from __future__ import annotations

import base64
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Literal, TypeAlias, cast
from urllib.parse import unquote

from cayu._aws_sigv4 import parse_credential_value, sign_request

_STRIPE_TEST_PREFIX = "sk_test_cayu_vc_"
_GENERIC_PREFIX = "cayu_vc_"
_VIRTUAL_VALUE_ENTROPY_BYTES = 24
_VIRTUAL_VALUE_TOKEN_HEX_CHARS = _VIRTUAL_VALUE_ENTROPY_BYTES * 2
_HEX_CHARS = frozenset("0123456789abcdef")

CredentialKind: TypeAlias = Literal[
    "stripe_bearer",
    "opaque_bearer",
    "opaque_token",
    "opaque_x_api_key",
    "opaque_x_goog_api_key",
    "aws_sigv4",
]
AuthorizationScheme: TypeAlias = Literal[
    "basic", "bearer", "token", "aws4_hmac_sha256", "aws4_ecdsa_p256_sha256"
]
# AWS's two signature algorithms as they open an Authorization header (SigV4 and SigV4A).
_AWS_SCHEMES: dict[str, AuthorizationScheme] = {
    "aws4-hmac-sha256": "aws4_hmac_sha256",
    "aws4-ecdsa-p256-sha256": "aws4_ecdsa_p256_sha256",
}
_AWS_SCOPE_PART = re.compile(r"[a-z0-9-]+")
_AWS_SCOPE_DATE = re.compile(r"[0-9]{8}")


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
    aws_scheme = _AWS_SCHEMES.get(normalized_scheme)
    if aws_scheme is not None:
        # The access key id is the part of Credential= before the first "/".
        key_id = _aws_parameters(credential).get("credential", "").partition("/")[0]
        return PresentedCredential(key_id or credential, aws_scheme)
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


def _aws_parameters(credential: str) -> dict[str, str]:
    """``Credential=..., SignedHeaders=..., Signature=...`` as lowercase names to values."""

    parameters: dict[str, str] = {}
    for part in credential.split(","):
        name, separator, value = part.strip().partition("=")
        if separator:
            parameters.setdefault(name.strip().lower(), value.strip())
    return parameters


@dataclass(frozen=True)
class _AwsSignature:
    """The client's signature parameters: what scope to sign in and what it signed."""

    scheme: str
    region: str
    service: str
    signed_headers: tuple[str, ...]


def _header(headers: Mapping[str, str], name: str) -> str | None:
    return next((value for key, value in headers.items() if key.lower() == name), None)


def _aws_signature(headers: Mapping[str, str]) -> _AwsSignature | str:
    """The client's AWS signature parameters, or why they can't be used."""

    value = (_header(headers, "authorization") or "").strip()
    scheme, _, credential = value.partition(" ")
    scheme = scheme.lower()
    if scheme not in _AWS_SCHEMES:
        return "The request is not signed with an AWS signature."
    parameters = _aws_parameters(credential)
    scope = parameters.get("credential", "").split("/")
    if (
        len(scope) != 5
        or not _AWS_SCOPE_DATE.fullmatch(scope[1])
        or scope[4] != "aws4_request"
        or not _AWS_SCOPE_PART.fullmatch(scope[2])
        or not _AWS_SCOPE_PART.fullmatch(scope[3])
    ):
        return "The AWS credential scope is malformed."
    signed = tuple(
        name.strip().lower() for name in parameters.get("signedheaders", "").split(";") if name
    )
    return _AwsSignature(scheme, scope[2], scope[3], signed)


# Headers the signer sets itself, and the one the transport may change after signing.
_AWS_UNSIGNED_CLIENT_HEADERS = frozenset(
    {"authorization", "host", "x-amz-date", "x-amz-security-token", "accept-encoding"}
)


def _aws_signed_headers(signature: _AwsSignature, headers: Mapping[str, str]) -> list[str]:
    """What the client signed, still present and not managed by the signer or transport.

    The signer adds ``host``, ``x-amz-date``, the session token, every other ``x-amz-*``
    header and ``Content-Type``/``Content-MD5`` itself."""

    present = {name.lower() for name in headers}
    return [
        name
        for name in signature.signed_headers
        if name in present and name not in _AWS_UNSIGNED_CLIENT_HEADERS
    ]


def _refuse_aws_sigv4(request: OutboundRequest) -> str | None:
    signature = _aws_signature(request.headers)
    if isinstance(signature, str):
        return signature
    if signature.scheme != "aws4-hmac-sha256":
        return "SigV4A (AWS4-ECDSA-P256-SHA256) requests are not supported; sign with SigV4."
    content_hash = (_header(request.headers, "x-amz-content-sha256") or "").strip()
    encoding = (_header(request.headers, "content-encoding") or "").lower()
    if content_hash.startswith("STREAMING-") or "aws-chunked" in encoding:
        return (
            "Streaming AWS payloads (STREAMING-* content hashes, aws-chunked encoding) "
            "are not supported; send the body as one payload."
        )
    if presigned_aws_query(request.query):
        return "An AWS request is signed in its query and its Authorization header."
    signed = set(_aws_signed_headers(signature, request.headers))
    for name, value in request.headers.items():
        lowered = name.lower()
        always_signed = lowered.startswith("x-amz-") or lowered in {"content-type", "content-md5"}
        if (lowered in signed or always_signed) and not value.isascii():
            return f"The signed header {lowered} is not ASCII."
    return None


def _apply_aws_sigv4(secret: str, request: OutboundRequest, now: datetime) -> AppliedCredential:
    """Sign the outbound request with the resolved AWS credential, in the client's scope.

    The region and service come from the client's ``Credential=`` scope: they only pick
    the signing key, and AWS checks them against the endpoint, whose host the grant has
    already admitted."""

    signature = _aws_signature(request.headers)
    if isinstance(signature, str):
        raise ValueError(signature)
    credential = parse_credential_value(secret)
    headers = sign_request(
        credential=credential,
        region=signature.region,
        service=signature.service,
        method=request.method,
        host=_header(request.headers, "host") or request.host,
        path=request.path,
        query=request.query,
        headers=request.headers,
        body=request.body,
        now=now,
        signed_headers=_aws_signed_headers(signature, request.headers),
    )
    return AppliedCredential(headers=headers, secrets=credential.secret_values())


_AWS_OPERATION = re.compile(r"[A-Za-z0-9]+")
_FORM_MEDIA_TYPE = "application/x-www-form-urlencoded"
# AWS's JSON protocols send application/x-amz-json-1.0 or -1.1 with X-Amz-Target.
_JSON_MEDIA_TYPE_PREFIX = "application/x-amz-json"


def describe_aws_request(
    credential_kind: str, headers: Mapping[str, str], body: bytes
) -> dict[str, str]:
    """The AWS service, region and operation an ``aws_sigv4`` request names, as far as it does.

    Read from the request alone, never a secret: the service and region from the client's
    ``Credential=`` scope, the operation from ``X-Amz-Target`` for an AWS JSON body (the
    part after the last ``.``) or a form body's ``Action`` (query protocol). A REST request has
    no operation field; its method and path are its operation. A value that isn't
    well-formed is left out."""

    if credential_kind != "aws_sigv4":
        return {}
    details: dict[str, str] = {}
    signature = _aws_signature(headers)
    if not isinstance(signature, str):
        details["aws_service"] = signature.service
        details["aws_region"] = signature.region
    # The source the protocol reads, chosen by the body's media type: a query-protocol
    # service runs the form's Action whatever X-Amz-Target says, so a workload can't
    # make the record name another operation.
    operation: str | None = None
    media_type = (_header(headers, "content-type") or "").split(";", 1)[0].strip().lower()
    if media_type.startswith(_JSON_MEDIA_TYPE_PREFIX):
        target = _header(headers, "x-amz-target")
        if target is not None:
            operation = target.strip().rpartition(".")[2]
    elif media_type == _FORM_MEDIA_TYPE:
        for piece in body.split(b"&"):
            name, _, value = piece.partition(b"=")
            if name == b"Action":
                operation = unquote(value.decode("ascii", "replace"))
                break
    if operation is not None and _AWS_OPERATION.fullmatch(operation):
        details["aws_operation"] = operation
    return details


def presigned_aws_query(query: str) -> bool:
    """Whether a query carries AWS query authentication (a presigned URL)."""

    for piece in query.split("&"):
        name = unquote(piece.partition("=")[0]).lower()
        if name in {"x-amz-credential", "x-amz-signature"}:
            return True
    return False


def presigned_virtual_aws_credential(query: str) -> bool:
    """Whether a presigned AWS query presents a key id in Cayu's virtual namespace."""

    for piece in query.split("&"):
        name, _, value = piece.partition("=")
        if unquote(name).lower() == "x-amz-credential" and uses_virtual_credential_namespace(
            unquote(value).partition("/")[0]
        ):
            return True
    return False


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
    # The sandbox's AWS SDK signs with the stand-in key id; the broker discards that
    # signature and signs the request as sent with the resolved credential, whose value
    # is JSON: {"access_key_id", "secret_access_key", "session_token" (optional)}.
    "aws_sigv4": CredentialKindDescriptor(
        credential_kind="aws_sigv4",
        virtual_prefix=_GENERIC_PREFIX,
        accepted_authorization_schemes=("aws4_hmac_sha256", "aws4_ecdsa_p256_sha256"),
        apply=_apply_aws_sigv4,
        refuse=_refuse_aws_sigv4,
    ),
}


def virtual_credential_prefix() -> str:
    """The prefix of every generic virtual credential value; no provider key starts so."""

    return _GENERIC_PREFIX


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
