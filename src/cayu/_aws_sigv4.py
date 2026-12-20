"""AWS Signature Version 4 request signing, standard library only.

The algorithm follows AWS's "Create a signed AWS API request" page in the IAM
User Guide. Where that page leaves a choice open, this module does what
botocore's ``SigV4Auth`` and ``S3SigV4Auth`` do, and the tests compare the two.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote, unquote_to_bytes

from cayu._clock import normalize_utc_datetime

ALGORITHM = "AWS4-HMAC-SHA256"

# The longest time AWS publishes for a signed request to reach a service after
# its X-Amz-Date: 15 minutes, in STS's common errors ("RequestExpired: ... the
# request took more than 15 minutes to reach the service, the date stamp is more
# than 15 minutes in the future",
# https://docs.aws.amazon.com/STS/latest/APIReference/CommonErrors.html) and
# S3's time stamp requirement ("within 15 minutes of the Amazon S3 system
# time", https://docs.aws.amazon.com/AmazonS3/latest/developerguide/RESTAuthentication.html).
# Many services allow less: IAM's SigV4 overview says that "in most cases" a
# request must arrive within five minutes
# (https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv.html).
# A credential's remaining lifetime has to cover the longest window, so a
# request signed with it either arrives while the credential is valid or is
# refused for its own age.
AWS_SIGNATURE_VALIDITY = timedelta(minutes=15)

_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
_SCOPE_TERMINATOR = "aws4_request"
_CONTENT_SHA256 = "x-amz-content-sha256"
# Headers that transports and proxies change in transit, never signed when
# the caller lets the signer choose. AWS's "Create a signed AWS API request"
# page names them; botocore's SIGNED_HEADERS_BLACKLIST is the same list.
_UNSIGNABLE_HEADERS = frozenset(
    {
        "connection",
        "expect",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "user-agent",
        "x-amzn-trace-id",
    }
)
# Headers the signer always sets itself.
_REPLACED_HEADERS = frozenset({"authorization", "host", "x-amz-date", "x-amz-security-token"})
# Signed whenever present, even with an explicit subset: AWS's "Create a
# signed AWS API request" page requires Content-Type, and S3 requires
# Content-MD5. Neither is changed by a transport.
_SIGNED_WHEN_PRESENT = frozenset({"content-type", "content-md5"})
# A streaming body carries per-chunk signatures chained to the client's
# signature, which can't be re-signed by replacing headers.
_STREAMING_REFUSAL = (
    "AWS streaming payloads (STREAMING-* content hashes, aws-chunked encoding) "
    "can't be signed here; send the body as one payload."
)
_SCOPE_PART = re.compile(r"[a-z0-9-]+")
_CREDENTIAL_FIELDS = frozenset({"access_key_id", "secret_access_key", "session_token"})
_PRINTABLE_ASCII = re.compile(r"[!-~]+")


@dataclass(frozen=True)
class AwsCredential:
    """An AWS access key, optionally with a session token. Never shown in repr."""

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        for name in ("access_key_id", "secret_access_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"AWS credential {name} must be a non-blank string.")
        token = self.session_token
        if token is not None and (not isinstance(token, str) or not token.strip()):
            raise ValueError("AWS credential session_token must be a non-blank string.")

    def secret_values(self) -> tuple[str, ...]:
        """Every part of the credential, each a value response scrubbing must remove."""

        parts = (self.access_key_id, self.secret_access_key)
        return parts if self.session_token is None else (*parts, self.session_token)

    def unprintable_part(self) -> str | None:
        """The name of the first part that isn't printable ASCII, or ``None``.

        AWS credentials are printable ASCII. Anything else (a pasted non-breaking
        space, a trailing newline) would end up in a header a client can't send,
        and its error would carry the header.
        """

        for name in ("access_key_id", "secret_access_key", "session_token"):
            value = getattr(self, name)
            if value is not None and not _PRINTABLE_ASCII.fullmatch(value):
                return name
        return None


def credential_value(credential: AwsCredential) -> str:
    """The compact JSON form a vault returns for an AWS credential."""

    value = {
        "access_key_id": credential.access_key_id,
        "secret_access_key": credential.secret_access_key,
    }
    if credential.session_token is not None:
        value["session_token"] = credential.session_token
    return json.dumps(value, separators=(",", ":"))


def parse_credential_value(value: str) -> AwsCredential:
    """Read the JSON form; errors never include any part of the value."""

    # Decode outside the handler, so no error raised here keeps the decoder's
    # exception, which holds the whole value, as its context.
    parsed: Any = None
    with contextlib.suppress(TypeError, ValueError):
        parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("AWS credential value is not a JSON object.")
    if not set(parsed) <= _CREDENTIAL_FIELDS:
        # The unknown names aren't shown: a malformed value may hold a secret there.
        raise ValueError(
            "AWS credential value may only have access_key_id, secret_access_key and session_token."
        )
    credential = AwsCredential(
        access_key_id=parsed.get("access_key_id"),
        secret_access_key=parsed.get("secret_access_key"),
        session_token=parsed.get("session_token"),
    )
    unprintable = credential.unprintable_part()
    if unprintable is not None:
        raise ValueError(f"AWS credential {unprintable} has characters outside printable ASCII.")
    return credential


def sign_request(
    *,
    credential: AwsCredential,
    region: str,
    service: str,
    method: str,
    host: str,
    path: str,
    query: str,
    headers: Mapping[str, str],
    body: bytes,
    now: datetime,
    signed_headers: Iterable[str] | None = None,
) -> dict[str, str]:
    """Sign a request with SigV4 and return the complete headers to send.

    ``host`` is the ``Host`` header value, ``path`` the request path and
    ``query`` the query string as they go on the wire (percent-encoded, no
    ``?``). Any ``Authorization``, ``Host``, ``X-Amz-Date`` and
    ``X-Amz-Security-Token`` in ``headers`` are replaced. The payload is always
    hashed; an ``x-amz-content-sha256`` header (always sent for ``s3``) carries
    that hash. ``signed_headers=None`` signs every header except the ones
    transports change; otherwise the named headers are signed together with
    ``host``, ``x-amz-date``, every ``x-amz-*`` header, and ``Content-Type`` and
    ``Content-MD5`` when present. A streaming payload (a ``STREAMING-*``
    content hash or ``aws-chunked`` encoding) is refused.
    """

    if not _SCOPE_PART.fullmatch(region):
        raise ValueError("AWS region must match [a-z0-9-]+.")
    if not _SCOPE_PART.fullmatch(service):
        raise ValueError("AWS service must match [a-z0-9-]+.")
    if not host:
        raise ValueError("Host must be non-empty.")
    if path and not path.startswith("/"):
        raise ValueError("Path must start with '/'.")
    timestamp = normalize_utc_datetime(now, "now").strftime(_TIMESTAMP_FORMAT)
    payload_hash = hashlib.sha256(body).hexdigest()

    outgoing: dict[str, str] = {}
    names: dict[str, str] = {}
    for name, value in headers.items():
        lowered = name.strip().lower()
        if lowered == _CONTENT_SHA256 and value.strip().startswith("STREAMING-"):
            raise ValueError(_STREAMING_REFUSAL)
        if lowered == "content-encoding" and "aws-chunked" in value.lower():
            raise ValueError(_STREAMING_REFUSAL)
        if lowered in names:
            raise ValueError(f"Header {lowered} is given more than once.")
        names[lowered] = name
        if lowered not in _REPLACED_HEADERS:
            outgoing[name] = value
    outgoing["Host"] = host
    outgoing["X-Amz-Date"] = timestamp
    if credential.session_token is not None:
        outgoing["X-Amz-Security-Token"] = credential.session_token
    if _CONTENT_SHA256 in names:
        outgoing[names[_CONTENT_SHA256]] = payload_hash
    elif service == "s3":
        outgoing["X-Amz-Content-SHA256"] = payload_hash

    present = {name.strip().lower(): value for name, value in outgoing.items()}
    if signed_headers is None:
        signing = {name for name in present if name not in _UNSIGNABLE_HEADERS}
    else:
        signing = {name.strip().lower() for name in signed_headers}
        # Always signed: host, the date, every x-amz-* header (which carries the
        # token and the content hash), and the headers AWS's signing page says
        # must be signed when present.
        signing |= {"host", "x-amz-date"}
        signing |= {
            name for name in present if name.startswith("x-amz-") or name in _SIGNED_WHEN_PRESENT
        }
        for name in sorted(signing):
            if name not in present:
                raise ValueError(f"Signed header {name} is not in the request.")
    ordered = sorted(signing)
    canonical_headers = ""
    for name in ordered:
        value = present[name]
        if not value.isascii():
            raise ValueError(f"Signed header {name} has a value that is not ASCII.")
        canonical_headers += f"{name}:{' '.join(value.split())}\n"
    signed = ";".join(ordered)

    canonical_request = "\n".join(
        (
            method.upper(),
            canonical_path(path, service=service),
            canonical_query(query),
            canonical_headers,
            signed,
            payload_hash,
        )
    )
    date = timestamp[:8]
    scope = f"{date}/{region}/{service}/{_SCOPE_TERMINATOR}"
    string_to_sign = "\n".join(
        (
            ALGORITHM,
            timestamp,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        )
    )
    key = _hmac(f"AWS4{credential.secret_access_key}".encode(), date)
    for part in (region, service, _SCOPE_TERMINATOR):
        key = _hmac(key, part)
    signature = _hmac(key, string_to_sign).hex()
    outgoing["Authorization"] = (
        f"{ALGORITHM} Credential={credential.access_key_id}/{scope}, "
        f"SignedHeaders={signed}, Signature={signature}"
    )
    return outgoing


def canonical_path(path: str, *, service: str) -> str:
    """The canonical URI for a wire path.

    S3 signs the path as sent. Every other service signs it with dot segments
    and repeated slashes removed and percent-encoded a second time, as AWS's
    signing page and botocore's ``SigV4Auth`` do.
    """

    if not path:
        return "/"
    if service == "s3":
        return path
    return quote(_remove_dot_segments(path), safe="/~")


def canonical_query(query: str) -> str:
    """Each name and value decoded once, re-encoded, then sorted."""

    pairs: list[tuple[str, str]] = []
    for piece in query.split("&"):
        if not piece:
            continue
        name, _, value = piece.partition("=")
        pairs.append((_uri_encode(name), _uri_encode(value)))
    return "&".join(f"{name}={value}" for name, value in sorted(pairs))


def _uri_encode(text: str) -> str:
    # Bytes in, so a percent-escape that is not UTF-8 survives the round trip.
    return quote(unquote_to_bytes(text), safe="-_.~")


def _remove_dot_segments(path: str) -> str:
    # RFC 3986 section 5.2.4, with empty segments dropped as AWS requires.
    segments: list[str] = []
    for segment in path.split("/"):
        if not segment or segment == ".":
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        segments.append(segment)
    trailing = "/" if path.endswith("/") and segments else ""
    return "/" + "/".join(segments) + trailing


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()
