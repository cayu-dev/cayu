from __future__ import annotations

import itertools
import re
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import pytest

from cayu._aws_sigv4 import (
    AWS_SIGNATURE_VALIDITY,
    AwsCredential,
    canonical_path,
    credential_value,
    parse_credential_value,
    sign_request,
)

# Obviously fake values: none of them is shaped like a real key.
_KEY_ID = "fake-access-key-id"
_SECRET = "fake-secret-access-key"
_TOKEN = "fake-session-token"
_NOW = datetime(2027, 1, 15, 12, 30, 45, tzinfo=UTC)


def _credential(token: bool) -> AwsCredential:
    return AwsCredential(_KEY_ID, _SECRET, _TOKEN if token else None)


def _encode(text: str, *, loose: bool = False) -> str:
    if not loose:
        return quote(text, safe="-_.~")
    # Another client's spelling of the same bytes: lowercase hex, and some
    # reserved characters left unencoded.
    encoded = quote(text, safe="-_.~/:,")
    return re.sub(r"%[0-9A-F]{2}", lambda match: match.group(0).lower(), encoded)


def _wire_query(pairs: list[tuple[str, str]], *, loose: bool = False) -> str:
    return "&".join(
        f"{_encode(key, loose=loose)}={_encode(value, loose=loose)}" for key, value in pairs
    )


def _botocore_sign(
    monkeypatch: pytest.MonkeyPatch,
    *,
    service: str,
    region: str,
    method: str,
    host: str,
    path: str,
    pairs: list[tuple[str, str]],
    headers: dict[str, str],
    body: bytes,
    token: bool,
) -> dict[str, str]:
    pytest.importorskip("botocore")
    import botocore.auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    monkeypatch.setattr(
        botocore.auth,
        "get_current_datetime",
        lambda remove_tzinfo=True: _NOW.replace(tzinfo=None) if remove_tzinfo else _NOW,
    )
    signer_type = botocore.auth.S3SigV4Auth if service == "s3" else botocore.auth.SigV4Auth
    signer = signer_type(Credentials(_KEY_ID, _SECRET, _TOKEN if token else None), service, region)
    request = AWSRequest(
        method=method,
        url=f"https://{host}{path}",
        headers=dict(headers),
        data=body,
        params=list(pairs),
    )
    signer.add_auth(request)
    return {name.lower(): value for name, value in request.headers.items()}


_PATHS = (
    "/",
    "",
    "/plain/path",
    "/with%20space/and%2Bplus",
    "/" + quote("unicodé/ключ", safe="/~"),
    "/a/../b/./c",
    "/double//slash/",
    "/encoded%2Fslash",
    "/trailing/",
)
_QUERIES: tuple[list[tuple[str, str]], ...] = (
    [],
    [("Action", "DescribeInstances"), ("Version", "2016-11-15")],
    [("b", "2"), ("a", "z"), ("a", "1")],
    [("empty", ""), ("acl", "")],
    [("reserved", "a b+c/d:e=f&g"), ("tilde~", "x*y'z!")],
    [("prefix", "ключ/é")],
)
_HEADER_SETS: tuple[dict[str, str], ...] = (
    {},
    {
        "Content-Type": "  application/x-amz-json-1.1  ",
        "X-Amz-Target": "AWSInsightsIndexService.GetCostAndUsage",
    },
    {"X-Amz-Meta-Note": "several   inner\tspaces  here", "User-Agent": "client/1.0"},
)
_BODIES = (b"", b"Action=GetCallerIdentity&Version=2011-06-15", '{"é": 1}'.encode())


@pytest.mark.parametrize("service", ["ec2", "s3"])
@pytest.mark.parametrize("token", [False, True])
def test_signer_matches_botocore_across_the_matrix(
    monkeypatch: pytest.MonkeyPatch, service: str, token: bool
) -> None:
    cases = itertools.product(
        ("GET", "POST", "HEAD"), _PATHS, _QUERIES, _HEADER_SETS, _BODIES, (False, True)
    )
    compared = 0
    for method, path, pairs, headers, body, loose in cases:
        if loose and not pairs:
            continue
        if service == "s3" and not path:
            # S3SigV4Auth signs an empty path as empty, but a request line
            # always carries "/", which is what S3 signs and what we sign.
            continue
        expected = _botocore_sign(
            monkeypatch,
            service=service,
            region="us-west-2",
            method=method,
            host=f"{service}.us-west-2.amazonaws.com",
            path=path,
            pairs=pairs,
            headers=headers,
            body=body,
            token=token,
        )
        signed = sign_request(
            credential=_credential(token),
            region="us-west-2",
            service=service,
            method=method,
            host=f"{service}.us-west-2.amazonaws.com",
            path=path,
            query=_wire_query(pairs, loose=loose),
            headers=headers,
            body=body,
            now=_NOW,
        )
        actual = {name.lower(): value for name, value in signed.items()}
        case = (method, path, pairs, headers, body, loose)
        for name in ("authorization", "x-amz-date", "x-amz-security-token", "x-amz-content-sha256"):
            assert actual.get(name) == expected.get(name), (name, case)
        compared += 1
    assert compared > 1000


def test_signed_subset_matches_botocore_signing_only_those_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signed_names = {"content-type": "application/x-amz-json-1.0", "x-amz-target": "Svc.Op"}
    expected = _botocore_sign(
        monkeypatch,
        service="monitoring",
        region="eu-central-1",
        method="POST",
        host="monitoring.eu-central-1.amazonaws.com",
        path="/",
        pairs=[],
        headers={"Content-Type": signed_names["content-type"], "X-Amz-Target": "Svc.Op"},
        body=b"{}",
        token=True,
    )
    signed = sign_request(
        credential=_credential(True),
        region="eu-central-1",
        service="monitoring",
        method="POST",
        host="monitoring.eu-central-1.amazonaws.com",
        path="/",
        query="",
        headers={
            "Content-Type": signed_names["content-type"],
            "X-Amz-Target": "Svc.Op",
            "Accept-Encoding": "identity",
            "Content-Length": "2",
        },
        body=b"{}",
        now=_NOW,
        signed_headers=signed_names,
    )
    assert signed["Authorization"] == expected["authorization"]
    assert (
        "SignedHeaders=content-type;host;x-amz-date;x-amz-security-token;x-amz-target"
        in (signed["Authorization"])
    )
    assert signed["Accept-Encoding"] == "identity"


def test_client_signing_headers_are_replaced() -> None:
    signed = sign_request(
        credential=_credential(True),
        region="us-east-1",
        service="s3",
        method="GET",
        host="s3.amazonaws.com",
        path="/",
        query="",
        headers={
            "authorization": "AWS4-HMAC-SHA256 Credential=stand-in/...",
            "X-Amz-Date": "20000101T000000Z",
            "x-amz-security-token": "client-token",
            "x-amz-content-sha256": "UNSIGNED-PAYLOAD",
            "host": "elsewhere.example",
        },
        body=b"payload",
        now=_NOW,
    )
    lowered = {name.lower(): value for name, value in signed.items()}
    assert len(lowered) == len(signed)
    assert lowered["host"] == "s3.amazonaws.com"
    assert lowered["x-amz-date"] == "20270115T123045Z"
    assert lowered["x-amz-security-token"] == _TOKEN
    assert lowered["x-amz-content-sha256"] == (
        "239f59ed55e737c77147cf55ad0c1b030b6d7ee748a7426952f9b852d5a935e5"
    )
    assert lowered["authorization"].startswith(
        f"AWS4-HMAC-SHA256 Credential={_KEY_ID}/20270115/us-east-1/s3/aws4_request, "
    )


def test_signing_time_is_converted_to_utc_and_must_be_aware() -> None:
    pacific = _NOW.astimezone(timezone(timedelta(hours=-8)))
    common: dict[str, Any] = {
        "credential": _credential(False),
        "region": "us-east-1",
        "service": "sts",
        "method": "POST",
        "host": "sts.us-east-1.amazonaws.com",
        "path": "/",
        "query": "",
        "headers": {},
        "body": b"",
    }
    assert sign_request(**common, now=pacific) == sign_request(**common, now=_NOW)
    with pytest.raises(ValueError, match="timezone-aware"):
        sign_request(**common, now=_NOW.replace(tzinfo=None))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"region": "US-EAST-1"}, "region"),
        ({"service": "s3/x"}, "service"),
        ({"path": "relative"}, "Path"),
        ({"headers": {"X-Note": "a", "x-note": "b"}}, "more than once"),
        ({"headers": {"X-Note": "café"}}, "not ASCII"),
        ({"signed_headers": ["x-missing"]}, "not in the request"),
        ({"headers": {"X-Amz-Content-SHA256": "STREAMING-AWS4-HMAC-SHA256-PAYLOAD"}}, "streaming"),
        ({"headers": {"x-amz-content-sha256": "STREAMING-UNSIGNED-PAYLOAD-TRAILER"}}, "streaming"),
        ({"headers": {"Content-Encoding": "gzip, AWS-Chunked"}}, "streaming"),
    ],
)
def test_bad_requests_are_refused(change: dict[str, Any], message: str) -> None:
    arguments: dict[str, Any] = {
        "credential": _credential(False),
        "region": "us-east-1",
        "service": "ec2",
        "method": "GET",
        "host": "ec2.us-east-1.amazonaws.com",
        "path": "/",
        "query": "",
        "headers": {},
        "body": b"",
        "now": _NOW,
    }
    arguments.update(change)
    with pytest.raises(ValueError, match=message):
        sign_request(**arguments)


def test_an_unsigned_header_may_carry_any_text() -> None:
    signed = sign_request(
        credential=_credential(False),
        region="us-east-1",
        service="ec2",
        method="GET",
        host="ec2.us-east-1.amazonaws.com",
        path="/",
        query="",
        headers={"User-Agent": "café"},
        body=b"",
        now=_NOW,
    )
    assert "user-agent" not in signed["Authorization"]


# Fixed vectors, computed once with botocore's SigV4Auth and S3SigV4Auth at
# _NOW with the fake credential above, so these checks hold without botocore
# and don't move with it.
def _authorization(rest: str) -> str:
    return f"AWS4-HMAC-SHA256 Credential={_KEY_ID}/20270115/{rest}"


_VECTORS: tuple[tuple[dict[str, Any], str], ...] = (
    (
        {
            "service": "sts",
            "region": "us-east-1",
            "method": "POST",
            "host": "sts.us-east-1.amazonaws.com",
            "path": "/",
            "query": "",
            "headers": {"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
            "body": b"Action=GetCallerIdentity&Version=2011-06-15",
            "token": True,
        },
        _authorization(
            "us-east-1/sts/aws4_request, SignedHeaders=content-type;host;x-amz-date;x-amz-security-token, "
            "Signature=85534ac13ceedb01860525c610423959429c88bb4109bb49d15c8de93045f358"
        ),
    ),
    (
        {
            "service": "ce",
            "region": "us-east-1",
            "method": "POST",
            "host": "ce.us-east-1.amazonaws.com",
            "path": "/",
            "query": "",
            "headers": {
                "Content-Type": "application/x-amz-json-1.1",
                "X-Amz-Target": "AWSInsightsIndexService.GetCostAndUsage",
            },
            "body": b'{"Granularity":"DAILY"}',
            "token": False,
        },
        _authorization(
            "us-east-1/ce/aws4_request, SignedHeaders=content-type;host;x-amz-date;x-amz-target, "
            "Signature=5486c45cfc20b268333a8b843e36c7a8a8eb4acdaf993c4a2552cff45e4e257d"
        ),
    ),
    (
        {
            "service": "s3",
            "region": "us-west-2",
            "method": "GET",
            "host": "example-bucket.s3.us-west-2.amazonaws.com",
            "path": "/a%20key/with//slashes",
            "query": "list-type=2&prefix=a%2Fb",
            "headers": {},
            "body": b"",
            "token": True,
        },
        _authorization(
            "us-west-2/s3/aws4_request, SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-amz-security-token, "
            "Signature=0900ea724d5e718a1ec838e85827b84d21acb7942981241d0ad042b6c742bac2"
        ),
    ),
    (
        {
            "service": "logs",
            "region": "eu-west-1",
            "method": "GET",
            "host": "logs.eu-west-1.amazonaws.com",
            "path": "/x/../y%2Fz",
            "query": "b=2&a=%7e&a=1",
            "headers": {"X-Amz-Meta-Note": "  two   spaces "},
            "body": b"",
            "token": False,
        },
        _authorization(
            "eu-west-1/logs/aws4_request, SignedHeaders=host;x-amz-date;x-amz-meta-note, "
            "Signature=3e2b86583db6fe8a81a870e7a54ea1c4fc3285d59a4f6e3e150cd0e752a2e507"
        ),
    ),
)


@pytest.mark.parametrize(("case", "authorization"), _VECTORS)
def test_fixed_vectors(case: dict[str, Any], authorization: str) -> None:
    arguments = dict(case)
    token = arguments.pop("token")
    signed = sign_request(credential=_credential(token), now=_NOW, **arguments)
    assert signed["Authorization"] == authorization


def test_credential_value_round_trips_and_hides_its_parts() -> None:
    credential = _credential(True)
    assert parse_credential_value(credential_value(credential)) == credential
    assert parse_credential_value(credential_value(_credential(False))).session_token is None
    assert credential.secret_values() == (_KEY_ID, _SECRET, _TOKEN)
    assert _credential(False).secret_values() == (_KEY_ID, _SECRET)
    shown = repr(credential) + str(credential)
    for part in credential.secret_values():
        assert part not in shown


@pytest.mark.parametrize(
    "value",
    [
        "not json fake-secret-access-key",
        '["fake-secret-access-key"]',
        '{"access_key_id": "fake-access-key-id"}',
        '{"fake-secret-access-key": "x", "access_key_id": "a", "secret_access_key": "b"}',
        '{"access_key_id": "fake-access-key-id", "secret_access_key": " "}',
        '{"access_key_id": "fake-access-key-id", "secret_access_key": "fake-secret-access-key",'
        ' "extra": "fake-session-token"}',
    ],
)
def test_unreadable_credential_values_are_refused_without_echo(value: str) -> None:
    with pytest.raises(ValueError) as caught:
        parse_credential_value(value)
    error: BaseException | None = caught.value
    while error is not None:
        for part in (_SECRET, _TOKEN):
            assert part not in str(error)
            assert all(part not in str(arg) for arg in error.args)
        error = error.__cause__ or error.__context__
    assert caught.value.__context__ is None


def test_signature_validity_is_aws_longest_published_window() -> None:
    assert timedelta(minutes=15) == AWS_SIGNATURE_VALIDITY


def test_an_empty_path_signs_as_the_root() -> None:
    assert canonical_path("", service="s3") == "/"
    assert canonical_path("", service="ec2") == "/"


def test_a_subset_still_signs_amz_and_required_content_headers() -> None:
    signed = sign_request(
        credential=_credential(True),
        region="us-east-1",
        service="s3",
        method="PUT",
        host="example-bucket.s3.amazonaws.com",
        path="/key",
        query="",
        headers={
            "Content-Type": "text/plain",
            "Content-MD5": "fake-md5",
            "X-Amz-Meta-Note": "note",
            "Accept-Encoding": "identity",
        },
        body=b"data",
        now=_NOW,
        signed_headers=[],
    )
    assert (
        "SignedHeaders=content-md5;content-type;host;x-amz-content-sha256;x-amz-date;"
        "x-amz-meta-note;x-amz-security-token,"
    ) in signed["Authorization"]
