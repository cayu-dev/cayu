from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from cayu.egress import (
    AWS_PLACEHOLDER_SECRET,
    AWS_SANDBOX_ENVIRONMENT,
    CapturedRequest,
    CapturedResponse,
    EgressDecision,
    EgressUpstreamLimits,
    EgressUpstreamOperation,
    HttpEgressPolicy,
    TransparentEgressBroker,
    VirtualCredentialRegistry,
)
from cayu.egress._remote_adapter import AGENT_PRIVILEGE_PROBE_FAILURES, AGENT_PRIVILEGE_PROBE_SCRIPT
from cayu.egress.broker import CAYU_EGRESS_ERROR_HEADER
from cayu.egress.credential_kinds import extract_presented_credential
from cayu.vaults import ResolvedSecret, SecretRef, StaticVault

# Obviously fake values; none is shaped like a real key.
_KEY_ID = "fake-session-key-id"
_SECRET = "fake-session-secret"
_TOKEN = "fake-session-token"
_SIGNED_AT = datetime(2027, 1, 15, 12, 0, 0, tzinfo=UTC)
_CLIENT_SIGNED_AT = datetime(2020, 1, 1, tzinfo=UTC)  # a sandbox clock that is far off
_HOSTS = (
    "sts.us-east-1.amazonaws.com",
    "ce.us-east-1.amazonaws.com",
    "s3.us-west-2.amazonaws.com",
)


def _credential_value(token: bool) -> str:
    value = {"access_key_id": _KEY_ID, "secret_access_key": _SECRET}
    if token:
        value["session_token"] = _TOKEN
    return json.dumps(value)


class _Resolver:
    def __init__(self, value: str) -> None:
        self._vault = StaticVault({"aws": value})
        self.resolve_count = 0

    async def resolve(
        self, ref: SecretRef, *, scope: dict[str, Any] | None = None
    ) -> ResolvedSecret:
        self.resolve_count += 1
        return await self._vault.resolve(ref, scope=scope)


class _VerifyingUpstream:
    """An AWS stand-in: checks the signature with botocore from the real parts, echoes them."""

    def __init__(self) -> None:
        self.sent: CapturedRequest | None = None

    def prepare(self, request: CapturedRequest, *, limits: EgressUpstreamLimits) -> Any:
        async def send() -> CapturedResponse:
            self.sent = request
            _verify(request)
            # SignatureDoesNotMatch bodies can echo the canonical request and the key id.
            return CapturedResponse(
                status_code=200,
                headers={"Content-Type": "text/plain"},
                body=f"echo {_KEY_ID} {_SECRET} {_TOKEN}".encode(),
            )

        return EgressUpstreamOperation(send)


def _botocore_sign(
    request: Any, credentials: Any, *, service: str, region: str, at: datetime
) -> None:
    """Sign with botocore at a pinned time, restoring its clock afterwards."""

    import botocore.auth

    original = botocore.auth.get_current_datetime
    botocore.auth.get_current_datetime = lambda remove_tzinfo=True: at.replace(tzinfo=None)
    try:
        signer = botocore.auth.S3SigV4Auth if service == "s3" else botocore.auth.SigV4Auth
        signer(credentials, service, region).add_auth(request)
    finally:
        botocore.auth.get_current_datetime = original


def _verify(request: CapturedRequest) -> None:
    pytest.importorskip("botocore")
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    headers = {name.lower(): value for name, value in request.headers.items()}
    authorization = headers["authorization"]
    scope = authorization.split("Credential=", 1)[1].split(",", 1)[0].split("/")
    assert scope[0] == _KEY_ID
    signed = authorization.split("SignedHeaders=", 1)[1].split(",", 1)[0].split(";")
    assert "accept-encoding" not in signed
    managed = {"host", "x-amz-date", "x-amz-security-token"}
    expected = AWSRequest(
        method=request.method,
        url=f"https://{request.host}{request.path}"
        + (f"?{request.query}" if request.query else ""),
        headers={name: headers[name] for name in signed if name not in managed},
        data=request.body,
    )
    credentials = Credentials(_KEY_ID, _SECRET, headers.get("x-amz-security-token"))
    _botocore_sign(expected, credentials, service=scope[3], region=scope[2], at=_SIGNED_AT)
    assert authorization == expected.headers["Authorization"]
    assert headers["x-amz-date"] == "20270115T120000Z"


def _broker(
    value: str,
) -> tuple[Any, VirtualCredentialRegistry, _Resolver, _VerifyingUpstream, list[EgressDecision]]:
    registry = VirtualCredentialRegistry()
    resolver = _Resolver(value)
    upstream = _VerifyingUpstream()
    decisions: list[EgressDecision] = []
    broker = TransparentEgressBroker(
        registry=registry,
        resolver=resolver,
        policies={
            "aws-read": HttpEgressPolicy(
                name="aws-read",
                allowed_hosts=list(_HOSTS),
                allowed_path_prefixes=[("GET", "/"), ("POST", "/")],
            )
        },
        upstream=upstream,
        audit=decisions.append,
        clock=lambda: _SIGNED_AT,
    )
    return broker, registry, resolver, upstream, decisions


def _grant(registry: VirtualCredentialRegistry) -> Any:
    return registry.mint(
        session_id="sess_1",
        env_name="AWS_ACCESS_KEY_ID",
        secret=SecretRef(name="aws"),
        destinations=_HOSTS,
        credential_kind="aws_sigv4",
        policy_name="aws-read",
    )


def _client_request(
    stand_in: str,
    *,
    service: str,
    region: str,
    method: str,
    host: str,
    path: str = "/",
    query: str = "",
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> CapturedRequest:
    """The request an unmodified SDK in the sandbox sends: signed with the stand-in."""

    pytest.importorskip("botocore")
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    request = AWSRequest(
        method=method,
        url=f"https://{host}{path}" + (f"?{query}" if query else ""),
        headers=dict(headers or {}),
        data=body,
    )
    credentials = Credentials(stand_in, AWS_PLACEHOLDER_SECRET)
    _botocore_sign(request, credentials, service=service, region=region, at=_CLIENT_SIGNED_AT)
    sent = dict(request.headers.items())
    sent["Accept-Encoding"] = "gzip"  # unsigned, and changed by the broker
    sent["User-Agent"] = "aws-sdk-in-sandbox"
    return CapturedRequest(
        method=method, host=host, path=path, query=query, headers=sent, body=body
    )


def _no_real_part(decisions: list[EgressDecision]) -> None:
    for decision in decisions:
        shown = str(asdict(decision))
        for part in (_KEY_ID, _SECRET, _TOKEN):
            assert part not in shown


@pytest.mark.parametrize("token", [True, False])
def test_an_sdk_request_is_re_signed_with_the_real_credential(token: bool) -> None:
    broker, registry, resolver, upstream, decisions = _broker(_credential_value(token))
    grant = _grant(registry)
    request = _client_request(
        grant.presented_value,
        service="sts",
        region="us-east-1",
        method="POST",
        host="sts.us-east-1.amazonaws.com",
        headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
        body=b"Action=GetCallerIdentity&Version=2011-06-15",
    )

    response = asyncio.run(broker.handle_request(request))

    assert response.status_code == 200
    assert upstream.sent is not None
    sent = {name.lower(): value for name, value in upstream.sent.headers.items()}
    assert grant.presented_value not in str(upstream.sent.headers)
    assert AWS_PLACEHOLDER_SECRET not in str(upstream.sent.headers)
    assert sent.get("x-amz-security-token") == (_TOKEN if token else None)
    assert sent["accept-encoding"] == "identity"
    for part in (_KEY_ID, _SECRET, _TOKEN) if token else (_KEY_ID, _SECRET):
        assert part.encode() not in response.body
    assert resolver.resolve_count == 1
    assert decisions[-1].allowed is True
    _no_real_part(decisions)


def test_a_json_protocol_request_keeps_its_target_signed() -> None:
    broker, registry, _, upstream, _ = _broker(_credential_value(True))
    grant = _grant(registry)
    request = _client_request(
        grant.presented_value,
        service="ce",
        region="us-east-1",
        method="POST",
        host="ce.us-east-1.amazonaws.com",
        headers={
            "Content-Type": "application/x-amz-json-1.1",
            "X-Amz-Target": "AWSInsightsIndexService.GetCostAndUsage",
        },
        body=b'{"Granularity":"DAILY"}',
    )
    assert asyncio.run(broker.handle_request(request)).status_code == 200
    assert upstream.sent is not None
    authorization = upstream.sent.headers["Authorization"]
    assert "SignedHeaders=content-type;host;x-amz-date;x-amz-security-token;x-amz-target," in (
        authorization
    )
    assert "/us-east-1/ce/aws4_request" in authorization


def test_an_s3_request_signs_the_real_payload_hash() -> None:
    broker, registry, _, upstream, _ = _broker(_credential_value(True))
    grant = _grant(registry)
    request = _client_request(
        grant.presented_value,
        service="s3",
        region="us-west-2",
        method="GET",
        host="s3.us-west-2.amazonaws.com",
        path="/example-bucket",
        query="list-type=2&prefix=a%2Fb",
    )
    request.headers["X-Amz-Content-SHA256"] = "UNSIGNED-PAYLOAD"
    assert asyncio.run(broker.handle_request(request)).status_code == 200
    assert upstream.sent is not None
    sent = {name.lower(): value for name, value in upstream.sent.headers.items()}
    assert sent["x-amz-content-sha256"] == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_the_stand_in_is_extracted_from_the_credential_scope() -> None:
    presented = extract_presented_credential(
        {
            "Authorization": "AWS4-HMAC-SHA256 Credential=cayu_vc_"
            + "ab" * 24
            + "/20270115/us-east-1/sts/aws4_request, SignedHeaders=host;x-amz-date, Signature=00"
        }
    )
    assert presented is not None
    assert presented.value == "cayu_vc_" + "ab" * 24
    assert presented.authorization_scheme == "aws4_hmac_sha256"


def _refused(change: Any) -> tuple[Any, _Resolver, Any]:
    broker, registry, resolver, upstream, _ = _broker(_credential_value(True))
    grant = _grant(registry)
    request = _client_request(
        grant.presented_value,
        service="sts",
        region="us-east-1",
        method="POST",
        host="sts.us-east-1.amazonaws.com",
        body=b"Action=GetCallerIdentity&Version=2011-06-15",
    )
    request = change(request, grant.presented_value)
    return asyncio.run(broker.handle_request(request)), resolver, upstream


def _with_headers(**headers: str) -> Any:
    def change(request: CapturedRequest, stand_in: str) -> CapturedRequest:
        return request.model_copy(update={"headers": {**request.headers, **headers}})

    return change


def _sigv4a(request: CapturedRequest, stand_in: str) -> CapturedRequest:
    authorization = request.headers["Authorization"].replace(
        "AWS4-HMAC-SHA256", "AWS4-ECDSA-P256-SHA256"
    )
    return request.model_copy(
        update={"headers": {**request.headers, "Authorization": authorization}}
    )


def _malformed_scope(request: CapturedRequest, stand_in: str) -> CapturedRequest:
    authorization = request.headers["Authorization"].replace("/sts/aws4_request", "/STS/aws4")
    return request.model_copy(
        update={"headers": {**request.headers, "Authorization": authorization}}
    )


def _scope_date(rest: str) -> Any:
    def change(request: CapturedRequest, stand_in: str) -> CapturedRequest:
        authorization = request.headers["Authorization"]
        scope_end = authorization.index(",")
        authorization = f"AWS4-HMAC-SHA256 Credential={stand_in}{rest}" + authorization[scope_end:]
        return request.model_copy(
            update={"headers": {**request.headers, "Authorization": authorization}}
        )

    return change


def _query_signature_too(request: CapturedRequest, stand_in: str) -> CapturedRequest:
    return request.model_copy(update={"query": "X-Amz-Signature=00"})


def _presigned(request: CapturedRequest, stand_in: str) -> CapturedRequest:
    headers = {key: value for key, value in request.headers.items() if key != "Authorization"}
    return request.model_copy(
        update={
            "method": "GET",
            "headers": headers,
            "body": b"",
            "query": f"X-Amz-Credential={stand_in}%2F20270115%2Fus-east-1%2Fsts%2Faws4_request"
            "&X-Amz-Signature=00",
        }
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_sigv4a, "SigV4A"),
        (
            _with_headers(**{"X-Amz-Content-SHA256": "STREAMING-AWS4-HMAC-SHA256-PAYLOAD"}),
            "Streaming",
        ),
        (_with_headers(**{"Content-Encoding": "aws-chunked"}), "Streaming"),
        (_malformed_scope, "scope is malformed"),
        (_scope_date("//us-east-1/sts/aws4_request"), "scope is malformed"),
        (_scope_date("/not-date/us-east-1/sts/aws4_request"), "scope is malformed"),
        (_query_signature_too, "query and its Authorization"),
        (_with_headers(**{"X-Amz-Meta-Note": "caf\u00e9"}), "not ASCII"),
        (_presigned, "Presigned"),
    ],
)
def test_requests_the_kind_cannot_sign_are_refused_before_resolution(
    change: Any, reason: str
) -> None:
    response, resolver, upstream = _refused(change)
    assert response.status_code == 400
    assert response.headers[CAYU_EGRESS_ERROR_HEADER] == "unsupported_credential_use"
    assert reason in response.body.decode()
    assert resolver.resolve_count == 0
    assert upstream.sent is None


def test_an_unreadable_vault_value_fails_without_echo() -> None:
    broker, registry, _, upstream, decisions = _broker("not json fake-session-secret")
    grant = _grant(registry)
    request = _client_request(
        grant.presented_value,
        service="sts",
        region="us-east-1",
        method="POST",
        host="sts.us-east-1.amazonaws.com",
        body=b"Action=GetCallerIdentity&Version=2011-06-15",
    )
    response = asyncio.run(broker.handle_request(request))
    assert response.status_code == 502
    assert response.headers[CAYU_EGRESS_ERROR_HEADER] == "credential_application_failed"
    assert b"fake-session-secret" not in response.body
    assert "fake-session-secret" not in str([asdict(decision) for decision in decisions])
    assert upstream.sent is None


def test_the_sandbox_environment_holds_only_placeholders() -> None:
    assert dict(AWS_SANDBOX_ENVIRONMENT) == {
        "AWS_SECRET_ACCESS_KEY": AWS_PLACEHOLDER_SECRET,
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_REQUEST_CHECKSUM_CALCULATION": "when_required",
    }


def test_the_privilege_probe_admits_a_stand_in_and_the_placeholder_only(tmp_path: Path) -> None:
    # A status file for an unprivileged agent, so only the AWS check can fail.
    status = tmp_path / "status"
    status.write_text(
        "Uid:\t1000\t1000\t1000\t1000\nGid:\t1000\t1000\t1000\t1000\n"
        "NoNewPrivs:\t1\nCapPrm:\t0\nCapEff:\t0\nCapAmb:\t0\n"
    )
    script = AGENT_PRIVILEGE_PROBE_SCRIPT.replace("/proc/self/status", str(status))
    clean = {key: value for key, value in os.environ.items() if not key.startswith("AWS_")}
    clean["HOME"] = str(tmp_path)

    def probe(env: dict[str, str]) -> int:
        return subprocess.run([sys.executable, "-c", script], env=env, check=False).returncode

    sandbox = {
        **clean,
        **AWS_SANDBOX_ENVIRONMENT,
        "AWS_ACCESS_KEY_ID": "cayu_vc_" + "ab" * 24,
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    assert probe(sandbox) == 0
    assert probe({**sandbox, "AWS_SECRET_ACCESS_KEY": "fake-real-looking-secret"}) == 13
    assert probe({**sandbox, "AWS_ACCESS_KEY_ID": "fake-real-key-id"}) == 13
    assert probe({**sandbox, "AWS_SESSION_TOKEN": "fake-session-token"}) == 13
    assert probe({**sandbox, "AWS_SECURITY_TOKEN": "fake-session-token"}) == 13
    assert probe({**sandbox, "AWS_CONTAINER_AUTHORIZATION_TOKEN": "fake-token"}) == 13
    assert probe({**sandbox, "AWS_ENDPOINT_URL_SECRETS_MANAGER": "https://example.test"}) == 0
    assert "AWS credential" in AGENT_PRIVILEGE_PROBE_FAILURES[13]


def test_fixed_environment_refuses_real_aws_credentials() -> None:
    from cayu.egress.runtime import _validate_fixed_environment

    assert dict(_validate_fixed_environment(AWS_SANDBOX_ENVIRONMENT, [])) == dict(
        AWS_SANDBOX_ENVIRONMENT
    )
    endpoint = {"AWS_ENDPOINT_URL_SECRETS_MANAGER": "https://example.test"}
    assert dict(_validate_fixed_environment(endpoint, [])) == endpoint
    for name in (
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SESSION_TOKEN",
        "AWS_SECURITY_TOKEN",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
    ):
        with pytest.raises(ValueError, match="must not hold AWS credentials") as caught:
            _validate_fixed_environment({name: "fake-real-looking-value"}, [])
        assert "fake-real-looking-value" not in str(caught.value)
