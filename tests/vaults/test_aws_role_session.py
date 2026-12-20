from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qsl

import httpx
import pytest
from pydantic import SecretStr

from cayu.vaults import (
    AwsRoleSession,
    AwsRoleSessionVault,
    ResolvedSecret,
    SecretNotFound,
    SecretRef,
    VaultError,
    sign_aws_request,
)

# Obviously fake values throughout; none is shaped like a real key.
_ROLE_ARN = "arn:aws:iam::account:role/example-reader"
_BASE_KEY_ID = "fake-base-key-id"
_BASE_SECRET = "fake-base-secret"
_START = datetime(2027, 1, 15, 12, 0, 0, tzinfo=UTC)


class _Clock:
    def __init__(self) -> None:
        self.now = _START

    def __call__(self) -> datetime:
        return self.now


class _Base:
    """A resolver whose values can change between refreshes."""

    def __init__(self) -> None:
        self.values = {"base-key-id": _BASE_KEY_ID, "base-secret": _BASE_SECRET}
        self.calls = 0

    async def resolve(self, ref: SecretRef, *, scope: dict[str, Any] | None = None) -> Any:
        self.calls += 1
        if ref.name not in self.values:
            raise SecretNotFound(f"Secret not found: {ref.name}")
        return ResolvedSecret(name=ref.name, value=SecretStr(self.values[ref.name]))


class _FakeSts:
    """STS on httpx.MockTransport that checks each request's signature with botocore."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.forms: list[dict[str, str]] = []
        self.key_ids: list[str] = []
        self.fail_with: str | None = None
        self.network_error = False
        self.gate: asyncio.Event | None = None
        self.issued: list[tuple[str, str, str]] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if self.gate is not None:
            await self.gate.wait()
        body = await request.aread()
        self._verify_signature(request, body)
        form = dict(parse_qsl(body.decode(), keep_blank_values=True))
        self.forms.append(form)
        if self.network_error:
            raise httpx.ConnectError(f"refused {request.headers['authorization']}")
        if self.fail_with is not None:
            return httpx.Response(
                403,
                content=(
                    '<ErrorResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">'
                    f"<Error><Type>Sender</Type><Code>{self.fail_with}</Code>"
                    f"<Message>denied for {_BASE_KEY_ID}</Message></Error>"
                    "<RequestId>request-1</RequestId></ErrorResponse>"
                ).encode(),
            )
        count = len(self.issued) + 1
        issued = (
            f"fake-session-key-{count}",
            f"fake-session-secret-{count}",
            f"fake-token-{count}",
        )
        self.issued.append(issued)
        expires = (
            self.clock.now + timedelta(seconds=int(form.get("DurationSeconds", 3600)))
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        return httpx.Response(
            200,
            content=(
                '<AssumeRoleResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">'
                "<AssumeRoleResult><SourceIdentity>example-app</SourceIdentity>"
                "<AssumedRoleUser><Arn>arn:aws:sts::account:assumed-role/example-reader/s</Arn>"
                "<AssumedRoleId>role-id:s</AssumedRoleId></AssumedRoleUser>"
                f"<Credentials><AccessKeyId>{issued[0]}</AccessKeyId>"
                f"<SecretAccessKey>{issued[1]}</SecretAccessKey>"
                f"<SessionToken>\n  {issued[2]}\n</SessionToken>"
                f"<Expiration>{expires}</Expiration></Credentials>"
                "</AssumeRoleResult><ResponseMetadata><RequestId>request-1</RequestId>"
                "</ResponseMetadata></AssumeRoleResponse>"
            ).encode(),
        )

    def _verify_signature(self, request: httpx.Request, body: bytes) -> None:
        pytest.importorskip("botocore")
        import botocore.auth
        from botocore.awsrequest import AWSRequest
        from botocore.credentials import Credentials

        authorization = request.headers["authorization"]
        credential = authorization.split("Credential=", 1)[1].split(",", 1)[0]
        key_id, date, region, service, _ = credential.split("/")
        assert (region, service) == ("us-east-1", "sts")
        self.key_ids.append(key_id)
        signed = authorization.split("SignedHeaders=", 1)[1].split(",", 1)[0].split(";")
        assert signed == ["content-type", "host", "x-amz-date"]
        signed_at = datetime.strptime(request.headers["x-amz-date"], "%Y%m%dT%H%M%SZ")
        assert signed_at.strftime("%Y%m%d") == date
        assert signed_at.replace(tzinfo=UTC) == self.clock.now
        secret = {_BASE_KEY_ID: _BASE_SECRET, "rotated-key-id": "rotated-secret"}[key_id]
        expected = AWSRequest(
            method=request.method,
            url=str(request.url),
            headers={"Content-Type": request.headers["content-type"]},
            data=body,
        )
        original = botocore.auth.get_current_datetime
        botocore.auth.get_current_datetime = lambda remove_tzinfo=True: signed_at
        try:
            botocore.auth.SigV4Auth(Credentials(key_id, secret), "sts", "us-east-1").add_auth(
                expected
            )
        finally:
            botocore.auth.get_current_datetime = original
        assert request.headers["host"] == "sts.us-east-1.amazonaws.com"
        assert authorization == expected.headers["Authorization"]


def _session(**changes: Any) -> AwsRoleSession:
    values: dict[str, Any] = {
        "role_arn": _ROLE_ARN,
        "access_key_id": SecretRef(name="base-key-id"),
        "secret_access_key": SecretRef(name="base-secret"),
        "role_session_name": "example-app.account-a",
        "sts_region": "us-east-1",
        "external_id": "example-external-id",
        "source_identity": "example-app",
    }
    values.update(changes)
    return AwsRoleSession(**values)


def _vault(
    sts: _FakeSts, clock: _Clock, base: _Base | None = None, **session: Any
) -> AwsRoleSessionVault:
    return AwsRoleSessionVault(
        base=base or _Base(),
        sessions={"reader": _session(**session)},
        clock=clock,
        transport=sts.transport,
    )


def _parts(resolved: ResolvedSecret) -> dict[str, str]:
    return json.loads(resolved.value.get_secret_value())


def test_one_sts_call_serves_many_resolves() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    vault = _vault(sts, clock, duration_seconds=1800)

    async def scenario() -> list[ResolvedSecret]:
        ref = await vault.get("reader", scope={"grant_id": "g1"})
        assert ref.handle == "aws-role-session:reader"
        assert ref.metadata["role_arn"] == _ROLE_ARN
        return [await vault.resolve(ref, scope={"grant_id": "g1"}) for _ in range(5)]

    resolved = asyncio.run(scenario())
    assert len(sts.forms) == 1
    assert sts.forms[0] == {
        "Action": "AssumeRole",
        "Version": "2011-06-15",
        "RoleArn": _ROLE_ARN,
        "RoleSessionName": "example-app.account-a",
        "ExternalId": "example-external-id",
        "SourceIdentity": "example-app",
        "DurationSeconds": "1800",
    }
    assert _parts(resolved[0]) == {
        "access_key_id": "fake-session-key-1",
        "secret_access_key": "fake-session-secret-1",
        "session_token": "fake-token-1",
    }
    assert resolved[0].name == "reader"
    assert resolved[0].metadata["expires_at"] == "2027-01-15T12:30:00+00:00"
    assert resolved[0].metadata["scope"] == {"grant_id": "g1"}


def test_optional_fields_are_left_out_of_the_call() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    vault = _vault(sts, clock, external_id=None, source_identity=None)
    asyncio.run(vault.resolve(SecretRef(name="reader")))
    assert set(sts.forms[0]) == {"Action", "Version", "RoleArn", "RoleSessionName"}


def test_a_session_is_refreshed_with_less_than_fifteen_minutes_left() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    vault = _vault(sts, clock)
    ref = SecretRef(name="reader")

    async def resolve_at(offset: timedelta) -> str:
        clock.now = _START + offset
        return _parts(await vault.resolve(ref))["access_key_id"]

    async def scenario() -> list[str]:
        return [
            await resolve_at(timedelta()),
            await resolve_at(timedelta(minutes=45)),  # exactly 15 minutes left
            await resolve_at(timedelta(minutes=45, seconds=1)),
            await resolve_at(timedelta(minutes=50)),
        ]

    assert asyncio.run(scenario()) == [
        "fake-session-key-1",
        "fake-session-key-1",
        "fake-session-key-2",
        "fake-session-key-2",
    ]
    assert len(sts.forms) == 2


def test_concurrent_resolves_share_one_refresh() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    vault = _vault(sts, clock)

    async def scenario() -> list[ResolvedSecret]:
        sts.gate = asyncio.Event()
        waiting = [asyncio.create_task(vault.resolve(SecretRef(name="reader"))) for _ in range(20)]
        await asyncio.sleep(0)
        sts.gate.set()
        return await asyncio.gather(*waiting)

    resolved = asyncio.run(scenario())
    assert len(sts.forms) == 1
    assert {_parts(item)["access_key_id"] for item in resolved} == {"fake-session-key-1"}


def test_a_cancelled_caller_does_not_cancel_the_refresh() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    vault = _vault(sts, clock)

    async def scenario() -> ResolvedSecret:
        sts.gate = asyncio.Event()
        first = asyncio.create_task(vault.resolve(SecretRef(name="reader")))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(vault.resolve(SecretRef(name="reader")))
        await asyncio.sleep(0)
        sts.gate.set()
        return await second

    resolved = asyncio.run(scenario())
    assert len(sts.forms) == 1
    assert _parts(resolved)["access_key_id"] == "fake-session-key-1"


def _assert_no_value(error: BaseException, values: tuple[str, ...]) -> None:
    current: BaseException | None = error
    while current is not None:
        shown = (str(current), repr(current), *(repr(arg) for arg in current.args))
        for value in values:
            assert all(value not in text for text in shown)
        current = current.__cause__ or current.__context__
    assert error.__cause__ is None
    assert error.__context__ is None


@pytest.mark.parametrize("network_error", [False, True])
def test_a_failure_raises_the_code_and_no_value(
    network_error: bool, caplog: pytest.LogCaptureFixture
) -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    sts.fail_with = "AccessDenied"
    sts.network_error = network_error
    vault = _vault(sts, clock)
    caplog.set_level(logging.DEBUG)

    with pytest.raises(VaultError) as caught:
        asyncio.run(vault.resolve(SecretRef(name="reader")))

    message = str(caught.value)
    assert _ROLE_ARN in message
    assert ("network error (ConnectError)" if network_error else "AccessDenied") in message
    _assert_no_value(caught.value, (_BASE_KEY_ID, _BASE_SECRET, "Signature="))
    warnings = [
        record for record in caplog.records if record.name == "cayu.vaults.aws_role_session"
    ]
    assert [record.levelno for record in warnings] == [logging.WARNING]
    for value in (_BASE_KEY_ID, _BASE_SECRET, "Signature="):
        assert value not in caplog.text


def test_a_failed_refresh_keeps_a_still_valid_session_until_it_expires() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    vault = _vault(sts, clock)
    ref = SecretRef(name="reader")

    async def scenario() -> None:
        assert _parts(await vault.resolve(ref))["access_key_id"] == "fake-session-key-1"
        sts.fail_with = "Throttling"
        clock.now = _START + timedelta(minutes=50)
        assert _parts(await vault.resolve(ref))["access_key_id"] == "fake-session-key-1"
        clock.now = _START + timedelta(minutes=59, seconds=59)
        assert _parts(await vault.resolve(ref))["access_key_id"] == "fake-session-key-1"
        clock.now = _START + timedelta(hours=1)
        with pytest.raises(VaultError, match="Throttling"):
            await vault.resolve(ref)
        sts.fail_with = None
        assert _parts(await vault.resolve(ref))["access_key_id"] == "fake-session-key-2"

    asyncio.run(scenario())
    assert len(sts.forms) == 5


def test_the_base_key_is_read_again_on_each_refresh() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    base = _Base()
    vault = _vault(sts, clock, base)
    ref = SecretRef(name="reader")

    async def scenario() -> None:
        await vault.resolve(ref)
        await vault.resolve(ref)
        base.values = {"base-key-id": "rotated-key-id", "base-secret": "rotated-secret"}
        clock.now = _START + timedelta(minutes=46)
        await vault.resolve(ref)

    asyncio.run(scenario())
    assert sts.key_ids == [_BASE_KEY_ID, "rotated-key-id"]
    assert base.calls == 4


def test_an_unresolvable_base_key_fails_closed() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    base = _Base()
    base.values = {}
    vault = _vault(sts, clock, base)
    with pytest.raises(VaultError, match=r"base key for reader not resolved \(SecretNotFound\)"):
        asyncio.run(vault.resolve(SecretRef(name="reader")))
    assert sts.forms == []


@pytest.mark.parametrize(
    ("status", "content", "code"),
    [
        (200, b"not xml", "unreadable answer (HTTP 200)"),
        (200, b"<AssumeRoleResponse><AssumeRoleResult/></AssumeRoleResponse>", "credentials"),
        (500, b"<html>oops</html>", "HTTP 500"),
        (200, b'<?xml version="1.0" encoding="unknown"?><x/>', "unreadable answer (HTTP 200)"),
    ],
)
def test_an_unreadable_answer_fails_closed(status: int, content: bytes, code: str) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=content)

    vault = AwsRoleSessionVault(
        base=_Base(),
        sessions={"reader": _session()},
        clock=_Clock(),
        transport=httpx.MockTransport(handle),
    )
    with pytest.raises(VaultError, match=re.escape(code)):
        asyncio.run(vault.resolve(SecretRef(name="reader")))


def test_nothing_secret_is_logged_at_debug(caplog: pytest.LogCaptureFixture) -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    vault = _vault(sts, clock)
    caplog.set_level(logging.DEBUG)
    resolved = asyncio.run(vault.resolve(SecretRef(name="reader")))
    shown = caplog.text + repr(resolved) + str(resolved)
    for value in (_BASE_KEY_ID, _BASE_SECRET, *sts.issued[0]):
        assert value not in shown


def test_references_are_checked() -> None:
    clock = _Clock()
    vault = _vault(_FakeSts(clock), clock)
    with pytest.raises(SecretNotFound):
        asyncio.run(vault.get("other"))
    with pytest.raises(VaultError, match="handle does not match"):
        asyncio.run(vault.resolve(SecretRef(name="reader", handle="aws-role-session:other")))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"duration_seconds": 900}, "duration_seconds"),
        ({"duration_seconds": 43_201}, "duration_seconds"),
        ({"role_session_name": "has space"}, "role_session_name"),
        ({"role_session_name": "x"}, "role_session_name"),
        ({"source_identity": "aws:reserved"}, "source_identity"),
        ({"external_id": "x"}, "external_id"),
        ({"sts_region": "US-EAST-1"}, "sts_region"),
        ({"role_arn": "arn:short"}, "role_arn"),
        ({"sts_host": "https://sts.example"}, "sts_host"),
    ],
)
def test_session_settings_follow_aws_formats(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _session(**change)


def test_duration_just_over_the_refresh_margin_is_accepted() -> None:
    assert _session(duration_seconds=901).duration_seconds == 901
    assert _session(duration_seconds=43_200).duration_seconds == 43_200


def test_a_partition_host_is_used_for_the_call() -> None:
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            403, content=b"<ErrorResponse><Error><Code>X</Code></Error></ErrorResponse>"
        )

    vault = AwsRoleSessionVault(
        base=_Base(),
        sessions={"reader": _session(sts_host="sts.example-partition.test")},
        clock=_Clock(),
        transport=httpx.MockTransport(handle),
    )
    with pytest.raises(VaultError):
        asyncio.run(vault.resolve(SecretRef(name="reader")))
    assert seen == ["https://sts.example-partition.test/"]


def test_sign_aws_request_matches_botocore(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("botocore")
    import botocore.auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    credential = ResolvedSecret(
        name="audit",
        value=SecretStr(
            json.dumps(
                {
                    "access_key_id": "fake-session-key",
                    "secret_access_key": "fake-session-secret",
                    "session_token": "fake-token",
                }
            )
        ),
    )
    url = "https://logs.us-west-2.amazonaws.com/"
    headers = {
        "Content-Type": "application/x-amz-json-1.1",
        "X-Amz-Target": "Logs_20140328.StartQuery",
    }
    body = b'{"queryString":"fields @timestamp"}'
    signed = sign_aws_request(
        credential, "POST", url, headers, body, _START, region="us-west-2", service="logs"
    )

    monkeypatch.setattr(
        botocore.auth,
        "get_current_datetime",
        lambda remove_tzinfo=True: _START.replace(tzinfo=None),
    )
    expected = AWSRequest(method="POST", url=url, headers=dict(headers), data=body)
    botocore.auth.SigV4Auth(
        Credentials("fake-session-key", "fake-session-secret", "fake-token"), "logs", "us-west-2"
    ).add_auth(expected)
    assert signed["Authorization"] == expected.headers["Authorization"]
    assert signed["X-Amz-Security-Token"] == "fake-token"
    assert signed["Host"] == "logs.us-west-2.amazonaws.com"


def test_sign_aws_request_refuses_an_unreadable_credential_without_echo() -> None:
    credential = ResolvedSecret(name="audit", value=SecretStr("fake-secret-not-json"))
    with pytest.raises(ValueError) as caught:
        sign_aws_request(
            credential,
            "GET",
            "https://ec2.us-east-1.amazonaws.com/",
            {},
            b"",
            _START,
            region="us-east-1",
            service="ec2",
        )
    assert "fake-secret-not-json" not in str(caught.value)


@pytest.mark.parametrize("part", ["access_key_id", "secret_access_key", "session_token"])
@pytest.mark.parametrize("unprintable", ["\u00a0", "\n", " ", "\x7f"])
def test_sign_aws_request_refuses_an_unprintable_part_by_name(part: str, unprintable: str) -> None:
    parts = {
        "access_key_id": "fake-key-id",
        "secret_access_key": "fake-secret",
        "session_token": "fake-token",
    }
    parts[part] += unprintable
    credential = ResolvedSecret(name="audit", value=SecretStr(json.dumps(parts)))
    with pytest.raises(ValueError, match=f"{part} has characters outside printable ASCII") as error:
        sign_aws_request(
            credential,
            "GET",
            "https://ec2.us-east-1.amazonaws.com/",
            {},
            b"",
            _START,
            region="us-east-1",
            service="ec2",
        )
    _assert_no_value(error.value, tuple(value.strip() for value in parts.values()))


@pytest.mark.parametrize("bad_key_id", ["fake\u2013key-id", "fake-key-id\n", "fake key id"])
def test_a_malformed_base_key_fails_closed_and_keeps_a_valid_session(bad_key_id: str) -> None:
    clock = _Clock()
    sts = _FakeSts(clock)
    base = _Base()
    vault = _vault(sts, clock, base)
    ref = SecretRef(name="reader")

    async def scenario() -> None:
        assert _parts(await vault.resolve(ref))["access_key_id"] == "fake-session-key-1"
        base.values["base-key-id"] = bad_key_id
        clock.now = _START + timedelta(minutes=50)
        assert _parts(await vault.resolve(ref))["access_key_id"] == "fake-session-key-1"
        clock.now = _START + timedelta(hours=1)
        with pytest.raises(VaultError, match="outside printable ASCII") as caught:
            await vault.resolve(ref)
        _assert_no_value(caught.value, (bad_key_id, _BASE_SECRET))

    asyncio.run(scenario())
    assert len(sts.forms) == 1


def test_the_application_transport_is_left_open() -> None:
    clock = _Clock()
    sts = _FakeSts(clock)

    class _Recording(httpx.MockTransport):
        closed = 0

        async def aclose(self) -> None:
            type(self).closed += 1

    transport = _Recording(sts.handle)
    vault = AwsRoleSessionVault(
        base=_Base(),
        sessions={"reader": _session(), "other": _session(role_session_name="other-app")},
        clock=clock,
        transport=transport,
    )

    async def scenario() -> None:
        await asyncio.gather(
            vault.resolve(SecretRef(name="reader")), vault.resolve(SecretRef(name="other"))
        )

    asyncio.run(scenario())
    assert len(sts.forms) == 2
    assert _Recording.closed == 0
