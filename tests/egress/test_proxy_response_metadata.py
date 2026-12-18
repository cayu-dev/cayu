from __future__ import annotations

import asyncio
import ssl

import httpx
import pytest

from cayu.egress import (
    ApprovedEgressDestination,
    BrowserEgressPolicy,
    HttpEgressPolicy,
    HttpxUpstream,
    TransparentEgressBroker,
    VirtualCredentialRegistry,
)
from cayu.egress.proxy_server import TransparentEgressProxyServer
from cayu.vaults import SecretRef, StaticVault

_REAL_SECRET = "sk_test_51RealHeadLengthSecret"


def test_browser_head_does_not_claim_a_length() -> None:
    async def run() -> None:
        async def origin(request: httpx.Request) -> httpx.Response:
            assert request.method == "HEAD"
            return httpx.Response(200, headers={"Content-Length": "1234"})

        policy = BrowserEgressPolicy(name="files", allowed_hosts=["files.example.test"])
        broker = TransparentEgressBroker(
            registry=VirtualCredentialRegistry(),
            policies={policy.name: policy},
            approved_destinations=[ApprovedEgressDestination("files.example.test", policy.name)],
            upstream=HttpxUpstream(
                transport=httpx.MockTransport(origin),
                routes={"files.example.test": "http://192.0.2.10"},
            ),
        )
        server = TransparentEgressProxyServer(broker, loop=asyncio.get_running_loop())
        port = await server.start()
        try:
            context = ssl.create_default_context(cadata=server.authority.ca_cert_pem().decode())
            async with httpx.AsyncClient(
                proxy=f"http://127.0.0.1:{port}",
                verify=context,
                trust_env=False,
                timeout=5,
            ) as client:
                response = await client.head("https://files.example.test/archive.zip")
            assert response.status_code == 200
            assert response.content == b""
            # A browser page weighs a declared length against its page budget,
            # so a HEAD for a large file must not state one (nor claim zero).
            assert "content-length" not in response.headers
        finally:
            await server.close()

    asyncio.run(run())


async def _head_through_proxy(
    origin, *, credentialed: bool = False, path: str = "/v1/files/f_1"
) -> httpx.Response:
    registry = VirtualCredentialRegistry()
    policy = HttpEgressPolicy(
        name="files",
        allowed_hosts=["api.stripe.com"],
        allowed_endpoints=[("HEAD", "/v1/files/f_1")],
    )
    broker = TransparentEgressBroker(
        registry=registry,
        resolver=StaticVault({"stripe_test_key": _REAL_SECRET}),
        policies={policy.name: policy},
        approved_destinations=(
            [] if credentialed else [ApprovedEgressDestination("api.stripe.com", policy.name)]
        ),
        upstream=HttpxUpstream(
            transport=httpx.MockTransport(origin),
            routes={"api.stripe.com": "http://192.0.2.10"},
        ),
    )
    headers = {}
    if credentialed:
        grant = registry.mint(
            session_id="sess_head",
            env_name="STRIPE_SECRET_KEY",
            secret=SecretRef(name="stripe_test_key"),
            destinations=("api.stripe.com",),
            credential_kind="stripe_bearer",
            policy_name=policy.name,
        )
        headers["Authorization"] = f"Bearer {grant.presented_value}"
    server = TransparentEgressProxyServer(broker, loop=asyncio.get_running_loop())
    port = await server.start()
    try:
        context = ssl.create_default_context(cadata=server.authority.ca_cert_pem().decode())
        async with httpx.AsyncClient(
            proxy=f"http://127.0.0.1:{port}",
            verify=context,
            trust_env=False,
            timeout=5,
        ) as client:
            return await client.head(f"https://api.stripe.com{path}", headers=headers)
    finally:
        await server.close()


def test_credentialed_head_keeps_the_representation_length_after_scrubbing() -> None:
    async def origin(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {_REAL_SECRET}"
        return httpx.Response(200, headers={"Content-Length": "52428800", "ETag": '"v1"'})

    response = asyncio.run(_head_through_proxy(origin, credentialed=True))

    assert response.status_code == 200
    assert response.content == b""
    assert response.headers["content-length"] == "52428800"
    assert response.headers["etag"] == '"v1"'


@pytest.mark.parametrize("length", ["-1", "12, 12", "0x10", "1 2"])
def test_head_omits_a_content_length_that_is_not_a_number(length: str) -> None:
    async def origin(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(200)
        response.headers["Content-Length"] = length
        return response

    response = asyncio.run(_head_through_proxy(origin))

    assert response.status_code == 200
    assert "content-length" not in response.headers


def test_denied_head_sends_no_body() -> None:
    async def origin(request: httpx.Request) -> httpx.Response:
        raise AssertionError("A denied request must not reach the origin.")

    response = asyncio.run(_head_through_proxy(origin, path="/v1/other"))

    assert response.status_code == 403
    assert response.content == b""
    assert response.headers["x-cayu-egress-error"]


def test_credentialless_head_passes_on_the_representation_length() -> None:
    async def origin(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "1234"})

    response = asyncio.run(_head_through_proxy(origin))

    assert response.status_code == 200
    assert response.content == b""
    assert response.headers["content-length"] == "1234"


@pytest.mark.parametrize("credentialed", [False, True])
def test_head_under_a_content_coding_states_no_length(credentialed: bool) -> None:
    async def origin(request: httpx.Request) -> httpx.Response:
        # The stored object is gzip; a GET would return its larger decoded bytes.
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip", "Content-Length": "52"},
            stream=httpx.ByteStream(b""),
        )

    response = asyncio.run(_head_through_proxy(origin, credentialed=credentialed))

    assert response.status_code == 200
    assert "content-length" not in response.headers
    assert "content-encoding" not in response.headers
