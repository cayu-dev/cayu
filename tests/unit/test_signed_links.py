"""A signed storage link's query is a credential: it is sent whole and shown nowhere."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import socketserver
import threading
from collections.abc import Iterator

import httpx
import pytest

from cayu._signed_links import signed
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.sandbox_broker import (
    SandboxBrokerClient,
    SandboxBrokerError,
    SandboxBrokerSettings,
    SandboxSignedTransfer,
)
from cayu.sandbox_broker import client as broker_module

SECRET = "a1%2Fb2%2Bc3%3D"
TARGET = f"/staged/some%20key.tar?X-Credential=id%2F20260101&X-Signature={SECRET}&x-id=Object"
DATA = b"archive"


class _Storage(socketserver.ThreadingTCPServer):
    """Storage that keeps each request as it came and answers ``status``, or hangs up on None."""

    daemon_threads = True
    status: int | None = 200

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Answer)
        self.received: list[tuple[str, dict[str, str], bytes]] = []


class _Answer(socketserver.StreamRequestHandler):
    server: _Storage

    def handle(self) -> None:
        line = self.rfile.readline().decode().rstrip("\r\n")
        headers: dict[str, str] = {}
        while header := self.rfile.readline().decode().rstrip("\r\n"):
            name, _, value = header.partition(": ")
            headers[name.lower()] = value
        body = self.rfile.read(int(headers.get("content-length", "0")))
        self.server.received.append((line, headers, body))
        if self.server.status is not None:
            self.wfile.write(
                f"HTTP/1.1 {self.server.status} Answer\r\nContent-Length: {len(DATA)}\r\n"
                "Connection: close\r\n\r\n".encode()
                + DATA
            )


@pytest.fixture
def storage() -> Iterator[_Storage]:
    with _Storage() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def _staged(call: str, url: str) -> None:
    async def scenario() -> None:
        settings = SandboxBrokerSettings(
            api_url="https://broker.example.test", application_id="app", token="token"
        )
        async with SandboxBrokerClient(settings) as client:
            transfer = SandboxSignedTransfer(
                url=url,
                method="PUT" if call == "upload_staged" else "GET",
                headers={"x-signed-header": "kept"},
            )
            if call == "upload_staged":
                await client.upload_staged(transfer, io.BytesIO(DATA), size=len(DATA))
            else:
                sink = io.BytesIO()
                digest = hashlib.sha256(DATA).hexdigest()
                await client.download_staged(transfer, sink, size=len(DATA), sha256=digest)
                assert sink.getvalue() == DATA

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [200, 403, None])
@pytest.mark.parametrize("call", ["upload_staged", "download_staged", "upload_bytes"])
def test_a_signed_storage_link_is_sent_whole_and_never_shown(
    storage: _Storage,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    call: str,
    status: int | None,
) -> None:
    monkeypatch.setattr(broker_module, "_RETRY_DELAYS_SECONDS", (0.001,))
    caplog.set_level(logging.DEBUG)
    storage.status = status
    host = f"127.0.0.1:{storage.server_address[1]}"
    url = f"http://{host}{TARGET}"
    error: Exception | None = None
    try:
        if call == "upload_bytes":
            CloudApiClient(api_url="https://cloud.example.test", api_key="key").upload_bytes(
                url, DATA
            )
        else:
            _staged(call, url)
    except (CloudApiError, SandboxBrokerError) as raised:
        error = raised

    # A lost connection is tried again by the broker's client alone.
    assert len(storage.received) == (2 if status is None and call != "upload_bytes" else 1)
    for line, headers, body in storage.received:
        method = "GET" if call == "download_staged" else "PUT"
        assert line == f"{method} {TARGET} HTTP/1.1"
        assert headers["host"] == host
        assert body == (b"" if method == "GET" else DATA)
        if call == "upload_bytes":
            assert headers["content-type"] == "application/gzip"
        else:
            assert headers["x-signed-header"] == "kept"

    logged = [record for record in caplog.records if record.name == "httpx"]
    assert len(logged) == (0 if status is None else 1)
    assert SECRET not in caplog.text
    if status == 200:
        assert error is None
        return
    assert error is not None
    assert SECRET not in f"{error!r} {vars(error)}"
    # An httpx error here would hold the request, and with it the link.
    assert (error.__cause__, error.__context__) == (None, None)


def test_a_signed_links_url_equals_the_link_it_was_built_from() -> None:
    link = f"https://storage.example.test{TARGET}"
    url = signed(httpx.Request("GET", link)).url
    assert str(url) == "https://storage.example.test/[signed]"
    assert url == url and url == link and url == httpx.URL(link) and httpx.URL(link) == url
    assert {httpx.URL(link): "found"}[url] == "found"
    assert url != httpx.URL(link.replace(SECRET, "other")) and url != str(url)
