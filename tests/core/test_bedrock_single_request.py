"""One recorded model attempt is one HTTP request to Bedrock, whatever the AWS setup says."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.providers import BedrockProvider
from cayu.providers.bedrock import _sdk_failure_kind
from cayu.providers.retry_policy import RetryPolicy
from cayu.storage import SQLiteSessionStore

pytest.importorskip("botocore")

_LOST = "lost"
_SILENT = "silent"
_AWS_CONFIG = """[default]
max_attempts = 4
retry_mode = {mode}
"""


class _Endpoint:
    """A stand-in for Bedrock that fails every request in the same way and counts them."""

    def __init__(self, answer: tuple[int, str] | str) -> None:
        self.requests = 0
        self.closed = threading.Event()
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                endpoint.requests += 1
                self.close_connection = True
                if answer == _SILENT:
                    endpoint.closed.wait(30)
                if isinstance(answer, str):
                    return  # The connection closes without an answer.
                status, code = answer
                self.send_response(status)
                if code:
                    self.send_header("x-amzn-ErrorType", code)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.closed.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture
def aws_setup(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[pytest.MonkeyPatch]:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    for name in ("AWS_PROFILE", "AWS_MAX_ATTEMPTS", "AWS_RETRY_MODE"):
        monkeypatch.delenv(name, raising=False)
    yield monkeypatch


async def _attempts(
    tmp_path, provider: BedrockProvider, max_attempts: int = 2, unknown: int = 1, **switches: bool
) -> tuple[int, int]:
    """Run one step that always fails; the recorded attempts and the retries among them."""

    store = SQLiteSessionStore(tmp_path / "attempts.sqlite")
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="anthropic.claude-test"))
    try:
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id="attempts",
                messages=[Message.text("user", "hello")],
                # More unknown attempts than one would hide a failure that isn't classified.
                retry_policy=RetryPolicy(
                    max_attempts=max_attempts,
                    max_unknown_attempts=unknown,
                    initial_delay_s=0.0,
                    **switches,
                ),
            )
        ):
            pass
        events = await store.load_events("attempts")
    finally:
        await app.aclose()
        await store.close()
    return (
        sum(event.type is EventType.MODEL_STARTED for event in events),
        sum(event.type is EventType.MODEL_RETRY for event in events),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("where", ["default", "environment", "config_file"])
@pytest.mark.parametrize("mode", ["legacy", "standard", "adaptive"])
async def test_the_aws_setup_adds_no_request(tmp_path, aws_setup, where, mode):
    if where == "environment":
        aws_setup.setenv("AWS_MAX_ATTEMPTS", "4")
        aws_setup.setenv("AWS_RETRY_MODE", mode)
    elif where == "config_file":
        (tmp_path / "config").write_text(_AWS_CONFIG.format(mode=mode))
    elif mode != "legacy":
        pytest.skip("Without a setup there is one default.")
    endpoint = _Endpoint((503, "ServiceUnavailableException"))
    provider = BedrockProvider(region_name="us-east-1", endpoint_url=endpoint.url)
    try:
        assert await _attempts(tmp_path, provider) == (2, 1)
        assert provider._client.meta.config.retries == {
            "total_max_attempts": 1,
            "mode": "standard",
        }
    finally:
        endpoint.close()
    assert endpoint.requests == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "answer",
    [
        _LOST,
        (400, "ThrottlingException"),
        (400, "Throttling"),
        (400, "ThrottledException"),
        (400, "RequestThrottledException"),
        (400, "ProvisionedThroughputExceededException"),
        (408, "RequestTimeout"),
        (429, "TooManyRequestsException"),
        (500, "InternalServerException"),
        (500, ""),
        (502, ""),
        (503, ""),
        (504, ""),
        (509, ""),
    ],
    ids=str,
)
async def test_the_retry_policy_repeats_what_the_sdk_did(tmp_path, aws_setup, answer):
    endpoint = _Endpoint(answer)
    provider = BedrockProvider(region_name="us-east-1", endpoint_url=endpoint.url)
    try:
        assert await _attempts(tmp_path, provider, max_attempts=3) == (3, 2)
    finally:
        endpoint.close()
    assert endpoint.requests == 3


@pytest.mark.anyio
@pytest.mark.parametrize(
    "answer", [(400, "ValidationException"), (403, "AccessDeniedException")], ids=str
)
async def test_a_refused_request_is_not_repeated(tmp_path, aws_setup, answer):
    endpoint = _Endpoint(answer)
    provider = BedrockProvider(region_name="us-east-1", endpoint_url=endpoint.url)
    try:
        assert await _attempts(tmp_path, provider) == (1, 0)
    finally:
        endpoint.close()
    assert endpoint.requests == 1


@pytest.mark.anyio
async def test_an_endpoint_that_cannot_be_reached_is_tried_again(tmp_path, aws_setup):
    endpoint = _Endpoint(_LOST)
    endpoint.close()
    provider = BedrockProvider(region_name="us-east-1", endpoint_url=endpoint.url)
    assert await _attempts(tmp_path, provider, max_attempts=3) == (3, 2)


_TIMEOUT_OFF = {"retry_on_timeout": False}
_CONNECTION_OFF = {"retry_on_connection_error": False}


def _client(endpoint, attempts=1, **options):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        endpoint_url=endpoint.url,
        config=Config(retries={"total_max_attempts": attempts, "mode": "standard"}, **options),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("answer", "switches", "requests"),
    [
        (_SILENT, {}, 2),
        (_SILENT, _TIMEOUT_OFF, 1),
        (_SILENT, _CONNECTION_OFF, 2),
        ((408, "RequestTimeout"), _TIMEOUT_OFF, 1),
        ((408, "ModelTimeoutException"), _TIMEOUT_OFF, 1),
        ((408, "ModelTimeoutException"), _CONNECTION_OFF, 2),
        (_LOST, _TIMEOUT_OFF, 2),
        (_LOST, _CONNECTION_OFF, 1),
    ],
    ids=str,
)
async def test_each_switch_decides_its_own_kind(tmp_path, aws_setup, answer, switches, requests):
    endpoint = _Endpoint(answer)
    client = _client(endpoint, read_timeout=1)
    try:
        # A kind that is switched off must not be repeated as an unknown failure either.
        attempts = await _attempts(tmp_path, BedrockProvider(client=client), unknown=2, **switches)
    finally:
        client.close()
        endpoint.close()
    assert attempts == (requests, requests - 1)
    assert endpoint.requests == requests


def test_the_kind_of_every_error_without_an_answer():
    from botocore import exceptions as sdk

    url = {"endpoint_url": "http://localhost"}
    kinds = {
        # Never connected, so nothing was processed.
        sdk.EndpointConnectionError(error="x", **url): "connection",
        sdk.ConnectTimeoutError(error="x", **url): "connection",
        sdk.ProxyConnectionError(proxy_url="http://localhost", error="x"): "connection",
        sdk.SSLError(error="x", **url): "connection",
        # Sent, and it may have been processed.
        sdk.ConnectionClosedError(error="x", **url): "connection",
        sdk.ResponseStreamingError(error="x"): "connection",
        sdk.ReadTimeoutError(error="x", **url): "timeout",
        # It may have been sent, and the cause isn't known: not classified.
        sdk.HTTPClientError(error="x"): None,
        ValueError("x"): None,
    }
    assert {error: _sdk_failure_kind(error) for error in kinds} == kinds


@pytest.mark.anyio
async def test_a_client_passed_in_keeps_its_own_retries(tmp_path, aws_setup):
    endpoint = _Endpoint((503, "ServiceUnavailableException"))
    client = _client(endpoint, attempts=2)
    try:
        assert await _attempts(tmp_path, BedrockProvider(client=client), max_attempts=1) == (1, 0)
    finally:
        client.close()
        endpoint.close()
    assert endpoint.requests == 2
