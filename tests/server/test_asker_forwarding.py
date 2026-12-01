"""Who is asking, forwarded to Cayu Cloud's connection broker: the proxy identity a request's
``ProxyIdentityAuth`` verified, unchanged, only while that request is served."""

from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import aclosing
from typing import Any
from uuid import uuid4

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jwt")

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.background import BackgroundTask
from starlette.middleware.base import BaseHTTPMiddleware
from tests.connector_broker_support import served
from tests.core.test_tool_approval_changed_arguments import _runtime
from tests.server.test_proxy_identity import (
    AUDIENCE,
    HEADER,
    ISSUER,
    JWKS_URL,
    OPERATOR,
    FakeJwks,
    _token,
)

from cayu import Message, RunRequest
from cayu._operation_context import operation_stack
from cayu.applications import CayuApp
from cayu.connections import CloudConnectionBroker
from cayu.connections._asker import (
    ASKER_HEADER,
    ServingRequest,
    forwarded_identity,
    outside_request,
    session_run,
)
from cayu.events import EventType
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.server import BasicAuth, ProxyIdentityAuth, ServerConfig, create_server, mount_cayu
from cayu.server.config import OpenAccess
from cayu.sessions.execution import execution_owner_kind
from cayu.sessions.invocation import (
    InvocationOrigin,
    InvocationOriginTrust,
    SessionExecutionSource,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import run_request_with_runtime_invocation
from cayu.tasks.dispatch import TaskStoreDispatcher

BROKER = "https://api.example.test/v1/agent-connections"
_ANSWER = {"status": 200, "headers": [], "body": base64.b64encode(b"{}").decode()}


class Broker:
    """Cayu Cloud's broker: what each call forwarded as who is asking."""

    def __init__(self) -> None:
        self.askers: list[str | None] = []
        self.client = CloudConnectionBroker(
            url=BROKER, token="cayu_conn_test", transport=httpx.MockTransport(self._handle)
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.askers.append(request.headers.get(ASKER_HEADER))
        return httpx.Response(200, json=_ANSWER)

    async def call(self) -> None:
        await self.client.request("warehouse", "GET", "/rows")


def _app(jwks: FakeJwks, broker: Broker, *, header: str = HEADER) -> tuple[FastAPI, dict[str, Any]]:
    """An Agent whose routes call the broker while they serve a request; ``held`` keeps what
    a route left running after it answered."""

    auth = ProxyIdentityAuth(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_url=JWKS_URL,
        http_client=jwks.client(),
        header=header,
        fallback=BasicAuth(username=OPERATOR[0], password=OPERATOR[1]),
    )

    async def who(request: Request) -> None:
        await auth.authenticate(request)

    app = FastAPI(dependencies=[Depends(who)])
    app.add_middleware(ServingRequest)
    held: dict[str, Any] = {}

    @app.get("/ask")
    async def ask() -> dict[str, str]:
        await broker.call()
        # A stream's pump runs in a task of its own, inside the request.
        await asyncio.create_task(broker.call())
        return {}

    @app.get("/queued")
    async def queued() -> dict[str, str]:
        with outside_request():
            await broker.call()
        with execution_owner_kind("recovery"):
            await broker.call()
        with execution_owner_kind("server_stream"):
            await broker.call()
        return {}

    @app.get("/later")
    async def later() -> dict[str, str]:
        go = held["go"] = asyncio.Event()

        async def after() -> None:
            await go.wait()
            await broker.call()

        held["task"] = asyncio.create_task(after())
        return {}

    return app, held


async def _get(app: FastAPI, path: str, headers: dict[str, str]) -> int:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://agent.example"
    ) as client:
        return (await client.get(path, headers=headers)).status_code


@pytest.fixture
def jwks(signing_key) -> FakeJwks:
    return FakeJwks(signing_key)


@pytest.fixture
def signing_key():
    from cryptography.hazmat.primitives.asymmetric import ec

    return ec.generate_private_key(ec.SECP256R1())


def test_a_verified_identity_is_forwarded_unchanged_while_its_request_is_served(
    jwks: FakeJwks, signing_key, caplog: pytest.LogCaptureFixture
) -> None:
    broker = Broker()
    app, _ = _app(jwks, broker)
    token = _token(signing_key)

    with caplog.at_level(logging.DEBUG):
        status = asyncio.run(_get(app, "/ask", {HEADER: token}))

    assert status == 200
    # The route's own call and a task it awaits inside the request: the router's value as sent.
    assert broker.askers == [token, token]
    # Never logged.
    assert token not in caplog.text


def test_a_custom_identity_header_is_forwarded_as_x_cayu_identity(
    jwks: FakeJwks, signing_key
) -> None:
    broker = Broker()
    app, _ = _app(jwks, broker, header="X-Proxy-Person")
    token = _token(signing_key)

    assert asyncio.run(_get(app, "/ask", {"X-Proxy-Person": token})) == 200
    assert broker.askers == [token, token]


def test_a_request_without_a_verified_identity_forwards_none(jwks: FakeJwks, signing_key) -> None:
    broker = Broker()
    app, _ = _app(jwks, broker)
    operator = "Basic " + base64.b64encode(":".join(OPERATOR).encode()).decode()
    forged = _token(signing_key, aud="agent:another")

    assert asyncio.run(_get(app, "/ask", {"Authorization": operator})) == 200
    # An identity that doesn't verify never reaches the route.
    assert asyncio.run(_get(app, "/ask", {HEADER: forged})) == 401
    assert broker.askers == [None, None]


def test_queued_work_and_recovery_forward_none_even_inside_a_request(
    jwks: FakeJwks, signing_key
) -> None:
    broker = Broker()
    app, _ = _app(jwks, broker)
    token = _token(signing_key)

    assert asyncio.run(_get(app, "/queued", {HEADER: token})) == 200
    assert broker.askers == [None, None, token]


def test_a_task_that_outlives_its_request_forwards_none(jwks: FakeJwks, signing_key) -> None:
    broker = Broker()
    app, held = _app(jwks, broker)
    token = _token(signing_key)

    async def scenario() -> None:
        assert await _get(app, "/later", {HEADER: token}) == 200
        held["go"].set()
        await held["task"]

    asyncio.run(scenario())

    assert broker.askers == [None]


def test_a_call_outside_any_request_forwards_none() -> None:
    broker = Broker()

    asyncio.run(broker.call())

    assert broker.askers == [None]
    assert forwarded_identity() is None


def test_a_queued_task_runs_outside_the_request_that_ran_it(
    monkeypatch: pytest.MonkeyPatch, jwks: FakeJwks, signing_key
) -> None:
    seen: list[str | None] = []

    async def process(self: Any, runtime: Any, **_: Any) -> None:
        seen.append(forwarded_identity())

    monkeypatch.setattr(TaskStoreDispatcher, "_process_next_owned", process)
    dispatcher = object.__new__(TaskStoreDispatcher)
    dispatcher._tasks = None  # type: ignore[attr-defined]
    token = _token(signing_key)
    auth = ProxyIdentityAuth(
        issuer=ISSUER, audience=AUDIENCE, jwks_url=JWKS_URL, http_client=jwks.client()
    )

    async def who(request: Request) -> None:
        await auth.authenticate(request)

    app = FastAPI(dependencies=[Depends(who)])
    app.add_middleware(ServingRequest)

    @app.get("/run-task")
    async def run_task() -> dict[str, str]:
        seen.append(forwarded_identity())
        await dispatcher.process_next(None, worker_id="w")  # type: ignore[arg-type]
        return {}

    assert asyncio.run(_get(app, "/run-task", {HEADER: token})) == 200
    assert seen == [token, None]


def test_the_server_opens_a_scope_for_each_request() -> None:
    server = create_server(CayuApp(), config=ServerConfig.local_development())

    assert ServingRequest in [middleware.cls for middleware in server.user_middleware]


def test_a_background_task_of_the_response_forwards_none(jwks: FakeJwks, signing_key) -> None:
    broker = Broker()
    app, _ = _app(jwks, broker)

    @app.get("/background")
    async def background(tasks: BackgroundTasks) -> dict[str, str]:
        tasks.add_task(broker.call)
        return {}

    assert asyncio.run(_get(app, "/background", {HEADER: _token(signing_key)})) == 200
    assert broker.askers == [None]


def test_a_session_tool_run_forwards_only_its_owners_identity() -> None:
    owner = InvocationOrigin(
        trust=InvocationOriginTrust.SERVER_VERIFIED, subject="person-1", tenant="org-1"
    )
    claimed = InvocationOrigin(trust=InvocationOriginTrust.HOST_ASSERTED, subject="person-1")

    async def in_run(origin: InvocationOrigin) -> str | None:
        with session_run(origin):
            return forwarded_identity()

    async def in_operation() -> str | None:
        token = operation_stack.set((object(),))
        try:
            return forwarded_identity()
        finally:
            operation_stack.reset(token)

    def ask(work: Any, *, subject: str = "person-1", tenant: str = "org-1") -> str | None:
        return asyncio.run(served("the-token", work, subject=subject, tenant=tenant))

    assert ask(lambda: in_run(owner)) == "the-token"
    # Someone else resuming or approving the owner's session; the same person of another
    # Organization; a session nobody verified started.
    assert ask(lambda: in_run(owner), subject="person-2") is None
    assert ask(lambda: in_run(owner), tenant="org-2") is None
    assert ask(lambda: in_run(claimed)) is None
    # Application work outside a tool run (a reconciler, a policy).
    assert ask(in_operation) is None


_OWNER = InvocationOrigin(
    trust=InvocationOriginTrust.SERVER_VERIFIED, subject="person-1", tenant="org-1"
)


def _paused_session(signing_key) -> tuple[TestClient, Any, list[str | None]]:
    """A session person-1 started, paused for a tool approval, behind proxy identity; the
    tool records what it would forward."""

    key = base64.urlsafe_b64encode(bytes([53]) * 32).decode().rstrip("=")
    store = InMemorySessionStore(
        public_authority_alias_codec=PublicAuthorityAliasCodec(
            PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr(key)})
        )
    )
    app, _provider, tool, _policy = _runtime(store, siblings=())
    seen: list[str | None] = []
    recorded = tool.run

    async def run(ctx: Any, arguments: dict[str, Any]) -> Any:
        seen.append(forwarded_identity())
        return await recorded(ctx, arguments)

    tool.run = run  # type: ignore[method-assign]
    session_id = f"asker-{uuid4().hex[:12]}"

    async def pause() -> dict[str, Any]:
        request = run_request_with_runtime_invocation(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "Run the round.")],
                metadata={"tenant": "acme"},
            ),
            source=SessionExecutionSource.HTTP_RUN,
            verified_origin=_OWNER,
        )
        async with aclosing(app.run(request)) as stream:
            events = [event async for event in stream]
        event = next(e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        return {
            "session_id": session_id,
            "approval_id": event.payload["approval_id"],
            "tool_round_id": event.payload["tool_round_id"],
            "tool_call_id": event.payload["tool_call_id"],
            "decision": "approve",
        }

    body = asyncio.run(pause())
    jwks = FakeJwks(signing_key)
    auth = ProxyIdentityAuth(
        issuer=ISSUER, audience=AUDIENCE, jwks_url=JWKS_URL, http_client=jwks.client()
    )
    client = TestClient(create_server(app, config=ServerConfig.protected(auth)))
    return client, body, seen


@pytest.mark.parametrize(("approver", "forwarded"), [("person-1", True), ("person-2", False)])
def test_an_approval_forwards_only_the_session_owners_identity(
    signing_key, approver: str, forwarded: bool
) -> None:
    client, body, seen = _paused_session(signing_key)
    token = _token(signing_key, sub=approver)

    with client.stream(
        "POST", "/api/tool-approvals/resolve", json=body, headers={HEADER: token}
    ) as response:
        list(response.iter_lines())

    assert response.status_code == 200
    assert seen == [token if forwarded else None]


def test_a_background_task_inside_a_hosts_middleware_forwards_none(
    jwks: FakeJwks, signing_key
) -> None:
    broker = Broker()
    host = FastAPI()
    auth = ProxyIdentityAuth(
        issuer=ISSUER, audience=AUDIENCE, jwks_url=JWKS_URL, http_client=jwks.client()
    )

    class Later(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next: Any) -> Any:
            response = await call_next(request)
            response.background = BackgroundTask(broker.call)
            return response

    @host.get("/host/ask")
    async def ask(request: Request, tasks: BackgroundTasks) -> dict[str, str]:
        await auth.authenticate(request)
        await broker.call()
        # Runs inside the host's middleware, before its answer reaches the outer scope.
        tasks.add_task(broker.call)
        return {}

    # Registered before the mount, so it sits inside Cayu's request scope.
    host.add_middleware(Later)
    mount_cayu(host, CayuApp(), access=OpenAccess(), dashboard=False)

    assert asyncio.run(_get(host, "/host/ask", {HEADER: _token(signing_key)})) == 200
    assert broker.askers[0] is not None
    assert broker.askers[1:] == [None, None]
