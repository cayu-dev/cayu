from __future__ import annotations

# ruff: noqa: E402
import asyncio
import importlib
import re
import sys
import time
import uuid
from copy import copy
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
jwt = pytest.importorskip("jwt")

import httpx
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import APIRouter, Depends, FastAPI, HTTPException, WebSocket, routing
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from jwt.algorithms import ECAlgorithm
from starlette.requests import HTTPConnection  # noqa: TC002 - FastAPI resolves this at runtime.

from cayu._operator_credentials import OPERATOR_PASSWORD_VARIABLE, OPERATOR_USERNAME_VARIABLE
from cayu.applications import CayuApp
from cayu.server import (
    AuthConfigurationError,
    AuthContext,
    BasicAuth,
    ControlPlaneRoles,
    ProductPrincipal,
    ProxyIdentityAuth,
    ServerConfig,
    create_server,
)
from cayu.server.oidc import OidcTokenError
from cayu.server.proxy_identity import (
    _READ_AND_DECIDE_ROUTES,
    PROXY_IDENTITY_AUDIENCE_VARIABLE,
    PROXY_IDENTITY_HEADER_VARIABLE,
    PROXY_IDENTITY_ISSUER_VARIABLE,
    PROXY_IDENTITY_JWKS_URL_VARIABLE,
    PROXY_IDENTITY_TOKEN_TYPE,
    _bind_routes,
    _ControlPlaneRoute,
    proxy_identity_configured,
)

ISSUER = "https://sign-in.example.com"
JWKS_URL = "https://sign-in.example.com/jwks"
AUDIENCE = "agent:app-1"
HEADER = "X-Cayu-Identity"
OPERATOR = ("operator", "secret-password")


@pytest.fixture(scope="module")
def signing_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture(scope="module")
def other_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


class FakeJwks:
    """The sign-in proxy's published keys, served through httpx.MockTransport."""

    def __init__(self, key: ec.EllipticCurvePrivateKey, kid: str = "key-1") -> None:
        jwk = ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
        self.keys = [{**jwk, "kid": kid, "use": "sig", "alg": "ES256"}]
        self.unreachable = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.unreachable:
            raise httpx.ConnectError("connection refused", request=request)
        if str(request.url) == JWKS_URL:
            return httpx.Response(200, json={"keys": self.keys})
        return httpx.Response(404)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


def _token(
    key: ec.EllipticCurvePrivateKey,
    *,
    role: str = "admin",
    kid: str = "key-1",
    typ: str = PROXY_IDENTITY_TOKEN_TYPE,
    lifetime: int = 60,
    remove: tuple[str, ...] = (),
    **claims: Any,
) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "person-1",
        "org": "org-1",
        "role": role,
        "name": "Ada Lovelace",
        "email": "ada@example.com",
        "iat": now,
        "nbf": now,
        "exp": now + lifetime,
        "jti": uuid.uuid4().hex,
        **claims,
    }
    for name in remove:
        payload.pop(name)
    return jwt.encode(payload, key, algorithm="ES256", headers={"kid": kid, "typ": typ})


def _auth(jwks: FakeJwks, **options: Any) -> ProxyIdentityAuth:
    return ProxyIdentityAuth(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_url=JWKS_URL,
        http_client=jwks.client(),
        **options,
    )


def _server(auth: ProxyIdentityAuth) -> TestClient:
    return TestClient(create_server(CayuApp(), config=ServerConfig.protected(auth)))


@pytest.fixture
def jwks(signing_key) -> FakeJwks:
    return FakeJwks(signing_key)


@pytest.fixture
def client(jwks) -> TestClient:
    return _server(_auth(jwks, fallback=BasicAuth(username=OPERATOR[0], password=OPERATOR[1])))


def _as(token: str, **headers: str) -> dict[str, str]:
    return {HEADER: token, **headers}


def test_a_valid_identity_reaches_the_control_plane_as_that_person(signing_key, jwks) -> None:
    auth = _auth(jwks)
    seen: list[AuthContext] = []
    app = FastAPI()

    @app.get("/whoami")
    async def whoami(context: AuthContext = Depends(auth.authenticate)) -> dict[str, Any]:  # noqa: B008
        seen.append(context)
        return context.claims

    response = TestClient(app).get("/whoami", headers=_as(_token(signing_key, role="member")))

    assert response.status_code == 200
    context = seen[0]
    assert context.subject == "person-1"
    assert context.tenant == "org-1"
    assert context.claims["auth"] == "proxy-identity"
    assert context.claims["role"] == "member"
    assert context.claims["name"] == "Ada Lovelace"
    assert context.claims["email"] == "ada@example.com"
    assert context.claims["iss"] == ISSUER
    assert context.claims["aud"] == AUDIENCE
    assert "jti" in context.claims
    assert (
        _server(_auth(jwks)).get("/api/sessions", headers=_as(_token(signing_key))).status_code
        == 200
    )


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda key, other: _token(key, aud="agent:other"), id="wrong-audience"),
        pytest.param(lambda key, other: _token(key, iss="https://evil.example"), id="wrong-issuer"),
        pytest.param(lambda key, other: _token(key, typ="JWT"), id="wrong-type"),
        pytest.param(lambda key, other: _token(key, kid="key-9"), id="unknown-key"),
        pytest.param(lambda key, other: _token(other), id="wrong-signature"),
        pytest.param(
            lambda key, other: _token(key, iat=int(time.time()) - 600, exp=int(time.time()) - 300),
            id="expired",
        ),
        pytest.param(lambda key, other: _token(key, lifetime=121), id="lifetime-too-long"),
        pytest.param(lambda key, other: _token(key, remove=("jti",)), id="missing-jti"),
        pytest.param(lambda key, other: _token(key, remove=("iat",)), id="missing-iat"),
        pytest.param(lambda key, other: _token(key, remove=("org",)), id="missing-org"),
        pytest.param(lambda key, other: _token(key, role="owner"), id="unknown-role"),
        pytest.param(lambda key, other: _token(key, email=["a@example.com"]), id="bad-email"),
        pytest.param(
            lambda key, other: _token(key, nbf=int(time.time()) + 300), id="not-yet-valid"
        ),
        pytest.param(lambda key, other: "not-a-jwt", id="malformed"),
        pytest.param(lambda key, other: "", id="empty"),
    ],
)
def test_an_invalid_identity_is_refused_and_never_falls_back(
    client, signing_key, other_key, build
) -> None:
    response = client.get(
        "/api/sessions", headers=_as(build(signing_key, other_key)), auth=OPERATOR
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid sign-in."}
    assert "Basic" not in response.headers["www-authenticate"]


def test_a_token_signed_with_another_algorithm_is_refused(client) -> None:
    token = jwt.encode(
        {"iss": ISSUER, "aud": AUDIENCE, "sub": "p", "org": "o", "role": "admin"},
        "shared-secret-that-is-long-enough-for-hmac",
        algorithm="HS256",
        headers={"kid": "key-1", "typ": PROXY_IDENTITY_TOKEN_TYPE},
    )

    assert client.get("/api/sessions", headers=_as(token)).status_code == 401


def test_two_identity_headers_are_refused(client, signing_key) -> None:
    headers = [(HEADER, _token(signing_key)), (HEADER, _token(signing_key))]

    assert client.get("/api/sessions", headers=headers).status_code == 401


@pytest.mark.parametrize(
    "path",
    ["/api/sessions", "/cayu/", "/api/sessions/missing/events/stream", "/app/whoami"],
    ids=["dashboard-api", "dashboard-shell", "event-stream", "own-route"],
)
def test_without_the_header_the_fallback_decides(jwks, signing_key, path) -> None:
    auth = _auth(jwks, fallback=BasicAuth(username=OPERATOR[0], password=OPERATOR[1]))
    server = create_server(CayuApp(), config=ServerConfig.protected(auth))

    @server.get("/app/whoami")
    async def whoami(context: AuthContext = Depends(auth.authenticate)) -> dict[str, Any]:  # noqa: B008
        return {"subject": context.subject}

    client = TestClient(server)

    # No credentials at all, as a page's background fetch after the proxy sign-in expired:
    # no Basic challenge, so the browser shows no credential prompt.
    refused = client.get(path)
    assert refused.status_code == 401
    assert refused.headers["www-authenticate"] == 'ProxyIdentity realm="Cayu"'
    assert refused.json() == {"detail": "Sign-in required."}
    # A request that tried another scheme hasn't tried the fallback's login either.
    other = client.get(path, headers={"Authorization": "Bearer not-a-token"})
    assert other.headers["www-authenticate"] == 'ProxyIdentity realm="Cayu"'
    # A Basic login that is wrong gets the fallback's own answer.
    for wrong in ({"Authorization": "Basic not-base64!"}, {"Authorization": "basic b3A6d3Jvbmc="}):
        assert client.get(path, headers=wrong).headers["www-authenticate"] == 'Basic realm="Cayu"'
    wrong_password = client.get(path, auth=("operator", "wrong"))
    assert wrong_password.status_code == 401
    assert wrong_password.headers["www-authenticate"] == 'Basic realm="Cayu"'
    if path != "/api/sessions/missing/events/stream":
        assert client.get(path, auth=OPERATOR).status_code == 200
        assert client.get(path, headers=_as(_token(signing_key))).status_code == 200


def test_the_basic_login_alone_still_asks_the_browser() -> None:
    client = TestClient(
        create_server(
            CayuApp(),
            config=ServerConfig.protected(BasicAuth(username=OPERATOR[0], password=OPERATOR[1])),
        )
    )

    refused = client.get("/api/sessions")

    assert refused.status_code == 401
    assert refused.headers["www-authenticate"] == 'Basic realm="Cayu"'


def test_a_fallback_refusal_without_a_challenge_is_kept(jwks) -> None:
    def refuse(request) -> AuthContext:
        raise HTTPException(status_code=401, detail="Not you.")

    refused = _server(_auth(jwks, fallback=refuse)).get("/api/sessions")

    assert refused.status_code == 401
    assert refused.json() == {"detail": "Not you."}
    assert "www-authenticate" not in refused.headers


def test_without_a_fallback_a_request_without_the_header_is_refused(jwks) -> None:
    assert _server(_auth(jwks)).get("/api/sessions", auth=OPERATOR).status_code == 401


def test_the_operator_login_acts_as_admin(client) -> None:
    # Deleting a session is a full-access route; the session doesn't exist.
    assert client.delete("/api/sessions/missing", auth=OPERATOR).status_code == 204


def test_unreachable_keys_answer_503(jwks, signing_key) -> None:
    jwks.unreachable = True

    response = _server(_auth(jwks)).get("/api/sessions", headers=_as(_token(signing_key)))

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/sessions"),
        ("GET", "/api/sessions/missing"),
        ("GET", "/api/sessions/missing/model-calls"),
        ("GET", "/api/sessions/missing/tool-calls"),
        ("POST", "/api/sessions/rollup"),
        ("POST", "/api/sessions/missing/model-calls"),
        ("POST", "/api/sessions/missing/forks"),
        ("GET", "/api/pending-actions"),
        ("GET", "/api/inbox"),
        ("GET", "/api/inbox/item-1"),
        ("POST", "/api/inbox/item-1/settle"),
        ("POST", "/api/inbox/item-1/ask"),
        ("GET", "/api/inbox/item-1/ask"),
        ("POST", "/api/tool-approvals/resolve"),
        ("POST", "/api/user-input/resolve"),
        ("POST", "/api/knowledge/entry-1/approve"),
        ("POST", "/api/knowledge/entry-1/reject"),
        ("GET", "/api/knowledge/flags"),
        ("POST", "/api/knowledge/entry-1/confirm"),
        ("GET", "/api/contract"),
        ("GET", "/client.js"),
        ("GET", "/cayu/"),
    ],
)
def test_a_member_may_read_and_decide(client, signing_key, method, path) -> None:
    response = client.request(method, path, headers=_as(_token(signing_key, role="member")))

    assert response.status_code not in {401, 403}, response.text


def _api_routes(server: FastAPI) -> dict[tuple[str, str], APIRoute]:
    # Keep converters such as :path and routes excluded from OpenAPI.
    return {
        ("GET" if method == "HEAD" else method, route.path.removeprefix("/api")): original
        for route in getattr(routing, "iter_route_contexts", iter)(server.routes)
        if isinstance(original := getattr(route, "original_route", route), APIRoute)
        and route.path.startswith("/api/")
        for method in route.methods
    }


def test_included_routes_keep_their_prefix_and_converter_even_outside_the_schema():
    server = FastAPI()
    child = APIRouter()
    child.add_api_route(
        "/item/{key:path}", lambda: None, methods=["PATCH"], include_in_schema=False
    )
    parent = APIRouter()
    parent.include_router(child, prefix="/nested")
    server.include_router(parent, prefix="/api")
    assert set(_api_routes(server)) == {("PATCH", "/nested/item/{key:path}")}


def test_control_plane_route_preserves_the_handler_and_schema() -> None:
    from cayu.server import create_router

    app = CayuApp()
    router = create_router(cayu_app=app, session_store=app.session_store, task_store=None)
    [health] = [
        route
        for route in router.routes
        if isinstance(route, APIRoute) and route.path == "/api/health"
    ]
    assert type(health) is _ControlPlaneRoute
    assert type(health).get_route_handler is APIRoute.get_route_handler
    plain = FastAPI()
    plain.add_api_route(health.path, health.endpoint, response_model=health.response_model)
    marked = FastAPI()
    marked.router.routes.append(health)
    assert marked.openapi() == plain.openapi()
    with TestClient(plain) as before, TestClient(marked) as after:
        assert before.get(health.path).json() == after.get(health.path).json() == {"ok": True}


def test_every_member_route_is_a_control_plane_route() -> None:
    from starlette.requests import Request

    server = create_server(
        CayuApp(),
        config=ServerConfig.protected(BasicAuth(username=OPERATOR[0], password=OPERATOR[1])),
    )
    roles = ControlPlaneRoles()
    roles.add_api_path("/api")
    member = AuthContext(subject="person", claims={"role": "member"})
    routes = _api_routes(server)
    assert routes.keys() >= _READ_AND_DECIDE_ROUTES
    for (method, template), route in routes.items():
        path = "/api" + re.sub(r"\{[^}]+\}", "item", template)
        request = Request(
            {
                "type": "http",
                "method": method,
                "path": path,
                "route": route,
                "endpoint": route.endpoint,
            }
        )
        assert roles.permits(request, member) == ((method, template) in _READ_AND_DECIDE_ROUTES), (
            method,
            template,
        )


#: Control-plane routes that change state and stay with admins and developers, by the
#: server feature that registers them. With `_READ_AND_DECIDE_ROUTES` they name every such
#: route, so a new one is a decision about members rather than one left closed (or opened)
#: by default.
_FULL_ACCESS_MUTATIONS: dict[str, frozenset[tuple[str, str]]] = {
    "default": frozenset(
        {
            ("DELETE", "/sessions/{session_id}"),
            ("PATCH", "/sessions/{session_id}/labels"),
            ("PATCH", "/sessions/{session_id}/metadata"),
            ("POST", "/artifacts/index/reindex"),
            ("POST", "/diagnostics/model-check"),
            ("POST", "/knowledge"),
            ("POST", "/knowledge/changed"),
            ("POST", "/knowledge/prune"),
            ("POST", "/knowledge/erase"),
            ("POST", "/knowledge/{entry_id}/retire"),
            ("POST", "/knowledge/{entry_id}/revise"),
            ("POST", "/knowledge/outcomes"),
            ("POST", "/notices/erase"),
            ("POST", "/provider-operations/resolve"),
            ("POST", "/resume"),
            ("POST", "/run"),
            ("POST", "/sessions/{session_id}/close"),
            ("POST", "/sessions/{session_id}/rollover"),
            ("POST", "/sessions/deletions"),
            ("POST", "/sessions/{session_id}/fork-workspace/discard"),
            ("POST", "/sessions/{session_id}/fork-workspace/publish"),
            ("POST", "/sessions/{session_id}/compact"),
            ("POST", "/sessions/{session_id}/interrupt"),
            ("POST", "/sessions/{session_id}/messages"),
            ("POST", "/sessions/{session_id}/messages/source-snapshot"),
            ("POST", "/sessions/{session_id}/messages/{queue_id}/quarantine"),
            ("POST", "/sessions/{session_id}/messages/{queue_id}/withdraw"),
            ("POST", "/budgets/request-charges/ask"),
            ("POST", "/budgets/request-charges/settle"),
            ("POST", "/shared-allocations/release"),
            ("POST", "/task-graphs"),
            ("POST", "/task-series/{series_id:path}/delete"),
            ("POST", "/task-series/{series_id:path}/pause"),
            ("POST", "/task-series/{series_id:path}/resume"),
            ("POST", "/tasks"),
            ("POST", "/tasks/schedule/cancel"),
            ("POST", "/tasks/schedule/reschedule"),
            ("POST", "/tasks/scrub-errors"),
            ("POST", "/tasks/{task_id}/block"),
            ("POST", "/tasks/{task_id}/cancel"),
            ("POST", "/tasks/{task_id}/delete"),
            ("POST", "/fenced-tasks/settle"),
            ("POST", "/tasks/cancellations"),
            ("POST", "/tasks/{task_id}/needs-attention"),
            ("POST", "/tasks/{task_id}/pause"),
            ("POST", "/tasks/{task_id}/replay"),
            ("POST", "/tasks/{task_id}/resume"),
            ("POST", "/tasks/{task_id}/scrub-error"),
            ("POST", "/tool-approvals/recover"),
            ("POST", "/tool-rounds/recover"),
            ("POST", "/user-input/recover"),
        }
    ),
    "evals": frozenset(
        {
            ("POST", "/evals/comparisons"),
            ("POST", "/evals/corpora"),
            ("POST", "/evals/judge-calibrations"),
            ("POST", "/evals/judge-calibrations/preview"),
            ("POST", "/evals/memory-reports"),
            ("POST", "/evals/memory-reports/report.html"),
            ("POST", "/evals/promotion/sessions/{session_id}/export"),
            ("POST", "/evals/promotion/sessions/{session_id}/preview"),
            ("POST", "/evals/result-comparisons"),
            ("POST", "/evals/results/{result_revision}/baseline"),
            ("POST", "/evals/runs"),
            ("POST", "/evals/runs/{run_id}/cancel"),
            ("POST", "/evals/runs/{run_id}/scenario-approval"),
            ("POST", "/evals/scenarios"),
            ("POST", "/evals/scenarios/artifacts/{requirement_id}/materialize"),
            ("POST", "/evals/scenarios/preview"),
            ("POST", "/evals/scenarios/{scenario_revision}/runs"),
            ("POST", "/evals/sessions/{session_id}/additions"),
            ("POST", "/evals/sessions/{session_id}/additions/preview"),
            ("POST", "/evals/sessions/{session_id}/evaluation/export"),
            ("POST", "/evals/sessions/{session_id}/evaluation/launch"),
            ("POST", "/evals/sessions/{session_id}/evaluation/preview"),
            ("POST", "/evals/sessions/{session_id}/evaluation/save"),
            ("POST", "/evals/suites"),
            ("POST", "/evals/suites/preview"),
            ("POST", "/evals/suites/{suite_revision}/runs"),
            ("POST", "/evals/suites/{suite_revision}/runs/preview"),
        }
    ),
    "tool_authorization_grants": frozenset(
        {
            ("POST", "/tool-authorization-grants/approve"),
            ("POST", "/tool-authorization-grants/{grant_id}/reconcile"),
            ("POST", "/tool-authorization-grants/{grant_id}/revoke"),
        }
    ),
    "browser_control": frozenset(
        {
            ("POST", "/browser-control/handback"),
            ("POST", "/browser-control/input-ticket"),
            ("POST", "/browser-control/operator-session"),
            ("POST", "/browser-control/pages"),
            ("POST", "/browser-control/renew"),
            ("POST", "/browser-control/sensitive-entry"),
            ("POST", "/browser-control/takeover"),
            ("POST", "/browser-control/view-ticket"),
        }
    ),
}
#: Routes that change state under their own credential rather than the control-plane
#: login, so no role reaches them: an eval reporter's grant and an enrolled fork
#: controller's token.
_OWN_CREDENTIAL_MUTATIONS = frozenset(
    {
        ("POST", "/evals/reports"),
        ("POST", "/fork-controller/events/query"),
        ("POST", "/fork-controller/fork"),
        ("POST", "/fork-controller/resume"),
        ("POST", "/fork-controller/supervision-events/query"),
    }
)


@pytest.fixture
def feature_servers(jwks, tmp_path, monkeypatch) -> dict[str, FastAPI]:
    """A server for each feature that registers routes of its own, all behind proxy
    identity. Cayu Cloud's reader routes only read, so none is built for them."""

    from pydantic import SecretBytes
    from tests.core.test_browser_control import operator_purpose
    from tests.core.test_browser_control_authorization import Policy
    from tests.runtime.authorization_grant_support import Harness, _command_turn

    from cayu.agents import AgentSpec
    from cayu.evals.execution import CorpusTarget
    from cayu.server import BrowserControlServerConfig, DashboardConfig
    from cayu.server.authorization_grants import ToolAuthorizationGrantServer
    from cayu.server.config import EvalsConfig, EvaluationPromotionConfig
    from cayu.sessions.requests import RunRequest
    from cayu.storage.evals_sqlite import SQLiteEvalStore
    from cayu.tools.browser_control_config import BrowserControlConfig

    def config(**features: Any) -> ServerConfig:
        auth = _auth(jwks, fallback=BasicAuth(username=OPERATOR[0], password=OPERATOR[1]))
        return ServerConfig.protected(auth, dashboard=DashboardConfig(enabled=False), **features)

    evals_app = CayuApp(enable_logging=False)
    evals_app.register_agent(AgentSpec(name="assistant", model="made-up-model"))
    target = CorpusTarget(
        key="assistant.default",
        app=evals_app,
        request_base=RunRequest(agent_name="assistant", messages=[], max_steps=1),
        application_release_id="release-1",
    )
    # An enrolled fork controller, which the process environment configures.
    monkeypatch.setenv("CAYU_FORK_CONTROLLER_NAME", "guard")
    monkeypatch.setenv("CAYU_FORK_CONTROLLER_AGENTS", "assistant")
    monkeypatch.setenv("CAYU_FORK_CONTROLLER_TOKEN_SHA256", "0" * 64)
    evals = create_server(
        evals_app,
        config=config(
            evals=EvalsConfig(target=target, store=SQLiteEvalStore(tmp_path / "evals.db")),
            evaluation_promotion=EvaluationPromotionConfig(
                target_key="assistant.default",
                source_agent_name="assistant",
                application_release_id="release-1",
            ),
        ),
    )
    monkeypatch.delenv("CAYU_FORK_CONTROLLER_NAME")
    monkeypatch.delenv("CAYU_FORK_CONTROLLER_AGENTS")
    monkeypatch.delenv("CAYU_FORK_CONTROLLER_TOKEN_SHA256")

    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))

    async def no_reads(principal, grant) -> bool:
        return False

    browser_app = CayuApp(
        enable_logging=False,
        browser_control=BrowserControlConfig(
            purpose=operator_purpose(),
            policy=Policy(True),
            guest_endpoint="wss://127.0.0.1:9/api/browser-control/guest",
        ),
    )
    return {
        "default": create_server(CayuApp(), config=config()),
        "evals": evals,
        "tool_authorization_grants": create_server(
            harness.app,
            config=config(),
            tool_authorization_grants=ToolAuthorizationGrantServer(
                harness.service, authorize_read=no_reads
            ),
        ),
        "browser_control": create_server(
            browser_app,
            config=config(
                browser_control=BrowserControlServerConfig(
                    operator_origin="https://operator.test", signing_key=SecretBytes(b"k" * 32)
                )
            ),
        ),
    }


def test_every_mutating_route_says_whether_members_may_use_it(feature_servers) -> None:
    mutating = {
        (method, path)
        for server in feature_servers.values()
        for method, path in _api_routes(server)
        if method not in {"GET", "OPTIONS"}
    }
    full_access = frozenset().union(*_FULL_ACCESS_MUTATIONS.values())

    unnamed = mutating - _READ_AND_DECIDE_ROUTES - full_access - _OWN_CREDENTIAL_MUTATIONS
    assert unnamed == set(), (
        "Name each route in `_READ_AND_DECIDE_ROUTES` (cayu/server/proxy_identity.py) if "
        "members may use it, or in `_FULL_ACCESS_MUTATIONS` here if only admins and "
        "developers may. A route a new server feature registers needs that feature in "
        "`feature_servers` too."
    )
    named = (_READ_AND_DECIDE_ROUTES, *_FULL_ACCESS_MUTATIONS.values(), _OWN_CREDENTIAL_MUTATIONS)
    assert (full_access | _OWN_CREDENTIAL_MUTATIONS) - mutating == set()
    assert sum(len(routes) for routes in named) == len(set().union(*named))


def test_a_member_may_not_use_a_full_access_mutation(feature_servers, signing_key) -> None:
    member = _as(_token(signing_key, role="member"))
    for feature, routes in _FULL_ACCESS_MUTATIONS.items():
        with TestClient(feature_servers[feature]) as client:
            for method, template in sorted(routes):
                path = "/api" + re.sub(r"\{[^}]+\}", "missing", template)
                response = client.request(method, path, headers=member)
                assert response.status_code == 403, (feature, method, path, response.text)
                assert response.json()["detail"]["code"] == "role_forbidden", (method, path)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        # Each route that changes state is in `test_a_member_may_not_use_a_full_access_mutation`.
        ("GET", "/api/system/diagnostics"),
        ("GET", "/api/recovery/startup"),
    ],
)
def test_a_member_is_refused_everything_else(client, signing_key, method, path) -> None:
    response = client.request(method, path, headers=_as(_token(signing_key, role="member")))

    assert response.status_code == 403
    detail = response.json()["detail"]
    # Some routes answer a private error shape of their own.
    assert type(detail) is str or detail["code"] == "role_forbidden"


@pytest.mark.parametrize("role", ["admin", "developer"])
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/run"),
        ("DELETE", "/api/sessions/missing"),
        ("GET", "/api/system/diagnostics"),
        ("POST", "/api/sessions/missing/messages"),
        ("POST", "/api/inbox/item-1/settle"),
    ],
)
def test_admins_and_developers_use_every_route(client, signing_key, role, method, path) -> None:
    response = client.request(method, path, headers=_as(_token(signing_key, role=role)))

    assert response.status_code not in {401, 403}, response.text


def test_the_member_routes_follow_the_api_path_of_a_mounted_control_plane(
    jwks, signing_key
) -> None:
    from cayu.server import AuthenticatedAccess, mount_cayu

    auth = _auth(jwks)
    host = FastAPI()
    mount_cayu(
        host, CayuApp(), path="/cayu", access=AuthenticatedAccess(dependency=auth), dashboard=False
    )
    client = TestClient(host)
    member = _as(_token(signing_key, role="member"))

    assert auth.control_plane_roles.api_paths == {"/cayu/api"}
    assert client.get("/cayu/api/sessions", headers=member).status_code == 200
    assert client.delete("/cayu/api/sessions/missing", headers=member).status_code == 403


@pytest.mark.parametrize("mounted", [False, True])
def test_member_access_with_path_parameters(jwks, signing_key, mounted) -> None:
    from cayu.server import AuthenticatedAccess, ServerApiConfig, mount_cayu

    auth = _auth(jwks)
    prefix = "/groups/{group_id}"
    if mounted:
        server = FastAPI()
        mount_cayu(
            server,
            CayuApp(),
            path=prefix,
            access=AuthenticatedAccess(dependency=auth),
            dashboard=False,
        )
    else:
        config = ServerConfig.protected(auth, api=ServerApiConfig(path=prefix + "/api"))
        server = create_server(CayuApp(), config=config)

    member = _as(_token(signing_key, role="member"))
    with TestClient(server) as client:
        assert client.get("/groups/demo/api/sessions", headers=member).status_code == 200
        assert client.delete("/groups/demo/api/sessions/missing", headers=member).status_code == 403


def test_a_role_rule_that_knows_no_api_path_refuses_members(jwks, signing_key) -> None:
    auth = _auth(jwks)
    app = FastAPI()

    @app.get("/sessions", dependencies=[Depends(auth)])
    async def sessions() -> list[str]:
        return []

    client = TestClient(app)

    assert (
        client.get("/sessions", headers=_as(_token(signing_key, role="member"))).status_code == 403
    )
    assert (
        client.get("/sessions", headers=_as(_token(signing_key, role="admin"))).status_code == 200
    )


def test_a_cross_origin_browser_write_is_refused(client, signing_key) -> None:
    token = _token(signing_key)

    cross = client.post(
        "/api/inbox/item-1/settle", headers=_as(token, **{"Sec-Fetch-Site": "same-site"})
    )
    same = client.post(
        "/api/inbox/item-1/settle", headers=_as(token, **{"Sec-Fetch-Site": "same-origin"})
    )
    read = client.get("/api/sessions", headers=_as(token, **{"Sec-Fetch-Site": "cross-site"}))

    assert cross.status_code == 403
    assert same.status_code not in {401, 403}
    assert read.status_code == 200


def test_product_dependency_takes_the_person_from_the_identity_and_checks_roles(
    jwks, signing_key
) -> None:
    auth = _auth(jwks, fallback=BasicAuth(username=OPERATOR[0], password=OPERATOR[1]))
    app = FastAPI()

    admins_only = auth.product_dependency(roles=("admin",))

    @app.get("/reports")
    async def reports(principal: ProductPrincipal = Depends(admins_only)) -> dict[str, str | None]:  # noqa: B008
        return principal.model_dump()

    client = TestClient(app)

    allowed = client.get("/reports", headers=_as(_token(signing_key, role="admin")))
    assert allowed.status_code == 200
    # The token's name and email are the principal's display profile.
    assert allowed.json() == {
        "tenant_id": "org-1",
        "subject_id": "person-1",
        "name": "Ada Lovelace",
        "email": "ada@example.com",
    }
    bare = client.get(
        "/reports", headers=_as(_token(signing_key, role="admin", remove=("name", "email")))
    )
    assert (bare.json()["name"], bare.json()["email"]) == (None, None)
    assert (
        client.get("/reports", headers=_as(_token(signing_key, role="member"))).status_code == 403
    )
    # The operator login is for the control plane, not for product people.
    assert client.get("/reports", auth=OPERATOR).status_code == 401
    with pytest.raises(ValueError, match="roles"):
        auth.product_dependency(roles=("owner",))


def test_verify_token_names_the_reason_without_the_token(jwks, signing_key) -> None:
    auth = _auth(jwks)
    token = _token(signing_key, lifetime=500)

    with pytest.raises(OidcTokenError) as raised:
        asyncio.run(auth.verify_token(token))

    assert raised.value.reason == "token lifetime is too long"
    assert token not in str(raised.value)


def test_configuration_is_validated() -> None:
    jwks = FakeJwks(ec.generate_private_key(ec.SECP256R1()))
    with pytest.raises(ValueError, match="header"):
        _auth(jwks, header="Authorization")
    with pytest.raises(ValueError, match="header"):
        _auth(jwks, header="bad header")
    with pytest.raises(ValueError, match="jwks_url"):
        ProxyIdentityAuth(issuer=ISSUER, audience=AUDIENCE)
    with pytest.raises(ValueError, match="https"):
        ProxyIdentityAuth(issuer=ISSUER, audience=AUDIENCE, jwks_url="http://keys.example/jwks")
    with pytest.raises(ValueError, match="share a role"):
        ControlPlaneRoles(full_access=("admin",), read_and_decide=("admin",))


def _environment(**values: str) -> dict[str, str]:
    return {
        OPERATOR_USERNAME_VARIABLE: OPERATOR[0],
        OPERATOR_PASSWORD_VARIABLE: OPERATOR[1],
        **values,
    }


_PROXY_ENVIRONMENT = {
    PROXY_IDENTITY_ISSUER_VARIABLE: ISSUER,
    PROXY_IDENTITY_AUDIENCE_VARIABLE: AUDIENCE,
    PROXY_IDENTITY_JWKS_URL_VARIABLE: JWKS_URL,
}


def _import_environment_auth(monkeypatch, environment: dict[str, str]):
    for name in (
        OPERATOR_USERNAME_VARIABLE,
        OPERATOR_PASSWORD_VARIABLE,
        *_PROXY_ENVIRONMENT,
        PROXY_IDENTITY_HEADER_VARIABLE,
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    sys.modules.pop("cayu.server.environment_auth", None)
    try:
        return importlib.import_module("cayu.server.environment_auth")
    finally:
        sys.modules.pop("cayu.server.environment_auth", None)


def test_environment_auth_with_every_variable_trusts_the_proxy_and_keeps_the_operator(
    monkeypatch,
) -> None:
    module = _import_environment_auth(monkeypatch, _environment(**_PROXY_ENVIRONMENT))
    auth = module.OPERATOR_BASIC_AUTH

    assert type(auth) is ProxyIdentityAuth
    assert auth.issuer == ISSUER
    assert auth.audience == (AUDIENCE,)
    assert auth.signing_keys.jwks_url == JWKS_URL
    assert auth.header == HEADER
    assert type(auth.fallback) is BasicAuth
    assert auth.fallback.username == OPERATOR[0]
    assert (
        TestClient(create_server(CayuApp(), config=ServerConfig.protected(auth)))
        .get("/api/sessions", auth=OPERATOR)
        .status_code
        == 200
    )


def test_environment_auth_reads_a_custom_header(monkeypatch) -> None:
    environment = _environment(**_PROXY_ENVIRONMENT, **{PROXY_IDENTITY_HEADER_VARIABLE: "X-Person"})

    assert (
        _import_environment_auth(monkeypatch, environment).OPERATOR_BASIC_AUTH.header == "X-Person"
    )


def test_environment_auth_without_proxy_variables_is_the_operator_login(monkeypatch) -> None:
    assert (
        type(_import_environment_auth(monkeypatch, _environment()).OPERATOR_BASIC_AUTH) is BasicAuth
    )


@pytest.mark.parametrize(
    "missing",
    [
        (PROXY_IDENTITY_ISSUER_VARIABLE,),
        (PROXY_IDENTITY_AUDIENCE_VARIABLE, PROXY_IDENTITY_JWKS_URL_VARIABLE),
    ],
)
def test_environment_auth_refuses_a_partial_set(monkeypatch, missing) -> None:
    partial = {name: value for name, value in _PROXY_ENVIRONMENT.items() if name not in missing}

    with pytest.raises(AuthConfigurationError, match="partly configured") as raised:
        _import_environment_auth(monkeypatch, _environment(**partial))

    assert all(name in str(raised.value) for name in missing)
    assert ISSUER not in str(raised.value)


def test_environment_auth_refuses_a_header_name_alone(monkeypatch) -> None:
    with pytest.raises(AuthConfigurationError, match=PROXY_IDENTITY_HEADER_VARIABLE):
        _import_environment_auth(
            monkeypatch, _environment(**{PROXY_IDENTITY_HEADER_VARIABLE: "X-Person"})
        )


def test_environment_auth_names_an_unusable_variable_without_its_value(monkeypatch) -> None:
    environment = _environment(
        **{**_PROXY_ENVIRONMENT, PROXY_IDENTITY_JWKS_URL_VARIABLE: "http://keys.internal/jwks"}
    )

    with pytest.raises(AuthConfigurationError, match=PROXY_IDENTITY_JWKS_URL_VARIABLE) as raised:
        _import_environment_auth(monkeypatch, environment)

    assert "keys.internal" not in str(raised.value)


def test_proxy_identity_configured_reads_only_the_required_set() -> None:
    assert proxy_identity_configured({}) is False
    assert proxy_identity_configured(_PROXY_ENVIRONMENT) is True
    assert proxy_identity_configured({name: " " for name in _PROXY_ENVIRONMENT}) is False


@pytest.mark.parametrize(
    ("origin", "refused"),
    [
        ("https://close.agents.example", False),
        ("https://CLOSE.agents.example:443", False),
        ("http://testserver", True),
        ("https://other.agents.example", True),
        ("http://close.agents.example", True),
    ],
)
def test_a_signed_origin_claim_is_the_origin_browsers_must_match(
    client, signing_key, origin, refused
) -> None:
    # Behind the proxy the Agent sees http://testserver; the browser sees the proxy's origin.
    token = _token(signing_key, origin="https://close.agents.example")

    response = client.post("/api/sessions/unknown/interrupt", headers=_as(token, Origin=origin))

    assert (response.status_code == 403) is refused
    if not refused:
        assert response.status_code != 401


@pytest.mark.parametrize(
    "origin", ["close.agents.example", "https://close.agents.example/path", "ftp://x", 7, ""]
)
def test_an_invalid_origin_claim_refuses_the_token(client, signing_key, origin) -> None:
    response = client.get("/api/sessions", headers=_as(_token(signing_key, origin=origin)))

    assert response.status_code == 401


def test_the_operator_login_alone_still_requires_its_credentials(monkeypatch) -> None:
    with pytest.raises(AuthConfigurationError, match=OPERATOR_PASSWORD_VARIABLE):
        _import_environment_auth(
            monkeypatch,
            {OPERATOR_USERNAME_VARIABLE: OPERATOR[0], **_PROXY_ENVIRONMENT},
        )


@pytest.mark.parametrize(
    ("headers", "refused"),
    [
        ({"Origin": "http://evil.testserver"}, True),
        ({"Origin": "https://testserver"}, True),
        ({"Origin": "http://testserver:81"}, True),
        ({"Origin": "null"}, True),
        ({"Origin": ""}, True),
        ({"Origin": "not-a-url"}, True),
        ({"Origin": "http://testserver:bad"}, True),
        ({"Origin": "http://testserver/path"}, True),
        ({"Origin": "http://user@testserver"}, True),
        ({"Origin": "http://testserver", "Sec-Fetch-Site": "cross-site"}, True),
        ({"Origin": "http://evil.testserver", "Sec-Fetch-Site": "same-origin"}, True),
        ({"Referer": "http://evil.testserver/page"}, True),
        ({"Referer": "null"}, True),
        ({"Referer": ""}, True),
        ({"Origin": "null", "Referer": "http://testserver/page"}, True),
        ({"Origin": "http://testserver"}, False),
        ({"Origin": "http://TESTSERVER:80"}, False),
        ({"Referer": "http://testserver/page?query=1"}, False),
        ({"Origin": "http://testserver", "Referer": "http://elsewhere/page"}, False),
        ({}, False),
    ],
)
def test_bodyless_write_checks_browser_origin_without_fetch_metadata(
    client, signing_key, headers, refused
) -> None:
    response = client.post(
        "/api/sessions/unknown/interrupt", headers=_as(_token(signing_key), **headers)
    )
    assert (response.status_code == 403) is refused
    if refused:
        assert response.json() == {"detail": "Cross-origin request refused."}
    else:
        assert response.status_code not in {401, 403}


@pytest.mark.parametrize("header", ["Origin", "Referer", "Sec-Fetch-Site"])
def test_duplicate_browser_origin_headers_are_refused(client, signing_key, header) -> None:
    value = "same-origin" if header == "Sec-Fetch-Site" else "http://testserver"
    response = client.post(
        "/api/sessions/unknown/interrupt",
        headers=[(HEADER, _token(signing_key)), (header, value), (header, value)],
    )
    assert response.status_code == 403


@pytest.mark.parametrize("prefix", ["/api", ""])
@pytest.mark.parametrize("role", ["member", "developer", "admin"])
def test_inbox_roles_with_either_matched_template(jwks, signing_key, monkeypatch, prefix, role):
    from tests.server.test_server_inbox import _app, _pause, _wait_for_status

    from cayu.server._inbox_routes import _session_item_id, _SessionLocator

    original = ProxyIdentityAuth.__call__
    seen = set()

    async def with_template(self, request: HTTPConnection):
        # Simulate both framework representations at the real auth boundary.
        route = request.scope["route"]
        template = prefix + route.path.removeprefix("/api")
        request.scope["route"] = copy(route)
        request.scope["route"].path = template
        seen.add(template)
        return await original(self, request)

    monkeypatch.setattr(ProxyIdentityAuth, "__call__", with_template)
    app = _app()
    headers = _as(_token(signing_key, role=role))
    with TestClient(create_server(app, config=ServerConfig.protected(_auth(jwks)))) as client:
        for decision in ("approve", "deny", "answer"):
            _pause(client, app, decision, "asker" if decision == "answer" else "approver")
            listing = client.get("/api/inbox", headers=headers)
            assert listing.status_code == 200
            [item] = listing.json()["items"]
            path = f"/api/inbox/{item['id']}/settle"
            if decision == "approve" and role == "member":
                override = client.post(
                    path, headers=headers, json={"decision": "approve", "arguments": {}}
                )
                assert override.status_code == 403
            body = {"decision": decision}
            if decision == "answer":
                body["answer"] = "test"
            response = client.post(path, headers=headers, json=body)
            assert response.status_code == 200, response.text
            _wait_for_status(client, app, decision)
        for action in ("dismiss", "recover"):
            item_id = _session_item_id(_SessionLocator("recovery", "missing", 1, "attention"))
            response = client.post(
                f"/api/inbox/{item_id}/settle",
                headers=headers,
                json={"decision": action, "reason": "Run ended."},
            )
            assert response.status_code == (403 if role == "member" else 404)
        assert prefix + "/inbox/{item_id}/settle" in seen


@pytest.mark.parametrize(
    ("path", "permitted"),
    [
        ("/outer/agent/api/inbox/item/settle", True),
        ("/outer/agent/api/other/item/settle", False),
        ("/outer/agent/api/private/inbox/item/settle", False),
        ("/outer/agent/api-v2/inbox/item/settle", False),
        ("/outer/inbox/item/settle", False),
    ],
)
def test_relative_template_requires_the_configured_api_under_a_mount(path, permitted):
    from starlette.requests import Request

    roles = ControlPlaneRoles()
    roles.add_api_path("/agent/api")
    route = _ControlPlaneRoute("/inbox/{item_id}/settle", lambda: None, methods=["POST"])
    _bind_routes(APIRouter(routes=[route]))
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "root_path": "/outer",
            "path": path,
            "route": route,
        }
    )
    assert (
        roles.permits(request, AuthContext(subject="person", claims={"role": "member"}))
        is permitted
    )


@pytest.mark.parametrize("template", ["/settle", "/other/inbox/{item_id}/settle"])
def test_member_route_requires_a_consistent_template(template):
    from starlette.requests import Request

    roles = ControlPlaneRoles()
    roles.add_api_path("/api")
    route = _ControlPlaneRoute("/inbox/{item_id}/settle", lambda: None, methods=["POST"])
    _bind_routes(APIRouter(routes=[route]))
    route.path = template
    request = Request(
        {"type": "http", "method": "POST", "path": "/api/inbox/item/settle", "route": route}
    )
    assert not roles.permits(request, AuthContext(subject="person", claims={"role": "member"}))


def test_host_route_with_a_member_template_cannot_stand_in_for_an_included_route():
    from starlette.requests import Request

    from cayu.server import create_router

    roles = ControlPlaneRoles()
    roles.add_api_path("/environments")
    app = CayuApp()
    router = create_router(
        cayu_app=app, session_store=app.session_store, task_store=None, api_path="/environments"
    )
    template = "/environments/{environment_name:path}"
    [included] = [
        route
        for route in router.routes
        if isinstance(route, APIRoute) and route.path == "/environments" + template
    ]
    included.path = template
    host = APIRoute(template, lambda: None, methods=["GET"])
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/environments/environments/example",
            "route": host,
            "endpoint": host.endpoint,
        }
    )
    member = AuthContext(subject="person", claims={"role": "member"})
    assert not roles.permits(request, member)
    request.scope.update(route=included, endpoint=included.endpoint)
    assert roles.permits(request, member)


@pytest.mark.parametrize("representation", ["native", "prefixed", "relative"])
def test_member_route_registration(representation):
    from cayu.server import create_router

    roles = ControlPlaneRoles()
    roles.add_api_path("/api")
    group = "/groups/{group_id:int}"
    member = AuthContext(subject="person", claims={"role": "member"})

    def authorize(request: HTTPConnection):
        if representation != "native":
            route = copy(request.scope["route"])
            relative = (
                route.path.removeprefix("/first")
                .removeprefix("/second")
                .removeprefix(group)
                .removeprefix("/api")
            )
            route.path = "/api" + relative if representation == "prefixed" else relative
            request.scope["route"] = route
        roles.require(request, member)
        return member

    app = CayuApp()
    runtime = create_router(
        cayu_app=app, session_store=app.session_store, task_store=None, auth=authorize
    )
    host = APIRouter(prefix="/api", dependencies=[Depends(authorize)])
    host.add_api_route("/inbox", lambda: None)
    host.add_api_route("/inbox/{item_id}/settle", lambda: None, methods=["POST"])
    child = FastAPI()
    child.include_router(host)
    server = FastAPI()
    server.include_router(host, prefix="/first")
    server.include_router(runtime, prefix="/second")
    server.include_router(runtime, prefix=group)
    server.mount("/third", child)
    server.include_router(runtime)
    with TestClient(server) as client:
        assert client.get("/api/inbox").status_code == 200
        responses = [
            client.get("/first/api/inbox"),
            client.post("/first/api/inbox/item/settle"),
            client.get("/second/api/inbox"),
            client.get("/third/api/inbox"),
            client.post("/third/api/inbox/item/settle"),
        ]
        assert [response.status_code for response in responses] == [403] * len(responses)
        roles.add_api_path("/second/api")
        assert client.get("/second/api/inbox").status_code == 200
        assert client.get("/groups/7/api/inbox").status_code == 403
        roles.add_api_path(group + "/api")
        assert client.get("/groups/7/api/inbox").status_code == 200


def test_member_access_tracks_registered_routes():
    from starlette.requests import Request

    from cayu.server import create_router

    app = CayuApp()
    router = create_router(cayu_app=app, session_store=app.session_store, task_store=None)
    roles = ControlPlaneRoles()
    roles.add_api_path("/api")
    member = AuthContext(subject="person", claims={"role": "member"})
    path = "/api/health"
    [original] = [
        route for route in router.routes if isinstance(route, APIRoute) and route.path == path
    ]
    router.add_api_route("/health", lambda: None)
    added = router.routes[-1]
    replacement = APIRoute(path, original.endpoint, methods=["GET"])
    for route, expected in ((original, True), (added, False), (replacement, False)):
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": path,
                "route": route,
                "endpoint": route.endpoint,
            }
        )
        assert roles.permits(request, member) is expected


@pytest.mark.parametrize("missing", ["iterator", "original"])
def test_member_access_requires_route_information(monkeypatch, caplog, missing):
    from starlette.requests import Request

    router = APIRouter(prefix="/api", route_class=_ControlPlaneRoute)
    router.add_api_route("/health", lambda: None)
    route = router.routes[0]
    if missing == "iterator":
        monkeypatch.delattr(routing, "iter_route_contexts", raising=False)
        router.routes.append(SimpleNamespace(original_router=APIRouter()))
    else:
        context = SimpleNamespace(path=route.path)
        monkeypatch.setattr(
            routing, "iter_route_contexts", lambda routes: iter([context]), raising=False
        )
    _bind_routes(router)
    roles = ControlPlaneRoles()
    roles.add_api_path("/api")
    request = Request({"type": "http", "method": "GET", "path": route.path, "route": route})
    assert not roles.permits(request, AuthContext(subject="person", claims={"role": "member"}))
    assert "Cannot identify control-plane routes" in caplog.text


def test_shared_role_rule_matches_the_longest_api_prefix() -> None:
    from starlette.requests import Request

    roles = ControlPlaneRoles()
    roles.add_api_path("/api")
    roles.add_api_path("/api/control")
    context = AuthContext(subject="person", claims={"role": "member"})
    for prefix in ("/api", "/api/control"):
        path = prefix + "/sessions"
        route = _ControlPlaneRoute(path, lambda: None)
        _bind_routes(APIRouter(prefix=prefix, routes=[route]))
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": path,
                "headers": [],
                "route": route,
            }
        )
        assert roles.permits(request, context)


@pytest.mark.parametrize(
    ("scheme", "origin", "refused"),
    [
        ("https", "https://agent.example:443", False),
        ("https", "http://agent.example", True),
        ("https", "https://agent.example:444", True),
        ("wss", "https://agent.example", False),
        ("wss", "https://evil.example", True),
        ("ws", "http://agent.example:80", False),
    ],
)
def test_origin_comparison_uses_effective_ports_and_websocket_scheme(scheme, origin, refused):
    from starlette.requests import HTTPConnection

    from cayu.server.proxy_identity import _cross_origin_write

    request = HTTPConnection(
        {
            "type": "websocket" if scheme in {"ws", "wss"} else "http",
            "method": "POST",
            "scheme": scheme,
            "path": "/write",
            "query_string": b"",
            "headers": [(b"host", b"agent.example"), (b"origin", origin.encode())],
        }
    )
    assert _cross_origin_write(request) is refused


@pytest.mark.parametrize("path", ["with%20space", "with%5Cslash", "with%09tab"])
@pytest.mark.parametrize("header", ["Origin", "Referer"])
def test_same_origin_write_accepts_encoded_path_characters(jwks, signing_key, path, header):
    auth = _auth(jwks)
    app = FastAPI()

    @app.post("/write/{path:path}")
    async def write(context: AuthContext = Depends(auth.authenticate)):  # noqa: B008
        return {"subject": context.subject}

    response = TestClient(app).post(
        f"/write/{path}", headers=_as(_token(signing_key), **{header: "http://testserver"})
    )
    assert response.status_code == 200
    assert response.json() == {"subject": "person-1"}


@pytest.mark.parametrize("prefix", ["/api/agent", "/agent"])
@pytest.mark.parametrize("method", ["get", "head"])
def test_member_dashboard_under_outer_mount_uses_server_local_path(
    tmp_path, jwks, signing_key, prefix, method
):
    from cayu.server import DashboardConfig

    (tmp_path / "index.html").write_text("<!doctype html><title>dashboard</title>")
    (tmp_path / "asset.js").write_text("window.loaded = true;")
    auth = _auth(jwks)
    server = create_server(
        CayuApp(),
        config=ServerConfig.protected(auth, dashboard=DashboardConfig(directory=tmp_path)),
    )
    parent = FastAPI()
    parent.mount(prefix, server)
    client = TestClient(parent)
    member = _as(_token(signing_key, role="member"))
    for path in ("/cayu/", "/cayu/asset.js"):
        assert getattr(client, method)(prefix + path, headers=member).status_code == 200
    assert client.get(prefix + "/api/sessions", headers=member).status_code == 200
    assert client.delete(prefix + "/api/sessions/missing", headers=member).status_code == 403


def test_dashboard_mounted_inside_api_still_requires_member_route_allowlist(tmp_path):
    from starlette.requests import Request

    from cayu.server.static import DashboardStaticFiles

    roles = ControlPlaneRoles()
    roles.add_api_path("/api")
    context = AuthContext(subject="person", claims={"role": "member"})
    endpoint = DashboardStaticFiles(directory=str(tmp_path), base_path="/api/private")
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/agent/api/private/",
            "root_path": "/api/agent/api/private",
            "endpoint": endpoint,
        }
    )
    assert not roles.permits(request, context)


@pytest.mark.parametrize("kind", ["approval", "user_input"])
def test_refreshed_proxy_tokens_keep_decision_identity(jwks, kind):
    from cayu.approvals.tools import ToolApprovalRequest
    from cayu.approvals.user_input import UserInputResponse, user_input_resolution_request_digest
    from cayu.runtime._approval_support import approval_resolution_request_digest
    from cayu.server.authorization_grants import _actor
    from cayu.server.routes import _request_resolution_actor

    auth = _auth(jwks)
    claims = {
        "sub": "person",
        "org": "tenant",
        "role": "member",
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": 100,
        "exp": 220,
        "jti": "first",
    }
    original = auth.auth_context(claims)
    refreshed = auth.auth_context({**claims, "iat": 160, "exp": 280, "jti": "second"})
    assert original.claims["jti"] != refreshed.claims["jti"]

    def digest(context):
        actor = _request_resolution_actor(context, None)
        assert actor == _actor(context)
        if kind == "approval":
            return approval_resolution_request_digest(
                ToolApprovalRequest(
                    session_id="session",
                    approval_id="approval",
                    tool_round_id="round",
                    tool_call_id="call",
                    decision="approve",
                    resolved_by=actor,
                )
            )
        return user_input_resolution_request_digest(
            UserInputResponse(
                session_id="session",
                input_id="input",
                answer="yes",
                resolved_by=actor,
            )
        )

    assert digest(original) == digest(refreshed)
    for name, value in (("sub", "other"), ("org", "other"), ("role", "admin")):
        assert digest(original) != digest(auth.auth_context({**claims, name: value}))


@pytest.mark.parametrize("entrypoint", ["authenticate", "control_plane", "product"])
def test_proxy_dependencies_authenticate_websockets(jwks, signing_key, entrypoint):
    auth = _auth(jwks)
    dependency = {
        "authenticate": auth.authenticate,
        "control_plane": auth,
        "product": auth.product_dependency(),
    }[entrypoint]
    server = FastAPI()

    @server.websocket("/ws")
    async def socket(websocket: WebSocket, context=Depends(dependency)):  # noqa: B008
        await websocket.accept()
        subject = context.subject_id if isinstance(context, ProductPrincipal) else context.subject
        await websocket.send_text(subject)
        await websocket.close()

    with TestClient(server) as client:
        token = _token(signing_key, role="developer", origin="https://public.example")
        with client.websocket_connect(
            "/ws", headers=_as(token, Origin="https://public.example")
        ) as socket:
            assert socket.receive_text() == "person-1"


@pytest.mark.parametrize("mounted", [False, True])
def test_member_cannot_read_unrelated_host_routes(jwks, signing_key, mounted):
    from cayu.server import AuthenticatedAccess, mount_cayu

    auth = _auth(jwks)
    host = FastAPI()
    protected = FastAPI() if mounted else host

    @protected.get("/operator/secrets", dependencies=[Depends(auth)])
    def secrets():
        return {"secret": "operator only"}

    if mounted:
        host.mount("/internal", protected)
    mount_cayu(
        host, CayuApp(), path="/agent", access=AuthenticatedAccess(dependency=auth), dashboard=False
    )
    path = ("/internal" if mounted else "") + "/operator/secrets"
    response = TestClient(host).get(path, headers=_as(_token(signing_key, role="member")))
    assert response.status_code == 403


@pytest.mark.parametrize("role", ["member", "admin", "developer"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("arguments", {}),
        ("max_steps", 5),
        ("limits", {}),
        ("budget_limits", []),
        ("retry_policy", {}),
        ("structured_output", {}),
        ("thinking", {}),
    ],
)
def test_member_decisions_cannot_override_execution(jwks, signing_key, role, field, value):
    client = _server(_auth(jwks))
    headers = _as(_token(signing_key, role=role))
    for path in ("/api/tool-approvals/resolve", "/api/user-input/resolve"):
        payload = {"session_id": "missing"}
        if "tool-approvals" in path:
            payload.update(
                approval_id="missing",
                tool_round_id="round",
                tool_call_id="call",
                decision="approve",
            )
        else:
            payload.update(input_id="missing", answer="yes")
        response = client.post(path, json={**payload, field: value}, headers=headers)
        assert (response.status_code == 403) is (role == "member"), response.text
        plain = client.post(path, json={**payload, field: None}, headers=headers)
        assert plain.status_code not in {401, 403, 422}, plain.text


def test_member_denies_unknown_mounted_surface():
    from starlette.requests import Request

    policy = ControlPlaneRoles()
    policy.add_api_path("/api")
    request = Request({"type": "http", "method": "GET", "path": "/operator/secrets", "headers": []})
    assert not policy.permits(request, AuthContext(subject="member", claims={"role": "member"}))


@pytest.mark.parametrize("role", ["member", "admin", "developer"])
@pytest.mark.parametrize("field", ["arguments", "approval_revision"])
def test_member_inbox_decisions_cannot_replace_proposal(jwks, signing_key, role, field):
    client = _server(_auth(jwks))
    headers = _as(_token(signing_key, role=role))
    from cayu.server._inbox_routes import _session_item_id, _SessionLocator

    item_id = _session_item_id(_SessionLocator("approval", "missing", 1, "attention"))
    path = f"/api/inbox/{item_id}/settle"
    response = client.post(path, json={"decision": "approve", field: {}}, headers=headers)
    assert (response.status_code == 403) is (role == "member"), response.text
    plain = client.post(path, json={"decision": "approve"}, headers=headers)
    assert plain.status_code not in {401, 403, 422}, plain.text


def test_member_cannot_read_shadowing_browser_client(jwks, signing_key):
    from cayu.server import AuthenticatedAccess, mount_cayu

    auth = _auth(jwks)
    host = FastAPI()

    @host.get("/agent/client.js", dependencies=[Depends(auth)])
    def secrets():
        return {"secret": "operator only"}

    mount_cayu(
        host, CayuApp(), path="/agent", access=AuthenticatedAccess(dependency=auth), dashboard=False
    )
    response = TestClient(host).get(
        "/agent/client.js", headers=_as(_token(signing_key, role="member"))
    )
    assert response.status_code == 403


@pytest.mark.parametrize("role", ["member", "admin", "developer"])
def test_member_cannot_declare_approval_revision_in_metadata(jwks, signing_key, role):
    client = _server(_auth(jwks))
    headers = _as(_token(signing_key, role=role))
    payload = {
        "session_id": "missing",
        "approval_id": "missing",
        "tool_round_id": "round",
        "tool_call_id": "call",
        "decision": "approve",
        "metadata": {
            "cayu:approval_revision": {"proposed_digest": "original", "approved_digest": "edited"}
        },
    }
    response = client.post("/api/tool-approvals/resolve", json=payload, headers=headers)
    assert response.status_code == (403 if role == "member" else 404), response.text
    payload["metadata"] = {"comment": "approved"}
    assert (
        client.post("/api/tool-approvals/resolve", json=payload, headers=headers).status_code == 404
    )


def test_operator_only_auth_keeps_cloud_members_out_of_the_developer_dashboard(
    monkeypatch, jwks, signing_key
) -> None:
    module = _import_environment_auth(monkeypatch, _environment(**_PROXY_ENVIRONMENT))
    roles = module.OPERATOR_ONLY_AUTH.control_plane_roles

    assert type(module.OPERATOR_ONLY_AUTH) is ProxyIdentityAuth
    assert type(module.OPERATOR_ONLY_AUTH.fallback) is BasicAuth
    assert (roles.full_access, roles.read_and_decide) == (("admin", "developer"), ())
    client = _server(
        _auth(
            jwks,
            control_plane_roles=roles,
            fallback=BasicAuth(username=OPERATOR[0], password=OPERATOR[1]),
        )
    )
    # An application's own users sign in through the same proxy as members.
    member = _as(_token(signing_key, role="member"))
    assert client.get("/api/sessions", headers=member).status_code == 403
    assert client.get("/api/sessions", headers=_as(_token(signing_key))).status_code == 200
    assert client.get("/api/sessions", auth=OPERATOR).status_code == 200


def test_operator_only_auth_without_proxy_variables_is_the_operator_login(monkeypatch) -> None:
    module = _import_environment_auth(monkeypatch, _environment())

    assert type(module.OPERATOR_ONLY_AUTH) is BasicAuth


@pytest.mark.parametrize("decision", [[], {}])
def test_a_malformed_decision_is_a_validation_error(jwks, signing_key, decision):
    from cayu.server._inbox_routes import _session_item_id, _SessionLocator

    client = _server(_auth(jwks))
    item_id = _session_item_id(_SessionLocator("recovery", "missing", 1, "attention"))
    response = client.post(
        f"/api/inbox/{item_id}/settle",
        json={"decision": decision, "reason": "Run ended."},
        headers=_as(_token(signing_key, role="member")),
    )
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("decision", ["dismiss", "recover"])
@pytest.mark.parametrize("role", ["member", "admin", "developer"])
def test_only_full_access_can_dismiss_or_recover_recovery_items(jwks, signing_key, role, decision):
    from cayu.server._inbox_routes import _session_item_id, _SessionLocator

    client = _server(_auth(jwks))
    item_id = _session_item_id(_SessionLocator("recovery", "missing", 1, "attention"))
    response = client.post(
        f"/api/inbox/{item_id}/settle",
        json={"decision": decision, "reason": "Run ended."},
        headers=_as(_token(signing_key, role=role)),
    )
    assert response.status_code == (403 if role == "member" else 404), response.text
