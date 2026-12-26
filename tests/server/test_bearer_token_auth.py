from __future__ import annotations

import hashlib
import hmac
import logging

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from fastapi import Depends, FastAPI, WebSocket
from fastapi.testclient import TestClient
from tests.runtime.authorization_grant_support import Harness
from tests.server.test_server_knowledge_flags import _SCOPE, _flag

from cayu.applications import CayuApp
from cayu.notices import InMemoryNoticeStore
from cayu.server import (
    AuthConfigurationError,
    AuthContext,
    BasicAuth,
    BearerTokenAuth,
    ProxyIdentityAuth,
    ServerConfig,
    create_server,
)
from cayu.server._inbox_routes import _session_item_id, _SessionLocator
from cayu.server.auth import server_auth_dependency
from cayu.server.authorization_grants import ToolAuthorizationGrantServer
from cayu.server.development_identity import DevelopmentIdentityProxy
from cayu.server.operator_sign_in import (
    operator_context_dependency,
    operator_person_dependency,
)
from cayu.storage.memory import InMemoryKnowledgeStore

VARIABLE = "REPORT_READER_SHA256"
TOKEN = "fake-reader-token"
NEXT = "fake-reader-token-next"
LOGIN = ("operator", "fake-password")


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _client(auth: BearerTokenAuth) -> TestClient:
    api = FastAPI()
    caller_of = Depends(auth)

    @api.get("/report")
    async def read(caller: AuthContext = caller_of) -> dict[str, object]:
        return caller.model_dump()

    @api.post("/report")
    async def write(caller: AuthContext = caller_of) -> str:
        return caller.subject

    @api.websocket("/live")
    async def live(socket: WebSocket, caller: AuthContext = caller_of) -> None:
        await socket.accept()
        await socket.send_text(caller.subject)

    # A 500 comes back as a response, so a test sees the status a client would.
    return TestClient(api, raise_server_exceptions=False)


def _from_environment(value: str | None, **options) -> BearerTokenAuth:
    environ = {} if value is None else {VARIABLE: value}
    return BearerTokenAuth.from_environment(
        VARIABLE, subject="report-reader", environ=environ, **options
    )


def test_a_token_gives_the_chosen_name_and_nothing_more() -> None:
    response = _client(BearerTokenAuth([_digest(TOKEN)], subject="report-reader")).get(
        "/report", headers=_bearer(TOKEN)
    )

    assert response.status_code == 200
    assert response.json() == {"subject": "report-reader", "tenant": None, "claims": {}}


def test_tenant_and_claims_are_given_only_when_configured() -> None:
    auth = BearerTokenAuth(
        [_digest(TOKEN)], subject="report-reader", tenant="example", claims={"role": "member"}
    )

    context = _client(auth).get("/report", headers=_bearer(TOKEN)).json()
    assert context == {
        "subject": "report-reader",
        "tenant": "example",
        "claims": {"role": "member"},
    }


def test_the_dependency_also_guards_a_websocket() -> None:
    client = _client(BearerTokenAuth([_digest(TOKEN)], subject="report-reader"))
    with client.websocket_connect("/live", headers=_bearer(TOKEN)) as socket:
        assert socket.receive_text() == "report-reader"


def test_two_digests_accept_both_tokens_until_one_is_removed() -> None:
    both = _client(_from_environment(f" {_digest(TOKEN)} , {_digest(NEXT).upper()} "))
    assert [both.get("/report", headers=_bearer(t)).status_code for t in (TOKEN, NEXT)] == [
        200,
        200,
    ]
    after = _client(_from_environment(_digest(NEXT)))
    assert [after.get("/report", headers=_bearer(t)).status_code for t in (TOKEN, NEXT)] == [
        401,
        200,
    ]


def test_the_variable_is_read_once(monkeypatch) -> None:
    monkeypatch.setenv(VARIABLE, _digest(TOKEN))
    client = _client(BearerTokenAuth.from_environment(VARIABLE, subject="report-reader"))
    monkeypatch.setenv(VARIABLE, _digest(NEXT))

    assert client.get("/report", headers=_bearer(TOKEN)).status_code == 200
    assert client.get("/report", headers=_bearer(NEXT)).status_code == 401


@pytest.mark.parametrize(
    "authorization",
    [
        [],
        [b""],
        [b"Bearer"],
        [b"Bearer "],
        [b"Bearer    "],
        [b"Bearer \t"],
        [f"Bearer  {TOKEN}".encode()],
        [f"Bearer {TOKEN} extra".encode()],
        [f"Bearer {TOKEN}\u00e9".encode()],
        [b"Bearer \xff\xfe"],
        [f"Basic {TOKEN}".encode()],
        [TOKEN.encode()],
        [f"Bearer {TOKEN}".encode()] * 2,
        [f"Bearer {TOKEN}".encode(), b"Basic Og=="],
    ],
)
def test_a_request_without_one_well_formed_bearer_credential_gets_401(authorization) -> None:
    client = _client(BearerTokenAuth([_digest(TOKEN)], subject="report-reader"))

    response = client.get("/report", headers=[(b"authorization", v) for v in authorization])

    assert response.status_code == 401
    assert response.json() == {"detail": "Bearer token required."}
    assert response.headers["www-authenticate"] == 'Bearer realm="Cayu"'


@pytest.mark.parametrize("token", ["wrong", _digest(TOKEN), "a" * 1_000_000])
def test_a_token_that_matches_no_digest_gets_401(token) -> None:
    auth = BearerTokenAuth([_digest(TOKEN)], subject="report-reader", realm='the "report"')

    response = _client(auth).get("/report", headers=_bearer(token))

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid bearer token."}
    assert response.headers["www-authenticate"] == (
        'Bearer realm="the \\"report\\"", error="invalid_token"'
    )


def test_every_token_is_compared_with_every_digest(monkeypatch) -> None:
    compared: list[bytes] = []
    real_compare = hmac.compare_digest

    def counting_compare(left, right):
        compared.append(right)
        return real_compare(left, right)

    tokens = (TOKEN, NEXT, "fake-third-token")
    client = _client(BearerTokenAuth(map(_digest, tokens), subject="report-reader"))
    monkeypatch.setattr(hmac, "compare_digest", counting_compare)
    configured = [bytes.fromhex(_digest(token)) for token in tokens]
    for token in (*tokens, "wrong"):
        compared.clear()
        client.get("/report", headers=_bearer(token))
        assert compared == configured


@pytest.mark.parametrize("value", [None, "", "  "])
def test_without_a_digest_every_request_is_refused_and_a_warning_names_the_variable(
    value, caplog
) -> None:
    with caplog.at_level(logging.WARNING, logger="cayu.server.bearer_token"):
        auth = _from_environment(value)

    [record] = caplog.records
    assert record.getMessage() == (
        f"{VARIABLE} holds no token digest, so no bearer token is accepted for 'report-reader'."
    )
    assert auth.token_count == 0
    client = _client(auth)
    assert client.get("/report").status_code == 401
    assert client.get("/report", headers=_bearer("")).status_code == 401
    assert client.get("/report", headers=_bearer(TOKEN)).status_code == 401


@pytest.mark.parametrize(
    ("value", "position"),
    [
        (TOKEN, "entry 1 of 1"),
        (f"{_digest(NEXT)},{TOKEN}", "entry 2 of 2"),
        (f"{_digest(NEXT)},", "entry 2 of 2"),
        (f",{_digest(NEXT)}", "entry 1 of 2"),
        (",", "entry 1 of 2"),
        (f"{_digest(NEXT)[:-1]}", "entry 1 of 1"),
        (f"sha256:{_digest(NEXT)}", "entry 1 of 1"),
        (f"{_digest(NEXT)}\n{_digest(TOKEN)}", "entry 1 of 1"),
        (f"{_digest(NEXT)[:-1]}\u0660", "entry 1 of 1"),
    ],
)
def test_a_malformed_digest_is_refused_at_start_by_position_only(value, position) -> None:
    with pytest.raises(AuthConfigurationError) as raised:
        _from_environment(value)

    message = str(raised.value)
    assert message == (
        f"{VARIABLE}: {position} is not a token digest. Give the SHA-256 of the token as 64 "
        "hexadecimal characters, not the token itself."
    )
    assert raised.value.__context__ is None


def test_a_repeated_digest_is_refused_whatever_its_case() -> None:
    with pytest.raises(AuthConfigurationError, match=r"entry 2 of 2 repeats") as raised:
        _from_environment(f"{_digest(TOKEN)},{_digest(TOKEN).upper()}")
    assert _digest(TOKEN) not in str(raised.value).lower()


@pytest.mark.parametrize("digests", [_digest(TOKEN), _digest(TOKEN).encode()])
def test_one_string_is_not_a_list_of_digests(digests) -> None:
    with pytest.raises(TypeError):
        BearerTokenAuth(digests, subject="report-reader")


def test_the_constructor_refuses_a_value_that_is_not_text() -> None:
    with pytest.raises(AuthConfigurationError, match="digests: entry 1 of 1"):
        BearerTokenAuth([bytes.fromhex(_digest(TOKEN))], subject="report-reader")  # ty: ignore


def test_a_blank_name_or_an_uncallable_fallback_is_refused() -> None:
    with pytest.raises(ValueError, match="subject"):
        BearerTokenAuth([_digest(TOKEN)], subject=" ")
    with pytest.raises(ValueError, match="fallback"):
        BearerTokenAuth([_digest(TOKEN)], subject="reader", fallback="basic")  # ty: ignore


def test_neither_the_token_nor_its_digest_is_kept_or_logged(caplog) -> None:
    with caplog.at_level(logging.DEBUG):
        auth = BearerTokenAuth([_digest(TOKEN)], subject="report-reader")
        client = _client(auth)
        bodies = [client.get("/report", headers=_bearer(t)).text for t in (TOKEN, f"{TOKEN}x")]

    assert repr(auth) == "BearerTokenAuth(subject='report-reader', tokens=1)"
    text = "\n".join([repr(vars(auth)), caplog.text, *bodies])
    assert TOKEN not in text
    assert _digest(TOKEN) not in text


def test_a_fallback_answers_every_request_without_a_configured_token() -> None:
    basic = BasicAuth(username=LOGIN[0], password=LOGIN[1])
    client = _client(_from_environment(_digest(TOKEN), fallback=basic))

    assert client.get("/report", headers=_bearer(TOKEN)).json()["subject"] == "report-reader"
    assert client.get("/report", auth=LOGIN).json()["subject"] == "operator"
    for headers in ({}, _bearer("wrong")):
        refused = client.get("/report", headers=headers)
        assert refused.status_code == 401
        assert refused.headers["www-authenticate"] == 'Basic realm="Cayu"'
    unset = _client(_from_environment(None, fallback=basic))
    assert unset.get("/report", headers=_bearer(TOKEN)).status_code == 401
    assert unset.get("/report", auth=LOGIN).status_code == 200


def test_the_cross_site_rule_holds_for_the_fallback_login_and_not_the_token() -> None:
    basic = BasicAuth(username=LOGIN[0], password=LOGIN[1])
    client = _client(_from_environment(_digest(TOKEN), fallback=basic))
    cross_site = {"Sec-Fetch-Site": "cross-site"}

    assert client.post("/report", headers=_bearer(TOKEN) | cross_site).status_code == 200
    assert client.post("/report", headers=cross_site, auth=LOGIN).status_code == 403


def test_as_the_servers_auth_the_token_is_an_operator_login() -> None:
    """The docs say so: nothing here makes a token read-only on Cayu's own routes."""

    auth = BearerTokenAuth([_digest(TOKEN)], subject="report-reader")
    client = TestClient(create_server(CayuApp(), config=ServerConfig.protected(auth)))

    assert client.get("/api/sessions").status_code == 401
    assert client.get("/api/sessions", headers=_bearer("wrong")).status_code == 401
    assert client.get("/api/sessions", headers=_bearer(TOKEN)).status_code == 200
    write = "/api/sessions/missing/interrupt"
    assert client.post(write, json={}).status_code == 401
    assert client.post(write, json={}, headers=_bearer(TOKEN)).status_code not in (401, 403)


# Behind a sign-in proxy. `Depends(auth)` in the tests above has no role rules.
OUTER = "fake-outer-token"


@pytest.fixture(scope="module")
def proxy():
    return DevelopmentIdentityProxy()


def _proxy_auth(proxy, **options) -> ProxyIdentityAuth:
    return ProxyIdentityAuth(
        issuer=proxy.issuer,
        audience=proxy.audience,
        signing_keys=proxy.signing_keys(),
        **options,
    )


def _composition(shape: str, proxy, role: str = "member"):
    options = {"subject": "monitor", "claims": {"role": role}}
    if shape == "direct":
        return _proxy_auth(proxy)
    if shape == "wrapped":
        return BearerTokenAuth([_digest(TOKEN)], **options, fallback=_proxy_auth(proxy))
    if shape == "nested":
        inner = BearerTokenAuth([_digest(TOKEN)], **options, fallback=_proxy_auth(proxy))
        return BearerTokenAuth(
            [_digest(OUTER)], subject="outer", claims={"role": "admin"}, fallback=inner
        )
    assert shape == "proxy-first"
    return _proxy_auth(proxy, fallback=BearerTokenAuth([_digest(TOKEN)], **options))


# What each role gets: list sessions, change one, `/app`'s full access, the dashboard, dismiss a
# recovery item, list grants, read a flag's replaced text, an own route's person, and its context.
_FULL = (200, 404, True, 200, 404, 200, True, ("admin", True), 200)
_DEVELOPER = (*_FULL[:7], ("developer", True), 200)
_MEMBER = (200, 403, False, 200, 403, 403, False, ("member", False), 200)
_NOBODY = (401,) * 9


@pytest.mark.parametrize("shape", ["direct", "wrapped", "nested", "proxy-first"])
def test_every_place_with_a_role_rule_agrees_on_each_caller(shape, proxy, tmp_path) -> None:
    auth = _composition(shape, proxy)
    harness = Harness(tmp_path, turns=[])

    async def reads(principal, grant) -> bool:
        return True

    grants = TestClient(
        create_server(
            harness.app,
            config=ServerConfig.protected(auth),
            tool_authorization_grants=ToolAuthorizationGrantServer(
                harness.service, authorize_read=reads
            ),
        )
    )
    notices = InMemoryNoticeStore()
    server = create_server(
        CayuApp(
            knowledge_store=InMemoryKnowledgeStore(access_scope=_SCOPE),
            knowledge_access_scope=_SCOPE,
            notice_store=notices,
            enable_logging=False,
        ),
        config=ServerConfig.protected(auth),
    )
    # `cayu serve` gives a project's router function the auth adapted like this.
    adapted = server_auth_dependency(auth)
    person = Depends(operator_person_dependency(adapted))
    context = Depends(operator_context_dependency(adapted))
    own = FastAPI()

    @own.get("/me")
    async def me(caller=person) -> tuple[str, bool]:
        return caller.role, caller.may_change

    @own.get("/who")
    async def who(caller: AuthContext = context) -> str:
        return caller.subject

    routes = TestClient(own)
    client = TestClient(server)
    admin = proxy.headers("ada", role="admin")
    added = client.post(
        "/api/knowledge", headers=admin, json={"text": "Old window: 30 days.", "title": "Returns"}
    )
    entry = added.json()["entry_id"]
    _flag(notices, entry, 1, "expired", "Out of date")
    revised = client.post(
        f"/api/knowledge/{entry}/revise",
        headers=admin,
        json={"text": "Window: 60 days.", "expected_revision": 1},
    )
    assert revised.status_code == 200, revised.text
    recovery = _session_item_id(_SessionLocator("recovery", "missing", 1, "attention"))

    def seen(headers: dict[str, str]) -> tuple[object, ...]:
        app = client.get("/api/app", headers=headers)
        flags = client.get(f"/api/knowledge/{entry}/flags", headers=headers)
        mine = routes.get("/me", headers=headers)
        past = flags.status_code
        if past == 200:
            [old] = [view for view in flags.json()["revisions"] if view["revision"] == 1]
            past = old["text"] is not None
        return (
            client.get("/api/sessions", headers=headers).status_code,
            client.post("/api/sessions/missing/interrupt", headers=headers, json={}).status_code,
            app.json()["full_access"] if app.status_code == 200 else app.status_code,
            client.get("/cayu/", headers=headers).status_code,
            client.post(
                f"/api/inbox/{recovery}/settle",
                headers=headers,
                json={"decision": "dismiss", "reason": "Run ended."},
            ).status_code,
            grants.get("/api/tool-authorization-grants", headers=headers).status_code,
            past,
            tuple(mine.json()) if mine.status_code == 200 else mine.status_code,
            routes.get("/who", headers=headers).status_code,
        )

    assert seen(proxy.headers("ada", role="admin")) == _FULL
    assert seen(proxy.headers("dana", role="developer")) == _DEVELOPER
    assert seen(proxy.headers("grace", role="member")) == _MEMBER
    # A role the proxy doesn't accept is no sign-in at all.
    unknown = {proxy.header: _viewer_token(proxy)}
    assert seen(unknown) == _NOBODY
    assert seen({}) == _NOBODY
    assert seen(_bearer("wrong")) == _NOBODY
    # The token: its own role when it wraps the proxy, the proxy's `fallback_role` behind it.
    expected = {"direct": _NOBODY, "proxy-first": _FULL}.get(shape, _MEMBER)
    assert seen(_bearer(TOKEN)) == expected
    assert seen(_bearer(OUTER)) == (_FULL if shape == "nested" else _NOBODY)


def _viewer_token(proxy) -> str:
    import jwt

    claims = jwt.decode(proxy.token("vic", role="member"), options={"verify_signature": False})
    return jwt.encode(
        {**claims, "role": "viewer"},
        proxy._key,
        algorithm="ES256",
        headers={"kid": proxy._kid, "typ": "cayu-proxy-identity+jwt"},
    )


@pytest.mark.parametrize("claims", [None, {"role": "viewer"}, {"team": "ops"}])
def test_over_role_rules_a_token_without_a_known_role_is_refused_at_start(claims, proxy) -> None:
    people = _proxy_auth(proxy)
    inner = BearerTokenAuth(
        [_digest(TOKEN)], subject="monitor", claims={"role": "member"}, fallback=people
    )
    for fallback in (people, inner, server_auth_dependency(people)):
        with pytest.raises(AuthConfigurationError, match="admin, developer, member"):
            BearerTokenAuth([_digest(OUTER)], subject="outer", claims=claims, fallback=fallback)
        with pytest.raises(AuthConfigurationError, match="operator_context_dependency"):
            _from_environment(None, claims=claims, fallback=fallback)


def test_operator_context_dependency_is_a_fallback_that_needs_no_role(proxy) -> None:
    auth = _from_environment(
        _digest(TOKEN), fallback=operator_context_dependency(_proxy_auth(proxy))
    )
    client = _client(auth)

    assert client.get("/report", headers=_bearer(TOKEN)).json()["claims"] == {}
    member = client.get("/report", headers=proxy.headers("grace", role="member"))
    assert member.json()["subject"] == "grace"
    assert client.get("/report").status_code == 401
