from __future__ import annotations

import pytest

from cayu.egress import BrowserEgressPolicy, EgressRequest, HttpEgressPolicy


def _request(method: str, path: str, *, host: str = "api.stripe.com") -> EgressRequest:
    return EgressRequest(method=method, host=host, path=path)


def test_http_policy_allows_configured_host_method_and_path() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.example.com"],
        allowed_endpoints=[("POST", "/v1/widgets")],
    )

    result = policy.authorize(_request("POST", "/v1/widgets", host="api.example.com"))

    assert result.allowed is True
    assert result.metadata["policy"] == "provider-example"


def test_http_policy_denies_foreign_destination() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.example.com"],
        allowed_endpoints=[("POST", "/v1/widgets")],
    )

    result = policy.authorize(_request("POST", "/v1/widgets", host="evil.example.com"))

    assert result.allowed is False
    assert "not allowed" in (result.reason or "")


def test_http_policy_denies_unlisted_endpoint() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.example.com"],
        allowed_endpoints=[("POST", "/v1/widgets")],
    )

    result = policy.authorize(_request("POST", "/v1/other", host="api.example.com"))

    assert result.allowed is False
    assert "allowlist" in (result.reason or "")


def test_http_policy_denies_wrong_method_on_allowed_path() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.example.com"],
        allowed_endpoints=[("POST", "/v1/widgets")],
    )

    result = policy.authorize(_request("DELETE", "/v1/widgets", host="api.example.com"))

    assert result.allowed is False


def test_http_policy_denied_prefix_wins_over_allowlist() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.example.com"],
        allowed_endpoints=[("POST", "/v1/widgets"), ("POST", "/v1/admin")],
        denied_prefixes=["/v1/admin"],
    )

    result = policy.authorize(_request("POST", "/v1/admin", host="api.example.com"))

    assert result.allowed is False
    assert "explicitly denied" in (result.reason or "")


def test_http_policy_denied_prefix_matches_child_routes() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.example.com"],
        allowed_endpoints=[("POST", "/v1/widgets")],
        denied_prefixes=["/v1/admin"],
    )

    result = policy.authorize(_request("POST", "/v1/admin/key", host="api.example.com"))

    assert result.allowed is False
    assert "explicitly denied" in (result.reason or "")


def test_http_policy_root_denied_prefix_denies_all_paths_even_if_allowed() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.example.com"],
        allowed_endpoints=[("POST", "/v1/widgets")],
        denied_prefixes=["/"],
    )

    result = policy.authorize(_request("POST", "/v1/widgets", host="api.example.com"))

    assert result.allowed is False
    assert "explicitly denied" in (result.reason or "")


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (
            {"name": "bad", "allowed_hosts": [], "allowed_endpoints": [("POST", "/v1/widgets")]},
            "allowed host",
        ),
        (
            {"name": "bad", "allowed_hosts": ["api.example.com"], "allowed_endpoints": []},
            "allowed endpoint or allowed path prefix",
        ),
        (
            {"name": "bad", "allowed_hosts": ["api.example.com"]},
            "allowed endpoint or allowed path prefix",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["api.example.com"],
                "allowed_path_prefixes": [("GET", "relative")],
            },
            "start with",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["api.example.com"],
                "allowed_path_prefixes": ["/v1"],
            },
            "pairs",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["api.example.com"],
                "allowed_path_prefixes": [("GET", "/v1/../admin")],
            },
            "dot path segment",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["api.example.com"],
                "allowed_path_prefixes": [("GET", "/v1/%61dmin")],
            },
            "decoded canonical",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["api.example.com"],
                "allowed_endpoints": [("POST", "relative")],
            },
            "start with",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["api.example.com"],
                "allowed_endpoints": [("POST", "/v1/widgets")],
                "denied_prefixes": ["relative"],
            },
            "start with",
        ),
    ],
)
def test_http_policy_rejects_invalid_configuration(kwargs, match: str) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        HttpEgressPolicy(**kwargs)


def test_http_policy_does_not_interpret_provider_body_semantics() -> None:
    policy = HttpEgressPolicy(
        name="provider-example",
        allowed_hosts=["api.provider.test"],
        allowed_endpoints=[("POST", "/v1/orders")],
    )
    request = EgressRequest(
        method="POST",
        host="api.provider.test",
        path="/v1/orders",
        body=b"plan_id=provider_owned_plan_123",
        content_type="application/x-www-form-urlencoded",
    )

    result = policy.authorize(request)

    assert result.allowed is True


def _prefix_policy(**kwargs) -> HttpEgressPolicy:
    return HttpEgressPolicy(
        name="index",
        allowed_hosts=["pkgs.example.com"],
        allowed_path_prefixes=kwargs.pop("allowed_path_prefixes", [("GET", "/simple")]),
        **kwargs,
    )


@pytest.mark.parametrize("path", ["/simple", "/simple/", "/simple/pkg/", "/simple/pkg/a%20b"])
def test_http_policy_prefix_admits_paths_beneath_it(path: str) -> None:
    policy = _prefix_policy()

    result = policy.authorize(_request("GET", path, host="pkgs.example.com"))

    assert result.allowed is True
    assert result.metadata["policy"] == "index"


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/simplex"),
        ("GET", "/simple-pkg/"),
        ("GET", "/other/simple/"),
        ("POST", "/simple/pkg/"),
        ("HEAD", "/simple/pkg/"),
    ],
)
def test_http_policy_prefix_matches_on_segment_boundary_and_method(method: str, path: str) -> None:
    policy = _prefix_policy()

    result = policy.authorize(_request(method, path, host="pkgs.example.com"))

    assert result.allowed is False
    assert "allowlist" in (result.reason or "")


def test_http_policy_trailing_slash_prefix_is_the_same_prefix() -> None:
    policy = _prefix_policy(allowed_path_prefixes=[("get", "/simple/")])

    assert policy.allowed_path_prefixes == frozenset({("GET", "/simple")})
    assert policy.authorize(_request("GET", "/simple/pkg/", host="pkgs.example.com")).allowed


def test_http_policy_root_prefix_admits_every_path_for_its_method() -> None:
    policy = _prefix_policy(allowed_path_prefixes=[("POST", "/")])

    assert policy.authorize(_request("POST", "/", host="pkgs.example.com")).allowed
    assert policy.authorize(_request("POST", "/a/b?c", host="pkgs.example.com")).allowed
    assert not policy.authorize(_request("GET", "/", host="pkgs.example.com")).allowed


@pytest.mark.parametrize(
    "path",
    [
        "/simple/../admin",
        "/simple/./pkg",
        "/simple/%2e%2e/admin",
        "/simple/%2E%2E/admin",
        "/simple/..%2Fadmin",
        "/simple/..;/admin",
        "/simple/pkg;x=1/",
        "/simple/pkg%3b/",
        "/simple//pkg/",
        "/simple/%252e%252e/admin",
        "/simple/..\\admin",
    ],
)
def test_http_policy_prefix_refuses_ambiguous_path_spellings(path: str) -> None:
    policy = _prefix_policy()

    result = policy.authorize(_request("GET", path, host="pkgs.example.com"))

    assert result.allowed is False


def test_http_policy_prefix_refuses_an_encoded_path_that_decodes_elsewhere() -> None:
    policy = _prefix_policy(allowed_path_prefixes=[("GET", "/")], denied_prefixes=["/admin"])

    assert not policy.authorize(_request("GET", "/admin/keys", host="pkgs.example.com")).allowed
    assert not policy.authorize(_request("GET", "/%61dmin/keys", host="pkgs.example.com")).allowed
    for path in ("/admin;/keys", "/admin;x=1/keys", "/admin%3b/keys", "/public//admin/keys"):
        assert not policy.authorize(_request("GET", path, host="pkgs.example.com")).allowed
    assert policy.authorize(_request("GET", "/public/keys", host="pkgs.example.com")).allowed


def test_http_policy_denied_prefix_wins_over_allowed_prefix() -> None:
    policy = _prefix_policy(denied_prefixes=["/simple/private"])

    denied = policy.authorize(_request("GET", "/simple/private/pkg/", host="pkgs.example.com"))

    assert denied.allowed is False
    assert "explicitly denied" in (denied.reason or "")
    assert policy.authorize(_request("GET", "/simple/privates/", host="pkgs.example.com")).allowed


def test_http_policy_combines_exact_endpoints_and_prefixes() -> None:
    policy = _prefix_policy(
        allowed_endpoints=[("POST", "/search")],
        allowed_path_prefixes=[("GET", "/simple"), ("HEAD", "/simple")],
    )

    assert policy.authorize(_request("POST", "/search", host="pkgs.example.com")).allowed
    assert not policy.authorize(_request("POST", "/search/x", host="pkgs.example.com")).allowed
    assert policy.authorize(_request("HEAD", "/simple/pkg/", host="pkgs.example.com")).allowed


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_browser_policy_allows_read_only_requests_beneath_configured_prefix(
    method: str,
) -> None:
    policy = BrowserEgressPolicy(
        name="public-docs",
        allowed_hosts=["Docs.Example.COM."],
        allowed_path_prefixes=["/guides/"],
    )

    result = policy.authorize(_request(method, "/guides/install", host="docs.example.com"))

    assert result.allowed is True
    assert result.metadata == {"policy": "public-docs"}


@pytest.mark.parametrize(
    ("method", "host", "path", "reason"),
    [
        ("GET", "other.example.com", "/guides/install", "not allowed"),
        ("POST", "docs.example.com", "/guides/install", "Method"),
        ("GET", "docs.example.com", "/other/install", "outside"),
        ("GET", "docs.example.com", "/guides/private/key", "explicitly denied"),
    ],
)
def test_browser_policy_denies_unadmitted_web_request(
    method: str,
    host: str,
    path: str,
    reason: str,
) -> None:
    policy = BrowserEgressPolicy(
        name="public-docs",
        allowed_hosts=["docs.example.com"],
        allowed_path_prefixes=["/guides"],
        denied_prefixes=["/guides/private"],
    )

    result = policy.authorize(_request(method, path, host=host))

    assert result.allowed is False
    assert reason in (result.reason or "")


def test_browser_policy_root_prefix_allows_all_paths_on_configured_hosts_only() -> None:
    policy = BrowserEgressPolicy(
        name="public-site",
        allowed_hosts=["www.example.com"],
    )

    assert policy.authorize(_request("GET", "/anything", host="www.example.com")).allowed
    assert not policy.authorize(_request("GET", "/anything", host="cdn.example.com")).allowed


def test_browser_policy_denies_get_request_bodies() -> None:
    policy = BrowserEgressPolicy(
        name="public-site",
        allowed_hosts=["www.example.com"],
    )
    request = EgressRequest(
        method="GET",
        host="www.example.com",
        path="/anything",
        body=b"unexpected mutation input",
    )

    result = policy.authorize(request)

    assert result.allowed is False
    assert "bodies" in (result.reason or "")


@pytest.mark.parametrize(
    "path",
    [
        "/guides/%70rivate/key",
        "/guides/%2e%2e/private",
        "/guides/%252e%252e/private",
        "/guides//private/key",
        "/guides/%2Fprivate/key",
        "/guides\\private",
        "/guides/private;ignored",
        "/guides/private%3Bignored",
        "/guides/..;/admin",
        "/guides/%2e%2e%3b/admin",
        "/guides/%",
    ],
)
def test_browser_policy_denies_ambiguous_path_spellings(path: str) -> None:
    policy = BrowserEgressPolicy(
        name="public-docs",
        allowed_hosts=["docs.example.com"],
        allowed_path_prefixes=["/guides"],
        denied_prefixes=["/guides/private"],
    )

    result = policy.authorize(_request("GET", path, host="docs.example.com"))

    assert result.allowed is False


def test_browser_policy_matches_percent_decoded_path() -> None:
    policy = BrowserEgressPolicy(
        name="public-docs",
        allowed_hosts=["docs.example.com"],
        allowed_path_prefixes=["/product guides"],
    )

    result = policy.authorize(_request("GET", "/product%20guides/install", host="docs.example.com"))

    assert result.allowed is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"name": "bad", "allowed_hosts": []},
            "allowed host",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "allowed_path_prefixes": [],
            },
            "allowed path prefix",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "allowed_path_prefixes": ["relative"],
            },
            "start with",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "denied_prefixes": ["relative"],
            },
            "start with",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "allowed_path_prefixes": ["/guides/%252e%252e"],
            },
            "ambiguous",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "allowed_path_prefixes": ["//"],
            },
            "ambiguous",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "denied_prefixes": ["/guides//private"],
            },
            "ambiguous",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "allowed_path_prefixes": ["/product%20guides"],
            },
            "canonical",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "allowed_path_prefixes": ["/guides;audience=public"],
            },
            "ambiguous",
        ),
        (
            {
                "name": "bad",
                "allowed_hosts": ["docs.example.com"],
                "denied_prefixes": ["/guides/private%3Bignored"],
            },
            "ambiguous",
        ),
    ],
)
def test_browser_policy_rejects_invalid_configuration(kwargs, match: str) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        BrowserEgressPolicy(**kwargs)
