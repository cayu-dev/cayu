"""`cayu cloud agent routes`: the routes an Agent serves of its own, read as the person."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import main

if TYPE_CHECKING:
    import pytest

cloud = _cloud

_AGENTS = {"items": [{"id": "my-agent", "name": "My agent"}]}
_HOST = "my-agent.agents.example"
_SESSION = "s" * 43
_COOKIE = f"__Host-cayu-agent-session={_SESSION}"
_DOCUMENT = {
    "openapi": "3.1.0",
    "info": {"title": "My agent", "version": "0.1.0"},
    "paths": {
        "/app/runs": {"get": {"summary": "List runs"}},
        "/app/runs/{run_id}/retry": {
            "post": {"summary": "Retry a run", "parameters": [{"name": "run_id", "in": "path"}]}
        },
        "/app/whoami": {"get": {}, "parameters": []},
    },
}


def _at_agent(answer: httpx.Response):
    def respond(request: httpx.Request) -> httpx.Response:
        # Only the Agent's own address gets the session, and never Cloud's credential.
        assert request.url.host == _HOST
        assert request.headers["cookie"] == _COOKIE
        assert "authorization" not in request.headers
        return answer

    return respond


def _served(described: httpx.Response) -> dict:
    return {
        ("GET", "/v1/applications?lifecycle=all"): httpx.Response(200, json=_AGENTS),
        ("POST", "/v1/applications/my-agent/sign-in/session"): httpx.Response(
            200,
            json={
                "url": f"https://{_HOST}",
                "cookie": "__Host-cayu-agent-session",
                "session": _SESSION,
                "sign_out_url": f"https://{_HOST}/.cayu/sign-out",
                "expires_at": 1792000000,
                "role": "member",
            },
        ),
        ("GET", "/v1/applications/my-agent/service"): httpx.Response(
            200, json={"status": "running", "cayu_url": f"https://{_HOST}/"}
        ),
        ("GET", "/api/project-routes"): _at_agent(described),
        ("POST", "/.cayu/sign-out"): _at_agent(httpx.Response(200, text="Signed out")),
    }


def _routes(*arguments: str) -> int:
    return main(["cloud", "agent", "routes", "--application", "My agent", *arguments])


def test_routes_lists_each_route_with_its_access_and_summary(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_served(httpx.Response(200, json=_DOCUMENT)))

    assert _routes() == 0

    assert capsys.readouterr().out.splitlines() == [
        "METHOD  PATH                      ACCESS  SUMMARY",
        "GET     /app/runs                 read    List runs",
        "POST    /app/runs/{run_id}/retry  write   Retry a run",
        "GET     /app/whoami               read    -",
    ]
    # The sign-in is ended once the Agent has answered.
    assert fake.requests[-1].url.path == "/.cayu/sign-out"


def test_json_carries_the_agents_whole_document(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(_served(httpx.Response(200, json=_DOCUMENT)))

    assert _routes("--json") == 0

    output = json.loads(capsys.readouterr().out)
    assert output["operation"] == "agent.routes"
    assert output["role"] == "member"
    assert output["result"]["openapi"] == _DOCUMENT
    assert output["result"]["routes"][1] == {
        "method": "POST",
        "path": "/app/runs/{run_id}/retry",
        "access": "write",
        "summary": "Retry a run",
    }


def test_an_agent_with_no_routes_of_its_own_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_served(httpx.Response(200, json={**_DOCUMENT, "paths": {}})))

    assert _routes() == 0

    assert capsys.readouterr().out == "my-agent serves no routes of its own.\n"


def test_an_agent_whose_cayu_does_not_describe_routes_is_named_and_the_sign_in_ends(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_served(httpx.Response(404, json={"detail": "Not Found"})))

    assert _routes() == 2

    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "not_served"
    assert error["message"] == (
        "The Agent doesn't describe its routes: its Cayu is older than this CLI, or its web "
        "process doesn't serve Cayu's API. Deploy it on a Cayu that serves "
        "GET /api/project-routes."
    )
    assert fake.requests[-1].url.path == "/.cayu/sign-out"


def test_an_answer_that_is_not_a_description_is_refused(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_served(httpx.Response(200, json={"paths": []})))

    assert _routes() == 2

    assert json.loads(capsys.readouterr().out)["error"]["category"] == "api_response_invalid"


def test_an_agent_on_its_own_sign_in_is_read_with_the_operator_login(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    def as_operator(request: httpx.Request) -> httpx.Response:
        assert request.url.host == _HOST
        assert request.headers["authorization"].startswith("Basic ")
        assert "cookie" not in request.headers
        return httpx.Response(200, json=_DOCUMENT)

    fake = cloud(
        {
            **_served(httpx.Response(500)),
            ("POST", "/v1/applications/my-agent/sign-in/session"): httpx.Response(
                409, json={"detail": {"code": "agent_sign_in_required"}}
            ),
            ("GET", "/v1/applications/my-agent/operator-credentials"): httpx.Response(
                200,
                json={
                    "username": "operator",
                    "password": "p" * 32,
                    "env": {"username": "OPERATOR_USERNAME", "password": "OPERATOR_PASSWORD"},
                },
            ),
            ("GET", "/api/project-routes"): as_operator,
        }
    )

    assert _routes("--json") == 0

    output = json.loads(capsys.readouterr().out)
    assert output["role"] is None
    assert len(output["result"]["routes"]) == 3
    assert all(request.url.path != "/.cayu/sign-out" for request in fake.requests)


def test_a_person_cloud_refuses_on_the_agent_is_not_read_as_the_operator(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            **_served(httpx.Response(200, json=_DOCUMENT)),
            ("POST", "/v1/applications/my-agent/sign-in/session"): httpx.Response(
                403, json={"detail": {"code": "agent_not_yours"}}
            ),
        }
    )

    assert _routes() == 2

    assert json.loads(capsys.readouterr().out)["error"]["message"] == (
        "You aren't one of this Agent's people, so you can't sign in to it."
    )
    assert all(request.url.host == "cloud.example" for request in fake.requests)
