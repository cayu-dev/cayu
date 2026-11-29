"""`cayu cloud agent call`: an Agent's own routes, called as the person signed in to Cloud."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import _cloud_agent_call, main

cloud = _cloud

_AGENTS = {"items": [{"id": "my-agent", "name": "My agent"}]}
_LIST = ("GET", "/v1/applications?lifecycle=all")
_OPEN = ("POST", "/v1/applications/my-agent/sign-in/session")
_HOST = "my-agent.agents.example"
_SESSION = "s" * 43
_COOKIE = f"__Host-cayu-agent-session={_SESSION}"


def _opened(**changes: object) -> dict[str, object]:
    return {
        "url": f"https://{_HOST}",
        "cookie": "__Host-cayu-agent-session",
        "session": _SESSION,
        "sign_out_url": f"https://{_HOST}/.cayu/sign-out",
        "expires_at": 1792000000,
        "role": "developer",
        **changes,
    }


def _at_agent(answer: httpx.Response):
    def respond(request: httpx.Request) -> httpx.Response:
        # Only the Agent's own address ever gets the session, and never Cloud's credential.
        assert request.url.host == _HOST
        assert request.url.scheme == "https"
        assert request.headers["cookie"] == _COOKIE
        assert "authorization" not in request.headers
        assert "sec-fetch-site" not in request.headers
        return answer

    return respond


def _routes(answer: httpx.Response, **extra) -> dict:
    return {
        _LIST: httpx.Response(200, json=_AGENTS),
        _OPEN: httpx.Response(200, json=_opened()),
        ("POST", "/app/runs/7/retry"): _at_agent(answer),
        ("POST", "/.cayu/sign-out"): _at_agent(httpx.Response(200, text="Signed out")),
        **extra,
    }


def _call(*arguments: str) -> int:
    return main(["cloud", "agent", "call", "--application", "My agent", "POST", *arguments])


def test_a_call_carries_the_persons_sign_in_and_prints_the_agents_answer(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_routes(httpx.Response(202, json={"run": 7, "state": "queued"})))

    assert _call("/app/runs/7/retry", "--json", '{"reason": "rerun"}') == 0

    assert json.loads(capsys.readouterr().out) == {"run": 7, "state": "queued"}
    opened, called, ended = (request for request in fake.requests if request.method == "POST")
    # The session comes from Cloud with the person's login, and nothing else is sent there.
    assert opened.headers["authorization"] == "Bearer login-token"
    assert opened.url.host == "cloud.example"
    assert called.url.path == "/app/runs/7/retry"
    assert json.loads(called.content) == {"reason": "rerun"}
    assert called.headers["content-type"] == "application/json"
    # It is ended at the router once the Agent has answered.
    assert ended.url.path == "/.cayu/sign-out"


def test_the_envelope_says_the_status_and_the_persons_role(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_routes(httpx.Response(200, json={"ok": True})))

    assert _call("/app/runs/7/retry", "--envelope") == 0

    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is True
    assert output["operation"] == "agent.call"
    assert output["role"] == "developer"
    assert output["result"] == {
        "status": 200,
        "content_type": "application/json",
        "json": {"ok": True},
    }
    assert _SESSION not in json.dumps(output)


def test_a_refusal_from_the_agent_exits_1_and_still_ends_the_session(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_routes(httpx.Response(403, json={"detail": "Your role can't change this."})))

    assert _call("/app/runs/7/retry") == 1

    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"detail": "Your role can't change this."}
    assert "answered HTTP 403" in captured.err
    assert fake.requests[-1].url.path == "/.cayu/sign-out"


def test_the_session_ends_even_when_the_agent_cant_be_reached(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    fake = cloud({**_routes(httpx.Response(200)), ("POST", "/app/runs/7/retry"): unreachable})

    assert _call("/app/runs/7/retry") == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"]["category"] == "agent_unreachable"
    assert fake.requests[-1].url.path == "/.cayu/sign-out"


@pytest.mark.parametrize(
    ("answer", "category"),
    [
        (httpx.Response(404, json={"detail": "Not Found"}), "agent_call_unsupported"),
        (
            httpx.Response(
                409,
                json={
                    "detail": {
                        "code": "agent_sign_in_required",
                        "message": "This Agent uses its own sign-in.",
                    }
                },
            ),
            "api_request_rejected",
        ),
        (
            httpx.Response(
                403,
                json={"detail": {"code": "person_required", "message": "Only a person."}},
            ),
            "api_request_rejected",
        ),
    ],
    ids=["older-cloud", "own-sign-in", "api-key"],
)
def test_cloud_refusing_the_sign_in_sends_nothing_to_the_agent(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response, category: str
) -> None:
    fake = cloud({**_routes(httpx.Response(200)), _OPEN: answer})

    assert _call("/app/runs/7/retry") == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"]["category"] == category
    if category == "api_request_rejected":
        assert output["error"]["message"] in _cloud_agent_call._SIGN_IN_REFUSALS.values()
    assert all(request.url.host == "cloud.example" for request in fake.requests)


@pytest.mark.parametrize(
    "changes",
    [
        {"url": f"http://{_HOST}"},
        {"url": f"https://{_HOST}/elsewhere"},
        {"url": f"https://user@{_HOST}"},
        {"sign_out_url": "https://attacker.example/.cayu/sign-out"},
        {"cookie": "session"},
        {"session": "short"},
        {"session": "s" * 40 + "\r\nX: y"},
    ],
)
def test_an_unusable_sign_in_answer_is_never_sent_anywhere(
    cloud, capsys: pytest.CaptureFixture[str], changes: dict[str, object]
) -> None:
    fake = cloud(
        {**_routes(httpx.Response(200)), _OPEN: httpx.Response(200, json=_opened(**changes))}
    )

    assert _call("/app/runs/7/retry") == 2

    assert json.loads(capsys.readouterr().out)["error"]["category"] == "api_response_invalid"
    assert all(request.url.host == "cloud.example" for request in fake.requests)


def test_a_redirect_to_sign_in_is_refused_rather_than_followed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        _routes(httpx.Response(303, headers={"location": "https://portal.example/agent-sign-in"}))
    )

    assert _call("/app/runs/7/retry") == 2

    assert json.loads(capsys.readouterr().out)["error"]["category"] == "agent_call_not_signed_in"


@pytest.mark.parametrize(
    "path",
    [
        "app/runs",
        "//attacker.example/app",
        "https://attacker.example/app",
        "/app/../cayu/api",
        "/app/%2e%2e/cayu",
        "/.cayu/sign-out",
        "/.cayu",
        "/%2Ecayu/sign-out",
        "/app/runs#fragment",
        "/app/a b",
    ],
)
def test_only_a_path_on_the_agents_own_routes_is_called(
    cloud, capsys: pytest.CaptureFixture[str], path: str
) -> None:
    fake = cloud(_routes(httpx.Response(200)))

    assert main(["cloud", "agent", "call", "--application", "my-agent", "GET", path]) == 2

    assert "argument PATH" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert fake.requests == []


def test_a_body_is_json_from_the_flag_or_a_file(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud(_routes(httpx.Response(204)))
    body = tmp_path / "body.json"
    body.write_text('{"reason": "from a file"}')

    assert _call("/app/runs/7/retry", "--json", f"@{body}") == 0
    called = next(request for request in fake.requests if request.url.path.startswith("/app"))
    assert json.loads(called.content) == {"reason": "from a file"}

    assert _call("/app/runs/7/retry", "--json", "{not json") == 2
    assert "isn't JSON" in json.loads(capsys.readouterr().out.splitlines()[-1])["error"]["message"]
    assert (
        main(
            [
                "cloud",
                "agent",
                "call",
                "--application",
                "my-agent",
                "GET",
                "/app/runs",
                "--json",
                "{}",
            ]
        )
        == 2
    )


def test_the_calls_timeout_leaves_the_cloud_api_timeout_alone() -> None:
    from cayu.cli.cloud import _build_parser

    parsed = _build_parser().parse_args(
        ["--timeout-seconds", "5", "agent", "call", "--application", "x", "GET", "/app"]
    )
    assert (parsed.timeout_seconds, parsed.call_timeout_seconds) == (5.0, 60.0)
    parsed = _build_parser().parse_args(
        ["agent", "call", "--application", "x", "GET", "/app", "--timeout-seconds", "9"]
    )
    assert (parsed.timeout_seconds, parsed.call_timeout_seconds) == (30.0, 9.0)
