"""`cayu cloud reach list|end` over Cloud's reach-grant list and fork controller route."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_GRANTS = "/v1/organization/reach-grants"
_CONTROLLER = "/v1/applications/example-agent/fork-controller"
_AGENTS = [
    {"id": "example-agent", "name": "Example agent", "lifecycle": "active"},
    {"id": "month-end-close", "name": "Month-end close", "lifecycle": "active"},
]


def _controller(**changes: object) -> dict[str, Any]:
    return {
        "agents": ["close"],
        "allow_model_runs": False,
        "caller": None,
        "fork_budget": None,
        "granted_at": None,
        "granted_by": None,
        "host_tools": [],
        "mode": "observe",
        "name": "auditor",
        "subject": "fork-controller:auditor",
        **changes,
    }


def _compass_grant() -> dict[str, Any]:
    return {
        "application_id": "month-end-close",
        "application_name": "Month-end close",
        "kind": "compass",
        "caller_name": "Compass",
        "fork_controller": _controller(
            name="compass",
            subject="fork-controller:compass",
            caller="example-compass",
            allow_model_runs=True,
            fork_budget={
                "usd": "2.50",
                "reservation_input_tokens": 20000,
                "reservation_output_tokens": 4000,
            },
            granted_at="2026-11-30T14:00:00Z",
            granted_by="user:user_admin",
        ),
        "end": {"method": "DELETE", "path": "/v1/compass/agents/month-end-close"},
    }


def _general_grant() -> dict[str, Any]:
    return {
        "application_id": "example-agent",
        "application_name": "Example agent",
        "kind": "general",
        "caller_name": None,
        "fork_controller": _controller(
            agents=["ledger"],
            host_tools=["lookup_ledger"],
            granted_at="2026-11-29T09:30:00Z",
            granted_by="user:user_dev",
        ),
        "end": {"method": "DELETE", "path": _CONTROLLER},
    }


def _refusal(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


_Answer = httpx.Response | Callable[[httpx.Request], httpx.Response]


class _Cloud:
    def __init__(self, routes: dict[tuple[str, str], _Answer]) -> None:
        self.routes = {
            ("GET", "/v1/applications"): httpx.Response(200, json={"items": _AGENTS}),
            **routes,
        }
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes.get((request.method, request.url.path))
        if answer is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return answer if isinstance(answer, httpx.Response) else answer(request)

    def changes(self) -> list[tuple[str, str]]:
        return [
            (request.method, request.url.path)
            for request in self.requests
            if request.method != "GET"
        ]


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str], _Answer]], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_ORGANIZATION", raising=False)

    def install(routes: dict[tuple[str, str], _Answer]) -> _Cloud:
        fake = _Cloud(routes)
        real_client = httpx.Client
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        return fake

    return install


def _json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "reach", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "reach", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_list_prints_each_grant_and_the_command_that_ends_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _GRANTS): httpx.Response(
                200, json={"items": [_general_grant(), _compass_grant()]}
            )
        }
    )

    code, out, err = _text(["list"], capsys)

    assert code == 0
    assert out.splitlines() == [
        "example-agent (Example agent): grant",
        "  Caller:     not known to Cayu Cloud",
        "  Controller: auditor",
        "  Reads:      ledger",
        "  Mode:       observe",
        "  Host tools: lookup_ledger",
        "  Model runs: not allowed",
        "  Granted:    2026-11-29T09:30:00Z by user:user_dev",
        "  End with:   cayu cloud reach end --application example-agent",
        "",
        "month-end-close (Month-end close): Compass enrollment",
        "  Caller:     example-compass (Compass)",
        "  Controller: compass",
        "  Reads:      close",
        "  Mode:       observe",
        "  Host tools: none",
        "  Model runs: allowed, up to $2.50 a fork",
        "  Granted:    2026-11-30T14:00:00Z by user:user_admin",
        "  End with:   cayu cloud compass disable month-end-close",
    ]
    # A read says nothing about where it acts.
    assert "acting in" not in err
    assert [(r.method, r.url.path) for r in fake.requests] == [("GET", _GRANTS)]
    assert fake.requests[0].headers["authorization"] == "Bearer login-token"


def test_list_json_is_the_envelope_with_clouds_items(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    items = [_compass_grant()]
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": items})})

    code, output = _json(["list"], capsys)

    assert code == 0
    assert output["ok"] is True
    assert output["operation"] == "reach.list"
    assert output["result"] == {
        "items": [
            {**items[0], "end_command": "cayu cloud compass disable month-end-close"},
        ]
    }


def test_an_empty_list_reads_plainly(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": []})})

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    assert out.strip() == "No Agent of this Organization may reach another."


def test_a_grant_from_before_cloud_recorded_it_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grant = {**_general_grant(), "fork_controller": _controller()}
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant]})})

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    assert "  Caller:     not known to Cayu Cloud" in out.splitlines()
    assert "  Granted:    not recorded" in out.splitlines()


def test_a_cloud_without_the_list_says_so(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({})

    code, output = _json(["list"], capsys)

    assert code == 2
    assert output["error"]["category"] == "reach_grants_unsupported"
    assert output["error"]["message"].startswith(
        "This Cayu Cloud doesn't list the grants between its Agents; it may be older than that."
    )


def test_a_cloud_without_the_list_says_so_in_text_too(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})

    code, out, err = _text(["list"], capsys)

    assert code == 2
    assert out == ""
    assert "Traceback" not in err
    assert "doesn't list the grants between its Agents" in err.splitlines()[-1]


def test_a_member_is_told_clouds_refusal(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", _GRANTS): _refusal(
                403, "developer_required", "Only a developer or an admin can do this."
            )
        }
    )

    code, output = _json(["list"], capsys)

    assert code == 2
    assert output["error"]["code"] == "developer_required"
    assert output["error"]["message"] == (
        "Cayu Cloud API returned HTTP 403: Only a developer or an admin can do this."
    )


def test_an_invalid_listing_is_refused(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [1]})})

    code, output = _json(["list"], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"


def test_text_is_made_safe_for_the_terminal(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    grant = _general_grant()
    grant["fork_controller"]["granted_by"] = "user:\x1b[2Jx"
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant]})})

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    assert "\x1b" not in out
    assert "user:?[2Jx" in out


def test_end_removes_the_agents_fork_controller(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("DELETE", _CONTROLLER): httpx.Response(
                200,
                json={"fork_controller": None, "token": None, "service": {"status": "deploying"}},
            )
        }
    )

    code, out, err = _text(["end", "--application", "Example agent"], capsys)

    assert code == 0
    assert fake.changes() == [("DELETE", _CONTROLLER)]
    assert out.splitlines() == [
        "Ended the grant on example-agent: its fork controller is removed, and no Agent "
        "reaches it through one.",
        "Its service: deploying.",
    ]
    assert "acting in Organization Test Organization (org_test)" in err


def test_end_json_is_the_envelope(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("DELETE", _CONTROLLER): httpx.Response(
                200, json={"fork_controller": None, "token": None, "service": None}
            )
        }
    )

    code, output = _json(["end", "--application", "example-agent"], capsys)

    assert code == 0
    assert output["operation"] == "reach.end"
    assert output["result"] == {
        "application_id": "example-agent",
        "fork_controller": None,
        "service": None,
    }
    assert output["organization"]["id"] == "org_test"


def test_end_on_a_compass_enrollment_shows_clouds_refusal(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "Agent example-agent's fork controller is the one its Compass enrollment made, which "
        "only Compass changes: disable the enrollment with `cayu cloud compass disable`, which "
        "removes it."
    )
    cloud({("DELETE", _CONTROLLER): _refusal(409, "fork_controller_conflict", message)})

    code, out, err = _text(["end", "--application", "example-agent"], capsys)

    assert code == 2
    assert out == ""
    assert err.splitlines()[-1] == f"Error: Cayu Cloud API returned HTTP 409: {message}"


def test_end_with_an_api_key_shows_that_a_person_must_sign_in(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "Only a signed-in person sets or removes an Agent's fork controller, which holds a "
        "credential to read and fork the Agent's sessions; an Organization API key can't. "
        "Sign in with `cayu cloud login` and set it as yourself."
    )
    cloud({("DELETE", _CONTROLLER): _refusal(403, "person_required", message)})

    code, output = _json(["end", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["code"] == "person_required"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 403: {message}"


def test_end_answered_not_found_says_why_it_may_be(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})

    code, output = _json(["end", "--application", "example-agent"], capsys)

    assert code == 2
    assert "may be older than the route" in output["error"]["message"]


def test_end_needs_an_application(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _json(["end"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


def test_end_of_an_agent_cloud_doesnt_have_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, _ = _json(["end", "--application", "no-such-agent"], capsys)

    assert code == 2
    assert fake.changes() == []


_LONGEST = "a" * 31 + "-" + "b" * 31


def _context(tmp_path: Path) -> str:
    key_file = tmp_path / "key"
    key_file.write_text("unused\n")
    context = tmp_path / "staging context.json"
    context.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ready",
                "api_url": "https://staging.example.test",
                "api_key_file": str(key_file),
            }
        )
    )
    return str(context)


@pytest.mark.parametrize("scope", ["neither", "organization", "context", "both"])
def test_the_end_commands_act_where_the_list_was_read(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, scope: str
) -> None:
    general = {**_general_grant(), "application_id": _LONGEST}
    compass = {**_compass_grant(), "application_id": _LONGEST}
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [general, compass]})})
    before: list[str] = []
    if scope in {"context", "both"}:
        before += ["--context", _context(tmp_path)]
    if scope in {"organization", "both"}:
        before += ["--organization", "org_test"]

    code = main(["cloud", *before, "reach", "list"])
    out = capsys.readouterr().out

    assert code == 0, out
    expected = [
        shlex.join(["cayu", "cloud", *before, "reach", "end", "--application", _LONGEST]),
        shlex.join(["cayu", "cloud", *before, "compass", "disable", _LONGEST]),
    ]
    printed = [
        line.split("End with:", 1)[1].strip() for line in out.splitlines() if "End with:" in line
    ]
    assert printed == expected
    assert all("..." not in command for command in printed)


def test_an_end_command_names_no_agent_id_that_isnt_a_slug(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grant = {**_general_grant(), "application_id": "Not a slug; rm -rf"}
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant]})})

    code, output = _json(["list"], capsys)

    assert code == 0
    assert output["result"]["items"][0]["end_command"] is None
