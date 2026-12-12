"""`cayu cloud reach list|grant|end|rotate` over Cloud's reach-grant list and fork controller route."""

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
_ROTATE = f"{_CONTROLLER}/rotate"
_AGENTS = [
    {"id": "example-agent", "name": "Example agent", "lifecycle": "active"},
    {"id": "month-end-close", "name": "Month-end close", "lifecycle": "active"},
    {"id": "my-agent", "name": "My agent", "lifecycle": "active"},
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
            {
                **items[0],
                "end_command": "cayu cloud compass disable month-end-close",
                "resume_command": None,
            },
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


# A Compass enrollment's grant while continuous improvement is turned off.
_PAUSE = {
    "reason": "feature_off",
    "feature": "improvement",
    "changed_by": "user:user_admin",
    "changed_at": "2026-12-01T09:00:00Z",
}


def test_a_paused_grant_is_listed_as_paused_with_how_it_comes_back(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grant = {**_compass_grant(), "paused": _PAUSE}
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant, _general_grant()]})})

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    lines = out.splitlines()
    assert lines[:3] == [
        "month-end-close (Month-end close): Compass enrollment, paused",
        "  Paused:     since 2026-12-01T09:00:00Z, because the improvement feature is turned off "
        "(changed by user:user_admin); it works again, as it was, once an Organization admin "
        "turns the feature on again (`cayu cloud features enable improvement`)",
        "  Caller:     example-compass (Compass)",
    ]
    # Only the paused grant says so.
    assert "example-agent (Example agent): grant" in lines
    assert sum("Paused" in line or "paused" in line for line in lines) == 2


def test_a_grant_paused_at_a_level_without_its_caller_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grant = {**_compass_grant(), "paused": {"reason": "not_in_level", "feature": "improvement"}}
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant]})})

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    assert out.splitlines()[1] == (
        "  Paused:     because the improvement feature is at a level without the calling Agent; "
        "it works again, as it was, once an Organization admin sets the feature to a level that "
        "includes it (`cayu cloud features enable improvement --level LEVEL`)"
    )


def test_list_json_passes_a_grants_pause_through(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    grant = {**_compass_grant(), "paused": _PAUSE}
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant]})})

    code, output = _json(["list"], capsys)

    assert code == 0
    assert output["result"]["items"][0]["paused"] == _PAUSE
    assert output["result"]["items"][0]["resume_command"] == (
        "cayu cloud features enable improvement"
    )


@pytest.mark.parametrize("scope", ["organization", "context"])
def test_a_paused_grants_resume_command_acts_where_the_list_was_read(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, scope: str
) -> None:
    grant = {**_compass_grant(), "paused": _PAUSE}
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant]})})
    before = (
        ["--organization", "org_test"]
        if scope == "organization"
        else ["--context", _context(tmp_path)]
    )

    code = main(["cloud", *before, "reach", "list"])
    out = capsys.readouterr().out

    assert code == 0, out
    command = shlex.join(["cayu", "cloud", *before, "features", "enable", "improvement"])
    assert out.splitlines()[1].endswith(f"(`{command}`)")


@pytest.mark.parametrize(
    "grant",
    [
        # A Cloud from before pausing sends no `paused`; one that pauses sends null.
        _compass_grant(),
        {**_compass_grant(), "paused": None},
    ],
)
def test_a_grant_that_isnt_paused_is_listed_as_before(
    cloud, capsys: pytest.CaptureFixture[str], grant: dict[str, Any]
) -> None:
    cloud({("GET", _GRANTS): httpx.Response(200, json={"items": [grant]})})

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    assert out.splitlines()[:2] == [
        "month-end-close (Month-end close): Compass enrollment",
        "  Caller:     example-compass (Compass)",
    ]
    assert "aused" not in out


def test_a_paused_grants_token_refusal_keeps_clouds_code_and_message() -> None:
    message = (
        "Agent example-compass is a built-in Agent that is paused because its Organization "
        "turned the improvement feature off, so its grants are paused too. Nothing about them "
        "is lost: each works again, as it was, once an Organization admin turns the feature on "
        "again (`cayu cloud features enable improvement`)."
    )

    refusal = _cloud_api._rejection(_refusal(409, "reach_paused", message))

    assert refusal.code == "reach_paused"
    assert str(refusal) == f"Cayu Cloud API returned HTTP 409: {message}"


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


def _rotated(**changes: object) -> dict[str, Any]:
    return {
        "fork_controller": _controller(
            **{
                "caller": "month-end-close",
                "generation": 2,
                "granted_at": "2026-11-29T09:30:00Z",
                "granted_by": "user:user_dev",
                **changes,
            }
        ),
        "service": {"status": "deploying"},
    }


def test_rotate_gives_the_grant_a_new_token_and_never_prints_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("POST", _ROTATE): httpx.Response(200, json=_rotated())})

    code, out, err = _text(["rotate", "--application", "Example agent"], capsys)

    assert code == 0
    assert fake.changes() == [("POST", _ROTATE)]
    assert fake.requests[-1].content == b""
    assert out.splitlines() == [
        "Rotated the grant on example-agent: its token is now generation 2, and the old one "
        "stops working once the Agent's service rolls out again.",
        "month-end-close fetches the new token from Cayu Cloud with its own credential; it is "
        "never printed.",
        "Its service: deploying.",
    ]
    assert "acting in Organization Test Organization (org_test)" in err


def test_rotate_json_is_the_envelope_without_a_token(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = _rotated()
    # Cloud answers no token; one sent all the same is never shown.
    answer["fork_controller"]["token"] = "cayu_reach_not_a_real_token"
    answer["fork_controller"]["token_sha256"] = "0" * 64
    cloud({("POST", _ROTATE): httpx.Response(200, json=answer)})

    code = main(["cloud", "reach", "rotate", "--application", "example-agent", "--json"])
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert code == 0
    assert output["operation"] == "reach.rotate"
    assert output["result"] == {
        "application_id": "example-agent",
        "fork_controller": _controller(
            caller="month-end-close",
            generation=2,
            granted_at="2026-11-29T09:30:00Z",
            granted_by="user:user_dev",
        ),
        "service": {"status": "deploying"},
    }
    assert output["organization"]["id"] == "org_test"
    assert "cayu_reach_" not in captured.out + captured.err
    assert "0" * 64 not in captured.out + captured.err


def test_rotate_of_a_compass_enrollment_says_compass_fetches_the_token(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("POST", _ROTATE): httpx.Response(
                200, json=_rotated(name="compass", subject="fork-controller:compass")
            )
        }
    )

    code, out, _ = _text(["rotate", "--application", "example-agent"], capsys)

    assert code == 0
    assert out.splitlines()[1] == (
        "Compass fetches the new token from Cayu Cloud once the Agent refuses the old one; it "
        "is never printed."
    )


def test_rotate_names_no_caller_cloud_doesnt_know(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = _rotated(caller=None, generation=None)
    answer["service"] = None
    cloud({("POST", _ROTATE): httpx.Response(200, json=answer)})

    code, out, _ = _text(["rotate", "--application", "example-agent"], capsys)

    assert code == 0
    assert out.splitlines() == [
        "Rotated the grant on example-agent, and the old one stops working once the Agent's "
        "service rolls out again.",
        "The calling Agent fetches the new token from Cayu Cloud with its own credential; it "
        "is never printed.",
    ]


def test_rotate_of_an_agent_without_a_grant_says_how_to_see_the_grants(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "Agent example-agent has no fork controller to rotate."
    cloud({("POST", _ROTATE): _refusal(404, "reach_not_granted", message)})

    code, output = _json(["rotate", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["code"] == "reach_not_granted"
    assert output["error"]["message"] == (
        f"Cayu Cloud API returned HTTP 404: {message} No Agent reaches it through a grant, so "
        "there is no token to rotate; `cayu cloud reach list` shows the grants there are."
    )


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (
            409,
            "reach_not_derived",
            "Cloud doesn't make the token of Agent example-agent's fork controller: grant it "
            "again, naming its caller, to have Cloud make one.",
        ),
        (
            409,
            "fork_controller_conflict",
            "Agent example-agent's fork controller is the one its Compass enrollment made, which "
            "only Compass changes: disable the enrollment with `cayu cloud compass disable`, "
            "which removes it.",
        ),
        (
            409,
            "reach_unavailable",
            "This install can't make the credential one Agent uses to reach another: it has no "
            "reach key (CAYU_CLOUD_REACH_KEY) or no Agent connections credentials.",
        ),
        (
            409,
            "fork_controller_changed",
            "Agent example-agent's fork controller changed while it was being rotated. Read it "
            "again and rotate it again.",
        ),
        (
            403,
            "person_required",
            "Only a signed-in person sets or removes an Agent's fork controller, which holds a "
            "credential to read and fork the Agent's sessions; an Organization API key can't. "
            "Sign in with `cayu cloud login` and set it as yourself.",
        ),
    ],
)
def test_rotate_shows_clouds_refusal_with_its_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    cloud({("POST", _ROTATE): _refusal(status, code, message)})

    exit_code, output = _json(["rotate", "--application", "example-agent"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP {status}: {message}"


def test_rotate_answered_not_found_says_why_it_may_be(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})

    code, output = _json(["rotate", "--application", "example-agent"], capsys)

    assert code == 2
    assert "may be older than the route" in output["error"]["message"]


def test_rotate_refuses_an_answer_without_the_controller(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("POST", _ROTATE): httpx.Response(200, json={"fork_controller": None})})

    code, output = _json(["rotate", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"


def test_rotate_needs_an_application(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _json(["rotate"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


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


_GRANTED = "/v1/applications/my-agent/fork-controller"
_GRANT = [
    "grant",
    "--application",
    "My agent",
    "--caller",
    "Example agent",
    "--name",
    "auditor",
    "--agent",
    "ledger",
    "--agent",
    "close",
]


def _granted(**changes: object) -> dict[str, Any]:
    return {
        "fork_controller": _controller(
            **{
                "agents": ["ledger", "close"],
                "caller": "example-agent",
                "generation": 1,
                "granted_at": "2026-12-01T10:00:00Z",
                "granted_by": "user:user_dev",
                **changes,
            }
        ),
        "service": {"status": "deploying"},
    }


def test_grant_sends_the_caller_name_and_agents_and_prints_the_grant_as_list_does(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("PUT", _GRANTED): httpx.Response(200, json=_granted())})

    code, out, err = _text(_GRANT, capsys)

    assert code == 0, err
    assert fake.changes() == [("PUT", _GRANTED)]
    assert json.loads(fake.requests[-1].content) == {
        "caller": "example-agent",
        "name": "auditor",
        "agents": ["ledger", "close"],
    }
    assert out.splitlines() == [
        "my-agent: grant",
        "  Caller:     example-agent",
        "  Controller: auditor",
        "  Reads:      ledger, close",
        "  Mode:       observe",
        "  Host tools: none",
        "  Model runs: not allowed",
        "  Granted:    2026-12-01T10:00:00Z by user:user_dev",
        "  End with:   cayu cloud reach end --application my-agent",
        "Its service: deploying.",
    ]
    assert "acting in Organization Test Organization (org_test)" in err


def test_grant_json_is_the_envelope_with_the_grant_as_list_gives_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = _granted()
    # Cloud answers no token or digest; neither is kept should one ever be sent.
    answer["fork_controller"]["token_sha256"] = "0" * 64
    cloud({("PUT", _GRANTED): httpx.Response(200, json=answer)})

    code, output = _json([*_GRANT, "--organization", "org_test"], capsys)

    assert code == 0
    assert output["operation"] == "reach.grant"
    assert output["result"] == {
        "application_id": "my-agent",
        "kind": "general",
        "fork_controller": _granted()["fork_controller"],
        "end_command": "cayu cloud --organization org_test reach end --application my-agent",
        "resume_command": None,
        "service": {"status": "deploying"},
    }


def test_grant_help_says_what_running_it_again_does(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["cloud", "reach", "grant", "--help"])
    text = " ".join(capsys.readouterr().out.split())

    assert "running this again with the same caller and name keeps the grant and its token" in text
    assert "another caller or name replaces the grant, and the old token stops working" in text


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (
            403,
            "person_required",
            "Only a signed-in person sets or removes an Agent's fork controller, which holds a "
            "credential to read and fork the Agent's sessions; an Organization API key can't. "
            "Sign in with `cayu cloud login` and set it as yourself.",
        ),
        (
            409,
            "fork_controller_conflict",
            "Agent my-agent's fork controller is the one its Compass enrollment made, which only "
            "Compass changes: change the enrollment with `cayu cloud compass enroll`, or disable "
            "it with `cayu cloud compass disable` before setting another controller.",
        ),
        (
            409,
            "builtin_agent",
            "Agent example-agent is a built-in Agent. What it may reach comes with its feature, "
            "never from this route.",
        ),
        (
            409,
            "reach_unavailable",
            "This install can't make the credential one Agent uses to reach another: it has no "
            "reach key (CAYU_CLOUD_REACH_KEY) or no Agent connections credentials.",
        ),
    ],
)
def test_grant_shows_clouds_refusal_with_its_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    cloud({("PUT", _GRANTED): _refusal(status, code, message)})

    exit_code, output = _json(_GRANT, capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP {status}: {message}"


def test_grant_from_a_cloud_older_than_grants_between_agents_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rejected = [
        {
            "loc": ["body", "caller"],
            "msg": "Extra inputs are not permitted",
            "type": "extra_forbidden",
        }
    ]
    cloud({("PUT", _GRANTED): httpx.Response(422, json={"detail": rejected})})

    code, output = _json(_GRANT, capsys)

    assert code == 2
    assert "older than grants between Agents" in output["error"]["message"]


def test_grant_from_a_cloud_without_the_route_says_why_it_may_be(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})

    code, output = _json(_GRANT, capsys)

    assert code == 2
    assert "may be older than the route" in output["error"]["message"]


def test_grant_to_a_caller_cloud_doesnt_have_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("PUT", _GRANTED): httpx.Response(200, json=_granted())})

    code, output = _json([*_GRANT[:3], "--caller", "no-such-agent", *_GRANT[5:]], capsys)

    assert code == 2
    assert output["error"]["category"] == "application_not_found"
    assert fake.changes() == []


@pytest.mark.parametrize("missing", ["--caller", "--name", "--agent"])
def test_grant_needs_a_caller_a_name_and_an_agent(
    cloud, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    fake = cloud({})
    kept: list[str] = []
    for option, value in zip(_GRANT[1::2], _GRANT[2::2], strict=True):
        if option != missing:
            kept += [option, value]

    code, output = _json(["grant", *kept], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


def test_grant_refuses_an_answer_without_the_controller(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("PUT", _GRANTED): httpx.Response(200, json={"fork_controller": None})})

    code, output = _json(_GRANT, capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"
