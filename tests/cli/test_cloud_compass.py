"""`cayu cloud compass` calls Cloud's Compass routes with the customer login."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_AGENT = "/v1/compass/agents/acme-agent"
# Cloud's paged listings of the Organization's findings and passes.
_PAGES = "/v1/compass"


class _Cloud:
    """Answers each request from ``routes`` and keeps what the CLI sent."""

    def __init__(self, routes: dict[tuple[str, str], list[httpx.Response]]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        target = request.url.raw_path.decode()
        answers = self.routes[(request.method, target)]
        return answers.pop(0) if len(answers) > 1 else answers[0]

    def bodies(self) -> list[object]:
        return [
            json.loads(request.content) if request.content else None for request in self.requests
        ]


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str], list[httpx.Response]]], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

    def install(routes: dict[tuple[str, str], list[httpx.Response]]) -> _Cloud:
        fake = _Cloud(routes)
        real_client = httpx.Client

        def client(**kwargs: Any) -> httpx.Client:
            return real_client(transport=httpx.MockTransport(fake), **kwargs)

        monkeypatch.setattr(_cloud_api.httpx, "Client", client)
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        return fake

    return install


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "compass", *arguments])
    return code, json.loads(capsys.readouterr().out)


def test_cloud_help_lists_compass(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for command in (
        "agents",
        "show",
        "enroll",
        "disable",
        "verify",
        "pass",
        "passes",
        "job",
        "missions",
    ):
        assert command in help_text
    assert "findings" in help_text


def test_enroll_sends_only_the_given_options_with_the_login_and_prints_the_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    enrollment = {"application_id": "acme-agent", "enrollment": {"state": "enrolled"}}
    fake = cloud({("PUT", _AGENT): [httpx.Response(200, json=enrollment)]})

    code, output = _run(
        [
            "enroll",
            "acme-agent",
            "--agent",
            "finder",
            "--agent",
            "filer",
            "--lookback-days",
            "7",
            "--release",
            "dep_one",
            "--api-path",
            "/cayu/api",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "compass.enroll"
    assert output["result"] == enrollment
    key = output["idempotency_key"]
    assert key.startswith("compass-enroll-")
    (request,) = fake.requests
    assert request.headers["Authorization"] == "Bearer login-token"
    assert request.headers["Idempotency-Key"] == key
    assert fake.bodies() == [
        {
            "agents": ["finder", "filer"],
            "api_path": "/cayu/api",
            "lookback_days": 7,
            "release_id": "dep_one",
        }
    ]


@pytest.mark.parametrize(
    ("options", "named"),
    [
        (["--allow-model-runs"], "--allow-model-runs"),
        (["--fork-budget-usd", "2.50"], "--fork-budget-usd"),
        (
            ["--allow-model-runs", "--fork-budget-usd", "2.50"],
            "--allow-model-runs and --fork-budget-usd",
        ),
    ],
)
def test_enroll_refuses_the_retired_model_run_options_before_sending_anything(
    cloud, capsys: pytest.CaptureFixture[str], options: list[str], named: str
) -> None:
    fake = cloud({})

    code, output = _run(["enroll", "acme-agent", "--agent", "finder", *options], capsys)

    assert code == 2
    assert output["error"] == {
        "category": "invalid_input",
        "message": (
            "An enrollment can't allow model runs: it lets Compass read and prepare only, and "
            f"a person starts a fork that runs the model. Enroll without {named}."
        ),
    }
    assert fake.requests == []


def test_enroll_help_states_no_default_of_clouds(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "enroll", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for stated in ("default 12", "default 5", "default 14", "default 20", "default 100", "1-16"):
        assert stated not in help_text
    assert help_text.count("left out, Cayu Cloud decides") == 3
    assert "Cloud uses the default when available" in help_text
    assert "New work stops at the mission's cost limit. The final cost can be higher." in help_text
    assert "Highest stop limit Compass can request" in help_text
    assert "room for another mission" in help_text
    assert "fresh baseline" not in help_text
    assert "Set this to at least one mission's budget" in help_text


def test_enroll_help_leaves_out_the_retired_options_and_says_who_runs_the_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "enroll", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--allow-model-runs" not in help_text
    assert "--fork-budget-usd" not in help_text
    assert "never run the model: a person starts a fork that does." in help_text


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            "model_runs_need_a_person",
            "Enrolling an Agent lets Compass read its sessions and prepare findings and "
            "missions, and nothing that spends: a fork that runs the model is started by a "
            "person.",
        ),
        (
            "over_organization_ceiling",
            "The enrollment's mission budget (mission_budget_usd), 80 USD, is above this "
            "Organization's ceiling for an enrollment's mission budget, 50 USD. An admin of "
            "the Organization sets that ceiling and can raise it; ask within it.",
        ),
    ],
)
def test_enroll_reports_clouds_refusal_of_spending_in_its_own_words(
    cloud, capsys: pytest.CaptureFixture[str], code: str, message: str
) -> None:
    detail = {"code": code, "message": message}
    cloud({("PUT", _AGENT): [httpx.Response(422, json={"detail": detail})]})

    exit_code, output = _run(
        ["enroll", "acme-agent", "--agent", "finder", "--mission-budget-usd", "80"], capsys
    )

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 422: {message}"


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (
            409,
            "compass_refused",
            "Compass refused this request because of its current state. Check that state "
            "before choosing another action.",
        ),
        (
            422,
            "compass_refused",
            "Compass could not accept this request. Check its fields before submitting it again.",
        ),
        (
            409,
            "no_alias_keyring",
            "The Agent sets one of its two alias keyring values but not the other, and the "
            "runtime needs both.",
        ),
        (
            422,
            "idempotency_key_required",
            "Idempotency-Key is required: 1 to 128 printable ASCII characters.",
        ),
        (502, "invalid_compass_record", "Compass answered without its enrollment."),
    ],
)
def test_enroll_reports_clouds_code_and_message_for_compass_refusals(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    detail = {"code": code, "message": message}
    cloud({("PUT", _AGENT): [httpx.Response(status, json={"detail": detail})]})

    exit_code, output = _run(
        ["enroll", "acme-agent", "--agent", "finder", "--idempotency-key", "enroll-1"], capsys
    )

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP {status}: {message}"


def test_show_prints_an_enrollment_that_still_allows_model_runs_as_cloud_answers_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    enrollment = {
        "application_id": "acme-agent",
        "enrollment": {"allow_model_runs": True, "fork_budget_usd": "2.50", "max_forks": 12},
    }
    cloud({("GET", _AGENT): [httpx.Response(200, json=enrollment)]})

    code, output = _run(["show", "acme-agent"], capsys)

    assert code == 0
    assert output["result"] == enrollment


# An enrollment's `paused` while continuous improvement is turned off.
_PAUSE = {
    "reason": "feature_off",
    "feature": "improvement",
    "changed_by": "user:user_admin",
    "changed_at": "2026-12-01T09:00:00Z",
}
_COMPASS_PAUSED_NOTE = (
    "cayu cloud: Compass is paused because continuous improvement is turned off for this "
    "Organization, so this is Cayu Cloud's own record of each enrollment, without Compass's "
    "counts and passes. Nothing about an enrollment is lost: each comes back as it was when an "
    "Organization admin turns the feature on again (`cayu cloud features enable improvement`)."
)


def _paused_note(
    application: str,
    why: str,
    back: str = "turns the feature on again",
    command: str = "cayu cloud features enable improvement",
) -> str:
    return (
        f"cayu cloud: {application}'s Compass enrollment is paused since 2026-12-01T09:00:00Z, "
        f"because {why}. It comes back as it was when an Organization admin {back} "
        f"(`{command}`)."
    )


def _run_with_err(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int, dict[str, Any], str]:
    code = main(["cloud", "compass", *arguments])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def test_show_of_a_paused_enrollment_says_why_and_how_it_comes_back(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {
        "application_id": "acme-agent",
        "name": "Acme agent",
        "lifecycle": "active",
        "enrollment": {"state": "enrolled", "agents": ["finder"], "paused": _PAUSE},
        "schedule": None,
        "passes": [],
        "counts": None,
        "compass_error": "paused",
    }
    cloud({("GET", _AGENT): [httpx.Response(200, json=detail)]})

    code, output, err = _run_with_err(["show", "acme-agent"], capsys)

    assert code == 0
    assert output["result"] == detail
    assert err.splitlines() == [
        _COMPASS_PAUSED_NOTE,
        _paused_note("acme-agent", "the improvement feature was turned off by user:user_admin"),
    ]


def test_agents_say_once_that_compass_is_paused_and_which_enrollments_are(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        {
            "application_id": "acme-agent",
            "enrollment": {"state": "enrolled", "paused": _PAUSE},
            "compass_error": "paused",
        },
        {
            "application_id": "beta-agent",
            "enrollment": {
                "state": "enrolled",
                "paused": {**_PAUSE, "reason": "not_in_level"},
            },
            "compass_error": "paused",
        },
        # Disabled before the feature went off: Cloud gives it no `paused`.
        {
            "application_id": "gamma-agent",
            "enrollment": {"state": "disabled", "paused": None},
            "compass_error": "paused",
        },
        {"application_id": "never-enrolled", "enrollment": None, "compass_error": None},
    ]
    cloud({("GET", "/v1/compass/agents"): [httpx.Response(200, json={"items": rows})]})

    code, output, err = _run_with_err(["agents"], capsys)

    assert code == 0
    assert output["result"] == {"items": rows}
    assert err.splitlines() == [
        _COMPASS_PAUSED_NOTE,
        _paused_note("acme-agent", "the improvement feature was turned off by user:user_admin"),
        _paused_note(
            "beta-agent",
            "the improvement feature was set to a level without Compass by user:user_admin",
            "sets the feature to a level that includes Compass",
            "cayu cloud features enable improvement --level LEVEL",
        ),
    ]


def test_the_commands_a_pause_names_act_in_the_organization_it_was_read_in(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {
        "application_id": "acme-agent",
        "enrollment": {"state": "enrolled", "paused": _PAUSE},
        "compass_error": "paused",
    }
    cloud({("GET", _AGENT): [httpx.Response(200, json=detail)]})

    code = main(["cloud", "--organization", "org_test", "compass", "show", "acme-agent"])
    err = capsys.readouterr().err

    assert code == 0
    command = "cayu cloud --organization org_test features enable improvement"
    notes = [line for line in err.splitlines() if "paused" in line]
    assert len(notes) == 2
    assert all(f"(`{command}`)" in note for note in notes)


def test_a_pause_names_no_command_for_a_feature_name_that_isnt_one(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {
        "application_id": "acme-agent",
        "enrollment": {"paused": {"reason": "feature_off", "feature": "rm -rf; x"}},
        "compass_error": "paused",
    }
    cloud({("GET", _AGENT): [httpx.Response(200, json=detail)]})

    code, _, err = _run_with_err(["show", "acme-agent"], capsys)

    assert code == 0
    assert err.splitlines()[1] == (
        "cayu cloud: acme-agent's Compass enrollment is paused, because the feature was "
        "turned off. It comes back as it was when an Organization admin turns the feature on "
        "again."
    )


@pytest.mark.parametrize(
    ("command", "path", "answer"),
    [
        # A Cloud from before pausing: Compass off on the install, or an enrollment Compass
        # holds no record of, and no `paused` anywhere.
        (
            ["show", "acme-agent"],
            _AGENT,
            {
                "application_id": "acme-agent",
                "enrollment": {"state": "enrolled"},
                "compass_error": "disabled",
            },
        ),
        (
            ["agents"],
            "/v1/compass/agents",
            {
                "items": [
                    {
                        "application_id": "acme-agent",
                        "enrollment": {"state": "enrolled"},
                        "compass_error": "unreadable",
                    }
                ]
            },
        ),
        # A Cloud that pauses, with the feature on.
        (
            ["show", "acme-agent"],
            _AGENT,
            {
                "application_id": "acme-agent",
                "enrollment": {"state": "enrolled", "paused": None},
                "compass_error": None,
            },
        ),
    ],
)
def test_an_answer_without_a_pause_says_nothing_more(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str], path: str, answer: object
) -> None:
    cloud({("GET", path): [httpx.Response(200, json=answer)]})

    code, output, err = _run_with_err(command, capsys)

    assert code == 0
    assert output["result"] == answer
    assert err == ""


def test_enroll_while_compass_is_paused_reports_clouds_code_and_message(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "This Organization turned continuous improvement off, so its Compass and every Agent's "
        "enrollment in it are paused. An Organization admin turning the feature on again "
        "(`cayu cloud features enable improvement`) brings each one back as it was."
    )
    detail = {"code": "compass_paused", "message": message}
    cloud({("PUT", _AGENT): [httpx.Response(409, json={"detail": detail})]})

    exit_code, output = _run(
        ["enroll", "acme-agent", "--agent", "finder", "--idempotency-key", "enroll-1"], capsys
    )

    assert exit_code == 2
    assert output["error"]["code"] == "compass_paused"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 409: {message}"


@pytest.mark.parametrize("code", ["compass_paused", "reach_paused"])
def test_a_paused_refusal_without_a_message_still_says_how_it_ends(code: str) -> None:
    refusal = _cloud_api._rejection(httpx.Response(409, json={"detail": {"code": code}}))

    assert refusal.code == code
    assert "Organization admin" in str(refusal)
    assert "cayu cloud features enable" in str(refusal)
    assert "--organization" in str(refusal)


_PAUSED_MESSAGE = (
    "This Organization turned continuous improvement off. An Organization admin turning the "
    "feature on again (`cayu cloud features enable improvement`) brings each one back."
)


def test_a_paused_refusal_names_the_command_for_the_organization_it_acted_in(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {"code": "compass_paused", "message": _PAUSED_MESSAGE}
    cloud({("PUT", _AGENT): [httpx.Response(409, json={"detail": detail})]})

    exit_code = main(
        [
            "cloud",
            "--organization",
            "org_test",
            "compass",
            "enroll",
            "acme-agent",
            "--agent",
            "finder",
            "--idempotency-key",
            "enroll-1",
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert output["error"]["code"] == "compass_paused"
    assert output["error"]["message"] == (
        f"Cayu Cloud API returned HTTP 409: {_PAUSED_MESSAGE} Where this command acted, that is "
        "`cayu cloud --organization org_test features enable improvement`."
    )
    # The write's key is still given, so the enroll can be repeated under it.
    assert output["error"]["idempotency_key"] == "enroll-1"


def test_a_paused_refusal_of_a_read_in_the_saved_organization_is_clouds_alone(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {"code": "compass_paused", "message": _PAUSED_MESSAGE}
    cloud({("GET", f"{_AGENT}/missions"): [httpx.Response(409, json={"detail": detail})]})

    exit_code, output = _run(["missions", "acme-agent"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == "compass_paused"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 409: {_PAUSED_MESSAGE}"


# What a Cloud that predates several agents answers for `agents`: FastAPI's validation.
_SINGLE_AGENT_CLOUD_REFUSAL = httpx.Response(
    422,
    json={
        "detail": [
            {"type": "missing", "loc": ["body", "agent"], "msg": "Field required"},
            {"type": "extra_forbidden", "loc": ["body", "agents"], "msg": "Extra inputs"},
        ]
    },
)


def test_enroll_falls_back_to_one_agent_on_a_cloud_without_several_agents(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    enrollment = {"application_id": "acme-agent", "enrollment": {"agent": "finder"}}
    fake = cloud(
        {("PUT", _AGENT): [_SINGLE_AGENT_CLOUD_REFUSAL, httpx.Response(200, json=enrollment)]}
    )

    code, output = _run(["enroll", "acme-agent", "--agent", "finder", "--min-runs", "3"], capsys)

    assert code == 0
    assert output["result"] == enrollment
    assert fake.bodies() == [
        {"agents": ["finder"], "min_runs": 3},
        {"agent": "finder", "min_runs": 3},
    ]
    keys = {request.headers["Idempotency-Key"] for request in fake.requests}
    assert keys == {output["idempotency_key"]}


def test_enroll_of_several_agents_on_a_cloud_without_them_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("PUT", _AGENT): [_SINGLE_AGENT_CLOUD_REFUSAL]})

    code, output = _run(
        ["enroll", "acme-agent", "--agent", "a1", "--agent", "a2", "--idempotency-key", "e-2"],
        capsys,
    )

    assert code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "idempotency_key": "e-2",
        "message": "This Cayu Cloud lets Compass watch one agent per Agent; pass --agent once.",
    }
    assert len(fake.requests) == 1


def test_enroll_reports_agents_required(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    message = "Agent acme-agent watches several agents; name every one to keep in agents."
    detail = {"code": "agents_required", "message": message}
    cloud({("PUT", _AGENT): [httpx.Response(409, json={"detail": detail})]})

    code, output = _run(["enroll", "acme-agent", "--agent", "finder"], capsys)

    assert code == 2
    assert output["error"]["code"] == "agents_required"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 409: {message}"


def test_enroll_refusal_reports_clouds_code_message_and_the_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "Release dep_one declares no objectives for Compass to judge findings by: its "
        "pyproject.toml declares no [tool.cayu.improvement]. Declare them under "
        "[tool.cayu.improvement] first (cayu objectives validate)."
    )
    cloud(
        {
            ("PUT", _AGENT): [
                httpx.Response(422, json={"detail": {"code": "no_objectives", "message": message}})
            ]
        }
    )

    code, output = _run(
        ["enroll", "acme-agent", "--agent", "finder", "--idempotency-key", "enroll-1"], capsys
    )

    assert code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "code": "no_objectives",
        "idempotency_key": "enroll-1",
        "message": f"Cayu Cloud API returned HTTP 422: {message}",
    }


def test_an_unregistered_refusal_shows_clouds_code_and_message_as_text(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "Compass can't read this Agent's releases yet."
    cloud(
        {
            ("GET", _AGENT): [
                httpx.Response(422, json={"detail": {"code": "newer_refusal", "message": message}})
            ]
        }
    )

    code, output = _run(["show", "acme-agent"], capsys)

    assert code == 2
    # Only a registered code is the error's `code`; an unregistered one is shown as text.
    assert output["error"] == {
        "category": "api_request_rejected",
        "message": f"Cayu Cloud API returned HTTP 422 (newer_refusal): {message}",
    }


@pytest.mark.parametrize(
    ("detail", "shown"),
    [
        # A message the private-text filter refuses, or one over its bound, is left out.
        ({"code": "newer_refusal", "message": "password=hunter2"}, " (newer_refusal)."),
        ({"code": "newer_refusal", "message": "x" * 513}, " (newer_refusal)."),
        ({"code": "newer_refusal", "message": "Bad \x1b[31mred"}, " (newer_refusal)."),
        # A message that repeats the request's own credential is left out.
        ({"code": "newer_refusal", "message": "Key login-token is wrong."}, " (newer_refusal)."),
        ({"code": "newer_refusal"}, " (newer_refusal)."),
        # A code that isn't a plain identifier hides the whole refusal.
        ({"code": "Not-A-Code", "message": "Free text."}, "."),
        ({"code": "x" * 65, "message": "Free text."}, "."),
        ({"code": 422, "message": "Free text."}, "."),
        ({"message": "Free text."}, "."),
        (["not", "an", "object"], "."),
    ],
)
def test_a_malformed_or_unsafe_refusal_shows_only_what_passes(
    cloud, capsys: pytest.CaptureFixture[str], detail: object, shown: str
) -> None:
    cloud({("GET", _AGENT): [httpx.Response(422, json={"detail": detail})]})

    code, output = _run(["show", "acme-agent"], capsys)

    assert code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "message": f"Cayu Cloud API returned HTTP 422{shown}",
    }


def test_a_refusal_body_that_is_not_json_shows_only_the_status(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _AGENT): [httpx.Response(422, content=b"<html>newer_refusal</html>")]})

    code, output = _run(["show", "acme-agent"], capsys)

    assert code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "message": "Cayu Cloud API returned HTTP 422.",
    }


def test_reads_call_the_compass_routes(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("GET", "/v1/compass/agents"): [httpx.Response(200, json={"items": []})],
            ("GET", _AGENT): [httpx.Response(200, json={"application_id": "acme-agent"})],
            ("GET", f"{_AGENT}/jobs/job%2F1"): [httpx.Response(200, json={"job_id": "job/1"})],
            ("GET", f"{_AGENT}/missions?status=ready"): [
                httpx.Response(200, json={"items": [], "start_problem": None})
            ],
            ("GET", f"{_AGENT}/findings?status=proposed&agent=filer"): [
                httpx.Response(200, json={"items": []})
            ],
            ("GET", f"{_AGENT}/findings/fnd_1"): [httpx.Response(200, json={"id": "fnd_1"})],
            ("DELETE", _AGENT): [httpx.Response(200, json={"state": "disabled"})],
        }
    )

    operations = []
    for arguments in (
        ["agents"],
        ["show", "acme-agent"],
        ["job", "acme-agent", "job/1"],
        ["missions", "acme-agent", "--status", "ready"],
        ["findings", "list", "acme-agent", "--status", "proposed", "--agent", "filer", "--json"],
        ["findings", "show", "acme-agent", "fnd_1"],
        ["disable", "acme-agent"],
    ):
        code, output = _run(arguments, capsys)
        assert code == 0
        assert "idempotency_key" not in output
        operations.append(output["operation"])

    assert operations == [
        "compass.agents",
        "compass.show",
        "compass.job",
        "compass.missions",
        "compass.findings.list",
        "compass.findings.show",
        "compass.disable",
    ]
    assert all("Idempotency-Key" not in request.headers for request in fake.requests)


def test_accepting_a_finding_as_written_sends_no_edits(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("POST", f"{_AGENT}/findings/fnd_1/accept"): [
                httpx.Response(200, json={"status": "accepted"})
            ]
        }
    )
    code, _ = _run(["findings", "accept", "acme-agent", "fnd_1"], capsys)
    assert code == 0
    assert fake.bodies() == [{}]


def test_accept_help_describes_evidence_without_a_path_override(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["cloud", "compass", "findings", "accept", "--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "--case" in help_text and "--anatomy" not in help_text


def test_findings_accept_and_dismiss_send_the_review(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("POST", f"{_AGENT}/findings/fnd_1/accept"): [
                httpx.Response(200, json={"status": "accepted"})
            ],
            ("POST", f"{_AGENT}/findings/fnd_2/dismiss"): [
                httpx.Response(200, json={"status": "dismissed"})
            ],
        }
    )

    accept_code, accepted = _run(
        [
            "findings",
            "accept",
            "acme-agent",
            "fnd_1",
            "--note",
            "Worth trying",
            "--expected-effect",
            "Fewer retries",
            "--case",
            "case-1",
            "--idempotency-key",
            "accept-1",
        ],
        capsys,
    )
    dismiss_code, dismissed = _run(
        ["findings", "dismiss", "acme-agent", "fnd_2", "--note", "Expected behavior", "--json"],
        capsys,
    )

    assert (accept_code, dismiss_code) == (0, 0)
    assert accepted["operation"] == "compass.findings.accept"
    assert accepted["idempotency_key"] == "accept-1"
    assert dismissed["idempotency_key"].startswith("compass-findings.dismiss-")
    assert fake.bodies() == [
        {
            "development_cases": ["case-1"],
            "expected_effect": "Fewer retries",
            "note": "Worth trying",
        },
        {"note": "Expected behavior"},
    ]


def test_pass_waits_for_the_job_and_rides_out_a_brief_outage(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    fake = cloud(
        {
            ("POST", f"{_AGENT}/passes"): [
                httpx.Response(202, json={"job_id": "job_1", "status": "queued"})
            ],
            ("GET", f"{_AGENT}/jobs/job_1"): [
                httpx.Response(200, json={"job_id": "job_1", "status": "running"}),
                httpx.Response(503, json={"detail": "busy"}),
                httpx.Response(200, json={"job_id": "job_1", "status": "succeeded"}),
            ],
        }
    )

    code, output = _run(["pass", "acme-agent", "--wait", "--poll-seconds", "1"], capsys)

    assert code == 0
    assert output["operation"] == "compass.pass"
    assert output["result"] == {"job_id": "job_1", "status": "succeeded"}
    assert [request.method for request in fake.requests] == ["POST", "GET", "GET", "GET"]


def test_verify_for_one_agent_waits_for_every_queued_job(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    queued = [
        {"job_id": "job_a", "agent": "finder", "status": "queued"},
        {"job_id": "job_b", "agent": "filer", "status": "succeeded"},
    ]
    finished = {**queued[0], "status": "succeeded"}
    fake = cloud(
        {
            ("POST", f"{_AGENT}/verify?agent=finder"): [
                httpx.Response(202, json={**queued[0], "jobs": queued})
            ],
            ("GET", f"{_AGENT}/jobs/job_a"): [httpx.Response(200, json=finished)],
        }
    )

    code, output = _run(["verify", "acme-agent", "--agent", "finder", "--wait"], capsys)

    assert code == 0
    assert output["result"] == {**finished, "jobs": [finished, queued[1]]}
    assert [request.url.raw_path.decode() for request in fake.requests] == [
        f"{_AGENT}/verify?agent=finder",
        f"{_AGENT}/jobs/job_a",
    ]


def test_verify_wait_fails_when_a_job_it_waited_for_failed(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    queued = [
        {"job_id": "job_a", "agent": "planner", "status": "queued"},
        {"job_id": "job_b", "agent": "writer", "status": "succeeded", "error": None},
    ]
    failed = {
        "job_id": "job_a",
        "agent": "planner",
        "status": "failed",
        "error": "The Agent refused to share its sessions.",
    }
    cloud(
        {
            ("POST", f"{_AGENT}/verify"): [httpx.Response(202, json={**queued[0], "jobs": queued})],
            ("GET", f"{_AGENT}/jobs/job_a"): [httpx.Response(200, json=failed)],
        }
    )

    code, output = _run(["verify", "acme-agent", "--wait", "--idempotency-key", "verify-2"], capsys)

    assert code == 2
    assert output["ok"] is False
    assert output["error"] == {
        "category": "compass_job_failed",
        "message": (
            "1 of 2 jobs failed. job_a (agent planner) failed: "
            "The Agent refused to share its sessions."
        ),
        "idempotency_key": "verify-2",
        "job_ids": ["job_a", "job_b"],
        "jobs": [failed, queued[1]],
    }


def test_pass_wait_fails_with_the_error_of_the_job_it_waited_for(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    failed = {"job_id": "job_4", "status": "failed", "error": "Compass can't read sessions."}
    cloud(
        {
            ("POST", f"{_AGENT}/passes"): [
                httpx.Response(202, json={"job_id": "job_4", "status": "queued"})
            ],
            ("GET", f"{_AGENT}/jobs/job_4"): [
                httpx.Response(200, json={"job_id": "job_4", "status": "running"}),
                httpx.Response(200, json=failed),
            ],
        }
    )

    code, output = _run(["pass", "acme-agent", "--wait", "--poll-seconds", "1"], capsys)

    assert code == 2
    assert output["ok"] is False
    error = output["error"]
    assert error["category"] == "compass_job_failed"
    assert error["message"] == "Job job_4 failed: Compass can't read sessions."
    assert error["idempotency_key"].startswith("compass-pass-")
    assert (error["job_ids"], error["jobs"]) == (["job_4"], [failed])


def test_pass_without_wait_prints_a_failed_job_without_failing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {"job_id": "job_5", "status": "failed", "error": None}
    cloud({("POST", f"{_AGENT}/passes"): [httpx.Response(202, json=failed)]})

    code, output = _run(["pass", "acme-agent"], capsys)

    assert (code, output["result"]) == (0, failed)


def test_verify_wait_times_out_with_the_job_command(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("cayu.cli._cloud_compass.time.monotonic", lambda: float(next(clock)))
    cloud(
        {
            ("POST", f"{_AGENT}/verify"): [
                httpx.Response(202, json={"job_id": "job_2", "status": "queued"})
            ],
            ("GET", f"{_AGENT}/jobs/job_2"): [
                httpx.Response(200, json={"job_id": "job_2", "status": "running"})
            ],
        }
    )

    code, output = _run(
        [
            "verify",
            "acme-agent",
            "--wait",
            "--poll-seconds",
            "5",
            "--wait-seconds",
            "25",
            "--idempotency-key",
            "verify-1",
        ],
        capsys,
    )

    assert code == 2
    assert output["error"] == {
        "category": "wait_timeout",
        # The job is queued, so the key to repeat the command with and its id come back too.
        "idempotency_key": "verify-1",
        "job_ids": ["job_2"],
        "message": (
            "Job job_2 didn't finish within 25 seconds; read it later with "
            "`cayu cloud compass job acme-agent JOB_ID`, or repeat the command with its "
            "idempotency key."
        ),
    }


def test_a_wait_that_runs_out_of_retries_keeps_the_key_of_the_queued_pass(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    cloud(
        {
            ("POST", f"{_AGENT}/passes"): [
                httpx.Response(202, json={"job_id": "job_3", "status": "queued"})
            ],
            ("GET", f"{_AGENT}/jobs/job_3"): [httpx.Response(503, json={"detail": "busy"})],
        }
    )

    code, output = _run(["pass", "acme-agent", "--wait", "--poll-seconds", "1"], capsys)

    assert code == 2
    assert output["error"]["message"] == "Cayu Cloud API returned HTTP 503."
    assert output["error"]["idempotency_key"].startswith("compass-pass-")
    assert output["error"]["job_ids"] == ["job_3"]


def test_waiting_for_several_jobs_sleeps_once_per_round(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", sleep)
    monkeypatch.setattr("cayu.cli._cloud_compass.time.monotonic", lambda: now[0])
    queued = [{"job_id": f"job_{index}", "status": "queued"} for index in range(3)]
    finished = [{**job, "status": "succeeded"} for job in queued]
    fake = cloud(
        {
            ("POST", f"{_AGENT}/passes"): [httpx.Response(202, json={**queued[0], "jobs": queued})],
            **{
                ("GET", f"{_AGENT}/jobs/{job['job_id']}"): [httpx.Response(200, json=job)]
                for job in finished
            },
        }
    )

    code, output = _run(
        ["pass", "acme-agent", "--wait", "--poll-seconds", "5", "--wait-seconds", "10"], capsys
    )

    assert code == 0
    assert output["result"] == {**finished[0], "jobs": finished}
    assert now[0] == 5.0
    assert len(fake.requests) == 4


def test_compass_commands_refuse_an_invalid_agent_slug(capsys: pytest.CaptureFixture[str]) -> None:
    code, output = _run(["show", "Not A Slug"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"


# Narrowing, counting and dismissing findings in bulk ------------------------------------


def _finding(
    finding_id: str,
    *,
    rule: str = "repeated_tool",
    dimension: str = "time",
    score: int = 5,
    status: str = "proposed",
    tool: str | None = "search",
    step: str = "tool",
) -> dict[str, Any]:
    return {
        "finding_id": finding_id,
        "rule": rule,
        "dimension": dimension,
        "score": score,
        "status": status,
        "agent": "finder",
        "ledger_rows": [{"kind": step, "name": tool, "runs": 9, "sessions": 3}],
    }


_FINDINGS = [
    _finding("f-1", score=9),
    _finding("f-2", score=4),
    _finding("f-3", rule="failing_tool", dimension="correctness", score=3, tool="fetch"),
    _finding("f-4", rule="edited_gate", dimension="attention", step="approval_gate"),
    _finding("f-5", rule="costliest_model_calls", dimension="cost", tool="gpt", step="model_call"),
    _finding("f-6", status="dismissed"),
    _finding("f-7", status="accepted", tool="fetch"),
]


def test_findings_list_sends_the_filters_and_prints_what_cloud_matched(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            (
                "GET",
                f"{_AGENT}/findings?status=proposed&rule=repeated_tool&dimension=time"
                "&min_score=4&tool=search&limit=1",
            ): [httpx.Response(200, json={"items": [_FINDINGS[0]], "total": 2})]
        }
    )

    code = main(
        [
            "cloud",
            "compass",
            "findings",
            "list",
            "acme-agent",
            "--status",
            "proposed",
            "--rule",
            "repeated_tool",
            "--dimension",
            "time",
            "--min-score",
            "4",
            "--tool",
            "search",
            "--limit",
            "1",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert len(fake.requests) == 1
    assert out.splitlines()[0].split() == [
        "FINDING",
        "STATUS",
        "DIMENSION",
        "SCORE",
        "RULE",
        "TOOL",
        "AGENT",
    ]
    assert out.splitlines()[1].split() == [
        "f-1",
        "proposed",
        "time",
        "9",
        "repeated_tool",
        "search",
        "finder",
    ]
    assert out.splitlines()[-1] == "1 of 2 findings."


def test_findings_list_filters_itself_on_a_cloud_that_answers_every_finding(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    every = {"items": _FINDINGS}
    cloud(
        {
            ("GET", f"{_AGENT}/findings?tool=search"): [httpx.Response(200, json=every)],
            ("GET", f"{_AGENT}/findings?rule=repeated_tool&min_score=5"): [
                httpx.Response(200, json=every)
            ],
            # A Cloud from before paging ignores `limit` there and answers no total.
            ("GET", f"{_PAGES}/findings?agent=acme-agent"): [
                httpx.Response(200, json={"findings": _FINDINGS})
            ],
            ("GET", f"{_AGENT}/findings?limit=3"): [httpx.Response(200, json=every)],
            ("GET", f"{_AGENT}/findings?dimension=correctness"): [httpx.Response(200, json=every)],
        }
    )

    def listed(*options: str) -> tuple[list[str], int]:
        code, output = _run(["findings", "list", "acme-agent", *options, "--json"], capsys)
        assert code == 0
        result = output["result"]
        return [item["finding_id"] for item in result["items"]], result["total"]

    # A tool's calls, and the approval gate on it; never a model's name.
    assert listed("--tool", "search") == (["f-1", "f-2", "f-4", "f-6"], 4)
    assert listed("--rule", "repeated_tool", "--min-score", "5") == (["f-1", "f-6", "f-7"], 3)
    # The strongest, ranked as Compass ranks them: correctness, cost, time, attention.
    assert listed("--limit", "3") == (["f-3", "f-5", "f-1"], 7)
    assert listed("--dimension", "correctness") == (["f-3"], 1)


def test_findings_summary_counts_by_rule_and_tool(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", f"{_AGENT}/findings"): [httpx.Response(200, json={"items": _FINDINGS})]})

    code, output = _run(["findings", "list", "acme-agent", "--summary", "--json"], capsys)

    assert code == 0
    assert output["operation"] == "compass.findings.summary"
    assert output["result"]["total"] == 7
    groups = output["result"]["groups"]
    assert groups[0] == {
        "rule": "repeated_tool",
        "tool": "search",
        "dimension": "time",
        "findings": 3,
        "proposed": 2,
        "accepted": 0,
        "dismissed": 1,
        "top_score": 9,
    }
    assert [(group["rule"], group["tool"]) for group in groups[1:]] == [
        ("costliest_model_calls", None),
        ("edited_gate", "search"),
        ("failing_tool", "fetch"),
        ("repeated_tool", "fetch"),
    ]

    assert main(["cloud", "compass", "findings", "list", "acme-agent", "--summary"]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[0].split()[:3] == ["RULE", "TOOL", "DIMENSION"]
    assert table[1].split() == ["repeated_tool", "search", "time", "3", "2", "0", "1", "9"]
    assert table[-1] == "7 findings."

    code, output = _run(
        ["findings", "list", "acme-agent", "--summary", "--limit", "2", "--json"], capsys
    )
    assert (code, output["error"]["category"]) == (2, "invalid_input")


def test_bulk_dismiss_sends_a_rules_proposed_findings_in_one_request_under_its_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rule = [_finding(f"r-{index}") for index in range(3)]
    rule += [_finding("r-done", status="dismissed"), _finding("r-kept", status="accepted")]
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(200, json={"items": rule, "total": 5})
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [
                httpx.Response(
                    200,
                    json={
                        "dismissed": [{"finding_id": "r-0"}, {"finding_id": "r-1"}],
                        "skipped": [{"finding_id": "r-2", "status": "dismissed"}],
                        "missing": [],
                        "refused": [],
                    },
                ),
            ],
        }
    )

    code, output = _run(
        [
            "findings",
            "dismiss",
            "acme-agent",
            "--rule",
            "repeated_tool",
            "--note",
            "The rule counts paging as repeats.",
            "--yes",
            "--idempotency-key",
            "bulk-1",
            "--json",
        ],
        capsys,
    )

    assert code == 0
    result = output["result"]
    assert output["idempotency_key"] == "bulk-1"
    assert result["dismissed"] == ["r-0", "r-1"]
    assert result["matched"] == 5
    assert sorted(item["finding_id"] for item in result["skipped"]) == ["r-2", "r-done", "r-kept"]
    posts = [request for request in fake.requests if request.method == "POST"]
    assert [request.headers["Idempotency-Key"] for request in posts] == ["bulk-1"]
    assert fake.bodies()[1:] == [
        {"finding_ids": ["r-0", "r-1", "r-2"], "note": "The rule counts paging as repeats."},
    ]


def test_bulk_dismiss_prints_how_many_it_dismissed_and_repeats_as_a_no_op(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = [_finding("r-0"), _finding("r-1", status="dismissed")]
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(200, json={"items": listing, "total": 2}),
                httpx.Response(
                    200,
                    json={"items": [{**listing[0], "status": "dismissed"}, listing[1]], "total": 2},
                ),
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [
                httpx.Response(200, json={"dismissed": [{"finding_id": "r-0"}]})
            ],
        }
    )
    command = [
        "cloud",
        "compass",
        "findings",
        "dismiss",
        "acme-agent",
        "--rule",
        "repeated_tool",
        "--note",
        "Noise.",
        "--yes",
        "--idempotency-key",
        "bulk-2",
    ]

    assert main(command) == 0
    first = capsys.readouterr().out.splitlines()
    assert main(command) == 0
    second = capsys.readouterr().out.splitlines()

    assert first == [
        "Dismissed 1 of the 2 matching findings of rule repeated_tool.",
        "Left as they were, already reviewed: 1 dismissed.",
        "Idempotency key: bulk-2",
    ]
    assert second[0] == "Dismissed 0 of the 2 matching findings of rule repeated_tool."
    assert [request.method for request in fake.requests] == ["GET", "POST", "GET"]


def test_bulk_dismiss_falls_back_to_one_at_a_time_on_a_cloud_without_the_bulk_route(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(
                    200, json={"items": [_finding("r-0"), _finding("r-1"), _finding("r-2")]}
                )
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [
                httpx.Response(405, json={"detail": "Method Not Allowed"})
            ],
            ("GET", f"{_AGENT}/findings/r-0"): [httpx.Response(200, json=_finding("r-0"))],
            ("GET", f"{_AGENT}/findings/r-1"): [httpx.Response(200, json=_finding("r-1"))],
            # Accepted by someone else after the listing: read again, it is left alone.
            ("GET", f"{_AGENT}/findings/r-2"): [
                httpx.Response(200, json=_finding("r-2", status="accepted"))
            ],
            ("POST", f"{_AGENT}/findings/r-0/dismiss"): [
                httpx.Response(200, json={"finding_id": "r-0", "status": "dismissed"})
            ],
            ("POST", f"{_AGENT}/findings/r-1/dismiss"): [
                httpx.Response(
                    409, json={"detail": {"code": "refused", "message": "In a mission."}}
                )
            ],
        }
    )

    code = main(
        [
            "cloud",
            "compass",
            "findings",
            "dismiss",
            "acme-agent",
            "--rule",
            "repeated_tool",
            "--note",
            "Noise.",
            "--yes",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    assert code == 0
    assert "no bulk dismiss yet; dismissing the 3 findings one at a time" in captured.err
    assert output["result"]["dismissed"] == ["r-0"]
    assert [item["finding_id"] for item in output["result"]["refused"]] == ["r-1"]
    assert output["result"]["skipped"] == [{"finding_id": "r-2", "status": "accepted"}]
    posts = [request for request in fake.requests[2:] if request.method == "POST"]
    assert [request.url.path for request in posts] == [
        f"{_AGENT}/findings/r-0/dismiss",
        f"{_AGENT}/findings/r-1/dismiss",
    ]
    keys = [request.headers["Idempotency-Key"] for request in posts]
    assert len(set(keys)) == 2
    assert all(key.startswith("compass-") and len(key) <= 128 for key in keys)


def test_bulk_dismiss_asks_first_and_dismisses_nothing_without_a_yes(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(200, json={"items": [_finding("r-0")], "total": 1})
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [
                httpx.Response(200, json={"dismissed": [{"finding_id": "r-0"}]})
            ],
        }
    )
    command = ["dismiss", "acme-agent", "--rule", "repeated_tool", "--note", "Noise.", "--json"]

    class _Terminal:
        def __init__(self, answer: str, *, tty: bool = True) -> None:
            self.answer, self.tty = answer, tty

        def isatty(self) -> bool:
            return self.tty

        def readline(self) -> str:
            return self.answer

    monkeypatch.setattr("sys.stdin", _Terminal("", tty=False))
    code, output = _run(["findings", *command], capsys)
    assert (code, output["error"]["category"]) == (2, "confirmation_required")
    assert "idempotency_key" not in output["error"]

    monkeypatch.setattr("sys.stdin", _Terminal("n\n"))
    code = main(["cloud", "compass", "findings", *command])
    captured = capsys.readouterr()
    assert "1 proposed findings of Agent acme-agent to dismiss:" in captured.err
    assert "Dismiss these 1 findings? [y/N]" in captured.err
    assert (code, json.loads(captured.out)["error"]["category"]) == (2, "not_confirmed")
    assert all(request.method == "GET" for request in fake.requests)

    monkeypatch.setattr("sys.stdin", _Terminal("yes\n"))
    code, output = _run(["findings", *command], capsys)
    assert (code, output["result"]["dismissed"]) == (0, ["r-0"])


# Cloud's validation refusal of the list of findings itself.
_TOO_MANY = httpx.Response(
    422,
    json={
        "detail": [{"loc": ["body", "finding_ids"], "msg": "Too many (fake)", "type": "too_long"}]
    },
)


def test_bulk_dismiss_splits_the_findings_when_cloud_refuses_that_many_at_once(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rule = [_finding(f"r-{index}") for index in range(3)]
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(200, json={"items": rule, "total": 3})
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [
                _TOO_MANY,
                httpx.Response(
                    200, json={"dismissed": [{"finding_id": "r-0"}, {"finding_id": "r-1"}]}
                ),
                httpx.Response(200, json={"dismissed": [{"finding_id": "r-2"}]}),
            ],
        }
    )
    arguments = ["--rule", "repeated_tool", "--note", "Noise.", "--yes", "--idempotency-key", "k"]

    code, output = _run(["findings", "dismiss", "acme-agent", *arguments, "--json"], capsys)

    assert code == 0
    assert output["result"]["dismissed"] == ["r-0", "r-1", "r-2"]
    posts = [request for request in fake.requests if request.method == "POST"]
    assert [json.loads(request.content)["finding_ids"] for request in posts] == [
        ["r-0", "r-1", "r-2"],
        ["r-0", "r-1"],
        ["r-2"],
    ]
    # One key for every part: Cloud derives each finding's own key from it.
    assert {request.headers["Idempotency-Key"] for request in posts} == {"k"}


def test_bulk_dismiss_that_fails_partway_says_how_many_it_dismissed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(200, json={"items": [_finding("r-0"), _finding("r-1")], "total": 2})
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [
                _TOO_MANY,
                httpx.Response(200, json={"dismissed": [{"finding_id": "r-0"}]}),
                httpx.Response(503, json={"detail": "busy"}),
            ],
        }
    )

    code = main(
        [
            "cloud",
            "compass",
            "findings",
            "dismiss",
            "acme-agent",
            "--rule",
            "repeated_tool",
            "--note",
            "Noise.",
            "--yes",
            "--idempotency-key",
            "bulk-3",
        ]
    )

    assert code == 2
    assert capsys.readouterr().err.splitlines() == [
        # Said before the change is sent (`tests/cli/conftest.py` names the Organization).
        "cayu cloud: acting in Organization Test Organization (org_test) on https://cloud.example",
        "Error: Cayu Cloud API returned HTTP 503. Dismissed 1 findings before that; repeating "
        "the command with the same --idempotency-key dismisses the rest.",
        "Idempotency key: bulk-3",
    ]


def test_bulk_dismiss_stops_when_cloud_refuses_a_single_finding(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(200, json={"items": [_finding("r-0")], "total": 1})
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [_TOO_MANY],
        }
    )
    arguments = ["--rule", "repeated_tool", "--note", "Noise.", "--yes", "--json"]

    code, output = _run(["findings", "dismiss", "acme-agent", *arguments], capsys)

    assert code == 2 and "Too many (fake)" in output["error"]["message"]
    assert len([request for request in fake.requests if request.method == "POST"]) == 1


def test_bulk_dismiss_keeps_its_key_when_the_login_fails_to_refresh(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cayu.cli._cloud_auth import CloudAuthError

    cloud(
        {
            ("GET", f"{_AGENT}/findings?rule=repeated_tool"): [
                httpx.Response(200, json={"items": [_finding("r-0"), _finding("r-1")], "total": 2})
            ],
            ("POST", f"{_AGENT}/findings/dismiss"): [
                httpx.Response(200, json={"dismissed": [{"finding_id": "r-0"}]})
            ],
        }
    )
    calls = [0]

    def token() -> str:
        calls[0] += 1
        if calls[0] > 1:
            raise CloudAuthError("login_required", "Run `cayu cloud login` again.")
        return "login-token"

    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kwargs: CloudApiClient(
            api_url="https://cloud.example", api_key="login-token", api_key_provider=token
        ),
    )

    code, output = _run(
        [
            "findings",
            "dismiss",
            "acme-agent",
            "--rule",
            "repeated_tool",
            "--note",
            "Noise.",
            "--yes",
            "--idempotency-key",
            "bulk-4",
            "--json",
        ],
        capsys,
    )

    assert code == 2
    error = output["error"]
    assert (error["category"], error["idempotency_key"], error["dismissed"]) == (
        "login_required",
        "bulk-4",
        0,
    )
    assert error["message"] == "Run `cayu cloud login` again."


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["f-1", "--rule", "repeated_tool"], "not both (--rule)"),
        (["--tool", "search"], "or --rule to dismiss"),
    ],
)
def test_dismiss_takes_a_finding_id_or_a_rule(
    cloud, options: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})
    code, output = _run(
        ["findings", "dismiss", "acme-agent", *options, "--note", "x", "--json"], capsys
    )

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert message in output["error"]["message"]


def test_a_findings_sessions_are_listed_in_full_and_show_says_its_a_sample(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    """`findings sessions` and the sample note in `findings show`."""

    def rows(*names: str) -> list[dict[str, object]]:
        return [{"session_id": name, "last_seen_at": "2026-10-27T16:56:00Z"} for name in names]

    sessions = f"{_AGENT}/findings/fnd_1/sessions"
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings/fnd_1"): [
                httpx.Response(
                    200, json={"finding_id": "fnd_1", "sessions": ["s1", "s2"], "session_count": 3}
                )
            ],
            ("GET", sessions): [
                httpx.Response(
                    200,
                    json={"sessions": rows("s3", "s2"), "next_cursor": "c2", "total": 3},
                )
            ],
            ("GET", f"{sessions}?cursor=c2"): [
                httpx.Response(200, json={"sessions": rows("s1"), "next_cursor": None, "total": 3})
            ],
            ("GET", f"{sessions}?limit=1"): [
                httpx.Response(200, json={"sessions": rows("s3"), "next_cursor": "c1", "total": 3})
            ],
        }
    )

    code, shown = _run(["findings", "show", "acme-agent", "fnd_1"], capsys)
    assert code == 0
    assert shown["result"]["sessions_cited"].startswith("2 of 3;")

    code, listed = _run(["findings", "sessions", "acme-agent", "fnd_1"], capsys)
    assert code == 0
    result = listed["result"]
    assert [row["session_id"] for row in result["sessions"]] == ["s3", "s2", "s1"]
    assert (result["total"], result["complete"]) == (3, True)

    code, latest = _run(["findings", "sessions", "acme-agent", "fnd_1", "--limit", "1"], capsys)
    assert code == 0
    assert [row["session_id"] for row in latest["result"]["sessions"]] == ["s3"]
    assert latest["result"]["complete"] is False
    # Cloud's own page held more than --limit, so it was read again, cut to one.
    assert [request.url.query.decode() for request in fake.requests[-2:]] == ["", "limit=1"]


def test_an_older_cloud_says_it_cant_list_a_findings_sessions(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_AGENT}/findings/fnd_1/sessions"): [
                httpx.Response(404, json={"detail": "Not Found"})
            ]
        }
    )

    code, output = _run(["findings", "sessions", "acme-agent", "fnd_1"], capsys)
    assert code != 0
    assert output["error"]["category"] == "finding_sessions_unavailable"


def test_a_findings_sessions_that_repeat_a_cursor_stop_the_listing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions = f"{_AGENT}/findings/fnd_1/sessions"
    row = {"session_id": "s1", "last_seen_at": "2026-10-27T16:56:00Z"}
    cloud(
        {
            ("GET", sessions): [httpx.Response(200, json={"sessions": [row], "next_cursor": "c1"})],
            ("GET", f"{sessions}?cursor=c1"): [
                httpx.Response(200, json={"sessions": [row], "next_cursor": "c1"})
            ],
        }
    )

    code, output = _run(["findings", "sessions", "acme-agent", "fnd_1"], capsys)

    assert (code, output["error"]["category"]) == (2, "api_response_invalid")
    assert "repeat a cursor" in output["error"]["message"]


def test_clouds_own_404_codes_for_a_findings_sessions_are_kept(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_AGENT}/findings/fnd_1/sessions"): [
                httpx.Response(404, json={"detail": {"code": "not_enrolled", "message": "x"}})
            ]
        }
    )

    code, output = _run(["findings", "sessions", "acme-agent", "fnd_1"], capsys)
    assert code != 0
    assert output["error"]["category"] != "finding_sessions_unavailable"


def _page(items: list[dict[str, Any]], *, next_cursor: str | None, total: int) -> httpx.Response:
    return httpx.Response(200, json={"findings": items, "next_cursor": next_cursor, "total": total})


def test_findings_list_pages_by_status_and_kind_and_prints_the_next_cursor(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    """--limit keeps the N strongest findings and returns a cursor to continue after them."""

    paged = f"{_PAGES}/findings?agent=acme-agent&status=proposed&kind=agent_change"
    first, second = _FINDINGS[:2], _FINDINGS[2:3]
    fake = cloud(
        {
            ("GET", paged): [_page(first, next_cursor="c-2", total=3)],
            ("GET", f"{paged}&cursor=c-2"): [_page(second, next_cursor=None, total=3)],
        }
    )
    options = ["--status", "proposed", "--kind", "agent_change", "--limit", "2"]

    assert main(["cloud", "compass", "findings", "list", "acme-agent", *options]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[1:3]] == ["f-1", "f-2"]
    # The SCORE column shows the score each paged finding carries.
    assert [line.split()[3] for line in lines[1:3]] == ["9", "4"]
    assert lines[-2:] == [
        "2 of 3 findings.",
        "More findings follow: pass --cursor c-2 with the same options.",
    ]

    code, output = _run(
        ["findings", "list", "acme-agent", *options, "--cursor", "c-2", "--json"], capsys
    )
    assert code == 0
    assert output["operation"] == "compass.findings.list"
    result = output["result"]
    assert [item["finding_id"] for item in result["items"]] == ["f-3"]
    assert (result["total"], result["next_cursor"]) == (3, None)
    assert len(fake.requests) == 2


def test_findings_list_reads_a_large_limit_or_a_cursor_a_page_at_a_time(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    many = [_finding(f"f-{index:03}") for index in range(260)]
    paged = f"{_PAGES}/findings?agent=acme-agent"
    cloud(
        {
            ("GET", paged): [_page(many[:200], next_cursor="c-200", total=260)],
            # Cloud's own page holds more than --limit leaves, so it is read again, cut.
            ("GET", f"{paged}&limit=50&cursor=c-200"): [
                _page(many[200:250], next_cursor="c-250", total=260)
            ],
            ("GET", f"{paged}&cursor=c-200"): [_page(many[200:], next_cursor=None, total=260)],
        }
    )

    code, output = _run(["findings", "list", "acme-agent", "--limit", "250", "--json"], capsys)
    assert code == 0
    result = output["result"]
    assert (len(result["items"]), result["total"], result["next_cursor"]) == (250, 260, "c-250")

    # A cursor without --limit lists every finding after it.
    code, output = _run(["findings", "list", "acme-agent", "--cursor", "c-200", "--json"], capsys)
    assert code == 0
    result = output["result"]
    assert (len(result["items"]), result["next_cursor"]) == (60, None)


def test_findings_list_without_paging_options_reads_the_agents_findings_with_scores(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_AGENT}/findings?status=proposed"): [
                httpx.Response(200, json={"items": _FINDINGS[:1], "total": 1})
            ]
        }
    )

    code, output = _run(
        ["findings", "list", "acme-agent", "--status", "proposed", "--json"], capsys
    )

    assert code == 0
    assert output["result"]["items"][0]["score"] == 9
    assert "next_cursor" not in output["result"]
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--cursor", "c-1", "--rule", "repeated_tool"], "--cursor can't be combined with --rule"),
        (["--kind", "agent_change", "--tool", "search"], "--kind can't be combined with --tool"),
        (["--cursor", "c-1", "--agent", "finder"], "Cloud pages findings by --status and --kind"),
        (["--summary", "--cursor", "c-1"], "leave out --cursor"),
    ],
)
def test_findings_list_refuses_a_cursor_or_kind_with_filters_cloud_cant_page(
    cloud, options: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["findings", "list", "acme-agent", *options, "--json"], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert message in output["error"]["message"]
    assert fake.requests == []


def test_findings_list_with_a_cursor_on_a_cloud_that_cant_page_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_PAGES}/findings?agent=acme-agent&cursor=c-1"): [
                httpx.Response(200, json={"findings": _FINDINGS})
            ]
        }
    )

    code, output = _run(["findings", "list", "acme-agent", "--cursor", "c-1", "--json"], capsys)

    assert code == 2
    assert output["error"]["category"] == "compass_paging_unavailable"


def test_a_cursor_cloud_refuses_is_reported_with_its_code(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"detail": {"code": "invalid_cursor", "message": "Compass could not accept it."}}
    cloud(
        {
            ("GET", f"{_PAGES}/passes?agent=acme-agent&cursor=bad"): [
                httpx.Response(422, json=refusal)
            ]
        }
    )

    code, output = _run(["passes", "list", "acme-agent", "--cursor", "bad", "--json"], capsys)

    assert code == 2
    assert output["error"]["code"] == "invalid_cursor"
    assert "without --cursor" in output["error"]["message"]


def _passes(count: int, *, start: int = 0) -> list[dict[str, Any]]:
    return [
        {
            "enrollment_id": "acme-agent",
            "agent": "finder",
            "at": f"2026-11-{30 - index % 28:02}T10:00:00Z",
            "window_start": "2026-10-20T10:00:00Z",
            "window_end": "2026-11-03T10:00:00Z",
            "sessions_read": 40,
            "proposed_findings": 2,
            "waiting": [{"finding_id": "f-1", "reason": "proposed"}],
            "no_mission_reason": "nothing accepted",
            "finding_ids": ["f-1", "f-2"],
        }
        for index in range(start, start + count)
    ]


def test_passes_list_pages_through_every_pass(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    paged = f"{_PAGES}/passes?agent=acme-agent"
    mission = {**_passes(1)[0], "mission": {"mission_id": "msn_1", "status": "started"}}
    fake = cloud(
        {
            ("GET", paged): [
                httpx.Response(200, json={"passes": [mission, *_passes(19)], "next_cursor": "p-20"})
            ],
            ("GET", f"{paged}&cursor=p-20"): [
                httpx.Response(200, json={"passes": _passes(100), "next_cursor": "p-120"})
            ],
            ("GET", f"{paged}&cursor=p-120"): [
                httpx.Response(200, json={"passes": _passes(5), "next_cursor": None})
            ],
        }
    )

    assert main(["cloud", "compass", "passes", "list", "acme-agent"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:2] == ["AT", "AGENT"]
    assert lines[1].split()[-2:] == ["msn_1", "(started)"]
    assert lines[2].split()[1:6] == ["finder", "2026-10-20T10:00:00Z", "40", "2", "1"]
    assert lines[-1] == "More passes follow: pass --cursor p-20, or --all."

    code, output = _run(
        ["passes", "list", "acme-agent", "--cursor", "p-20", "--all", "--json"], capsys
    )
    assert code == 0
    assert output["operation"] == "compass.passes.list"
    result = output["result"]
    assert (len(result["items"]), result["next_cursor"]) == (105, None)
    assert result["application_id"] == "acme-agent"
    # This Cloud doesn't count passes.
    assert result["total"] is None
    assert len(fake.requests) == 3


def test_passes_list_prints_the_total_cloud_counts(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    paged = f"{_PAGES}/passes?agent=acme-agent"
    cloud(
        {
            ("GET", paged): [
                httpx.Response(200, json={"passes": _passes(2), "next_cursor": "p-2", "total": 3}),
                httpx.Response(200, json={"passes": _passes(1), "next_cursor": None, "total": -1}),
            ],
            ("GET", f"{paged}&cursor=p-2"): [
                httpx.Response(200, json={"passes": _passes(1), "next_cursor": None, "total": 3})
            ],
        }
    )

    assert main(["cloud", "compass", "passes", "list", "acme-agent", "--limit", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-3:] == ["", "2 of 3 passes.", "More passes follow: pass --cursor p-2, or --all."]

    assert (
        main(["cloud", "compass", "passes", "list", "acme-agent", "--cursor", "p-2", "--all"]) == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2:] == ["", "1 of 3 passes."]

    code, output = _run(
        ["passes", "list", "acme-agent", "--cursor", "p-2", "--all", "--json"], capsys
    )
    assert (code, output["result"]["total"]) == (0, 3)

    # A total no count can be is refused.
    code, output = _run(["passes", "list", "acme-agent", "--json"], capsys)
    assert (code, output["error"]["category"]) == (2, "api_response_invalid")


def test_passes_list_reads_a_page_again_cut_to_a_limit_inside_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    paged = f"{_PAGES}/passes?agent=acme-agent"
    fake = cloud(
        {
            ("GET", paged): [
                httpx.Response(200, json={"passes": _passes(30), "next_cursor": "p-30"})
            ],
            ("GET", f"{paged}&limit=7"): [
                httpx.Response(200, json={"passes": _passes(7), "next_cursor": "p-7"})
            ],
            ("GET", f"{paged}&cursor=p-30"): [
                httpx.Response(200, json={"passes": _passes(5), "next_cursor": None})
            ],
        }
    )

    code, output = _run(["passes", "list", "acme-agent", "--limit", "7", "--json"], capsys)

    assert code == 0
    assert (len(output["result"]["items"]), output["result"]["next_cursor"]) == (7, "p-7")
    assert len(fake.requests) == 2

    # A limit larger than any page is taken, and the listing ends where Cloud's does.
    code, output = _run(["passes", "list", "acme-agent", "--limit", "100000", "--json"], capsys)
    assert code == 0
    assert (len(output["result"]["items"]), output["result"]["next_cursor"]) == (35, None)
    assert "limit=" not in str(fake.requests[-1].url)


def test_passes_list_takes_a_limit_or_all_but_not_both(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_PAGES}/passes?agent=acme-agent"): [
                httpx.Response(200, json={"passes": _passes(3), "next_cursor": None})
            ]
        }
    )

    code, output = _run(["passes", "list", "acme-agent", "--limit", "3", "--json"], capsys)
    assert code == 0
    assert len(output["result"]["items"]) == 3

    code, output = _run(["passes", "list", "acme-agent", "--limit", "3", "--all", "--json"], capsys)
    assert (code, output["error"]["category"]) == (2, "invalid_input")


def test_passes_list_on_a_cloud_that_cant_page_them_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_PAGES}/passes?agent=acme-agent"): [
                httpx.Response(200, json={"passes": _passes(2)})
            ]
        }
    )

    code, output = _run(["passes", "list", "acme-agent", "--json"], capsys)

    assert code == 2
    assert output["error"]["category"] == "compass_paging_unavailable"
    assert "compass show" in output["error"]["message"]


def test_a_page_that_repeats_a_cursor_is_refused_even_at_the_limit(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    paged = f"{_PAGES}/passes?agent=acme-agent"
    findings = f"{_PAGES}/findings?agent=acme-agent"
    cloud(
        {
            ("GET", paged): [
                httpx.Response(200, json={"passes": _passes(100), "next_cursor": "p-100"})
            ],
            ("GET", f"{paged}&cursor=p-100"): [
                httpx.Response(200, json={"passes": _passes(100), "next_cursor": "p-100"})
            ],
            ("GET", f"{findings}&cursor=c-1"): [_page(_FINDINGS, next_cursor="c-1", total=7)],
        }
    )

    code, output = _run(["passes", "list", "acme-agent", "--limit", "200", "--json"], capsys)
    assert (code, output["error"]["category"]) == (2, "api_response_invalid")

    # The cursor a listing resumes from counts too.
    code, output = _run(["findings", "list", "acme-agent", "--cursor", "c-1", "--json"], capsys)
    assert (code, output["error"]["category"]) == (2, "api_response_invalid")


_PROPOSALS = f"{_AGENT}/grant-proposals"


def test_grants_reads_call_the_proposal_routes(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("GET", f"{_PROPOSALS}?status=proposed&status=live&agent=filer"): [
                httpx.Response(200, json={"items": [], "total": 0})
            ],
            ("GET", f"{_PROPOSALS}/grant%2F1"): [
                httpx.Response(200, json={"proposal_id": "grant/1"})
            ],
            ("GET", f"{_AGENT}/findings/fnd_1/grant-proposal"): [
                httpx.Response(200, json={"finding_id": "fnd_1", "proposal": None})
            ],
        }
    )

    operations = []
    for arguments in (
        ["list", "acme-agent", "--status", "proposed", "--status", "live", "--agent", "filer"],
        ["show", "acme-agent", "grant/1"],
        ["show", "acme-agent", "--finding", "fnd_1"],
    ):
        code, output = _run(["grants", *arguments], capsys)
        assert code == 0
        assert "idempotency_key" not in output
        operations.append(output["operation"])

    assert operations == ["compass.grants.list", "compass.grants.show", "compass.grants.show"]
    assert all("Idempotency-Key" not in request.headers for request in fake.requests)


@pytest.mark.parametrize("arguments", [[], ["grant-1", "--finding", "fnd_1"]])
def test_grants_show_takes_a_proposal_or_a_finding(
    arguments: list[str], cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["grants", "show", "acme-agent", *arguments], capsys)

    assert code == 2
    assert "PROPOSAL_ID or --finding" in output["error"]["message"]
    assert fake.requests == []


def test_grants_propose_sends_only_the_given_options_and_prints_the_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("POST", f"{_AGENT}/findings/fnd_1/propose-grant"): [
                httpx.Response(200, json={"proposal_id": "grant-1", "status": "proposed"})
            ]
        }
    )

    plain_code, plain = _run(["grants", "propose", "acme-agent", "fnd_1"], capsys)
    code, output = _run(
        [
            "grants",
            "propose",
            "acme-agent",
            "fnd_1",
            "--sample-rate-bps",
            "500",
            "--scope",
            "session",
            "--no-expiry",
            "--revoke-threshold",
            "0.1",
            "--idempotency-key",
            "propose-1",
        ],
        capsys,
    )
    timed_code, _timed = _run(
        ["grants", "propose", "acme-agent", "fnd_1", "--expires-in-seconds", "3600"], capsys
    )

    assert (plain_code, code, timed_code) == (0, 0, 0)
    assert plain["operation"] == "compass.grants.propose"
    assert plain["idempotency_key"].startswith("compass-grants.propose-")
    assert output["idempotency_key"] == "propose-1"
    assert fake.requests[1].headers["Idempotency-Key"] == "propose-1"
    assert fake.bodies() == [
        {},
        {
            "expires_in_seconds": None,
            "revoke_threshold": "0.1",
            "sampled_review_rate_bps": 500,
            "scope": "session",
        },
        {"expires_in_seconds": 3600},
    ]


def test_grants_propose_bounds_the_expiry_by_the_runtimes_longest_grant(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    from cayu.approvals.authorization_grants import TOOL_AUTHORIZATION_GRANT_MAX_LIFETIME_SECONDS

    longest = TOOL_AUTHORIZATION_GRANT_MAX_LIFETIME_SECONDS
    fake = cloud(
        {("POST", f"{_AGENT}/findings/fnd_1/propose-grant"): [httpx.Response(200, json={})]}
    )
    propose = ["grants", "propose", "acme-agent", "fnd_1", "--expires-in-seconds"]

    over_code, over = _run([*propose, str(longest + 1)], capsys)
    code, _output = _run([*propose, str(longest)], capsys)

    assert over_code == 2 and over["error"]["category"] == "invalid_input"
    assert code == 0
    assert fake.bodies() == [{"expires_in_seconds": longest}]


def test_grants_propose_help_states_no_default_of_compass(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "grants", "propose", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "30 days" not in help_text and "0.05" not in help_text
    assert "(default workspace)" not in help_text
    assert help_text.count("left out, Compass decides") == 3


def test_grants_decisions_send_the_note(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("POST", f"{_PROPOSALS}/grant-1/{decision}"): [
                httpx.Response(200, json={"proposal_id": "grant-1"})
            ]
            for decision in ("approve", "reject", "revoked", "keep")
        }
    )

    operations = []
    for arguments in (
        ["approve", "acme-agent", "grant-1"],
        ["reject", "acme-agent", "grant-1", "--note", "Too wide"],
        ["revoked", "acme-agent", "grant-1", "--note", "Revoked on the Agent"],
        ["keep", "acme-agent", "grant-1", "--note", "The corrections were a test"],
    ):
        code, output = _run(["grants", *arguments], capsys)
        assert code == 0
        assert output["idempotency_key"].startswith(f"compass-grants.{arguments[0]}-")
        operations.append(output["operation"])

    assert operations == [
        "compass.grants.approve",
        "compass.grants.reject",
        "compass.grants.revoked",
        "compass.grants.keep",
    ]
    assert fake.bodies() == [
        {},
        {"note": "Too wide"},
        {"note": "Revoked on the Agent"},
        {"note": "The corrections were a test"},
    ]


@pytest.mark.parametrize("decision", ["reject", "keep"])
def test_rejecting_or_keeping_a_grant_needs_a_reason(
    decision: str, cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["grants", decision, "acme-agent", "grant-1"], capsys)

    assert code == 2
    assert "--note" in output["error"]["message"]
    assert fake.requests == []


def test_a_decision_on_a_changed_proposal_says_what_it_is_now(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "The proposal is approved, not proposed."
    cloud(
        {
            ("POST", f"{_PROPOSALS}/grant-1/reject"): [
                httpx.Response(
                    409,
                    json={
                        "detail": {
                            "code": "proposal_changed",
                            "message": message,
                            "proposal": {
                                "proposal_id": "grant-1",
                                "status": "approved",
                                "tool": "send_email",
                            },
                        }
                    },
                )
            ]
        }
    )

    code, output = _run(
        ["grants", "reject", "acme-agent", "grant-1", "--note", "No", "--idempotency-key", "r-1"],
        capsys,
    )

    assert code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "code": "proposal_changed",
        "idempotency_key": "r-1",
        "message": f"Cayu Cloud API returned HTTP 409: {message}",
        "proposal": {"status": "approved"},
    }


@pytest.mark.parametrize(
    "code", ["compass_revision_unsupported", "finding_not_accepted", "mandatory_control"]
)
def test_a_refused_proposal_reports_clouds_code_and_message(
    code: str, cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("POST", f"{_AGENT}/findings/fnd_1/propose-grant"): [
                httpx.Response(409, json={"detail": {"code": code, "message": "Why it is not."}})
            ]
        }
    )

    exit_code, output = _run(
        ["grants", "propose", "acme-agent", "fnd_1", "--idempotency-key", "p-1"], capsys
    )

    assert exit_code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "code": code,
        "idempotency_key": "p-1",
        "message": "Cayu Cloud API returned HTTP 409: Why it is not.",
    }


def test_an_older_cloud_says_it_has_no_grant_proposals(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = [httpx.Response(404, json={"detail": "Not Found"})]
    cloud(
        {
            ("GET", _PROPOSALS): missing,
            ("POST", f"{_PROPOSALS}/grant-1/approve"): missing,
            ("GET", f"{_PROPOSALS}/grant-2"): [
                httpx.Response(404, json={"detail": {"code": "not_enrolled", "message": "x"}})
            ],
        }
    )

    read_code, read = _run(["grants", "list", "acme-agent"], capsys)
    write_code, written = _run(
        ["grants", "approve", "acme-agent", "grant-1", "--idempotency-key", "a-1"], capsys
    )
    kept_code, kept = _run(["grants", "show", "acme-agent", "grant-2"], capsys)

    assert (read_code, write_code, kept_code) == (2, 2, 2)
    assert read["error"]["category"] == "compass_grants_unavailable"
    assert written["error"]["category"] == "compass_grants_unavailable"
    assert written["error"]["idempotency_key"] == "a-1"
    assert kept["error"]["code"] == "not_enrolled"


@pytest.mark.parametrize(("command", "route"), [("verify", "verify"), ("pass", "passes")])
def test_a_job_on_a_disabled_enrollment_says_so_and_how_to_enable_it(
    command: str, route: str, cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # Cloud passes Compass's refusal on with its code and a message about the request's state.
    vague = (
        "Compass refused this request because of its current state. Check that state before "
        "choosing another action."
    )
    cloud(
        {
            ("POST", f"{_AGENT}/{route}"): [
                httpx.Response(409, json={"detail": {"code": "disabled", "message": vague}})
            ]
        }
    )

    code, output = _run([command, "acme-agent", "--idempotency-key", "j-1"], capsys)

    assert code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "code": "disabled",
        "idempotency_key": "j-1",
        "message": (
            "Agent acme-agent's Compass enrollment is disabled, so Compass neither checks its "
            "consent nor passes over it. Enroll it again to enable it: `cayu cloud compass "
            "enroll acme-agent --agent NAME`, naming each agent Compass should watch."
        ),
    }


def test_another_refused_job_keeps_clouds_message(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "Agent acme-agent's enrollment didn't finish: enroll it again or disable it."
    cloud(
        {
            ("POST", f"{_AGENT}/verify"): [
                httpx.Response(
                    409, json={"detail": {"code": "enrollment_incomplete", "message": message}}
                )
            ]
        }
    )

    code, output = _run(["verify", "acme-agent", "--idempotency-key", "j-2"], capsys)

    assert code == 2
    assert output["error"]["code"] == "enrollment_incomplete"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 409: {message}"


# `compass model-runs` and `compass probe`: a person allows model runs, and starts each probe.
_MODEL_RUNS = "/v1/applications/acme-agent/compass/model-runs"
_ALLOWANCE = {
    "id": "cmr_1",
    "application_id": "acme-agent",
    "state": "on",
    "fork_budget_usd": "2.50",
    "total_budget_usd": "20",
    "allowed_by": "user:person",
    "allowed_at": "2026-12-08T17:00:00+00:00",
    "expires_at": "2026-12-15T17:00:00+00:00",
    "spent_usd": None,
    "last_probe_at": None,
    "ended_at": None,
    "ended_by": None,
    "end_reason": None,
    "end_note": None,
}


def test_compass_help_lists_model_runs_and_probe(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "--help"])

    assert raised.value.code == 0
    help_text = capsys.readouterr().out
    assert "model-runs" in help_text
    assert "probe" in help_text


def test_model_runs_allow_sends_the_caps_and_expiry_and_prints_clouds_answer(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    allowed = {"model_runs": _ALLOWANCE, "fork_controller": {"name": "compass"}, "service": None}
    fake = cloud({("PUT", _MODEL_RUNS): [httpx.Response(200, json=allowed)]})

    code, output = _run(
        [
            "model-runs",
            "allow",
            "acme-agent",
            "--fork-budget-usd",
            "2.50",
            "--total-budget-usd",
            "20",
            "--expires-in-hours",
            "48",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "compass.model-runs.allow"
    assert output["result"] == allowed
    (request,) = fake.requests
    assert request.headers["Authorization"] == "Bearer login-token"
    assert fake.bodies() == [
        {"fork_budget_usd": "2.50", "total_budget_usd": "20", "expires_in_hours": 48}
    ]


def test_model_runs_allow_leaves_the_expiry_to_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    allowed = {"model_runs": _ALLOWANCE, "fork_controller": {}, "service": None}
    fake = cloud({("PUT", _MODEL_RUNS): [httpx.Response(200, json=allowed)]})

    code, _output = _run(
        ["model-runs", "allow", "acme-agent", "--fork-budget-usd", "1", "--total-budget-usd", "1"],
        capsys,
    )

    assert code == 0
    assert fake.bodies() == [{"fork_budget_usd": "1", "total_budget_usd": "1"}]


@pytest.mark.parametrize(
    ("options", "body"),
    [
        # No cap: nothing is sent for one, so Cloud never reads a zero or a made-up bound.
        ([], {}),
        (["--total-budget-usd", "20"], {"total_budget_usd": "20"}),
        (["--fork-budget-usd", "2.50"], {"fork_budget_usd": "2.50"}),
        (
            [
                "--total-budget-usd",
                "20",
                "--reservation-input-tokens",
                "200000",
                "--reservation-output-tokens",
                "16000",
            ],
            {
                "total_budget_usd": "20",
                "reservation_input_tokens": 200_000,
                "reservation_output_tokens": 16_000,
            },
        ),
        # Cloud checks the pair and its upper limit; the CLI passes on what it was given.
        (["--reservation-output-tokens", "16000"], {"reservation_output_tokens": 16_000}),
    ],
)
def test_model_runs_allow_sends_only_the_caps_and_reservation_given(
    cloud, options: list[str], body: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    allowed = {"model_runs": _ALLOWANCE, "fork_controller": {}, "service": None}
    fake = cloud({("PUT", _MODEL_RUNS): [httpx.Response(200, json=allowed)]})

    code, _output = _run(["model-runs", "allow", "acme-agent", *options], capsys)

    assert code == 0
    assert fake.bodies() == [body]


def test_model_runs_allow_help_says_the_caps_are_optional(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "model-runs", "allow", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "without it no fork has a cap of its own" in help_text
    assert "--reservation-input-tokens TOKENS" in help_text
    assert "can't read the Agent's models' limits" in help_text


def test_model_runs_allow_refuses_a_fork_cap_above_the_total_before_sending(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})
    caps = ["--fork-budget-usd", "5", "--total-budget-usd", "2"]

    code, output = _run(["model-runs", "allow", "acme-agent", *caps], capsys)

    assert code == 2
    assert output["error"] == {
        "category": "invalid_input",
        "message": (
            "--fork-budget-usd is the most one fork may spend, so it can't be above "
            "--total-budget-usd."
        ),
    }
    assert fake.requests == []


@pytest.mark.parametrize(
    "options",
    [
        ["--fork-budget-usd", "0", "--total-budget-usd", "2"],
        ["--fork-budget-usd", "1e2", "--total-budget-usd", "200"],
        ["--fork-budget-usd", "1", "--total-budget-usd", "-2"],
        ["--fork-budget-usd", "1", "--total-budget-usd", "2", "--expires-in-hours", "0"],
        ["--expires-in-hours", "-3"],
        ["--expires-in-hours", "a week"],
        ["--reservation-input-tokens", "0"],
        ["--reservation-output-tokens", "-5"],
        ["--reservation-input-tokens", "many"],
    ],
)
def test_model_runs_allow_refuses_caps_and_expiries_cloud_doesnt_take(
    cloud, options: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["model-runs", "allow", "acme-agent", *options], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


def test_model_runs_allow_sends_any_positive_expiry_and_cap_for_cloud_to_judge(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    allowed = {"model_runs": _ALLOWANCE, "fork_controller": {}, "service": None}
    fake = cloud({("PUT", _MODEL_RUNS): [httpx.Response(200, json=allowed)]})
    options = ["--total-budget-usd", "123456789.1234567", "--expires-in-hours", "100000"]

    code, _output = _run(["model-runs", "allow", "acme-agent", *options], capsys)

    assert code == 0
    assert fake.bodies() == [{"total_budget_usd": "123456789.1234567", "expires_in_hours": 100000}]


def _invalid(field: str, message: str) -> httpx.Response:
    detail = [{"loc": ["body", field], "type": "less_than_equal", "msg": message}]
    return httpx.Response(422, json={"detail": detail})


def test_a_value_clouds_validation_refuses_is_shown_in_clouds_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    said = "Input should be less than or equal to 99"
    fake = cloud(
        {
            ("PUT", _MODEL_RUNS): [_invalid("expires_in_hours", said)],
            ("POST", f"{_AGENT}/probes"): [_invalid("trials", said)],
            ("PUT", _AGENT): [_invalid("max_forks", said)],
        }
    )
    variant = ["--kind", "variant", "--cursor", "3", "--trials", "500"]

    allow_code, allow = _run(
        ["model-runs", "allow", "acme-agent", "--expires-in-hours", "744"], capsys
    )
    run_code, run = _run(
        ["probe", "run", "acme-agent", "ses_1", *variant, "--idempotency-key", "probe-9"], capsys
    )
    enroll_code, enroll = _run(
        ["enroll", "acme-agent", "--agent", "finder", "--max-forks", "500"], capsys
    )

    assert (allow_code, run_code, enroll_code) == (2, 2, 2)
    assert allow["error"]["message"] == f"Cayu Cloud refused the request (expires_in_hours): {said}"
    assert run["error"]["message"] == f"Cayu Cloud refused the request (trials): {said}"
    assert run["error"]["idempotency_key"] == "probe-9"
    assert enroll["error"]["message"] == f"Cayu Cloud refused the request (max_forks): {said}"
    assert len(fake.requests) == 3


def test_model_runs_help_states_no_limit_or_default_of_clouds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "model-runs", "allow", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "720" not in help_text and "168" not in help_text and "a week" not in help_text
    assert "left out, Cayu Cloud decides how long it lasts" in help_text


def test_model_runs_off_sends_a_long_note_for_cloud_to_judge(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    note = "n" * 5_000
    ended = {"model_runs": None, "ended": None, "service": None}
    fake = cloud({("DELETE", f"{_MODEL_RUNS}?note={note}"): [httpx.Response(200, json=ended)]})

    code, _output = _run(["model-runs", "off", "acme-agent", "--note", note], capsys)

    assert code == 0
    assert len(fake.requests) == 1


def test_model_runs_show_and_off_call_the_allowance_route(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    shown = {"model_runs": _ALLOWANCE, "history": [_ALLOWANCE]}
    ended = {
        "model_runs": None,
        "ended": {**_ALLOWANCE, "state": "ended", "end_reason": "turned_off"},
        "service": None,
    }
    fake = cloud(
        {
            ("GET", _MODEL_RUNS): [httpx.Response(200, json=shown)],
            ("DELETE", f"{_MODEL_RUNS}?note=Done+probing"): [httpx.Response(200, json=ended)],
            ("DELETE", _MODEL_RUNS): [httpx.Response(200, json={**ended, "ended": None})],
        }
    )

    show_code, show = _run(["model-runs", "show", "acme-agent"], capsys)
    off_code, off = _run(["model-runs", "off", "acme-agent", "--note", "Done probing"], capsys)
    again_code, again = _run(["model-runs", "off", "acme-agent"], capsys)

    assert (show_code, off_code, again_code) == (0, 0, 0)
    assert (show["operation"], show["result"]) == ("compass.model-runs.show", shown)
    assert (off["operation"], off["result"]) == ("compass.model-runs.off", ended)
    assert again["result"]["ended"] is None
    assert [request.method for request in fake.requests] == ["GET", "DELETE", "DELETE"]
    assert "Idempotency-Key" not in fake.requests[1].headers


def test_probe_plan_sends_the_window_under_a_key_for_the_named_agent(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    planned = {"agent": "finder", "job": {"job_id": "job_1", "kind": "probe_plan"}}
    fake = cloud(
        {("POST", f"{_AGENT}/probes/plan?agent=finder"): [httpx.Response(202, json=planned)]}
    )

    code, output = _run(
        [
            "probe",
            "plan",
            "acme-agent",
            "--start",
            "2026-12-01T00:00:00Z",
            "--end",
            "2026-12-08T00:00:00+00:00",
            "--limit",
            "5",
            "--agent",
            "finder",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "compass.probe.plan"
    assert output["result"] == planned
    key = output["idempotency_key"]
    assert key.startswith("compass-probe.plan-")
    (request,) = fake.requests
    assert request.headers["Idempotency-Key"] == key
    assert fake.bodies() == [
        {"start": "2026-12-01T00:00:00+00:00", "end": "2026-12-08T00:00:00+00:00", "limit": 5}
    ]


@pytest.mark.parametrize(
    ("window", "message"),
    [
        (
            ["--start", "2026-12-08T00:00:00Z", "--end", "2026-12-01T00:00:00Z"],
            "--start must be before --end.",
        ),
        (["--start", "2026-12-01T00:00:00", "--end", "2026-12-08T00:00:00Z"], "time zone"),
        (["--start", "yesterday", "--end", "2026-12-08T00:00:00Z"], "ISO 8601"),
    ],
)
def test_probe_plan_refuses_a_window_compass_cant_read(
    cloud, capsys: pytest.CaptureFixture[str], window: list[str], message: str
) -> None:
    fake = cloud({})

    code, output = _run(["probe", "plan", "acme-agent", *window], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert message in output["error"]["message"]
    assert fake.requests == []


def test_probe_run_sends_compass_probe_run_options_as_request_fields(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    started = {"agent": "finder", "job": {"job_id": "job_1", "kind": "probe"}}
    fake = cloud({("POST", f"{_AGENT}/probes"): [httpx.Response(202, json=started)]})

    code, output = _run(
        [
            "probe",
            "run",
            "acme-agent",
            "ses_1",
            "--kind",
            "variant",
            "--cursor",
            "12",
            "--instructions",
            "Check the ledger before filing.",
            "--model",
            "model-b",
            "--fact",
            "The ledger closes at 5 PM.",
            "--fact",
            "Refunds post the next day.",
            "--host-tool",
            "ledger.read",
            "--trials",
            "4",
            "--fixed-if",
            "ledger",
            "--role",
            "failure",
            "--finish",
            "Say what you do next.",
            "--answer-format",
            "ANSWER: (?P<answer>.+)",
            "--attach-to",
            "fnd_1",
            "--idempotency-key",
            "probe-1",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "compass.probe.run"
    assert output["result"] == started
    assert output["idempotency_key"] == "probe-1"
    (request,) = fake.requests
    assert request.headers["Idempotency-Key"] == "probe-1"
    assert fake.bodies() == [
        {
            "source_session_id": "ses_1",
            "kind": "variant",
            "cursor": 12,
            "instructions": "Check the ledger before filing.",
            "model": "model-b",
            "facts": ["The ledger closes at 5 PM.", "Refunds post the next day."],
            "host_tools": ["ledger.read"],
            "trials": 4,
            "fixed_if": "ledger",
            "role": "failure",
            "finish": "Say what you do next.",
            "answer_format": "ANSWER: (?P<answer>.+)",
            "attach_to": "fnd_1",
        }
    ]


def test_probe_run_of_an_investigation_sends_only_what_was_given(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    started = {"agent": "finder", "job": {"job_id": "job_2", "kind": "probe"}}
    fake = cloud({("POST", f"{_AGENT}/probes"): [httpx.Response(202, json=started)]})

    code, output = _run(
        ["probe", "run", "acme-agent", "ses_1", "--kind", "investigation", "--question", "Why?"],
        capsys,
    )

    assert code == 0
    assert output["idempotency_key"].startswith("compass-probe.run-")
    assert fake.bodies() == [
        {"source_session_id": "ses_1", "kind": "investigation", "question": "Why?"}
    ]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--kind", "investigation"], "An investigation asks a question: give --question."),
        (
            ["--kind", "variant", "--instructions", "x"],
            "A variant reruns one step: give --cursor, the step's checkpoint.",
        ),
    ],
)
def test_probe_run_refuses_a_request_compass_cant_run_before_sending(
    cloud, capsys: pytest.CaptureFixture[str], options: list[str], message: str
) -> None:
    fake = cloud({})

    code, output = _run(["probe", "run", "acme-agent", "ses_1", *options], capsys)

    assert code == 2
    assert output["error"] == {"category": "invalid_input", "message": message}
    assert fake.requests == []


def test_probe_commands_send_large_counts_for_compass_to_judge(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    planned = {"agent": "finder", "job": {"job_id": "job_1", "kind": "probe_plan"}}
    started = {"agent": "finder", "job": {"job_id": "job_2", "kind": "probe"}}
    fake = cloud(
        {
            ("POST", f"{_AGENT}/probes/plan"): [httpx.Response(202, json=planned)],
            ("POST", f"{_AGENT}/probes"): [httpx.Response(202, json=started)],
        }
    )
    window = ["--start", "2026-12-01T00:00:00Z", "--end", "2026-12-08T00:00:00Z"]
    facts = [option for index in range(30) for option in ("--fact", f"fact {index}")]
    tools = [option for index in range(30) for option in ("--host-tool", f"tool_{index}")]
    variant = ["--kind", "variant", "--cursor", str(2**70), "--trials", "500"]

    plan_code, _plan = _run(["probe", "plan", "acme-agent", *window, "--limit", "900"], capsys)
    run_code, _run_output = _run(
        ["probe", "run", "acme-agent", "ses_1", *variant, *facts, *tools], capsys
    )

    assert (plan_code, run_code) == (0, 0)
    plan_body, run_body = fake.bodies()
    assert plan_body["limit"] == 900
    assert run_body["cursor"] == 2**70
    assert run_body["trials"] == 500
    assert len(run_body["facts"]) == 30 and len(run_body["host_tools"]) == 30


@pytest.mark.parametrize(
    "options",
    [
        [
            "plan",
            "acme-agent",
            "--start",
            "2026-12-01T00:00:00Z",
            "--end",
            "2026-12-08T00:00:00Z",
            "--limit",
            "0",
        ],
        [
            "plan",
            "acme-agent",
            "--start",
            "2026-12-01T00:00:00Z",
            "--end",
            "2026-12-08T00:00:00Z",
            "--limit",
            "ten",
        ],
        ["run", "acme-agent", "ses_1", "--kind", "variant", "--cursor", "3", "--trials", "0"],
        ["run", "acme-agent", "ses_1", "--kind", "variant", "--cursor", "3", "--trials", "x"],
        ["run", "acme-agent", "ses_1", "--kind", "variant", "--cursor", "-1"],
    ],
)
def test_probe_commands_refuse_a_count_that_isnt_a_positive_whole_number(
    cloud, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    fake = cloud({})

    code, output = _run(["probe", *options], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


@pytest.mark.parametrize("command", [["plan"], ["run"]])
def test_probe_help_states_no_limit_or_default_of_compass(
    capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compass", "probe", *command, "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "at most 20" not in help_text and "1 to 50" not in help_text
    assert "(default 3," not in help_text and "(default 10)" not in help_text
    assert "Compass decides how many" in help_text
    assert "(the default)" not in help_text and "By default it holds none" not in help_text
    assert "next action and why" not in help_text


def test_probe_run_takes_one_outcome_rule(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})
    rules = ["--fixed-if", "a", "--kept-if", "b"]

    code, output = _run(
        ["probe", "run", "acme-agent", "ses_1", "--kind", "variant", "--cursor", "3", *rules],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


def test_probe_show_reads_one_probe(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    probe = {"agent": "finder", "probe": {"probe_id": "prb/1", "cost": None}}
    cloud({("GET", f"{_AGENT}/probes/prb%2F1"): [httpx.Response(200, json=probe)]})

    code, output = _run(["probe", "show", "acme-agent", "prb/1"], capsys)

    assert code == 0
    assert (output["operation"], output["result"]) == ("compass.probe.show", probe)


_ALLOW = (
    "`cayu cloud compass model-runs allow acme-agent --fork-budget-usd AMOUNT "
    "--total-budget-usd AMOUNT`"
)


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (
            403,
            "person_required",
            "Only a person signed in with `cayu cloud login` may plan, start or read a Compass "
            "probe; an API key, or an Agent's or Compass's own credentials, can't.",
        ),
        (
            403,
            "developer_required",
            "Only a developer or an administrator of the Organization may plan, start or read "
            "a Compass probe; a member can't.",
        ),
        (
            409,
            "model_runs_not_allowed",
            "Compass may not run the model on Agent acme-agent now: no allowance is on, or it "
            "ended when it expired or its total was spent. A signed-in developer or admin "
            f"allows it with {_ALLOW}; `cayu cloud compass model-runs show acme-agent` shows "
            "the last allowance and how it ended. If one was just allowed, Compass may not "
            "have seen it yet: `cayu cloud compass verify acme-agent --wait` has it check "
            "again.",
        ),
        (
            409,
            "probes_unsupported",
            "This Organization's Compass doesn't run probes yet, so nothing was planned or "
            "started. It does once it runs a Compass release that serves them.",
        ),
        (
            409,
            "model_unpriced",
            "The model the agent in Agent acme-agent runs on has no price, so its fork caps "
            "can't hold a fork's spend, and Compass doesn't fork it. Cayu Cloud said: Why "
            "it is not.",
        ),
        (
            409,
            "not_forkable",
            "Agent acme-agent says the agent can't be forked now, so Compass doesn't start a "
            "probe on it. Cayu Cloud said: Why it is not.",
        ),
        (
            409,
            "disabled",
            "Agent acme-agent's Compass enrollment is disabled, so Compass neither plans nor "
            "runs probes on it. Enroll it again to enable it: `cayu cloud compass enroll "
            "acme-agent --agent NAME`, naming each agent Compass should watch.",
        ),
        (
            409,
            "cost_budget_unpriced",
            "Agent acme-agent's Compass enrollment caps its cost (max_cost) in a way Compass "
            "on Cayu Cloud can't price, so Compass doesn't run probes on it. Cayu Cloud said: "
            "Why it is not.",
        ),
        (
            422,
            "invalid_request",
            "Compass can't run the probe as asked; nothing was started. Cayu Cloud said: Why "
            "it is not.",
        ),
        (
            422,
            "agent_required",
            "Agent acme-agent's Compass enrollment watches several agents: name the one to "
            "probe with --agent NAME.",
        ),
    ],
)
def test_a_refused_probe_says_why_in_plain_words_and_keeps_code_and_key(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    detail = {"code": code, "message": "Why it is not."}
    cloud({("POST", f"{_AGENT}/probes"): [httpx.Response(status, json={"detail": detail})]})

    exit_code, output = _run(
        [
            "probe",
            "run",
            "acme-agent",
            "ses_1",
            "--kind",
            "investigation",
            "--question",
            "Why?",
            "--idempotency-key",
            "probe-1",
        ],
        capsys,
    )

    assert exit_code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "code": code,
        "idempotency_key": "probe-1",
        "message": message,
    }


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (
            403,
            "person_required",
            "Only a person signed in with `cayu cloud login` may allow or turn off Compass "
            "model runs; an API key, or an Agent's or Compass's own credentials, can't.",
        ),
        (
            409,
            "compass_not_enrolled",
            "Agent acme-agent isn't enrolled in Compass, or its fork controller isn't "
            "Compass's, so Compass can't be allowed to run the model on it. Enroll it first: "
            "`cayu cloud compass enroll acme-agent --agent NAME`.",
        ),
        # Refusals with nothing to add keep Cloud's code and message.
        (409, "service_busy", "Cayu Cloud API returned HTTP 409: Why it is not."),
        (422, "fork_budget_above_total", "Cayu Cloud API returned HTTP 422: Why it is not."),
        (503, "compass_unavailable", "Cayu Cloud API returned HTTP 503: Why it is not."),
    ],
)
def test_a_refused_allowance_reports_its_code_and_what_to_do(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    detail = {"code": code, "message": "Why it is not."}
    cloud({("PUT", _MODEL_RUNS): [httpx.Response(status, json={"detail": detail})]})

    exit_code, output = _run(
        ["model-runs", "allow", "acme-agent", "--fork-budget-usd", "1", "--total-budget-usd", "2"],
        capsys,
    )

    assert exit_code == 2
    assert output["error"] == {
        "category": "api_request_rejected",
        "code": code,
        "message": message,
    }


@pytest.mark.parametrize(
    ("arguments", "route", "category", "message"),
    [
        (
            ["model-runs", "show", "acme-agent"],
            ("GET", _MODEL_RUNS),
            "compass_model_runs_unavailable",
            "No Agent acme-agent in this Organization, or this Cayu Cloud can't allow Compass "
            "model runs yet.",
        ),
        (
            ["probe", "show", "acme-agent", "prb_1"],
            ("GET", f"{_AGENT}/probes/prb_1"),
            "compass_probe_not_found",
            "Compass has no probe prb_1 of Agent acme-agent's watched agents, or there's no "
            "Agent acme-agent in this Organization.",
        ),
        (
            [
                "probe",
                "plan",
                "acme-agent",
                "--start",
                "2026-12-01T00:00:00Z",
                "--end",
                "2026-12-02T00:00:00Z",
            ],
            ("POST", f"{_AGENT}/probes/plan"),
            "application_not_found",
            "No Agent acme-agent in this Organization, or it isn't enrolled in Compass, or "
            "this Cayu Cloud has no Compass probes yet.",
        ),
    ],
)
def test_a_bare_404_names_what_isnt_there(
    cloud,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    route: tuple[str, str],
    category: str,
    message: str,
) -> None:
    cloud({route: [httpx.Response(404, json={"detail": "Not Found"})]})

    code, output = _run(arguments, capsys)

    assert code == 2
    assert output["error"]["category"] == category
    assert output["error"]["message"] == message


def test_a_compass_too_old_for_probes_is_probes_unsupported_even_for_show(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {"code": "probes_unsupported", "message": "Too old."}
    cloud({("GET", f"{_AGENT}/probes/prb_1"): [httpx.Response(409, json={"detail": detail})]})

    code, output = _run(["probe", "show", "acme-agent", "prb_1"], capsys)

    assert code == 2
    assert output["error"]["code"] == "probes_unsupported"
    assert output["error"]["message"].startswith("This Organization's Compass doesn't run probes")


def test_probe_run_wait_follows_the_job_and_prints_the_probe(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    probe = {"probe": {"probe_id": "prb_1", "state": "done"}, "attached": True}
    fake = cloud(
        {
            ("POST", f"{_AGENT}/probes"): [
                httpx.Response(
                    202,
                    json={"agent": "finder", "job": {"job_id": "job_1", "status": "queued"}},
                )
            ],
            ("GET", f"{_AGENT}/jobs/job_1"): [
                httpx.Response(200, json={"job_id": "job_1", "status": "running"}),
                httpx.Response(503, json={"detail": "busy"}),
                httpx.Response(
                    200, json={"job_id": "job_1", "status": "succeeded", "result": probe}
                ),
            ],
        }
    )

    code, output = _run(
        [
            "probe",
            "run",
            "acme-agent",
            "ses_1",
            "--kind",
            "investigation",
            "--question",
            "Why?",
            "--wait",
            "--poll-seconds",
            "1",
            "--idempotency-key",
            "probe-1",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "compass.probe.run"
    assert output["result"] == probe
    assert (output["agent"], output["job_id"]) == ("finder", "job_1")
    assert output["idempotency_key"] == "probe-1"
    assert [request.method for request in fake.requests] == ["POST", "GET", "GET", "GET"]


def test_probe_plan_wait_prints_the_checkpoints(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    plan = {"checkpoints": [{"session_id": "ses_1", "transcript_cursor": 4}]}
    cloud(
        {
            ("POST", f"{_AGENT}/probes/plan"): [
                httpx.Response(202, json={"agent": "finder", "job": {"job_id": "job_1"}})
            ],
            ("GET", f"{_AGENT}/jobs/job_1"): [
                httpx.Response(200, json={"job_id": "job_1", "status": "succeeded", "result": plan})
            ],
        }
    )

    code, output = _run(
        [
            "probe",
            "plan",
            "acme-agent",
            "--start",
            "2026-12-01T00:00:00Z",
            "--end",
            "2026-12-02T00:00:00Z",
            "--wait",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "compass.probe.plan"
    assert output["result"] == plan


def test_probe_run_wait_fails_with_the_jobs_error_and_code(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    failed = {
        "job_id": "job_1",
        "agent": "finder",
        "status": "failed",
        "error": "The Agent doesn't allow model runs now.",
        "error_code": "model_runs_not_allowed",
    }
    cloud(
        {
            ("POST", f"{_AGENT}/probes"): [
                httpx.Response(202, json={"agent": "finder", "job": {"job_id": "job_1"}})
            ],
            ("GET", f"{_AGENT}/jobs/job_1"): [httpx.Response(200, json=failed)],
        }
    )

    code, output = _run(
        [
            "probe",
            "run",
            "acme-agent",
            "ses_1",
            "--kind",
            "investigation",
            "--question",
            "Why?",
            "--wait",
            "--idempotency-key",
            "probe-1",
        ],
        capsys,
    )

    assert code == 2
    error = output["error"]
    assert error["category"] == "compass_job_failed"
    assert error["message"] == (
        "Job job_1 (agent finder) failed: The Agent doesn't allow model runs now."
    )
    assert error["error_code"] == "model_runs_not_allowed"
    assert error["idempotency_key"] == "probe-1"
    assert error["job_ids"] == ["job_1"]


def test_probe_run_wait_times_out_with_the_job_command(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = iter(range(0, 10_000, 10))
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("cayu.cli._cloud_compass.time.monotonic", lambda: float(next(clock)))
    cloud(
        {
            ("POST", f"{_AGENT}/probes"): [
                httpx.Response(202, json={"agent": "finder", "job": {"job_id": "job_1"}})
            ],
            ("GET", f"{_AGENT}/jobs/job_1"): [
                httpx.Response(200, json={"job_id": "job_1", "status": "running"})
            ],
        }
    )

    code, output = _run(
        [
            "probe",
            "run",
            "acme-agent",
            "ses_1",
            "--kind",
            "investigation",
            "--question",
            "Why?",
            "--wait",
            "--wait-seconds",
            "25",
            "--idempotency-key",
            "probe-1",
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "wait_timeout"
    assert "cayu cloud compass job acme-agent JOB_ID" in output["error"]["message"]
    assert output["error"]["job_ids"] == ["job_1"]
