"""`cayu cloud organizations limits show|set` over Cloud's Organization limits routes."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_features import cloud as _cloud

from cayu.cli import main
from cayu.cli._cloud_organization_limits import render_organization_limits

cloud = _cloud

_LIMITS = "/v1/organization/limits"
_CEILINGS = "/v1/organization/limits/ceilings"


def _limits(**changes: object) -> dict[str, Any]:
    return {
        "organization_id": "org_test",
        "limits": {"cpu_millis": 4000, "memory_mb": None, "agents": 5},
        "used": {"cpu_millis": 1500, "memory_mb": 3072, "agents": 2},
        "agents": [
            {
                "application_id": "example-agent",
                "processes": ["web", "worker"],
                "runs": 0,
                "cpu_millis": 1000,
                "memory_mb": 2048,
            },
            {
                "application_id": "example-reports",
                "processes": ["web"],
                "runs": 1,
                "cpu_millis": 500,
                "memory_mb": 1024,
            },
        ],
        "ceilings": _ceilings(),
        **changes,
    }


def _ceilings(amount: str | None = "50", steps: int | None = 40) -> dict[str, Any]:
    return {
        "compass_mission_budget_usd": amount,
        "currency": "USD",
        "run_max_steps": steps,
        "set_by": "user:ada",
        "set_at": "2026-11-30T12:00:00+00:00",
    }


def _refusal(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


def _json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "organizations", "limits", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "organizations", "limits", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_organizations_help_lists_limits(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["cloud", "organizations", "--help"])
    assert "limits" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["cloud", "organizations", "limits", "--help"])
    help_text = capsys.readouterr().out
    assert "show" in help_text
    assert "set" in help_text


def test_show_prints_the_limits_use_agents_and_ceilings(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _LIMITS): httpx.Response(200, json=_limits())})

    code, out, err = _text(["show"], capsys)

    assert code == 0
    assert out.splitlines() == [
        "Organization org_test",
        "  Limits the Cayu Cloud install sets:",
        "    LIMIT             USED  MAXIMUM",
        "    CPU (millicores)  1500  4000",
        "    Memory (MB)       3072  none",
        "    Running Agents    2     5",
        "  Agents that count:",
        "    AGENT            PROCESSES    RUNS  CPU (MILLICORES)  MEMORY (MB)",
        "    example-agent    web, worker  0     1000              2048",
        "    example-reports  web          1     500               1024",
        "  Ceilings its admin sets:",
        "    Highest mission stop limit: 50 USD",
        "    Steps per run: 40",
        "    Set: 2026-11-30T12:00:00+00:00 by user:ada",
    ]
    # A read says nothing about where it acts.
    assert "acting in" not in err
    (request,) = fake.requests
    assert (request.method, request.headers["authorization"]) == ("GET", "Bearer login-token")


def test_show_json_is_clouds_answer_in_the_envelope(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _LIMITS): httpx.Response(200, json=_limits())})

    code, output = _json(["show"], capsys)

    assert code == 0
    assert output["ok"] is True
    assert output["operation"] == "organizations.limits.show"
    assert output["result"] == _limits()


def test_show_with_no_limits_no_agents_and_no_ceiling_set(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unset = _limits(
        limits={"cpu_millis": None, "memory_mb": None, "agents": None},
        used={"cpu_millis": 0, "memory_mb": 0, "agents": 0},
        agents=[],
        ceilings={
            "compass_mission_budget_usd": None,
            "currency": "USD",
            "run_max_steps": None,
            "set_by": None,
            "set_at": None,
        },
    )
    cloud({("GET", _LIMITS): httpx.Response(200, json=unset)})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert "    CPU (millicores)  0     none" in out
    assert "  Agents that count: none" in out
    assert out.splitlines()[-2:] == [
        "    Highest mission stop limit: none",
        "    Steps per run: none",
    ]


def test_a_cloud_without_the_run_ceiling_says_it_isnt_offered(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    older = _ceilings()
    del older["run_max_steps"]
    cloud({("GET", _LIMITS): httpx.Response(200, json=_limits(ceilings=older))})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert "    Highest mission stop limit: 50 USD" in out
    assert "    Steps per run: not offered by this Cayu Cloud" in out


def test_a_cloud_without_ceilings_shows_its_limits_and_says_they_arent_offered(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    older = _limits()
    del older["ceilings"]
    cloud({("GET", _LIMITS): httpx.Response(200, json=older)})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert "    Running Agents    2     5" in out
    assert out.splitlines()[-1] == "  Ceilings: not offered by this Cayu Cloud"

    code, output = _json(["show"], capsys)
    assert code == 0
    assert output["result"]["ceilings"] is None


def test_a_limit_cloud_adds_is_shown_by_its_own_name(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _LIMITS): httpx.Response(
                200,
                json=_limits(
                    limits={"cpu_millis": 4000, "gpus": 2},
                    used={"cpu_millis": 0, "gpus": 1, "agents": 0},
                ),
            )
        }
    )

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert "    gpus              1     2" in out
    assert "    Running Agents    0     none" in out


def _quotas() -> list[dict[str, Any]]:
    return [
        {
            "name": "cayu_models",
            "title": "Cayu's models",
            "unit": "included or none",
            "value": "none",
            "source": "plan",
            "used": None,
        },
        {
            "name": "total_agents",
            "title": "Agents in total",
            "unit": "Agents",
            "value": None,
            "source": "unset",
            "used": 3,
        },
        {
            "name": "agents",
            "title": "Agents running at once",
            "unit": "Agents",
            "value": 5,
            "source": "override",
            "used": 2,
        },
        {
            "name": "cpu_millis",
            "title": "CPU at once",
            "unit": "millicores",
            "value": 4000,
            "source": "install",
            "used": 1500,
        },
        {
            "name": "memory_mb",
            "title": "Memory at once",
            "unit": "MB",
            "value": None,
            "source": "unset",
            "used": None,
        },
        {
            "name": "always_on",
            "title": "Always-on Agents",
            "unit": "allowed or not",
            "value": False,
            "source": "plan",
            "used": None,
        },
    ]


def test_a_cloud_listing_quotas_shows_them_in_place_of_the_limits(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _LIMITS): httpx.Response(200, json=_limits(quotas=_quotas()))})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert out.splitlines()[:9] == [
        "Organization org_test",
        "  Quotas:",
        "    QUOTA                   VALUE                    FROM",
        "    Cayu's models           not included             plan",
        "    Agents in total         3 Agents used, no limit  default",
        "    Agents running at once  2 of 5 Agents used       override",
        "    CPU at once             1.5 of 4 vCPU used       install",
        "    Memory at once          no limit                 default",
        "    Always-on Agents        not included             plan",
    ]
    assert "Limits the Cayu Cloud install sets" not in out
    assert out.splitlines()[9] == "  Agents that count:"

    code, output = _json(["show"], capsys)
    assert code == 0
    assert output["result"]["quotas"] == _quotas()


def test_a_quota_the_cli_doesnt_know_shows_generically_and_an_unreadable_one_is_left_out(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    quotas = [
        {"name": "gpus", "unit": "GPUs", "value": 2.0, "source": "plan", "used": 1},
        {"name": "sandboxes", "title": "Sandboxes", "unit": "", "value": 10, "source": "new"},
        {"name": "email", "title": "Email", "unit": "sent or not", "value": True, "used": "?"},
        {"name": "models", "title": "Models", "unit": "included or none", "value": "included"},
        {"name": "disk", "title": "Disk", "unit": "GB", "value": 1.5, "used": float("nan")},
        {"name": "mem", "title": "Memory", "unit": "MB", "value": 8192, "used": 512},
        {"name": "mem2", "title": "Memory 2", "unit": "MB", "value": 2048, "used": 1024.0},
        {"name": "mem3", "title": "Memory 3", "unit": "MB", "value": 1000, "used": None},
        {"name": "cpu", "title": "CPU", "unit": "millicores", "value": None, "used": 250},
        {"name": "regions", "title": "Regions", "value": ["eu"], "source": "plan"},
        {"name": "burst", "title": "Burst", "value": float("inf")},
        {"name": "", "title": "Blank", "value": 1},
        {"title": "No name", "value": 1},
        "not a quota",
    ]
    # Python's JSON reader takes NaN and Infinity, which httpx won't send as `json=`.
    answer = json.dumps(_limits(quotas=quotas)).encode()
    headers = {"content-type": "application/json"}
    cloud({("GET", _LIMITS): httpx.Response(200, content=answer, headers=headers)})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert out.splitlines()[1:12] == [
        "  Quotas:",
        "    QUOTA      VALUE                     FROM",
        "    gpus       1 of 2 GPUs used          plan",
        "    Sandboxes  10                        new",
        "    Email      included                  default",
        "    Models     included                  default",
        "    Disk       1.5 GB                    default",
        "    Memory     512 MB of 8 GB used       default",
        "    Memory 2   1 of 2 GB used            default",
        "    Memory 3   1000 MB                   default",
        "    CPU        0.25 vCPU used, no limit  default",
    ]
    assert out.splitlines()[12] == "  Agents that count:"


def test_a_quota_without_a_value_is_left_out_and_only_an_explicit_null_means_no_limit(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    quotas = [
        {"name": "agents", "title": "Agents running at once", "unit": "Agents", "used": 2},
        {
            "name": "total_agents",
            "title": "Agents in total",
            "unit": "Agents",
            "value": None,
            "used": 3,
        },
    ]
    cloud({("GET", _LIMITS): httpx.Response(200, json=_limits(quotas=quotas))})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert out.splitlines()[1:5] == [
        "  Quotas:",
        "    QUOTA            VALUE                    FROM",
        "    Agents in total  3 Agents used, no limit  default",
        "  Agents that count:",
    ]


@pytest.mark.parametrize(
    "quotas",
    [
        [],
        None,
        "none",
        [{"value": 1}],
        [{"name": "x", "value": {}}],
        [{"name": "agents", "unit": "Agents", "used": 2}, {"name": "cpu_millis", "used": 1500}],
    ],
)
def test_a_cloud_with_no_readable_quotas_prints_the_limits_as_before(
    cloud, capsys: pytest.CaptureFixture[str], quotas: object
) -> None:
    cloud({("GET", _LIMITS): httpx.Response(200, json=_limits(quotas=quotas))})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    before = {"operation": "organizations.limits.show", "result": _limits()}
    assert out == render_organization_limits(before) + "\n"
    assert "  Limits the Cayu Cloud install sets:" in out


def test_a_cloud_without_the_limits_route_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})

    code, output = _json(["show"], capsys)

    assert code == 2
    assert output["error"]["category"] == "organization_limits_unsupported"
    assert output["error"]["message"] == (
        "This Cayu Cloud doesn't report the Organization's limits; it may be older than them."
    )


def test_an_invalid_answer_is_refused(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _LIMITS): httpx.Response(200, json={"limits": "none"})})

    code, output = _json(["show"], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"


def test_a_member_is_told_cloud_needs_a_developer(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "Only a developer or an admin can do this."
    cloud({("GET", _LIMITS): _refusal(403, "developer_required", message)})

    code, output = _json(["show"], capsys)

    assert code == 2
    assert output["error"]["code"] == "developer_required"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 403: {message}"


def test_show_acts_in_the_organization_named(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _LIMITS): httpx.Response(200, json=_limits())})

    code = main(["cloud", "--organization", "org_test", "organizations", "limits", "show"])
    captured = capsys.readouterr()
    assert code == 0, captured.out
    assert "acting in Organization Test Organization (org_test)" in captured.err

    # Unlike the rest of `organizations`, it acts in one Organization, so naming another of the
    # login's is checked rather than refused as an option it doesn't take.
    code, output = (
        main(["cloud", "--organization", "org_other", "organizations", "limits", "show", "--json"]),
        json.loads(capsys.readouterr().out),
    )
    assert code == 2
    assert output["error"]["category"] == "organization_mismatch"


def test_set_sends_the_ceiling_and_says_where_it_acts(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("PUT", _CEILINGS): httpx.Response(200, json=_ceilings("12.50"))})

    code, out, err = _text(["set", "--compass-mission-budget-usd", "12.50"], capsys)

    assert code == 0
    (request,) = fake.requests
    assert json.loads(request.content) == {"compass_mission_budget_usd": "12.50"}
    assert out.splitlines() == [
        "Highest mission stop limit: 12.50 USD",
        "Set: 2026-11-30T12:00:00+00:00 by user:ada",
        "Cayu Cloud refuses with over_organization_ceiling an enrollment whose mission budget "
        "is above it, a mission Compass files above it, and a mission a person or an API key "
        "starts with a cost limit above it or unbounded; a start that names no cost limit uses "
        "this limit or a lower one. New work stops at the mission's cost limit. The final cost can be higher. A mission Compass made ready above it isn't started: it waits, and Cloud "
        "tries it again on its later passes. An enrollment saved above it before stays as it is.",
    ]
    assert "acting in Organization Test Organization (org_test)" in err


def test_set_help_says_what_cloud_does_with_each_kind_of_start_above_the_ceiling(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_:
        main(["cloud", "organizations", "limits", "set", "--help"])

    assert exit_.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "a mission a person or an API key starts with a cost limit above it or unbounded" in (
        text
    )
    assert "a start that names no cost limit uses this limit or a lower one" in text
    assert "A mission Compass made ready above it isn't started: it waits" in text
    assert "New work stops at the mission's cost limit. The final cost can be higher." in text
    assert "over_organization_ceiling" in text


def test_set_removes_the_ceiling_with_null(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("PUT", _CEILINGS): httpx.Response(200, json=_ceilings(None))})

    code, output = _json(["set", "--remove-compass-mission-budget"], capsys)

    assert code == 0
    assert json.loads(fake.requests[0].content) == {"compass_mission_budget_usd": None}
    assert output["operation"] == "organizations.limits.set"
    assert output["organization"]["id"] == "org_test"
    assert output["result"]["compass_mission_budget_usd"] is None

    code, out, _ = _text(["set", "--remove-compass-mission-budget"], capsys)
    assert code == 0
    assert out.splitlines()[0] == "Highest mission stop limit: removed"


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--compass-mission-budget-usd", "5", "--remove-compass-mission-budget"],
    ],
)
def test_set_takes_one_amount_or_the_removal(
    cloud, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    fake = cloud({})

    code, output = _json(["set", *options], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (
            _refusal(403, "admin_required", "Only an organization admin can do this."),
            "admin_required",
        ),
        (httpx.Response(403, json={"detail": "Forbidden"}), None),
    ],
)
def test_set_says_it_needs_a_signed_in_admin(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response, code: str | None
) -> None:
    cloud({("PUT", _CEILINGS): answer})

    exit_code, output = _json(["set", "--compass-mission-budget-usd", "50"], capsys)

    assert exit_code == 2
    assert output["error"].get("code") == code
    assert output["error"]["category"] == "organization_admin_required"
    assert output["error"]["message"].endswith(
        "`cayu cloud organizations limits set` needs a signed-in Organization admin "
        "(`cayu cloud login`); an Organization API key can't set ceilings."
    )
    if code is not None:
        assert "Only an organization admin can do this." in output["error"]["message"]


def test_set_reports_clouds_refusal_of_an_amount(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    message = (
        'compass_mission_budget_usd must be a positive amount of US dollars, such as "50" or '
        '"12.50", or null to remove the ceiling.'
    )
    cloud({("PUT", _CEILINGS): _refusal(422, "invalid_ceiling", message)})

    code, output = _json(["set", "--compass-mission-budget-usd", "0"], capsys)

    assert code == 2
    assert output["error"]["code"] == "invalid_ceiling"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 422: {message}"


@pytest.mark.parametrize("answer", [None, httpx.Response(405, json={"detail": "Not Allowed"})])
def test_a_cloud_without_ceilings_says_it_cant_set_them(
    cloud, capsys: pytest.CaptureFixture[str], answer: httpx.Response | None
) -> None:
    cloud({} if answer is None else {("PUT", _CEILINGS): answer})

    code, output = _json(["set", "--compass-mission-budget-usd", "50"], capsys)

    assert code == 2
    assert output["error"]["category"] == "organization_ceilings_unsupported"
    assert output["error"]["message"] == (
        "This Cayu Cloud doesn't offer ceilings for the Organization; it may be older than "
        "them. Nothing changed."
    )


def test_text_is_made_safe_for_the_terminal(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _LIMITS): httpx.Response(200, json=_limits(ceilings=_ceilings("5\x1b[2J")))})

    code, out, _ = _text(["show"], capsys)

    assert code == 0
    assert "\x1b" not in out
    assert "Highest mission stop limit: 5?[2J USD" in out


def test_set_sends_only_the_ceilings_it_names(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("PUT", _CEILINGS): httpx.Response(200, json=_ceilings(steps=25))})

    code, out, err = _text(["set", "--run-max-steps", "25"], capsys)

    assert code == 0
    # The mission budget isn't named, so Cloud leaves it as it is.
    assert json.loads(fake.requests[0].content) == {"run_max_steps": 25}
    assert out.splitlines() == [
        "Steps per run: 25",
        "Set: 2026-11-30T12:00:00+00:00 by user:ada",
        "Cayu Cloud refuses with over_organization_ceiling a settings change that asks an "
        "Agent for more steps per run (config.run.max_steps) or a higher run ceiling of its own "
        "(config.run.ceiling.max_steps). An Agent whose Release runs Cayu 0.24.0 or later gets "
        "the lower of its own run ceiling and this one, and its runs take no more steps; an "
        "older one can't hold it, and its settings say so.",
    ]
    assert "acting in Organization Test Organization (org_test)" in err

    code, _, _ = _text(
        ["set", "--compass-mission-budget-usd", "50", "--run-max-steps", "25"], capsys
    )
    assert code == 0
    assert json.loads(fake.requests[1].content) == {
        "compass_mission_budget_usd": "50",
        "run_max_steps": 25,
    }


def test_set_removes_the_run_ceiling_with_null(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("PUT", _CEILINGS): httpx.Response(200, json=_ceilings(steps=None))})

    code, output = _json(["set", "--remove-run-max-steps"], capsys)

    assert code == 0
    assert json.loads(fake.requests[0].content) == {"run_max_steps": None}
    assert output["result"]["run_max_steps"] is None

    code, out, _ = _text(["set", "--remove-run-max-steps"], capsys)
    assert code == 0
    assert out.splitlines()[0] == "Steps per run: removed"


@pytest.mark.parametrize(
    "options",
    [
        ["--run-max-steps", "25", "--remove-run-max-steps"],
        ["--run-max-steps", "0"],
        ["--run-max-steps", "many"],
    ],
)
def test_set_takes_a_whole_number_of_steps_or_the_removal(
    cloud, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    fake = cloud({})

    code, output = _json(["set", *options], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


def test_set_help_says_what_cloud_does_above_the_run_ceiling(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_:
        main(["cloud", "organizations", "limits", "set", "--help"])

    assert exit_.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "--run-max-steps" in text
    assert "--remove-run-max-steps" in text
    assert "its runs take no more steps" in text


def test_a_cloud_without_the_run_ceiling_says_it_cant_set_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    older = httpx.Response(
        422,
        json={
            "detail": [
                {
                    "type": "extra_forbidden",
                    "loc": ["body", "run_max_steps"],
                    "msg": "Extra inputs are not permitted",
                    "input": 25,
                }
            ]
        },
    )
    cloud({("PUT", _CEILINGS): older})

    code, output = _json(["set", "--run-max-steps", "25"], capsys)

    assert code == 2
    assert output["error"]["category"] == "organization_run_ceiling_unsupported"
    assert output["error"]["message"] == (
        "This Cayu Cloud can't set a ceiling on a run's steps; it may be older than it. "
        "Nothing changed."
    )
