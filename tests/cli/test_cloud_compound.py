"""`cayu cloud compound` calls Cloud's Compound mission routes with the customer login."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import _cloud_compound, main

cloud = _cloud

_ME = "/v1/me"
_ORGANIZATIONS = "/v1/me/organizations"
_APPS = "/v1/applications?lifecycle=all"
_AGENTS = {"items": [{"id": "month-end-close", "name": "Month-end close"}]}
_MISSIONS = "/v1/compound/missions"
_MISSION = f"{_MISSIONS}/mis_1"
_FINGERPRINT = "a" * 64
_IDENTITY = httpx.Response(200, json={"organization_id": "org_1"})
_NAMED = httpx.Response(200, json={"items": [{"id": "org_1", "name": "Acme"}]})
_BRIEF = {
    "schema_version": 1,
    "agent_id": "month-end-close",
    "title": "Fewer manual accruals",
    "requirements": [{"kind": "improvement", "text": "Reverse accruals before posting."}],
}
_DOCS = Path(__file__).resolve().parents[2] / "docs" / "cayu-cloud.md"


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "compound", *arguments])
    return code, json.loads(capsys.readouterr().out)


def _bodies(fake: Any) -> list[tuple[str, str, object, str | None]]:
    return [
        (
            request.method,
            request.url.raw_path.decode(),
            json.loads(request.content) if request.content else None,
            request.headers.get("Idempotency-Key"),
        )
        for request in fake.requests
    ]


def _detail(
    status: str, *, root_failure: dict[str, Any] | None = None, **waiting: int
) -> dict[str, Any]:
    return {
        "mission_id": "mis_1",
        "compound": {"mission": {"status": status}},
        "hosted": {"status": "running", "root_failure": root_failure},
        "waiting_on_person": {"open_requests": 0, "unreviewed_changes": 0, **waiting},
    }


def _failure(consecutive: object, **fields: object) -> dict[str, Any]:
    return {
        "error": "ProviderError: the provider failed",
        "consecutive_failures": consecutive,
        "failed_at": "2026-12-01T20:00:00Z",
        "next_attempt_at": "2026-12-01T20:05:00Z",
        "provider_protocol_reason": None,
        "provider_protocol_stage": None,
        **fields,
    }


def test_help_lists_every_mission_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compound", "--help"])

    assert raised.value.code == 0
    help_text = capsys.readouterr().out
    for command in (
        "start",
        "readiness",
        "evaluation",
        "approve-plan",
        "list",
        "at-a-glance",
        "obstacles",
        "production-results",
        "status",
        "watch",
        "steer",
        "pause",
        "resume",
        "stop",
        "requests",
        "candidates",
        "decisions",
        "changes",
    ):
        assert command in help_text


@pytest.mark.parametrize(
    "required,case_id,limit",
    [
        (False, None, None),
        (True, None, None),
        (True, "case-" + "c" * 32, None),
        (True, None, 1),
        (True, "case-" + "c" * 32, 3),
    ],
)
def test_start_resolves_the_agent_and_sends_the_brief_and_budget_under_a_key(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    required: bool,
    case_id: str | None,
    limit: int | None,
) -> None:
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(_BRIEF))
    budget = tmp_path / "budget.json"
    budget.write_text(json.dumps({"max_cost_microunits": 50_000_000}))
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(
                201, json={"mission_id": "mis_1", "status": "submitted"}
            ),
        }
    )

    code, output = _run(
        [
            "start",
            "--application",
            "Month-end close",
            "--brief",
            str(brief),
            "--budget",
            str(budget),
            *(["--require-confirmed-cases"] if required else []),
            *(["--case-id", case_id] if case_id else []),
            *(["--confirmed-case-candidate-limit", str(limit)] if limit is not None else []),
            "--acceptance-dimension",
            "cost",
            "--idempotency-key",
            "start-1",
        ],
        capsys,
    )

    assert code == 0, output
    assert output["operation"] == "compound.start"
    assert output["idempotency_key"] == "start-1"
    assert output["organization"]["id"] == "org_test"
    assert _bodies(fake)[-1] == (
        "POST",
        _MISSIONS,
        {
            "application_id": "month-end-close",
            "brief": _BRIEF,
            "budget": {"max_cost_microunits": 50_000_000},
            "acceptance_dimension": "cost",
            **({"require_confirmed_cases": True} if required else {}),
            **({"case_id": case_id} if case_id else {}),
            **({"confirmed_case_candidate_limit": limit} if limit is not None else {}),
        },
        "start-1",
    )


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (
            422,
            "compound_refused",
            "Compound could not accept this request. Check its fields before submitting it again.",
        ),
        (
            422,
            "change_too_large",
            "This change exceeds the size Cloud can read. Reduce the change before requesting "
            "review again.",
        ),
        (422, "invalid_compound_record", "A mission improves one of correctness, cost, time."),
        (
            422,
            "over_organization_ceiling",
            "The mission's cost limit is above this Organization's ceiling for one mission.",
        ),
        (
            422,
            "mission_unsealable",
            "Release rel_1 can't be improved on default: it has no held-out split.",
        ),
        (
            409,
            "compound_setting_up",
            "This Organization turned on its own Compound, which Cayu Cloud is still setting "
            "up, so missions can't start yet.",
        ),
        (409, "confirmed_cases_unavailable", "Cloud cannot attach confirmed cases."),
        (409, "confirmed_cases_expired", "Start a new mission with a new key."),
        (422, "confirmed_case_limit_unavailable", "This mission can check at most 2 candidates."),
        (422, "confirmed_case_budget_required", "Set a cost limit for this mission."),
        (422, "confirmed_cases_required", "Require confirmed cases for this mission."),
        (503, "confirmed_case_capacity_unknown", "Retry with the same key."),
        (503, "confirmed_cases_unavailable", "Cloud could not recheck the reader."),
        (409, "portable_allowance_required", "Ask an admin to raise the portable allowance."),
        (503, "portable_allowance_unavailable", "Cloud could not check the portable allowance."),
        (
            409,
            "sealed_cohort_spent",
            "The Release's sealed cohort has too few sealed submissions left for a mission.",
        ),
        (
            409,
            "too_many_open_missions",
            "This Organization already has 3 open missions. Start this one once another ends.",
        ),
        (
            409,
            "builtin_agent",
            "finder is a built-in Agent; no Compound mission changes it.",
        ),
        (
            503,
            "compound_gateway_required",
            "The Organization's own Compound has no Gateway key yet. Try again in a few minutes.",
        ),
        (
            503,
            "compound_grants_required",
            "The Organization's own Compound runs only missions under an evaluation grant, and "
            "this install gives missions none.",
        ),
        (
            503,
            "compound_run_settings_unavailable",
            "The Organization's own Compound has no run settings it can use, so no mission "
            "starts on it.",
        ),
    ],
)
def test_a_refused_start_reports_clouds_code_and_message(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    status: int,
    code: str,
    message: str,
) -> None:
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(_BRIEF))
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(
                status, json={"detail": {"code": code, "message": message}}
            ),
        }
    )

    exit_code, output = _run(
        [
            "start",
            "--application",
            "Month-end close",
            "--brief",
            str(brief),
            "--idempotency-key",
            "start-1",
        ],
        capsys,
    )

    assert exit_code == 2
    assert output["error"]["category"] == "api_request_rejected"
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP {status}: {message}"
    assert output["error"]["idempotency_key"] == "start-1"


def test_start_shows_an_older_clouds_refusal_of_the_candidate_limit(cloud, capsys, tmp_path):
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(_BRIEF))
    error = {
        "loc": ["body", "confirmed_case_candidate_limit"],
        "type": "extra_forbidden",
        "msg": "Extra inputs are not permitted",
        "input": "do not echo",
    }
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(422, json={"detail": [error]}),
        }
    )
    code, output = _run(
        [
            "start",
            "--application",
            "Month-end close",
            "--brief",
            str(brief),
            "--require-confirmed-cases",
            "--confirmed-case-candidate-limit",
            "3",
            "--idempotency-key",
            "start-1",
        ],
        capsys,
    )
    assert code == 2
    assert "confirmed_case_candidate_limit" in output["error"]["message"]
    assert error["msg"] in output["error"]["message"]
    assert error["input"] not in str(output)
    assert output["error"]["idempotency_key"] == "start-1"
    assert sum(request.method == "POST" for request in fake.requests) == 1


_TOO_FEW_SANDBOXES = (
    "This Organization's Compound may hold fewer sandboxes at once than a mission needs, so "
    "the mission wasn't started. A mission needs at least 2 at once: one its builder keeps for "
    "its whole session, and one for each check or trial the builder waits on."
)


@pytest.mark.parametrize(
    ("refused_by", "lift"),
    [
        (
            {"limit": "agent_sandbox_limit", "changed_by": "organization_admin"},
            "An Organization admin can raise the Compound Agent's sandbox limit (`agent_sandbox_limit`)",
        ),
        (
            {"limit": "install.organization_sandbox_limit", "changed_by": "operator"},
            "Ask the install's operator to raise the sandbox limit "
            "(`install.organization_sandbox_limit`)",
        ),
        (
            {"limit": "https://example.com/?token=x", "changed_by": "operator"},
            "Ask the install's operator to raise the sandbox limit",
        ),
        (
            None,
            "Raise the Organization's or the Compound Agent's sandbox limit, or ask the install's "
            "operator to",
        ),
    ],
)
@pytest.mark.parametrize(
    "message",
    [
        None,
        "",
        "Raise the limit described at https://example.com/limits.",
        "Line one\x07 with a control character.",
    ],
    ids=["missing", "empty", "filtered", "control"],
)
def test_a_start_refused_for_too_few_sandboxes_without_a_usable_message_says_who_can_raise_it(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    refused_by: dict[str, str] | None,
    lift: str,
    message: str | None,
) -> None:
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(_BRIEF))
    detail: dict[str, object] = {"code": "sandbox_limit_below_mission"}
    if message is not None:
        detail["message"] = message
    if refused_by is not None:
        detail["refused_by"] = refused_by
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(409, json={"detail": detail}),
        }
    )

    exit_code, output = _run(
        ["start", "--application", "Month-end close", "--brief", str(brief)], capsys
    )

    assert exit_code == 2
    assert output["error"]["code"] == "sandbox_limit_below_mission"
    assert output["error"]["message"] == (
        f"Cayu Cloud API returned HTTP 409: {_TOO_FEW_SANDBOXES} {lift}, then start the "
        "mission again."
    )


# Cloud's refusal of a start beside a mission already open on the Organization's Compound: it
# names the open mission and ends with what to do, past the length most refusals are cut to.
_ANOTHER_MISSION_OPEN = (
    "Another mission is open on this Organization's Compound (mis_open), and it can run "
    "1 mission at a time: it may hold at most 2 sandboxes at once, and each mission needs 2 "
    "(at the least), one its builder holds and one for the scoring the builder waits on. A "
    "mission is open from its start until it ends: waiting for its plan's approval, running "
    "or paused. One run beside it would take the sandboxes the open one scores with, and "
    "neither could finish. This one can start once an open mission ends; `cayu cloud "
    "compound stop MISSION` ends one for good. To run more at once, raise "
    "sandboxBroker.organizationLimit to 4 or more (sandboxBroker.organizationLimit: the "
    "install's operator sets it)."
)


def test_a_start_refused_beside_an_open_mission_shows_clouds_own_message(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(_BRIEF))
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(
                409,
                json={
                    "detail": {
                        "code": "sandbox_limit_below_mission",
                        "message": _ANOTHER_MISSION_OPEN,
                        "refused_by": {
                            "limit": "sandboxBroker.organizationLimit",
                            "changed_by": "operator",
                        },
                    }
                },
            ),
        }
    )

    exit_code, output = _run(
        ["start", "--application", "Month-end close", "--brief", str(brief)], capsys
    )

    assert exit_code == 2
    assert output["error"]["code"] == "sandbox_limit_below_mission"
    assert output["error"]["message"] == (
        f"Cayu Cloud API returned HTTP 409: {_ANOTHER_MISSION_OPEN}"
    )


_GRANT_ENDED = (
    "Mission mis_1's evaluation grant expired, so it can no longer score its candidates or "
    "finish, and {doing} isn't possible. It may still be on its Compound, where Cloud no "
    "longer counts it among the Organization's open missions. Stop it first with `cayu cloud "
    "compound stop mis_1`, then start the mission again."
)


@pytest.mark.parametrize(
    ("arguments", "path", "doing"),
    [
        (
            ["approve-plan", "mis_1", "--plan", _FINGERPRINT, "--idempotency-key", "plan-1"],
            "approve-plan",
            "approving its plan",
        ),
        (["resume", "mis_1", "--idempotency-key", "resume-1"], "resume", "resuming it"),
        (
            ["requests", "answer", "mis_1", "req/1", "--message", "EU", "--idempotency-key", "a"],
            "requests/req%2F1/answer",
            "answering its request",
        ),
    ],
)
def test_a_mission_write_refused_for_an_ended_grant_shows_clouds_own_message(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], path: str, doing: str
) -> None:
    message = _GRANT_ENDED.format(doing=doing)
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/{path}"): httpx.Response(
                409, json={"detail": {"code": "mission_grant_ended", "message": message}}
            ),
        }
    )

    exit_code, output = _run(arguments, capsys)

    assert exit_code == 2
    assert output["error"]["message"] == (
        f"Cayu Cloud API returned HTTP 409 (mission_grant_ended): {message}"
    )


@pytest.mark.parametrize(
    "capacity,expected",
    [
        (
            {"candidate_limit": 5, "candidates_remaining": 3, "pending_approval": True},
            "Requested limit: 5. Candidates remaining: 3. Pending approval: yes.",
        ),
        (
            {"candidate_limit": 5, "candidates_remaining": 0, "pending_approval": True},
            "Requested limit: 5. Candidates remaining: 0. Pending approval: yes.",
        ),
        (
            {"candidate_limit": 5, "candidates_remaining": None, "pending_approval": True},
            "Requested limit: 5. Candidates remaining: unknown. Pending approval: yes.",
        ),
        (
            {"candidate_limit": 3, "candidates_remaining": 0},
            "Candidate limit: 3. Candidates remaining: 0. Pending approval: no.",
        ),
    ],
)
def test_status_shows_confirmed_case_capacity(cloud, capsys, capacity, expected):
    detail = {**_detail("running"), "confirmed_case_capacity": capacity}
    cloud({("GET", _MISSION): httpx.Response(200, json=detail)})

    assert main(["cloud", "compound", "status", "mis_1"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["result"] == detail
    assert expected in output.err
    if capacity.get("pending_approval") and capacity["candidates_remaining"] == 3:
        assert "--confirmed-case-candidate-limit 3" in output.err
    else:
        assert "--confirmed-case-candidate-limit" not in output.err


@pytest.mark.parametrize("shown", [None, 3])
def test_approve_plan_reports_the_bound_limit_and_sends_only_the_count_given(cloud, capsys, shown):
    receipt = {"confirmed_case_capacity": {"candidate_limit": 3, "candidates_remaining": 1}}
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/approve-plan"): httpx.Response(200, json=receipt),
        }
    )
    args = ["approve-plan", "mis_1", "--plan", _FINGERPRINT, "--idempotency-key", "plan"]
    body: dict[str, object] = {"plan_fingerprint": _FINGERPRINT}
    if shown is not None:
        args.extend(["--confirmed-case-candidate-limit", str(shown)])
        body["confirmed_case_candidates_shown"] = shown

    assert main(["cloud", "compound", *args]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["result"] == receipt
    assert "Approved confirmed-case candidate limit: 3." in output.err
    assert _bodies(fake)[-1] == ("POST", f"{_MISSION}/approve-plan", body, "plan")


@pytest.mark.parametrize(("shown", "prefix"), [(3, "Only "), (0, "")])
def test_approve_plan_refuses_a_changed_count_without_retrying(cloud, capsys, shown, prefix):
    reason = f"{prefix}1 candidate can be checked now. Review the new count and approve again to continue."
    error = {"code": "confirmed_case_count_changed", "message": reason}
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/approve-plan"): httpx.Response(409, json={"detail": error}),
        }
    )
    code, output = _run(
        [
            "approve-plan",
            "mis_1",
            "--plan",
            _FINGERPRINT,
            "--confirmed-case-candidate-limit",
            str(shown),
            "--idempotency-key",
            "plan",
        ],
        capsys,
    )

    assert code == 2
    assert output["error"]["code"] == error["code"]
    assert output["error"]["idempotency_key"] == "plan"
    message = output["error"]["message"]
    assert f"preview showed {shown}" in message
    assert reason in message
    assert "compound status mis_1" in message
    assert [item for item in _bodies(fake) if item[0] == "POST"] == [
        (
            "POST",
            f"{_MISSION}/approve-plan",
            {"plan_fingerprint": _FINGERPRINT, "confirmed_case_candidates_shown": shown},
            "plan",
        )
    ]


def test_approve_plan_does_not_drop_the_count_on_an_older_cloud(cloud, capsys):
    field = "confirmed_case_candidates_shown"
    refusal = {
        "loc": ["body", field],
        "type": "extra_forbidden",
        "msg": "Extra inputs are not permitted",
    }
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/approve-plan"): httpx.Response(422, json={"detail": [refusal]}),
        }
    )
    code, output = _run(
        ["approve-plan", "mis_1", "--plan", _FINGERPRINT, "--confirmed-case-candidate-limit", "2"],
        capsys,
    )
    assert code == 2
    assert field in output["error"]["message"]
    assert sum(request.method == "POST" for request in fake.requests) == 1


def test_a_plan_approval_refused_beside_an_open_mission_shows_clouds_own_message(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = _ANOTHER_MISSION_OPEN.replace("This one can start", "This one's plan can be approved")
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/approve-plan"): httpx.Response(
                409, json={"detail": {"code": "sandbox_limit_below_mission", "message": message}}
            ),
        }
    )

    exit_code, output = _run(
        ["approve-plan", "mis_1", "--plan", _FINGERPRINT, "--idempotency-key", "plan-1"], capsys
    )

    assert exit_code == 2
    assert output["error"]["code"] == "sandbox_limit_below_mission"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 409: {message}"


def test_a_brief_that_is_not_a_json_object_is_refused_before_anything_is_sent(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    brief = tmp_path / "brief.json"
    brief.write_text("[]")
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
        }
    )

    code, output = _run(
        ["start", "--application", "month-end-close", "--brief", str(brief)], capsys
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert all(request.method == "GET" for request in fake.requests)


def _improvement(text: object = "Reverse accruals before posting.") -> dict[str, object]:
    return {"kind": "improvement", "text": text}


@pytest.mark.parametrize(
    ("brief", "message"),
    [
        (
            {"objective": "Fewer manual accruals."},
            "The brief's title must be non-empty text.",
        ),
        (
            {"title": "  ", "requirements": [_improvement()]},
            "The brief's title must be non-empty text.",
        ),
        (
            {"title": "Accruals"},
            'The brief\'s requirements must be a list of one or more requirements, each {"kind": '
            '..., "text": ...}.',
        ),
        (
            {"title": "Accruals", "requirements": []},
            'The brief\'s requirements must be a list of one or more requirements, each {"kind": '
            '..., "text": ...}.',
        ),
        (
            {"title": "Accruals", "requirements": [_improvement(), "Reverse accruals."]},
            "The brief's requirements[1] must be a JSON object with a kind and a text.",
        ),
        (
            {"title": "Accruals", "requirements": [{"text": "Reverse accruals."}]},
            "The brief's requirements[0].kind must be one of improvement, must_do.",
        ),
        (
            {"title": "Accruals", "requirements": [_improvement(" ")]},
            "The brief's requirements[0].text must be non-empty text.",
        ),
        (
            {"title": "Accruals", "requirements": [{"kind": "must_do", "text": "Reverse."}]},
            "The brief's requirements[0] is must_do, so its evidence.cases must cite the confirmed "
            "Arena case ids it references.",
        ),
        (
            {"agent_id": "", "title": "Accruals", "requirements": [_improvement()]},
            "The brief's agent_id must be non-empty text; leave it out to use the Agent's id.",
        ),
    ],
)
def test_a_wrong_brief_is_refused_by_field_before_anything_is_sent(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    brief: dict[str, object],
    message: str,
) -> None:
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief))
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
        }
    )

    code, output = _run(["start", "--application", "month-end-close", "--brief", str(path)], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert output["error"]["message"] == message
    assert all(request.method == "GET" for request in fake.requests)


@pytest.mark.parametrize(
    ("brief", "sent"),
    [
        (_BRIEF, _BRIEF),
        (
            {
                "title": "Accruals",
                "requirements": [
                    {"kind": "must_do", "text": "Reverse.", "evidence": {"cases": ["case-x"]}}
                ],
            },
            {
                "schema_version": 1,
                "agent_id": "month-end-close",
                "title": "Accruals",
                "requirements": [
                    {"kind": "must_do", "text": "Reverse.", "evidence": {"cases": ["case-x"]}}
                ],
            },
        ),
        (
            {**_BRIEF, "agent_id": "close-helper", "schema_version": 2},
            {**_BRIEF, "agent_id": "close-helper", "schema_version": 2},
        ),
    ],
    ids=["complete", "agent-and-version-left-out", "own-agent-and-version"],
)
def test_a_brief_is_sent_as_written_with_only_a_missing_agent_and_version_filled_in(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    brief: dict[str, object],
    sent: dict[str, object],
) -> None:
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief))
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(201, json={"mission_id": "mis_1"}),
        }
    )

    code, output = _run(["start", "--application", "Month-end close", "--brief", str(path)], capsys)

    assert code == 0, output
    assert "warnings" not in output
    method, path_sent, payload, _key = _bodies(fake)[-1]
    assert (method, path_sent) == ("POST", _MISSIONS)
    assert payload == {"application_id": "month-end-close", "brief": sent}


def test_an_unknown_requirement_kind_is_sent_with_a_warning_naming_the_known_kinds(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    brief = {**_BRIEF, "requirements": [{"kind": "goal", "text": "Reverse accruals."}]}
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief))
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(201, json={"mission_id": "mis_1"}),
        }
    )

    code = main(
        ["cloud", "compound", "start", "--application", "month-end-close", "--brief", str(path)]
    )
    captured = capsys.readouterr()

    warning = (
        "The brief's requirements[0].kind is 'goal', which this CLI doesn't know (it knows "
        "improvement, must_do); it is sent as written, for Compound to accept or refuse."
    )
    assert code == 0
    assert json.loads(captured.out)["warnings"] == [warning]
    assert f"cayu cloud: {warning}" in captured.err
    assert _bodies(fake)[-1][2] == {"application_id": "month-end-close", "brief": brief}


def test_title_and_requirements_write_a_brief_of_improvements(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", _MISSIONS): httpx.Response(201, json={"mission_id": "mis_1"}),
        }
    )

    code, output = _run(
        [
            "start",
            "--application",
            "Month-end close",
            "--title",
            " Fewer manual accruals ",
            "--requirement",
            "Reverse accruals before posting.",
            "--requirement",
            "Cite the ledger line.",
        ],
        capsys,
    )

    assert code == 0, output
    assert _bodies(fake)[-1][2] == {
        "application_id": "month-end-close",
        "brief": {
            "schema_version": 1,
            "agent_id": "month-end-close",
            "title": "Fewer manual accruals",
            "requirements": [
                {"kind": "improvement", "text": "Reverse accruals before posting."},
                {"kind": "improvement", "text": "Cite the ledger line."},
            ],
        },
    }


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--requirement", "Reverse accruals."], "--requirement needs --title, the brief's title."),
        (
            ["--brief", "brief.json", "--title", "Accruals"],
            "--title goes with --requirement, not --brief.",
        ),
    ],
)
def test_title_goes_only_with_requirements(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "brief.json").write_text(json.dumps(_BRIEF))
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
        }
    )

    code, output = _run(["start", "--application", "month-end-close", *arguments], capsys)

    assert code == 2
    assert output["error"]["message"] == message
    assert all(request.method == "GET" for request in fake.requests)


def test_brief_and_requirement_are_one_or_the_other(capsys: pytest.CaptureFixture[str]) -> None:
    code, output = _run(
        [
            "start",
            "--application",
            "month-end-close",
            "--brief",
            "brief.json",
            "--requirement",
            "Reverse accruals.",
        ],
        capsys,
    )

    assert code == 2
    assert output["error"] == {
        "category": "invalid_input",
        "message": "argument --requirement: not allowed with argument --brief",
    }


def test_the_docs_and_help_give_the_briefs_shape_and_when_a_budget_is_needed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compound", "start", "--help"])
    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "New work stops at the mission's cost limit. The final cost can be higher." in help_text
    assert "--confirmed-case-candidate-limit" in help_text and "enabled" in help_text
    assert "fresh baseline" in help_text and "permanently unknown" in help_text
    text = _DOCS.read_text(encoding="utf-8")
    section = text[text.index("\n## Compound missions\n") : text.index("\n## Console projects\n")]
    example = json.loads(section.split("```json\n", 1)[1].split("```", 1)[0])
    prose = " ".join(section.split())

    # The documented example passes the CLI's own checks as written.
    assert _cloud_compound._brief_warnings(example) == []
    for kind in _cloud_compound.REQUIREMENT_KINDS:
        assert f"`{kind}`" in prose and kind in help_text
    for name in ("title", "requirements", "kind", "text", "agent_id", "schema_version"):
        assert f"`{name}`" in prose and name in help_text
    for name in ("default_budget", "allow_unbounded"):
        assert f"`{name}`" in prose and name in help_text
    assert "--requirement" in prose and "--title" in prose


def test_at_a_glance_help_distinguishes_development_scores(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compound", "at-a-glance", "--help"])
    assert raised.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "development scores" in text
    assert "held-out" in text.replace("- ", "-")


def test_readiness_help_explains_the_cost_limit(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "compound", "readiness", "--help"])
    assert raised.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "New work stops at the mission's cost limit. The final cost can be higher." in text
    assert "fresh baseline" not in text


def test_a_mission_is_approved_steered_answered_and_its_change_reviewed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answered = {"receipt": {"replayed": False}}
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/approve-plan"): httpx.Response(200, json={"status": "running"}),
            ("POST", f"{_MISSION}/steer"): httpx.Response(200, json=answered),
            ("POST", f"{_MISSION}/requests/req%2F1/answer"): httpx.Response(200, json=answered),
            ("POST", f"{_MISSION}/pause"): httpx.Response(200, json={"status": "paused"}),
            ("POST", f"{_MISSION}/changes/chg_1/approve"): httpx.Response(
                200, json={"state": "approved"}
            ),
            ("POST", f"{_MISSION}/changes/chg_2/reject"): httpx.Response(
                200, json={"state": "rejected"}
            ),
        }
    )

    for arguments in (
        ["approve-plan", "mis_1", "--plan", _FINGERPRINT, "--idempotency-key", "plan-1"],
        ["steer", "mis_1", "--message", "Focus on accruals.", "--idempotency-key", "steer-1"],
        ["requests", "answer", "mis_1", "req/1", "--message", "EU", "--idempotency-key", "ans-1"],
        ["pause", "mis_1", "--reason", "Budget review.", "--idempotency-key", "pause-1"],
        ["changes", "approve", "mis_1", "chg_1", "--expires-in-seconds", "3600"],
        ["changes", "reject", "mis_1", "chg_2", "--reason", "Too risky."],
    ):
        code, output = _run(arguments, capsys)
        assert code == 0, output
        assert output["organization"]["id"] == "org_test"

    writes = [body for body in _bodies(fake) if body[0] == "POST"]
    assert writes[:4] == [
        ("POST", f"{_MISSION}/approve-plan", {"plan_fingerprint": _FINGERPRINT}, "plan-1"),
        ("POST", f"{_MISSION}/steer", {"message": "Focus on accruals."}, "steer-1"),
        ("POST", f"{_MISSION}/requests/req%2F1/answer", {"message": "EU"}, "ans-1"),
        ("POST", f"{_MISSION}/pause", {"reason": "Budget review."}, "pause-1"),
    ]
    approve, reject = writes[4:]
    assert approve[:3] == (
        "POST",
        f"{_MISSION}/changes/chg_1/approve",
        {"expires_in_seconds": 3600},
    )
    assert approve[3] is not None and approve[3].startswith("compound-changes-approve-")
    assert reject == ("POST", f"{_MISSION}/changes/chg_2/reject", {"reason": "Too risky."}, None)


def test_a_failed_write_prints_its_key_and_cloud_code_for_the_retry(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    message = tmp_path / "message.txt"
    message.write_text("Focus on accruals.")
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/steer"): httpx.Response(
                503,
                json={
                    "detail": {
                        "code": "compound_unavailable",
                        "message": "Compound is unavailable.",
                    }
                },
            ),
        }
    )

    code, output = _run(["steer", "mis_1", "--message-file", str(message)], capsys)

    assert code == 2
    assert output["error"]["code"] == "compound_unavailable"
    assert output["error"]["idempotency_key"].startswith("compound-steer-")


def test_reads_send_their_paging_and_need_no_organization_check(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"{_MISSIONS}?application_id=month-end-close"): httpx.Response(
                200, json={"items": [{"mission_id": "mis_1"}]}
            ),
            ("GET", "/v1/compound/at-a-glance"): httpx.Response(
                200, json={"items": [{"mission_id": "mis_1", "kept_changes": 2}]}
            ),
            ("GET", "/v1/compound/at-a-glance?application_id=month-end-close"): httpx.Response(
                200, json={"items": [{"mission_id": "mis_1", "kept_changes": 2}]}
            ),
            ("GET", "/v1/compound/agents/month-end-close/readiness"): httpx.Response(
                200, json={"ready": True}
            ),
            ("GET", f"{_MISSION}/candidates?offset=10&limit=5"): httpx.Response(
                200, json={"items": []}
            ),
            ("GET", f"{_MISSION}/decisions?offset=0&limit=50"): httpx.Response(
                200, json={"items": []}
            ),
            ("GET", f"{_MISSION}/changes/chg_1"): httpx.Response(200, json={"stageable": True}),
        }
    )

    for arguments, operation in (
        (["list", "--application", "month-end-close"], "compound.list"),
        (["at-a-glance"], "compound.at-a-glance"),
        (["at-a-glance", "--application", "month-end-close"], "compound.at-a-glance"),
        (["readiness", "--application", "month-end-close"], "compound.readiness"),
        (
            ["candidates", "list", "mis_1", "--offset", "10", "--limit", "5"],
            "compound.candidates.list",
        ),
        (["decisions", "mis_1"], "compound.decisions"),
        (["changes", "show", "mis_1", "chg_1"], "compound.changes.show"),
    ):
        code, output = _run(arguments, capsys)
        assert (code, output["operation"]) == (0, operation), output
        assert "organization" not in output
    assert all(request.url.path != _ME for request in fake.requests)


def test_at_a_glance_prints_clouds_rows_and_a_cloud_without_the_route_exits_2(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = {"items": [{"mission_id": "mis_1", "kept_changes": 2, "seed_validation": None}]}
    answers = [
        httpx.Response(200, json=rows),
        httpx.Response(404, json={"detail": "Not Found"}),
    ]
    cloud({("GET", "/v1/compound/at-a-glance"): lambda _request: answers.pop(0)})

    code, output = _run(["at-a-glance"], capsys)

    assert code == 0, output
    assert output["result"] == rows

    code, output = _run(["at-a-glance"], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_request_rejected", output


_OBSTACLES = "/v1/compound/obstacles"


def _obstacles(*items: dict[str, Any], **changes: object) -> dict[str, Any]:
    return {
        "items": list(items),
        "next_cursor": None,
        "total": len(items),
        "withheld": 0,
        "unread_missions": [],
        "observed_at": "2026-10-18T10:05:00+00:00",
        **changes,
    }


def _obstacle(**changes: object) -> dict[str, Any]:
    return {
        "kind": "finalization_failed",
        "component": "compound",
        "error_class": "ControlInspectionFailed",
        "count": 3,
        "missions": [{"mission_id": "m-example", "agent_id": "support-agent", "count": 3}],
        "wall_seconds": 12.5,
        "cost_microunits": 300,
        "went_on": 1,
        "did_not_go_on": 0,
        "undecided": 2,
        "first_at": "2026-10-18T09:00:00+00:00",
        "last_at": "2026-10-18T10:00:00+00:00",
        "reported_by": "code",
        **changes,
    }


def _obstacles_text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    assert main(["cloud", "compound", "obstacles", *arguments]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "query", "window"),
    [
        ([], "", {}),
        (["--application", "Month-end close"], "?application_id=month-end-close", {}),
        (["--mission", "m-example"], "?mission=m-example", {}),
        (
            ["--since", "2026-10-18T09:00:00Z"],
            "?since=2026-10-18T09%3A00%3A00%2B00%3A00",
            {"since": "2026-10-18T09:00:00+00:00"},
        ),
        (
            ["--until", "2026-10-18T11:00:00+02:00"],
            "?until=2026-10-18T09%3A00%3A00%2B00%3A00",
            {"until": "2026-10-18T09:00:00+00:00"},
        ),
        (["--limit", "5", "--cursor", "-a+b="], "?limit=5&cursor=-a%2Bb%3D", {}),
    ],
)
def test_obstacles_sends_each_option_and_prints_clouds_answer_as_json(
    cloud,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    query: str,
    window: dict[str, str],
) -> None:
    answer = _obstacles(_obstacle(), next_cursor="next")
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _OBSTACLES + query): httpx.Response(200, json=answer),
        }
    )

    code, output = _run(["obstacles", *arguments, "--json"], capsys)

    assert code == 0, output
    # The window goes beside Cloud's answer, only where one was given.
    beside = {"window": window} if window else {}
    assert output == {"ok": True, "operation": "compound.obstacles", "result": answer, **beside}


def test_obstacles_sends_a_span_as_a_time_with_its_offset(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    cursors = ["next", "next", None]

    def answer(self: object, method: str, path: str, *, query: dict[str, str]) -> dict[str, Any]:
        assert (method, path) == ("GET", _OBSTACLES)
        sent.append(query["since"])
        return _obstacles(_obstacle(), next_cursor=cursors.pop(0), total=2)

    cloud({})
    monkeypatch.setattr(_cloud_compound.CloudApiClient, "request", answer)
    text = _obstacles_text(["--since", "4h", "--limit", "1"], capsys)

    since = datetime.fromisoformat(sent[0])
    assert since.utcoffset() == timedelta(0)
    assert timedelta(0) <= datetime.now(UTC) - timedelta(hours=4) - since < timedelta(minutes=5)
    # The next page takes the same window, which the span itself would move.
    assert text.endswith(
        "Obstacles shown: 1 of 2.\n"
        f"More obstacles follow: pass --cursor next --since {sent[0]} with the same other "
        "options.\n"
    )
    # A script reads the same instant beside the cursor, and no window once the listing ends.
    code, output = _run(["obstacles", "--since", "4h", "--limit", "1", "--json"], capsys)
    assert (code, output["window"]) == (0, {"since": sent[1]})
    code, output = _run(["obstacles", "--since", sent[1], "--cursor", "next", "--json"], capsys)
    assert code == 0
    assert "window" not in output
    assert sent[2] == sent[1]


def test_obstacles_prints_a_table(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    # A kind this CLI doesn't know prints as it came, its controls replaced.
    newer = _obstacle(kind="newer\x1b_kind", missions=[], wall_seconds=None, cost_microunits=None)
    # A Cloud that doesn't say who reported an obstacle leaves the field out, or null.
    unsaid = _obstacle()
    del unsaid["reported_by"]
    answer = _obstacles(
        _obstacle(wall_seconds=184),
        newer,
        _obstacle(reported_by="root"),
        unsaid,
        _obstacle(reported_by=None),
    )
    cloud({("GET", _OBSTACLES): httpx.Response(200, json=answer)})

    lines = _obstacles_text([], capsys).splitlines()

    row = (
        "finalization_failed compound ControlInspectionFailed 3 1 12.5 s $0.0003 1 0 2 "
        "2026-10-18 10:00Z"
    )
    assert [" ".join(line.split()) for line in lines] == [
        "KIND COMPONENT ERROR CLASS COUNT MISSIONS TIME LOST EVAL COST WENT ON DID NOT "
        "UNDECIDED LAST MET REPORTED BY",
        "finalization_failed compound ControlInspectionFailed 3 1 3 min 4 s $0.0003 1 0 2 "
        "2026-10-18 10:00Z code",
        "newer?_kind compound ControlInspectionFailed 3 0 - - 1 0 2 2026-10-18 10:00Z code",
        f"{row} root",
        row,
        row,
        "",
        "Obstacles shown: 5 of 5.",
    ]


def test_obstacles_says_when_there_are_none_and_what_is_left_out(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = [
        _obstacles(),
        _obstacles(withheld=2, unread_missions=["m-one", "m-two"], next_cursor="next"),
    ]
    cloud({("GET", _OBSTACLES): lambda _request: httpx.Response(200, json=answers.pop(0))})

    assert _obstacles_text([], capsys) == "No obstacles to show.\n"
    assert _obstacles_text([], capsys).splitlines() == [
        "No obstacles to show.",
        "Left out of this page: 2, for naming a mission Cayu Cloud doesn't show in this scope.",
        "Missions whose records could not be read: m-one, m-two.",
        "More obstacles follow: pass --cursor next with the same options.",
    ]


def _refused(location: list[str], kind: str, message: str) -> list[dict[str, Any]]:
    return [{"loc": location, "type": kind, "msg": message, "input": "do not echo"}]


_TOO_OLD = "This Compound is from before obstacles were recorded."
_NO_ROUTE = "This Cayu Cloud can't list what got in the way of missions yet."


@pytest.mark.parametrize(
    ("status", "detail", "category", "code", "message"),
    [
        (
            409,
            {"code": "compound_obstacles_unsupported", "message": _TOO_OLD},
            "api_request_rejected",
            "compound_obstacles_unsupported",
            f"Cayu Cloud API returned HTTP 409: {_TOO_OLD}",
        ),
        (
            404,
            {"code": "compound_record_not_found", "message": "No such mission."},
            "api_request_rejected",
            "compound_record_not_found",
            "Cayu Cloud API returned HTTP 404: No such mission.",
        ),
        # An older Cloud takes `obstacles` for the name of one of its older lists.
        (
            422,
            _refused(["path", "resource"], "literal_error", "Input should be 'changes'"),
            "compound_obstacles_unavailable",
            None,
            _NO_ROUTE,
        ),
        (404, "Not Found", "compound_obstacles_unavailable", None, _NO_ROUTE),
        (
            422,
            _refused(["query", "limit"], "less_than_equal", "Input should be at most 200"),
            "api_request_rejected",
            None,
            "Cayu Cloud refused the request (query.limit): Input should be at most 200",
        ),
    ],
)
def test_obstacles_reports_a_refusal(
    cloud,
    capsys: pytest.CaptureFixture[str],
    status: int,
    detail: object,
    category: str,
    code: str | None,
    message: str,
) -> None:
    cloud({("GET", _OBSTACLES): httpx.Response(status, json={"detail": detail})})

    exit_code, output = _run(["obstacles", "--json"], capsys)

    assert exit_code == 2
    assert output["error"].get("code") == code
    assert (output["error"]["category"], output["error"]["message"]) == (category, message)

    assert main(["cloud", "compound", "obstacles"]) == 2
    assert capsys.readouterr().err == f"Error: {message}\n"


_RESULTS = "/v1/compound/production-results"


@pytest.mark.parametrize(
    ("arguments", "query"),
    [
        ([], ""),
        (["--application", "Month-end close"], "?application_id=month-end-close"),
        (["--mission", "m-example"], "?mission=m-example"),
        (
            ["--application", "Month-end close", "--mission", "m-example"],
            "?application_id=month-end-close&mission=m-example",
        ),
    ],
)
def test_production_results_sends_each_option_and_prints_clouds_answer(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], query: str
) -> None:
    item = {
        "application_id": "month-end-close",
        "change_id": "chg_1",
        "filed_at": "2026-10-18T10:05:01+00:00",
        "mission_id": "m-example",
        "release_id": "rel_2",
        "result": {
            "previous_release_id": "rel_1",
            "target": "cost",
            "verdict": "holds",
            "checked_at": "2026-10-18T10:05:00Z",
        },
    }
    answer = {"items": [item]}
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _RESULTS + query): httpx.Response(200, json=answer),
        }
    )

    code, output = _run(["production-results", *arguments], capsys)

    assert code == 0, output
    assert output == {"ok": True, "operation": "compound.production-results", "result": answer}


_NO_RESULTS_ROUTE = "This Cayu Cloud can't list what production measured of changes yet."


@pytest.mark.parametrize(
    ("status", "detail", "category", "code", "message"),
    [
        (
            404,
            {"code": "compound_record_not_found", "message": "No such mission."},
            "api_request_rejected",
            "compound_record_not_found",
            "Cayu Cloud API returned HTTP 404: No such mission.",
        ),
        # An older Cloud takes `production-results` for the name of one of its older lists.
        (
            422,
            _refused(["path", "resource"], "literal_error", "Input should be 'changes'"),
            "compound_production_results_unavailable",
            None,
            _NO_RESULTS_ROUTE,
        ),
        (404, "Not Found", "compound_production_results_unavailable", None, _NO_RESULTS_ROUTE),
        (
            422,
            _refused(["query", "mission"], "string_too_long", "Input should be shorter"),
            "api_request_rejected",
            None,
            "Cayu Cloud refused the request (query.mission): Input should be shorter",
        ),
    ],
)
def test_production_results_reports_a_refusal(
    cloud,
    capsys: pytest.CaptureFixture[str],
    status: int,
    detail: object,
    category: str,
    code: str | None,
    message: str,
) -> None:
    cloud({("GET", _RESULTS): httpx.Response(status, json={"detail": detail})})

    exit_code, output = _run(["production-results"], capsys)

    assert exit_code == 2
    assert output["error"].get("code") == code
    assert (output["error"]["category"], output["error"]["message"]) == (category, message)


def test_evaluation_set_replaces_the_settings_and_refuses_a_repeated_name(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    path = "/v1/compound/agents/month-end-close/evaluation"
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("PUT", path): httpx.Response(200, json={"settings": {"REGION": "eu"}}),
        }
    )

    code, output = _run(
        ["evaluation", "set", "--application", "month-end-close", "--setting", "REGION=eu"],
        capsys,
    )
    assert code == 0, output
    assert _bodies(fake)[-1] == ("PUT", path, {"settings": {"REGION": "eu"}}, None)

    code, output = _run(
        [
            "evaluation",
            "set",
            "--application",
            "month-end-close",
            "--setting",
            "REGION=eu",
            "--setting",
            "REGION=us",
        ],
        capsys,
    )
    assert code == 2
    assert output["error"]["category"] == "invalid_input"


def test_stop_sends_no_key(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", f"{_MISSION}/stop"): httpx.Response(200, json={"status": "stopped"}),
        }
    )

    code, output = _run(["stop", "mis_1"], capsys)

    assert (code, output["result"]["status"]) == (0, "stopped")
    assert "idempotency_key" not in output
    assert _bodies(fake)[-1] == ("POST", f"{_MISSION}/stop", None, None)


class _Clock:
    """A fake clock that moves only when the command sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(_cloud_compound, "_monotonic", fake.monotonic)
    monkeypatch.setattr(_cloud_compound, "_sleep", fake.sleep)
    return fake


def test_watch_waits_until_the_mission_needs_a_person(
    cloud, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    reads = iter(
        [
            httpx.Response(200, json=_detail("running")),
            httpx.Response(503, json={"error": {"code": "unavailable", "message": "Busy."}}),
            httpx.Response(200, json=_detail("running", unreviewed_changes=1)),
        ]
    )
    cloud({("GET", _MISSION): lambda _request: next(reads)})

    code = main(["cloud", "compound", "watch", "mis_1", "--poll-seconds", "1"])
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert code == 0, output
    assert output["result"]["polls"] == 2
    assert output["result"]["mission"]["waiting_on_person"]["unreviewed_changes"] == 1
    assert clock.sleeps == [1.0, 1.0]
    assert "waiting for mission mis_1 (to need a person); it is running." in captured.err


def test_watch_gives_up_at_its_deadline_and_says_how_to_go_on(
    cloud, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    cloud({("GET", _MISSION): httpx.Response(200, json=_detail("running"))})

    code, output = _run(
        ["watch", "mis_1", "--until", "completed", "--poll-seconds", "2", "--wait-seconds", "5"],
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "wait_timeout"
    assert "run watch again" in output["error"]["message"]
    # The last sleep is cut to what is left of the wait, and the mission is read once more.
    assert clock.sleeps == [2.0, 2.0, 1.0]


def test_watch_reads_again_at_the_deadline_when_the_wait_is_one_poll_long(
    cloud, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    reads = iter(
        [
            httpx.Response(200, json=_detail("running")),
            httpx.Response(200, json=_detail("running", open_requests=1)),
        ]
    )
    cloud({("GET", _MISSION): lambda _request: next(reads)})

    code, output = _run(["watch", "mis_1", "--wait-seconds", "15"], capsys)

    assert code == 0, output
    assert output["result"]["polls"] == 2
    assert clock.sleeps == [15.0]


@pytest.mark.parametrize(
    ("detail", "until", "satisfied"),
    [
        (_detail("running"), "waiting", False),
        (_detail("paused"), "waiting", True),
        (_detail("running", open_requests=1), "waiting", True),
        (_detail("running", open_requests=1), "completed", False),
        (_detail("completed"), "completed", True),
        ({**_detail("running"), "hosted": {"status": "failed"}}, "completed", True),
        ({"hosted": {"status": "stopped"}}, "waiting", True),
        ({"waiting_on_person": {"open_requests": True}}, "waiting", False),
        (_detail("running", root_failure=_failure(2)), "waiting", False),
        (_detail("running", root_failure=_failure(3)), "waiting", True),
        (_detail("running", root_failure=_failure(5)), "completed", False),
        (_detail("running", root_failure=_failure(True)), "waiting", False),
        (_detail("running", root_failure=_failure("9")), "waiting", False),
    ],
)
def test_watch_satisfied(detail: dict[str, Any], until: str, satisfied: bool) -> None:
    assert _cloud_compound.watch_satisfied(detail, until) is satisfied


def test_an_empty_application_is_refused_as_json(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _APPS): httpx.Response(200, json=_AGENTS)})

    code, output = _run(["readiness", "--application", ""], capsys)

    assert code == 2
    assert output["error"]["category"] == "application_not_found"


def test_status_names_a_failing_root_on_standard_error_and_keeps_the_json(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    failure = _failure(
        14,
        provider_protocol_reason="background_stream_ended_early",
        provider_protocol_stage="recovery",
    )
    detail = _detail("running", root_failure=failure)
    cloud({("GET", _MISSION): httpx.Response(200, json=detail)})

    code = main(["cloud", "compound", "status", "mis_1"])
    captured = capsys.readouterr()

    assert code == 0
    assert json.loads(captured.out) == {
        "ok": True,
        "operation": "compound.status",
        "result": detail,
    }
    assert captured.err == (
        "cayu cloud: mission mis_1's root is failing: 14 turns in a row failed, the last at "
        "2026-12-01T20:00:00Z; it tries again at 2026-12-01T20:05:00Z; provider protocol "
        "error background_stream_ended_early at stage recovery.\n"
    )


def test_status_says_nothing_more_while_the_root_succeeds(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _MISSION): httpx.Response(200, json=_detail("running"))})

    code = main(["cloud", "compound", "status", "mis_1"])

    assert code == 0
    assert capsys.readouterr().err == ""


def test_status_names_the_command_that_lists_the_missions_evaluations(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {
        **_detail("running"),
        "application_id": "month-end-close",
        "source_release_id": "dep_example",
        "created_at": "2026-12-01T19:00:00+00:00",
    }
    cloud({("GET", _MISSION): httpx.Response(200, json=detail)})

    code, output = _run(["status", "mis_1"], capsys)

    assert code == 0, output
    assert output["result"] == detail
    assert output["commands"] == {
        "evaluations": "cayu cloud eval runs list --application month-end-close "
        "--release dep_example"
    }


def test_status_names_no_evaluations_command_without_the_missions_release(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {**_detail("running"), "application_id": "month-end-close"}
    cloud({("GET", _MISSION): httpx.Response(200, json=detail)})

    code, output = _run(["status", "mis_1"], capsys)

    assert code == 0, output
    assert "commands" not in output


def test_evaluations_command_repeats_where_the_status_command_acted() -> None:
    detail = {"application_id": "my agent", "source_release_id": "dep_example"}

    assert _cloud_compound.evaluations_command(
        detail, ("--context", "staging", "--organization", "org_example")
    ) == (
        "cayu cloud --context staging --organization org_example eval runs list "
        "--application 'my agent' --release dep_example"
    )


@pytest.mark.parametrize(
    ("extra", "waiting"),
    [
        ({"mission_ended": True}, True),
        ({"mission_ended": "true"}, False),
        ({"guidance": {"kind": "closed"}}, True),
        ({"guidance": {"kind": "progress_overdue"}}, True),
        ({"guidance": {"kind": "unavailable"}}, True),
        ({"guidance": {"kind": "progress_unknown"}}, False),
        ({"guidance": {"kind": "waiting", "action": "review_results"}}, True),
        ({"guidance": {"kind": "waiting", "action": "wait"}}, False),
        ({"stuck": {"kind": "root_failing"}}, True),
        ({"stuck": {"request_id": "question"}}, True),
        ({"hosted": {"status": "running", "confirmed_case_check": {"state": "expired"}}}, True),
        ({"hosted": {"status": "running", "confirmed_case_check": {"state": "retrying"}}}, False),
    ],
)
def test_watch_distinguishes_attention_from_completion(extra, waiting):
    detail = {**_detail("running"), **extra}
    assert _cloud_compound.watch_satisfied(detail, "waiting") is waiting
    assert not _cloud_compound.watch_satisfied(detail, "completed")


def test_watch_reports_changed_guidance_once_while_waiting_for_completion(cloud, capsys, clock):
    pending = {
        **_detail("running"),
        "guidance": {"kind": "waiting", "message": "Waiting for proof.", "action": "wait"},
    }
    stuck = {
        **_detail("running", root_failure=_failure(3)),
        "stuck": {"kind": "root_failing", "summary": "Wait or stop the mission."},
        "guidance": {"kind": "progress_overdue", "message": "Check progress."},
    }
    closed = {
        **_detail("running"),
        "mission_ended": True,
        "guidance": {"kind": "closed", "message": "Replies are closed."},
    }
    reads = iter(
        [pending, pending, stuck, stuck, _detail("running"), pending, closed, _detail("completed")]
    )
    cloud({("GET", _MISSION): lambda _: httpx.Response(200, json=next(reads))})
    assert (
        main(["cloud", "compound", "watch", "mis_1", "--until", "completed", "--poll-seconds", "1"])
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["result"]["polls"] == 8
    assert captured.err.count("Waiting for proof.") == 2
    for line in [
        "Wait or stop the mission.",
        "Check progress.",
        "Replies are closed.",
        "works again",
    ]:
        assert captured.err.count(line) == 1
    assert "ProviderError" not in captured.err


def test_status_shows_owner_guidance_without_changing_json(cloud, capsys):
    detail = {
        **_detail("running"),
        "guidance": {"kind": "progress_overdue", "message": "Check the result."},
        "stuck": {"kind": "root_failing", "summary": "Wait or stop.", "error": "private"},
    }
    cloud({("GET", _MISSION): httpx.Response(200, json=detail)})
    assert main(["cloud", "compound", "status", "mis_1"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["result"] == detail
    assert captured.err.splitlines() == ["Check the result.", "Wait or stop."]


def test_watch_reports_a_failing_root_and_its_recovery(
    cloud, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    reads = iter(
        [
            httpx.Response(200, json=_detail("running", root_failure=_failure(1))),
            httpx.Response(200, json=_detail("running", root_failure=_failure(2))),
            httpx.Response(200, json=_detail("running")),
            httpx.Response(200, json=_detail("running", open_requests=1)),
        ]
    )
    cloud({("GET", _MISSION): lambda _request: next(reads)})

    code = main(["cloud", "compound", "watch", "mis_1", "--poll-seconds", "1"])
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert code == 0, output
    assert output["result"]["polls"] == 4
    assert output["result"]["root_failing"] is False
    lines = captured.err.splitlines()
    failing = [line for line in lines if "root is failing" in line]
    # Said once when the root starts failing, not again on each failed turn.
    assert failing == [
        "cayu cloud: mission mis_1's root is failing: its last turn failed, the last at "
        "2026-12-01T20:00:00Z; it tries again at 2026-12-01T20:05:00Z."
    ]
    assert "cayu cloud: mission mis_1's root works again: its last turn succeeded." in lines
    assert lines.index(failing[0]) < lines.index(
        "cayu cloud: mission mis_1's root works again: its last turn succeeded."
    )


def test_watch_returns_when_the_root_keeps_failing(
    cloud, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    reads = iter(
        [
            httpx.Response(200, json=_detail("running", root_failure=_failure(2))),
            httpx.Response(
                200,
                json=_detail(
                    "running",
                    root_failure=_failure(_cloud_compound.ROOT_FAILURES_NEED_A_PERSON),
                ),
            ),
        ]
    )
    cloud({("GET", _MISSION): lambda _request: next(reads)})

    code = main(["cloud", "compound", "watch", "mis_1", "--poll-seconds", "60"])
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert code == 0, output
    assert output["result"]["polls"] == 2
    assert output["result"]["root_failing"] is True
    assert output["result"]["mission"]["hosted"]["root_failure"]["consecutive_failures"] == 3
    assert clock.sleeps == [60.0]
    assert "mis_1's root has failed 3 or more turns in a row; it needs a person." in captured.err


def test_watch_until_completed_keeps_waiting_on_a_failing_root(
    cloud, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    reads = iter(
        [
            httpx.Response(200, json=_detail("running", root_failure=_failure(9))),
            httpx.Response(
                200,
                json={
                    **_detail("completed"),
                    "hosted": {"status": "completed", "root_failure": None},
                },
            ),
        ]
    )
    cloud({("GET", _MISSION): lambda _request: next(reads)})

    code = main(
        ["cloud", "compound", "watch", "mis_1", "--until", "completed", "--poll-seconds", "1"]
    )
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert code == 0, output
    assert output["result"]["polls"] == 2
    assert output["result"]["root_failing"] is False
    assert "root is failing: 9 turns in a row failed" in captured.err
    # A mission that ended has no root_failure, which isn't its root working again.
    assert "works again" not in captured.err


def test_readiness_start_and_status_pass_mission_coverage_through(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    coverage = {
        "status": "declared_only",
        "release_id": "rel-example-1",
        "eval_target": "default",
        "eligible_development_count": 0,
        "eligible_held_out_count": 0,
        "reason": "declared_suite_only",
        "summary": "This mission uses the Release's own tests. It runs 0 cases from review.",
    }
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", "/v1/compound/agents/month-end-close/readiness"): httpx.Response(
                200,
                json={
                    "application_id": "month-end-close",
                    "release_id": "rel-example-1",
                    "mission_coverage": coverage,
                },
            ),
            ("POST", _MISSIONS): httpx.Response(
                202,
                json={
                    "mission_id": "mis_1",
                    "application_id": "month-end-close",
                    "source_release_id": "rel-example-1",
                    "pre_spend_approval": "host",
                    "mission_coverage": coverage,
                },
            ),
            ("GET", _MISSION): httpx.Response(
                200,
                json={**_detail("running"), "mission_coverage": coverage},
            ),
        }
    )

    code, readiness = _run(["readiness", "--application", "month-end-close"], capsys)
    assert code == 0
    assert readiness["result"]["mission_coverage"] == coverage

    code, started = _run(
        [
            "start",
            "--application",
            "month-end-close",
            "--title",
            "Fewer manual accruals",
            "--requirement",
            "Reverse accruals before posting.",
            "--idempotency-key",
            "start-coverage-1",
        ],
        capsys,
    )
    assert code == 0
    assert started["result"]["mission_coverage"] == coverage

    code, status_out = _run(["status", "mis_1"], capsys)
    assert code == 0
    assert status_out["result"]["mission_coverage"] == coverage


def test_plan_warning_describes_possible_impact_before_any_candidate(cloud, capsys) -> None:
    detail = _detail("waiting")
    detail["compound"]["approval"] = {
        "plan": {
            "mutation_authority": {
                "mandatory_controls": [
                    {"tool_name": "publish", "approval_gate": None},
                    {"tool_name": "send", "approval_gate": "external"},
                ]
            }
        }
    }
    cloud({("GET", _MISSION): httpx.Response(200, json=detail)})
    assert main(["cloud", "compound", "status", "mis_1"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["result"] == detail
    assert output.err.startswith("Warning: mandatory controls may change")
    assert "publish (every gate)" in output.err
    assert "send (external)" in output.err
    assert "--approve-controls" not in output.err


def test_change_review_explains_each_control_and_preserves_evidence(cloud, capsys) -> None:
    review = {
        "control_review": {
            "fingerprint": _FINGERPRINT,
            "changes": [
                {
                    "tool_name": "publish",
                    "before": [{"step": "write", "policy_coverage": "approval_required"}],
                    "after": [{"step": "publish", "policy_coverage": "allowed"}],
                    "reason": "Move the final check.\nWatch the output.",
                },
                {
                    "tool_name": "send",
                    "approval_gate": "external",
                    "before": [],
                    "after": [
                        {
                            "step": "write",
                            "policy_coverage": "conditional",
                            "final_tools": [["send", "cancel"]],
                            "approval_validity_rules": ["exact content"],
                        }
                    ],
                    "reason": "Use the delivery policy.",
                },
            ],
        },
        "diff": "complete",
    }
    cloud({("GET", f"{_MISSION}/changes/draft"): httpx.Response(200, json=review)})
    assert main(["cloud", "compound", "changes", "show", "mis_1", "draft"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["result"] == review
    assert output.err.startswith(
        "Warning: mandatory control changes observed in the registered tool routes"
    )
    assert "Before: write asks a person" in output.err
    assert "After: publish allows without asking" in output.err
    assert r"Move the final check.\x0aWatch the output." in output.err
    assert "send (external)" in output.err
    assert "Before: no registered route" in output.err
    assert "Must finish with send or cancel" in output.err
    assert "Approval rules include exact content" in output.err
    assert f"--approve-controls {_FINGERPRINT}" in output.err
    assert "never authorizes an action" in output.err


def test_only_explicit_control_approval_sends_the_reviewed_fingerprint(cloud, capsys) -> None:
    path = f"{_MISSION}/changes/draft/approve"
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("POST", path): httpx.Response(200, json={"state": "approved"}),
        }
    )
    command = [
        "changes",
        "approve",
        "mis_1",
        "draft",
        "--approve-controls",
        _FINGERPRINT,
        "--idempotency-key",
        "decision",
    ]
    for _ in range(2):
        assert _run(command, capsys)[0] == 0
    assert [body for body in _bodies(fake) if body[0] == "POST"] == [
        ("POST", path, {"control_approval": _FINGERPRINT}, "decision")
    ] * 2


@pytest.mark.parametrize("value", ["", "a" * 63, "A" * 64, "g" * 64])
def test_control_approval_requires_an_exact_fingerprint(value, capsys) -> None:
    code, output = _run(["changes", "approve", "run", "draft", "--approve-controls", value], capsys)
    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "64 lowercase hex digits" in output["error"]["message"]


def test_incomplete_control_evidence_never_suggests_approval(cloud, capsys) -> None:
    review = {"control_review": {"changes": [{}], "fingerprint": _FINGERPRINT}}
    cloud({("GET", f"{_MISSION}/changes/draft"): httpx.Response(200, json=review)})
    assert main(["cloud", "compound", "changes", "show", "mis_1", "draft"]) == 0
    output = capsys.readouterr()
    assert "incomplete" in output.err
    assert "--approve-controls" not in output.err


@pytest.mark.parametrize(
    "flags",
    [
        ["--case-id", "case-" + "c" * 32],
        ["--require-confirmed-cases", "--case-id", "invalid"],
        ["--confirmed-case-candidate-limit", "2"],
    ],
)
def test_invalid_case_selection_never_starts(cloud, capsys, tmp_path, flags):
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(_BRIEF))
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
        }
    )
    code, out = _run(
        [
            "start",
            "--application",
            "Month-end close",
            "--brief",
            str(brief),
            "--idempotency-key",
            "start-1",
            *flags,
        ],
        capsys,
    )
    assert code and flags[-2] in str(out)
    assert all(r.method == "GET" for r in fake.requests)


@pytest.mark.parametrize(
    ("state", "refusal", "guidance"),
    [
        ("pending", None, "approve or reject this change in the portal"),
        ("approving", None, "Check the ongoing approval in the portal"),
        ("pending", "unverified_repository_change", "Reject the change"),
    ],
)
def test_unverified_rules_direct_the_reviewer_to_the_portal(
    cloud, capsys, state, refusal, guidance
) -> None:
    review = {
        "control_review": {"status": "unverified", "changes": []},
        "stage_refusal": refusal,
        "state": state,
        "diff": {"files": None},
    }
    cloud({("GET", f"{_MISSION}/changes/draft"): httpx.Response(200, json=review)})
    assert main(["cloud", "compound", "changes", "show", "mis_1", "draft"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["result"] == review
    assert guidance in output.err
    assert "incomplete" not in output.err
    assert "--approve-controls" not in output.err


@pytest.mark.parametrize(
    ("warnings", "expected"),
    [
        ([{"before_opaque_reason": "human_reviewer"}], 1),
        (
            [{"after_opaque_reason": "human_reviewer"}, {"before_opaque_reason": "human_reviewer"}],
            1,
        ),
        ([{"before_opaque_reason": "custom_policy"}, {"reason": "unverified_parent"}], 0),
        ([None, {"after_opaque_reason": ["human_reviewer"]}], 0),
        (None, 0),
    ],
)
def test_review_rule_guidance_uses_only_reported_reasons(cloud, capsys, warnings, expected):
    review = {
        "control_review": {"status": "unverified", "warnings": warnings},
        "state": "approved",
    }
    cloud({("GET", f"{_MISSION}/changes/draft"): httpx.Response(200, json=review)})
    assert main(["cloud", "compound", "changes", "show", "mis_1", "draft"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["result"] == review
    assert "Check the recorded acknowledgement" in output.err
    assert output.err.count("Compound cannot prove this change preserved it") == expected
    assert output.err.count("which actions require approval and who can approve them") == expected


def test_expired_question_guides_a_running_mission():
    detail = {**_detail("running"), "stuck": {"request_id": "question"}}
    assert _cloud_compound._notices(detail) == (
        "A question expired unanswered. Steer the mission with what it needs, or stop it.",
    )
