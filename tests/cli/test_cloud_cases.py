"""`cayu cloud cases status|enable|disable` over Cloud's case review route for one Agent."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_ROUTE = "/v1/applications/example-agent/case-review"
_AGENTS = [{"id": "example-agent", "name": "Example agent", "lifecycle": "active"}]


def _record(**changes: object) -> dict[str, Any]:
    return {
        "application_id": "example-agent",
        "state": "on",
        "arena_agent_id": "cloud.example-agent.0123456789ab",
        "enabled_by": "user:user_dev",
        "enabled_at": "2026-12-10T09:30:00+00:00",
        "ever_enrolled": True,
        "sealed_share_bps": 3334,
        "proposal_grant": {"generation": 1, "granted_at": "2026-12-10T09:30:01+00:00"},
        "compass_watching": True,
        "service": "ready",
        "service_message": None,
        "last_error": None,
        **changes,
    }


def _off() -> dict[str, Any]:
    return _record(
        state="off", enabled_by=None, enabled_at=None, proposal_grant=None, last_error=None
    )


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
    code = main(["cloud", "cases", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "cases", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_status_shows_who_turned_it_on_and_that_compass_proposes(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _ROUTE): httpx.Response(200, json=_record())})

    code, out, err = _text(["status", "--application", "Example agent"], capsys)

    assert code == 0, err
    assert out.splitlines() == [
        "Case review for example-agent: on",
        "  Turned on:           2026-12-10T09:30:00+00:00 by user:user_dev",
        "  Arena agent:         cloud.example-agent.0123456789ab",
        "  Compass:             watches this Agent",
        "  Proposals:           Compass proposes cases from this Agent's sessions",
        "  Case service:        ready",
    ]
    assert fake.changes() == []
    # Reading says nothing about where it acts.
    assert "acting in Organization" not in err


def test_status_json_is_clouds_answer_as_it_came(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _ROUTE): httpx.Response(200, json=_record())})

    code, output = _json(["status", "--application", "example-agent"], capsys)

    assert code == 0
    assert output["operation"] == "cases.status"
    assert output["result"] == _record()
    assert output["again_command"] is None
    assert output["off_command"] is None
    assert output["grant_command"] is None


def test_a_stopped_turn_on_shows_the_refusal_and_both_ways_out(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "The Organization's case service didn't answer. Try again in a minute: every step is "
        "safe to repeat."
    )
    cloud(
        {
            ("GET", _ROUTE): httpx.Response(
                200,
                json=_record(
                    state="enabling",
                    proposal_grant=None,
                    last_error={
                        "code": "case_review_unavailable",
                        "message": message,
                        "at": "2026-12-10T09:31:00+00:00",
                    },
                ),
            )
        }
    )

    code, out, _ = _text(["status", "--application", "example-agent"], capsys)

    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "Case review for example-agent: turning on, stopped before it finished"
    assert "  Proposals:           none" in lines
    assert (
        f"  Last attempt failed: {message} (case_review_unavailable) at 2026-12-10T09:31:00+00:00"
    ) in lines
    assert lines[-2:] == [
        "Every step is safe to repeat: run "
        "`cayu cloud cases enable --application example-agent` to finish it.",
        "To turn it off instead, run `cayu cloud cases disable --application example-agent --yes`.",
    ]


def test_a_stopped_turn_off_says_to_run_disable_again(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _ROUTE): httpx.Response(200, json=_record(state="disabling"))})

    code = main(
        [
            *("cloud", "--organization", "org_test", "cases", "status"),
            *("--application", "example-agent", "--json"),
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert code == 0
    assert output["again_command"] == (
        "cayu cloud --organization org_test cases disable --application example-agent --yes"
    )
    assert output["off_command"] is None


def test_status_shows_the_case_service_when_it_isnt_ready(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "Case review isn't turned on for this Organization. An Organization admin turns it on "
        "(`cayu cloud features enable case_review`); then case review can be turned on for "
        "each Agent."
    )
    cloud(
        {
            ("GET", _ROUTE): httpx.Response(
                200,
                json={
                    **_off(),
                    "arena_agent_id": None,
                    "sealed_share_bps": None,
                    "ever_enrolled": False,
                    "compass_watching": False,
                    "service": "not_enabled",
                    "service_message": message,
                },
            )
        }
    )

    code, out, _ = _text(["status", "--application", "example-agent"], capsys)

    assert code == 0
    assert out.splitlines() == [
        "Case review for example-agent: off",
        "  Compass:             doesn't watch this Agent",
        "  Proposals:           none",
        f"  Case service:        not turned on for the Organization: {message}",
    ]


def test_a_message_while_ready_is_shown_too(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    message = "The Organization's case service can't be reached now."
    cloud({("GET", _ROUTE): httpx.Response(200, json=_record(service_message=message))})

    _, out, _ = _text(["status", "--application", "example-agent"], capsys)

    assert f"  Case service:        ready: {message}" in out.splitlines()


def test_on_while_compass_watches_without_a_grant_says_to_run_enable(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _ROUTE): httpx.Response(200, json=_record(proposal_grant=None))})

    code, out, _ = _text(["status", "--application", "example-agent"], capsys)

    assert code == 0
    assert (
        "  Proposals:           Compass doesn't propose cases for this Agent yet; run "
        "`cayu cloud cases enable --application example-agent` to let it"
    ) in out.splitlines()


def test_on_while_compass_doesnt_watch_says_it_proposes_none(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ROUTE): httpx.Response(
                200, json=_record(proposal_grant=None, compass_watching=False)
            )
        }
    )

    code, output = _json(["status", "--application", "example-agent"], capsys)
    assert code == 0
    assert output["grant_command"] is None
    _, out, _ = _text(["status", "--application", "example-agent"], capsys)
    assert out.splitlines()[3:5] == [
        "  Compass:             doesn't watch this Agent",
        "  Proposals:           none: Compass doesn't watch this Agent, so it proposes no cases",
    ]


def test_status_of_an_agent_cloud_doesnt_have_keeps_its_code(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "Agent example-agent isn't an Agent here."
    cloud({("GET", _ROUTE): _refusal(404, "agent_not_found", message)})

    code, output = _json(["status", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["code"] == "agent_not_found"
    assert output["error"]["message"] == f"{message} (agent_not_found)"


def test_enable_puts_and_says_where_it_acts(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("PUT", _ROUTE): httpx.Response(200, json=_record())})

    code, out, err = _text(["enable", "--application", "Example agent"], capsys)

    assert code == 0, err
    assert fake.changes() == [("PUT", _ROUTE)]
    (put,) = [request for request in fake.requests if request.method == "PUT"]
    assert json.loads(put.content) == {}
    assert out.splitlines()[0] == "Case review for example-agent: on"
    assert "acting in Organization" in err


def test_disable_with_yes_deletes_and_says_the_cases_stay(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("DELETE", _ROUTE): httpx.Response(200, json=_off())})

    code, out, _ = _text(["disable", "--application", "example-agent", "--yes"], capsys)

    assert code == 0
    assert fake.changes() == [("DELETE", _ROUTE)]
    assert out.splitlines()[0] == "Case review for example-agent: off"
    assert out.splitlines()[-1] == (
        "Its cases stay at the Organization's case service and come back when case review is "
        "turned on again."
    )


def test_disable_asks_first_and_a_no_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud({("DELETE", _ROUTE): httpx.Response(200, json=_off())})
    answer = io.StringIO("n\n")
    answer.isatty = lambda: True  # type: ignore[method-assign]
    monkeypatch.setattr("sys.stdin", answer)

    code, _, err = _text(["disable", "--application", "example-agent"], capsys)

    assert code == 2
    assert fake.changes() == []
    assert "Turn it off? [y/N]" in err
    assert "Nothing was changed." in err


def test_disable_asks_first_and_a_yes_turns_it_off(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud({("DELETE", _ROUTE): httpx.Response(200, json=_off())})
    answer = io.StringIO("y\n")
    answer.isatty = lambda: True  # type: ignore[method-assign]
    monkeypatch.setattr("sys.stdin", answer)

    code, _, _ = _text(["disable", "--application", "example-agent"], capsys)

    assert code == 0
    assert fake.changes() == [("DELETE", _ROUTE)]


def test_disable_without_a_terminal_needs_yes(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud({("DELETE", _ROUTE): httpx.Response(200, json=_off())})
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    code, output = _json(["disable", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["category"] == "confirmation_required"
    assert fake.changes() == []


@pytest.mark.parametrize(("action", "method"), [("enable", "PUT"), ("disable", "DELETE")])
def test_an_api_key_is_told_to_sign_in_as_a_person(
    cloud, capsys: pytest.CaptureFixture[str], action: str, method: str
) -> None:
    cloud(
        {
            (method, _ROUTE): _refusal(
                403,
                "person_required",
                "An API key never decides this: sign in as a person, since what is recorded "
                "names who decided.",
            )
        }
    )

    yes = ["--yes"] if action == "disable" else []
    code, output = _json([action, "--application", "example-agent", *yes], capsys)

    assert code == 2
    assert output["error"]["code"] == "person_required"
    message = output["error"]["message"]
    verb = "on" if action == "enable" else "off"
    assert message.startswith(f"Only a person turns case review {verb}")
    assert "`cayu cloud login`" in message


# Each refusal Cloud's case review route answers, with the sentence it gives.
_REFUSALS = [
    (
        409,
        "case_review_not_enabled",
        "Case review isn't turned on for this Organization. An Organization admin turns it on "
        "(`cayu cloud features enable case_review`); then case review can be turned on for "
        "each Agent.",
    ),
    (
        409,
        "case_review_setting_up",
        "The Organization's own case service is being set up. Turn case review on for this "
        "Agent once it serves (`cayu cloud features show case_review` reads applied).",
    ),
    (
        409,
        "case_review_changing",
        "Another change of this Agent's case review is under way. Try again in a minute.",
    ),
    (
        409,
        "case_review_source_unsupported",
        "Arena's case service can't take this Agent's current Release: docs/latest is a link "
        "that leads out of the source. Change it, deploy the Agent, and turn case review on "
        "again.",
    ),
    (
        409,
        "case_review_refused",
        "Arena can't read this Agent's improvement declaration in its current Release: case "
        "review needs a valid `[tool.cayu.improvement]` section in the Agent's pyproject.toml. "
        "Fix it, deploy the Agent, and turn case review on again, or turn it off. Arena says: "
        "no eval suite is declared. (declaration_invalid)",
    ),
    (
        409,
        "case_review_refused",
        "Arena already holds this Agent's cases under another cohort rule, which never changes "
        "once its cases are drawn. Cayu's operator looks at it. (cohort_rule_changed)",
    ),
    (
        409,
        "agent_quarantined",
        "Agent example-agent is quarantined, so case review isn't turned on for it until an "
        "Organization admin lifts the quarantine.",
    ),
    (
        409,
        "case_review_paused",
        "This Organization turned case review off, so its case service is paused: Cayu Cloud "
        "calls none for it now. Nothing is lost. An Organization admin turning the feature on "
        "again (`cayu cloud features enable case_review`) brings every Agent's cases back as "
        "they were.",
    ),
    (
        409,
        "case_review_no_release",
        "This Agent has no current Release, so there is no source to enroll. Deploy it, then "
        "turn case review on.",
    ),
    (
        409,
        "case_review_source_too_large",
        "Arena's case service can't take this Agent's current Release: its source bundle packs "
        "to more than 16 MiB, Arena's limit.",
    ),
    (
        409,
        "case_review_source_unreadable",
        "Cayu Cloud doesn't keep the source of this Agent's current Release, so it can't enroll "
        "it. Deploy it again, then turn case review on.",
    ),
    (
        409,
        "case_review_refused",
        "Arena already binds this Agent, or its agent, to another one. Cayu's operator looks "
        "at it. (binding_conflict)",
    ),
    (
        422,
        "case_review_refused",
        "Arena refused the Agent's source or Cayu Cloud's request. A link in the source must "
        "point to a file inside it. (invalid_operator_request)",
    ),
    (
        503,
        "case_review_unavailable",
        "The Organization's case service didn't answer. Try again in a minute: every step is "
        "safe to repeat.",
    ),
    (
        503,
        "case_review_incompatible",
        "The Organization's case service can't be used by this Cayu Cloud (it doesn't serve "
        "this request). Cayu's operator updates it.",
    ),
    (
        503,
        "case_review_unconfigured",
        "This install doesn't run an Organization's own case service, so case review can't be "
        "turned on per Agent here.",
    ),
    (
        502,
        "case_review_outcome_unknown",
        "Cayu Cloud couldn't confirm a step of turning case review on at the Organization's "
        "case service. Turn it on again: every step is safe to repeat.",
    ),
    (
        409,
        "reach_unavailable",
        "This install has no reach key, so Cayu Cloud can't make the grant by which the "
        "Organization's Compass proposes cases. Cayu's operator sets one.",
    ),
    (409, "builtin_agent", "A built-in Agent's cases aren't reviewed."),
    (404, "agent_not_found", "Agent example-agent isn't an active Agent here."),
]


@pytest.mark.parametrize(("status", "code", "message"), _REFUSALS)
def test_every_refusal_prints_clouds_sentence_and_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    cloud({("PUT", _ROUTE): _refusal(status, code, message)})

    exit_code, out, err = _text(["enable", "--application", "example-agent"], capsys)

    assert exit_code == 2
    assert out == ""
    assert err.splitlines()[-1].startswith(f"Error: {message} ({code})")


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (502, "case_review_outcome_unknown"),
        (503, "case_review_unavailable"),
        (409, "case_review_changing"),
    ],
)
def test_a_step_that_stopped_names_the_command_that_finishes_it(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    cloud({("PUT", _ROUTE): _refusal(status, code, "A step didn't finish.")})

    exit_code, output = _json(["enable", "--application", "example-agent"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == (
        f"A step didn't finish. ({code}) Run "
        "`cayu cloud cases enable --application example-agent` to finish it."
    )


def test_status_shows_a_refusal_with_its_code(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    message = "Case review is unavailable. Try again later."
    cloud({("GET", _ROUTE): _refusal(503, "case_review_unavailable", message)})

    code, output = _json(["status", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["message"] == f"{message} (case_review_unavailable)"


@pytest.mark.parametrize(
    "arguments",
    [
        ["status", "--application", "example-agent"],
        ["enable", "--application", "example-agent"],
        ["disable", "--application", "example-agent", "--yes"],
    ],
)
def test_a_cloud_without_the_route_says_it_doesnt_offer_case_review(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    cloud({})

    code, output = _json(arguments, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_review_unsupported"
    assert "doesn't offer case review per Agent yet" in output["error"]["message"]


def test_an_agent_cloud_doesnt_have_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, _ = _json(["enable", "--application", "no-such-agent"], capsys)

    assert code == 2
    assert fake.changes() == []


def test_changes_act_on_the_agent() -> None:
    assert {
        action: cloud_cli._CHANGING_COMMANDS[("cases", action)] for action in ("enable", "disable")
    } == {"enable": "agent", "disable": "agent"}


def test_a_change_waits_as_long_as_cloud_may_take(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli import _cloud_cases

    timeouts: list[float] = []
    real_request = CloudApiClient.request

    def request(self: CloudApiClient, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if path == _ROUTE:
            timeouts.append(self.timeout_seconds)
        return real_request(self, method, path, **kwargs)

    monkeypatch.setattr(CloudApiClient, "request", request)
    cloud(
        {
            ("GET", _ROUTE): httpx.Response(200, json=_record()),
            ("PUT", _ROUTE): httpx.Response(200, json=_record()),
            ("DELETE", _ROUTE): httpx.Response(200, json=_off()),
        }
    )

    for arguments in (["status"], ["enable"], ["disable", "--yes"]):
        code, _ = _json([*arguments, "--application", "example-agent"], capsys)
        assert code == 0

    # The router's wait for a sleeping case service, and six operator exchanges.
    assert _cloud_cases.CHANGE_TIMEOUT_SECONDS == 40.0 + 6 * 60.0
    assert timeouts == [30.0, 400.0, 400.0]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.ReadTimeout("timed out"),
        httpx.Response(504, text="Gateway Timeout"),
    ],
)
def test_a_change_whose_answer_was_lost_may_have_gone_on(
    cloud, capsys: pytest.CaptureFixture[str], answer: object
) -> None:
    def put(request: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        assert isinstance(answer, httpx.Response)
        return answer

    cloud({("PUT", _ROUTE): put})

    code, output = _json(["enable", "--application", "example-agent"], capsys)

    assert code == 2
    message = output["error"]["message"]
    assert "Turning case review on may have gone on at Cayu Cloud." in message
    assert "`cayu cloud cases enable --application example-agent` to finish it" in message
    assert "`cayu cloud cases status --application example-agent`" in message


def test_enable_on_an_agent_already_on_reads_as_status(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("PUT", _ROUTE): httpx.Response(200, json=_record(proposal_grant=None))})

    code, output = _json(["enable", "--application", "example-agent"], capsys)

    assert code == 0
    assert fake.changes() == [("PUT", _ROUTE)]
    assert output["grant_command"] == "cayu cloud cases enable --application example-agent"


def test_portable_budget_distinguishes_missing_from_withdrawn(cloud, capsys) -> None:
    record = dict(allowance=5, count=2, left=3, derived_allowance=5, raised_to=None)
    fake = cloud({})
    for extra, expected in (
        ({}, "Portable allowance unavailable"),
        (dict(portable_raised_to=None, portable_left=0), "none, 0 left"),
        (dict(portable_raised_to=8, portable_left=3), "8, 3 left under both limits"),
    ):
        fake.routes["GET", _ROUTE + "/sealed-budget"] = httpx.Response(
            200, json={**record, **extra}
        )
        code, out, _ = _text(["allowance", "--application", "Example agent"], capsys)
        assert code == 0 and expected in out
        assert "2 used, 3 left of 5" in out and not fake.changes()


def test_portable_total_requires_explicit_disclosure_before_sending(
    cloud, capsys, monkeypatch
) -> None:
    route = _ROUTE + "/portable-allowance"
    response = dict(raised_to=8, allowance=5, derived_allowance=0, left=3, count=2)
    fake = cloud({("PUT", route): httpx.Response(200, json=response)})
    args = [
        "set-portable-allowance",
        "--application",
        "Example agent",
        "--raised-to",
        "8",
        "--reason",
        "More trials",
    ]
    answer = io.StringIO("n\ny\n")
    answer.isatty = lambda: True  # type: ignore[method-assign]
    monkeypatch.setattr("sys.stdin", answer)
    code, _, err = _text(args, capsys)
    assert code == 2 and not fake.changes()
    assert "full development roster" in err and "never refunded" in err and "two free" in err
    assert err.index("full development roster") < err.index("[y/N]")
    code, out, _ = _text(args, capsys)
    assert code == 0 and "8" in out and "3 left" in out
    assert fake.changes() == [("PUT", route)]
    assert json.loads(fake.requests[-1].content) == dict(
        raised_to=8, disclosure="full-development-roster-v1", reason="More trials"
    )
    code, result = _json([*args, "--yes"], capsys)
    assert code == 2 and result["error"]["category"] == "confirmation_required"
    assert len(fake.changes()) == 1
    code, result = _json([*args, "--yes", "--accept-full-development-roster"], capsys)
    assert code == 0 and result["result"] == response
    assert len(fake.changes()) == 2


def test_withdraw_portable_with_no_body_or_automatic_retry(cloud, capsys) -> None:
    route = _ROUTE + "/portable-allowance"
    args = ["withdraw-portable-allowance", "--application", "example-agent", "--yes"]
    fake = cloud({("DELETE", route): _refusal(504, "case_review_outcome_unknown", "Check first.")})
    code, _, err = _text(args, capsys)
    assert code and "cases allowance" in err
    assert fake.changes() == [("DELETE", route)] and not fake.requests[-1].content
    fake.routes["DELETE", route] = httpx.Response(204)
    code, out, err = _text(args, capsys)
    assert code and "cases allowance" in err and "withdrawn" not in out
    assert len(fake.changes()) == 2
    fake.routes["DELETE", route] = httpx.Response(
        200, json=dict(raised_to=None, allowance=0, derived_allowance=0, left=0, count=2)
    )
    code, out, _ = _text(args, capsys)
    assert code == 0 and "approval withdrawn" in out and "2 used" in out


@pytest.mark.parametrize("status", [500, 503])
def test_uncoded_allowance_error_preserves_explicit_timeout_and_recommends_a_read(
    cloud, capsys, monkeypatch, status
) -> None:
    route = _ROUTE + "/portable-allowance"
    fake = cloud({("DELETE", route): httpx.Response(status)})
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kwargs: CloudApiClient(
            api_url="https://cloud.example", api_key="login-token", timeout_seconds=5
        ),
    )
    code = main(
        [
            "cloud",
            "--timeout-seconds",
            "5",
            "cases",
            "withdraw-portable-allowance",
            "--application",
            "example-agent",
            "--yes",
        ]
    )
    assert code and "cases allowance" in capsys.readouterr().err
    assert fake.changes() == [("DELETE", route)]
    assert fake.requests[-1].extensions["timeout"]["read"] == 5


def test_sealed_floor_requires_a_limit_and_shows_the_effective_allowance(
    cloud, capsys, monkeypatch
) -> None:
    path = _ROUTE + "/sealed-allowance"
    budget = dict(raised_to=5, derived_allowance=7, allowance=7, count=2, left=5)
    fake = cloud({("PUT", path): httpx.Response(200, json=budget)})
    command = ["set-sealed-allowance", "--application", "Example agent"]
    code, out, err = _text([*command, "--yes"], capsys)
    assert code == 2 and "--raised-to" in out + err
    for invalid in (["0"], ["1001"], ["5", "--reason", "a" * 4097]):
        code, result = _json([*command, "--raised-to", *invalid, "--yes"], capsys)
        assert code == 2 and result["error"]["category"] == "invalid_allowance"

    answers = io.StringIO("n\ny\n")
    answers.isatty = lambda: True  # type: ignore[method-assign]
    monkeypatch.setattr("sys.stdin", answers)
    args = [*command, "--raised-to", "5", "--reason", "More trials"]
    code, _, err = _text(args, capsys)
    assert code == 2 and not fake.changes()
    assert "Sets an admin allowance floor for sealed submissions (1 to 1,000)." in err
    assert "The higher of the derived allowance and this raise applies." in err
    assert err.index("never refunded") < err.index("[y/N]")
    code, out, err = _text(args, capsys)
    assert code == 0, err
    assert "2 used, 5 left of 7" in out and "Admin floor: 5" in out
    assert fake.changes() == [("PUT", path)]
    assert json.loads(fake.requests[-1].content) == {"raised_to": 5, "reason": "More trials"}
    code, result = _json([*command, "--raised-to", "5", "--yes"], capsys)
    assert code == 0 and result["result"] == budget
    assert json.loads(fake.requests[-1].content) == {"raised_to": 5}


def test_withdraw_sealed_floor_keeps_used_submissions_and_sends_no_body(
    cloud, capsys, monkeypatch
) -> None:
    path = _ROUTE + "/sealed-allowance"
    budget = dict(raised_to=None, derived_allowance=2, allowance=2, count=4, left=0)
    fake = cloud({("DELETE", path): httpx.Response(200, json=budget)})
    command = ["withdraw-sealed-allowance", "--application", "example-agent"]
    answer = io.StringIO("no\n")
    answer.isatty = lambda: True  # type: ignore[method-assign]
    monkeypatch.setattr("sys.stdin", answer)
    code, _, err = _text(command, capsys)
    assert code == 2 and not fake.changes()
    assert "Returns this agent to its derived sealed submission allowance." in err
    assert err.index("never refunded") < err.index("[y/N]")
    code, out, err = _text([*command, "--yes"], capsys)
    assert code == 0, err
    assert "4 used, 0 left of 2" in out and "Admin floor: none" in out
    assert fake.changes() == [("DELETE", path)] and not fake.requests[-1].content


def test_sealed_changes_explain_access_and_uncertain_results_without_retry(cloud, capsys) -> None:
    path = _ROUTE + "/sealed-allowance"
    args = ["set-sealed-allowance", "--application", "example-agent", "--raised-to", "8", "--yes"]
    fake = cloud({("PUT", path): _refusal(403, "person_required", "Sign in.")})
    code, _, err = _text(args, capsys)
    assert code == 2 and "cayu cloud login" in err and "Organization admin" in err
    fake.routes["PUT", path] = _refusal(403, "admin_required", "An admin must approve.")
    code, _, err = _text(args, capsys)
    assert code == 2 and "An admin must approve." in err
    fake.routes["PUT", path] = httpx.Response(
        200, json=dict(raised_to=8, derived_allowance=9, allowance=8, count=2, left=6)
    )
    code, out, err = _text(args, capsys)
    assert code == 2 and "cases allowance" in err and "Admin floor" not in out
    assert fake.changes() == [("PUT", path)] * 3


def test_policy_is_versioned_and_never_raises_allowances(cloud, capsys):
    path = _ROUTE + "/mission-policy"
    policy = dict(model="example", eval_target="evals:run", cap_nano_usd=123000001)
    fake = cloud(
        {
            ("PUT", path): httpx.Response(
                200, json=dict(version=4, maximum_nano_usd=500000000, policy=policy)
            )
        }
    )
    args = [
        "set-mission-policy",
        "--application",
        "Example agent",
        "--model",
        "example",
        "--eval-target",
        "evals:run",
        "--version",
        "3",
        "--cap-usd",
        "0.123000001",
    ]
    assert _json(args, capsys)[0] == 2
    for amount in ("0.0000000001", "0", "-1", "NaN"):
        assert _json([*args[:-1], amount, "--yes"], capsys)[0] == 2
    assert not fake.changes()
    code, out, err = _text([*args, "--yes"], capsys)
    assert code == 0, err
    assert "0.123000001" in out and "Version 4" in out
    assert "cases allowance --application example-agent" in out and "future missions" in out
    assert fake.changes() == [("PUT", path)]
    assert json.loads(fake.requests[-1].content) == dict(version=3, policy=policy)


def test_policy_withdrawal_is_explicit_and_old_cloud_is_clear(cloud, capsys):
    path = _ROUTE + "/mission-policy"
    fake = cloud(
        {
            ("PUT", path): httpx.Response(
                200, json=dict(version=5, maximum_nano_usd=500000000, policy=None)
            )
        }
    )
    agent = ["--application", "Example agent"]
    code, _, err = _text(["mission-policy", *agent], capsys)
    assert code and "does not support" in err
    code, out, err = _text(["withdraw-mission-policy", *agent, "--version", "4", "--yes"], capsys)
    assert code == 0, err
    assert "off" in out and json.loads(fake.requests[-1].content) == dict(version=4, policy=None)


@pytest.mark.parametrize(
    "status,reason", [(503, "organization_directory_unavailable"), (404, "new_policy_refusal")]
)
def test_policy_preserves_structured_refusals(cloud, capsys, status, reason):
    cloud(
        {
            ("PUT", _ROUTE + "/mission-policy"): httpx.Response(
                status, json={"detail": {"code": reason, "message": "Refused."}}
            )
        }
    )
    code, _, err = _text(
        ["withdraw-mission-policy", "--application", "example-agent", "--version", "2", "--yes"],
        capsys,
    )
    assert code and "may have gone through" not in err and "does not support" not in err
