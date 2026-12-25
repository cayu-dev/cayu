"""`cayu cloud features list|show|enable|disable` over Cloud's built-in features routes."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import _cloud_features as features_cli
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_FEATURES = "/v1/organization/builtin-features"


def _feature(**changes: object) -> dict[str, Any]:
    return {
        "feature": "improvement",
        "levels": ["compass", "full"],
        "requested": True,
        "desired": "enabled",
        "level": "compass",
        "products": ["compass"],
        "revision": 2,
        "applied_revision": 2,
        "status": "applied",
        "agents": [
            {"product": "compass", "application_id": "example-compass", "version": "1.4.0+abc"}
        ],
        "last_error": None,
        "changed_by": "user_1",
        "changed_at": "2026-11-20T17:00:00+00:00",
        "updated_at": "2026-11-20T17:05:00+00:00",
        **changes,
    }


def _not_requested(feature: str = "console") -> dict[str, Any]:
    return {
        "feature": feature,
        "levels": [],
        "requested": False,
        "desired": "disabled",
        "level": None,
        "products": [],
        "revision": 0,
        "applied_revision": None,
        "status": "not_requested",
        "agents": [],
        "last_error": None,
        "changed_by": None,
        "changed_at": None,
        "updated_at": None,
    }


def _refusal(status: int, code: str, message: str, **extra: object) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message, **extra}})


_Answer = httpx.Response | Callable[[httpx.Request], httpx.Response]


class _Cloud:
    def __init__(self, routes: dict[tuple[str, str], _Answer]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes.get((request.method, request.url.raw_path.decode()))
        if answer is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return answer if isinstance(answer, httpx.Response) else answer(request)


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str], _Answer]], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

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
    code = main(["cloud", "features", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "features", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_list_prints_every_feature_with_its_agents(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {("GET", _FEATURES): httpx.Response(200, json={"items": [_feature(), _not_requested()]})}
    )

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    assert out.splitlines() == [
        "improvement: applied",
        "  Asked for:  enabled, level compass",
        "  Levels:     compass, full",
        "  Products:   compass",
        "  Revision:   2 (applied: 2)",
        "  Changed:    2026-11-20T17:00:00+00:00 by user_1",
        "  Agents:",
        "    PRODUCT  AGENT            VERSION",
        "    compass  example-compass  1.4.0+abc",
        "",
        "console: not requested",
        "  Asked for:  disabled",
        "  Revision:   0",
        "  Agents:     none",
    ]
    (request,) = fake.requests
    assert request.headers["authorization"] == "Bearer login-token"


def test_list_json_is_the_envelope(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _FEATURES): httpx.Response(200, json={"items": [_not_requested()]})})

    code, output = _json(["list"], capsys)

    assert code == 0
    assert output["ok"] is True
    assert output["operation"] == "features.list"
    assert output["result"] == {"items": [_not_requested()]}


def test_a_feature_cloud_adds_is_listed_as_cloud_answers_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _FEATURES): httpx.Response(
                200, json={"items": [_feature(feature="something-new", levels=["small"])]}
            )
        }
    )

    code, out, _ = _text(["list"], capsys)

    assert code == 0
    assert out.startswith("something-new: applied\n")
    assert "  Levels:     small\n" in out


def test_show_prints_the_last_error(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    failed = _feature(
        status="failed",
        revision=3,
        level="full",
        applied_revision=2,
        last_error="release_failed: The Release didn't start.",
    )
    fake = cloud({("GET", f"{_FEATURES}/improvement"): httpx.Response(200, json=failed)})

    code, out, _ = _text(["show", "improvement"], capsys)

    assert code == 0
    assert out.splitlines()[0] == "improvement: failed"
    assert "  Asked for:  enabled, level full" in out
    assert "  Revision:   3 (applied: 2)" in out
    assert "  Last error: release_failed: The Release didn't start." in out
    assert [request.method for request in fake.requests] == ["GET"]


def test_a_feature_name_is_sent_as_one_path_segment(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, _ = _json(["show", "a/b"], capsys)

    assert code == 2
    (request,) = fake.requests
    assert request.url.raw_path.decode() == f"{_FEATURES}/a%2Fb"


def test_enable_sends_the_level_and_revision_given(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    pending = _feature(status="pending", revision=1, applied_revision=None, agents=[])
    fake = cloud({("PUT", f"{_FEATURES}/improvement"): httpx.Response(200, json=pending)})

    code, out, err = _text(
        ["enable", "improvement", "--level", "compass", "--expected-revision", "0"], capsys
    )

    assert code == 0
    (request,) = fake.requests
    assert json.loads(request.content) == {
        "desired": "enabled",
        "level": "compass",
        "expected_revision": 0,
    }
    assert out.splitlines()[0] == "improvement: pending"
    assert "  Agents:     none" in out
    assert "`cayu cloud features show improvement` says when it is applied." in out
    assert "acting in Organization Test Organization (org_test)" in err


def test_enable_without_a_level_leaves_it_to_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {("PUT", f"{_FEATURES}/console"): httpx.Response(200, json=_feature(feature="console"))}
    )

    code, output = _json(["enable", "console"], capsys)

    assert code == 0
    assert json.loads(fake.requests[0].content) == {"desired": "enabled"}
    assert output["operation"] == "features.enable"
    assert output["organization"]["id"] == "org_test"


def test_disable_sends_only_desired_and_revision(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("PUT", f"{_FEATURES}/improvement"): httpx.Response(
                200, json=_feature(desired="disabled", status="pending", revision=3)
            )
        }
    )

    code, output = _json(["disable", "improvement", "--expected-revision", "2"], capsys)

    assert code == 0
    assert json.loads(fake.requests[0].content) == {"desired": "disabled", "expected_revision": 2}
    assert output["operation"] == "features.disable"


def test_disable_takes_no_level(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _json(["disable", "improvement", "--level", "full"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


@pytest.mark.parametrize("revision", ["-1", "two", "1.5"])
def test_a_revision_must_be_a_whole_number(
    cloud, capsys: pytest.CaptureFixture[str], revision: str
) -> None:
    fake = cloud({})

    code, output = _json(["enable", "console", "--expected-revision", revision], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.requests == []


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (404, "builtin_feature_unknown", "There is no built-in feature 'nope'."),
        (422, "builtin_feature_level_invalid", "Console has no levels."),
        (422, "builtin_feature_level_required", "Continuous improvement needs a level."),
    ],
)
def test_clouds_refusal_of_a_feature_or_level_is_reported(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    cloud({("PUT", f"{_FEATURES}/nope"): _refusal(status, code, message)})

    exit_code, output = _json(["enable", "nope"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP {status}: {message}"


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (409, "builtin_feature_unavailable", "This Cayu Cloud can't run Console yet."),
        (409, "compass_enrollments_active", "Disable the Agents enrolled in Compass first."),
        (409, "compass_busy", "An Agent is being enrolled in Compass; try again."),
        (409, "compound_missions_active", "Let the unfinished missions finish first."),
        (409, "compound_busy", "A Compound mission is being started; try again."),
        (503, "compound_missions_unknown", "Compound didn't say which missions run."),
    ],
)
def test_clouds_refusal_of_a_change_keeps_its_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    cloud({("PUT", f"{_FEATURES}/improvement"): _refusal(status, code, message)})

    exit_code, output = _json(["enable", "improvement", "--level", "full"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP {status}: {message}"


def test_an_older_clouds_refusal_to_turn_improvement_off_keeps_its_code(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # A Cloud from before pausing refuses `disable` while Agents are enrolled in Compass; a
    # newer one pauses them instead and answers the feature.
    message = "Disable the Agents enrolled in this Organization's Compass first."
    cloud(
        {("PUT", f"{_FEATURES}/improvement"): _refusal(409, "compass_enrollments_active", message)}
    )

    exit_code, output = _json(["disable", "improvement"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == "compass_enrollments_active"
    assert output["error"]["message"] == f"Cayu Cloud API returned HTTP 409: {message}"


def test_turning_improvement_off_on_a_cloud_that_pauses_prints_the_feature(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("PUT", f"{_FEATURES}/improvement"): httpx.Response(
                200, json=_feature(desired="disabled", status="pending", revision=3)
            )
        }
    )

    exit_code, output = _json(["disable", "improvement"], capsys)

    assert exit_code == 0
    assert output["operation"] == "features.disable"
    assert output["result"]["desired"] == "disabled"


def test_a_conflict_says_the_revision_it_is_at_now(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("PUT", f"{_FEATURES}/improvement"): _refusal(
                409,
                "builtin_feature_conflict",
                "The built-in feature changed since you read it. Read it again and retry.",
                revision=4,
            )
        }
    )

    code, out, err = _text(["disable", "improvement", "--expected-revision", "3"], capsys)

    assert code == 2
    assert out == ""
    assert err.splitlines()[-1] == (
        "Error: Cayu Cloud API returned HTTP 409: The built-in feature changed since you read "
        "it. Read it again and retry. It is at revision 4 now: check it with `cayu cloud "
        "features show improvement`, then run the command again with --expected-revision 4."
    )


@pytest.mark.parametrize("command", [["list"], ["show", "console"], ["enable", "console"]])
def test_a_cloud_without_built_in_features_says_so(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    cloud({})

    code, output = _json(command, capsys)

    assert code == 2
    assert output["error"]["category"] == "builtin_features_unsupported"
    assert output["error"]["message"] == (
        "This Cayu Cloud doesn't support built-in features; it may be older than them."
    )


def test_an_api_key_is_told_a_change_needs_a_signed_in_admin(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("PUT", f"{_FEATURES}/console"): httpx.Response(
                403, json={"detail": "Organization admin required"}
            )
        }
    )

    code, output = _json(["enable", "console"], capsys)

    assert code == 2
    assert output["error"]["category"] == "organization_admin_required"
    assert "needs a signed-in Organization admin" in output["error"]["message"]


def test_clouds_admin_refusal_keeps_its_code(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("PUT", f"{_FEATURES}/console"): _refusal(
                403, "organization_admin_required", "Admin required."
            )
        }
    )

    code, output = _json(["disable", "console"], capsys)

    assert code == 2
    assert output["error"]["code"] == "organization_admin_required"
    assert "can't act as an administrator" in output["error"]["message"]


def test_a_refusal_with_a_code_this_cli_does_not_know_keeps_clouds_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # A newer Cloud's own reason, not the sign-in or admin check, which names no code.
    cloud(
        {
            ("PUT", f"{_FEATURES}/console"): _refusal(
                403, "console_not_in_plan", "This Organization's plan doesn't include Console."
            )
        }
    )

    code, output = _json(["enable", "console"], capsys)

    assert code == 2
    message = output["error"]["message"]
    assert "(console_not_in_plan): This Organization's plan doesn't include Console." in message
    assert "needs a signed-in Organization admin" not in message


def test_an_invalid_listing_is_refused(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _FEATURES): httpx.Response(200, json={"items": "nope"})})

    code, output = _json(["list"], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"


def test_text_is_made_safe_for_the_terminal(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", f"{_FEATURES}/console"): httpx.Response(
                200, json=_feature(feature="console", last_error="bad\x1b[2Jthing")
            )
        }
    )

    code, out, _ = _text(["show", "console"], capsys)

    assert code == 0
    assert "\x1b" not in out
    assert "bad?[2Jthing" in out


@pytest.mark.parametrize(
    ("recovery", "reason", "expected"),
    [
        ((), "feature_off", "cayu cloud features enable improvement"),
        (
            ("--context", "staging.json", "--api-key-file", "read-key", "--organization", "org_b"),
            "feature_off",
            "cayu cloud --context staging.json --organization org_b features enable improvement",
        ),
        (
            ("--api-key-file", "read-key"),
            "not_in_level",
            "cayu cloud features enable improvement --level LEVEL",
        ),
    ],
)
def test_a_resume_command_keeps_the_scope_but_never_an_api_key(
    recovery: tuple[str, ...], reason: str, expected: str
) -> None:
    # Only a signed-in Organization admin changes a feature; an explicit key would win over
    # their login, so the command it would print could never succeed.
    assert features_cli.resume_command("improvement", reason, recovery) == expected


def test_a_resume_command_names_no_feature_that_isnt_one() -> None:
    assert features_cli.resume_command("rm -rf; x", "feature_off") is None
    assert features_cli.resume_command(None, "feature_off") is None
