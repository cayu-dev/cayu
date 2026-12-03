"""`cayu cloud service quarantine` and `service quarantine lift`."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx
from tests.cli.test_cloud_schedules_pause import _APP, _Cloud, cloud  # noqa: F401

from cayu.cli import main

if TYPE_CHECKING:
    import pytest

_QUARANTINE = {
    "id": "qrn_example",
    "quarantined_at": "2026-12-03T16:00:00Z",
    "quarantined_by": {"actor": "api-key:org_test", "authority": "api_key"},
    "reason": "Calls to an unknown host",
    "found": {"paused": False, "web_awake": True, "route_held": False},
    "lifted_at": None,
    "lifted_by": None,
    "message": "Agent acme-agent is quarantined: api-key:org_test quarantined it.",
    "lift_command": "cayu cloud service quarantine lift --application acme-agent",
}


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", *arguments])
    return code, json.loads(capsys.readouterr().out)


def test_quarantine_sends_the_reason_and_answers_the_record(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    answer = {"application_id": "acme-agent", "quarantine": _QUARANTINE, "complete": True}
    fake = cloud({("POST", f"{_APP}/service/quarantine"): httpx.Response(200, json=answer)})

    code, output = _run(
        [
            "service",
            "quarantine",
            "--application",
            "acme-agent",
            "--reason",
            "Calls to an unknown host",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "service.quarantine"
    assert output["result"]["quarantine"] == _QUARANTINE
    assert output["result"]["lift_command"] == (
        "cayu cloud service quarantine lift --application acme-agent"
    )
    assert "warnings" not in output
    assert json.loads(fake.requests[-1].content) == {"reason": "Calls to an unknown host"}


def test_a_quarantine_the_service_was_too_busy_to_finish_says_to_run_it_again(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    answer = {"application_id": "acme-agent", "quarantine": _QUARANTINE, "complete": False}
    cloud({("POST", f"{_APP}/service/quarantine"): httpx.Response(202, json=answer)})

    code, output = _run(
        ["service", "quarantine", "--application", "acme-agent", "--reason", "Alert"], capsys
    )

    assert code == 0
    (warning,) = output["warnings"]
    assert "processes may still run" in warning
    assert "`cayu cloud service quarantine --application acme-agent --reason Alert`" in warning


def test_a_quarantine_needs_a_reason_and_a_lift_takes_none(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = cloud({})

    for arguments in (
        ["service", "quarantine", "--application", "acme-agent"],
        ["service", "quarantine", "--application", "acme-agent", "--reason", "  "],
        ["service", "quarantine", "lift", "--application", "acme-agent", "--reason", "x"],
    ):
        code, output = _run(arguments, capsys)
        assert code == 2
        assert output["error"]["category"] == "invalid_input"
    assert all(request.method == "GET" for request in fake.requests)


def test_lift_posts_to_the_lift_route_with_no_body(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    lifted = {**_QUARANTINE, "lifted_by": {"actor": "user:user_a", "authority": "admin"}}
    answer = {"application_id": "acme-agent", "quarantine": None, "lifted": lifted}
    fake = cloud({("POST", f"{_APP}/service/quarantine/lift"): httpx.Response(200, json=answer)})

    code, output = _run(["service", "quarantine", "lift", "--application", "acme-agent"], capsys)

    assert code == 0
    assert output["operation"] == "service.quarantine.lift"
    assert output["result"]["lifted"]["lifted_by"]["actor"] == "user:user_a"
    assert fake.requests[-1].content == b""


def test_a_lift_with_an_api_key_passes_clouds_refusal_through(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    refusal = {"detail": {"code": "person_required", "message": "Sign in as a person."}}
    cloud({("POST", f"{_APP}/service/quarantine/lift"): httpx.Response(403, json=refusal)})

    code, output = _run(["service", "quarantine", "lift", "--application", "acme-agent"], capsys)

    assert code == 2
    assert output["error"]["code"] == "person_required"


def test_a_cloud_without_quarantine_says_so(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud(
        {("POST", f"{_APP}/service/quarantine"): httpx.Response(404, json={"detail": "Not Found"})}
    )

    code, output = _run(
        ["service", "quarantine", "--application", "acme-agent", "--reason", "Alert"], capsys
    )

    assert code == 2
    assert output["error"] == {
        "category": "service_quarantine_unsupported",
        "message": "This Cayu Cloud can't quarantine Agents yet.",
    }


def test_service_status_warns_while_the_agent_is_quarantined(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    service = {"status": "sleeping", "quarantine": _QUARANTINE}
    cloud({("GET", f"{_APP}/service"): httpx.Response(200, json=service)})

    code, output = _run(["service", "status", "--application", "acme-agent"], capsys)

    assert code == 0
    assert output["result"]["quarantine"] == _QUARANTINE
    (warning,) = output["warnings"]
    assert warning.startswith(_QUARANTINE["message"])
    assert "`cayu cloud service quarantine lift --application acme-agent`" in warning


def test_service_status_of_a_quarantined_agent_without_a_service_says_so(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    refusal = {
        "detail": {
            "code": "service_not_deployed",
            "message": "The Agent's service is not deployed.",
            "paused": True,
            "quarantine": _QUARANTINE,
        }
    }
    cloud({("GET", f"{_APP}/service"): httpx.Response(404, json=refusal)})

    code, output = _run(["service", "status", "--application", "acme-agent"], capsys)

    assert code == 2
    assert output["error"]["category"] == "service_not_deployed"
    assert "is quarantined" in output["error"]["message"]


def test_the_lift_command_leaves_out_the_api_key_that_cant_lift(
    cloud: Callable[[dict[tuple[str, str], httpx.Response]], _Cloud],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    key = tmp_path / "key"
    key.write_text("cayu_live_example")
    answer = {"application_id": "acme-agent", "quarantine": _QUARANTINE, "complete": True}
    cloud({("POST", f"{_APP}/service/quarantine"): httpx.Response(200, json=answer)})

    code, output = _run(
        [
            "--api-key-file",
            str(key),
            "service",
            "quarantine",
            "--application",
            "acme-agent",
            "--reason",
            "Alert",
        ],
        capsys,
    )

    assert code == 0
    assert output["result"]["lift_command"] == (
        "cayu cloud service quarantine lift --application acme-agent"
    )
