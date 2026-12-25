"""`cayu cloud organizations telemetry` over Cloud's Organization telemetry route."""

from __future__ import annotations

import json

import httpx
import pytest
from tests.cli.test_cloud_features import cloud as _cloud

from cayu.cli import main

cloud = _cloud

_PATH = "/v1/organization/telemetry"


def _setting(*, enabled: bool, offered: bool = True) -> dict[str, object]:
    return {
        "enabled": enabled,
        "offered": offered,
        "active": enabled and offered,
        "set_by": "user:ada" if enabled else None,
        "set_at": "2026-12-03T12:00:00+00:00" if enabled else None,
    }


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str], *, as_json: bool = False):
    code = main(
        ["cloud", "organizations", "telemetry", *arguments, *(["--json"] if as_json else [])]
    )
    captured = capsys.readouterr()
    return code, (json.loads(captured.out) if as_json else captured.out), captured.err


def test_show_says_whether_the_agents_send_and_who_changed_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _PATH): httpx.Response(200, json=_setting(enabled=True))})

    code, out, err = _run(["show"], capsys)

    assert code == 0, out
    assert out.splitlines() == [
        "Telemetry: on: the Agents send their traces and counts to the install's collector",
        "Changed: 2026-12-03T12:00:00+00:00 by user:ada",
    ]
    # Reading says nothing about where it acts.
    assert "acting in Organization" not in err


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (_setting(enabled=False), "Telemetry: off (the install offers it)"),
        (_setting(enabled=False, offered=False), "Telemetry: off (the install doesn't offer it)"),
        (
            _setting(enabled=True, offered=False),
            "Telemetry: off: turned on, but this install runs no telemetry collector",
        ),
    ],
)
def test_show_tells_apart_an_install_without_a_collector(
    cloud, capsys: pytest.CaptureFixture[str], answer: dict[str, object], expected: str
) -> None:
    cloud({("GET", _PATH): httpx.Response(200, json=answer)})
    code, out, _ = _run(["show"], capsys)
    assert code == 0, out
    assert out.splitlines()[0] == expected


@pytest.mark.parametrize(("action", "enabled"), [("enable", True), ("disable", False)])
def test_enable_and_disable_send_the_setting_and_say_where_they_act(
    cloud, capsys: pytest.CaptureFixture[str], action: str, enabled: bool
) -> None:
    fake = cloud({("PUT", _PATH): httpx.Response(200, json=_setting(enabled=enabled))})

    code, output, err = _run([action], capsys, as_json=True)

    assert code == 0, output
    (put,) = [request for request in fake.requests if request.method == "PUT"]
    assert json.loads(put.content) == {"enabled": enabled}
    assert output["operation"] == f"organizations.telemetry.{action}"
    assert output["result"]["enabled"] is enabled
    assert "acting in Organization" in err


def test_an_install_without_a_collector_is_refused_with_clouds_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "This install runs no telemetry collector, so its Agents can't send telemetry. The "
        "install's operator turns it on (agentTelemetry.enabled in the install's settings)."
    )
    cloud(
        {
            ("PUT", _PATH): httpx.Response(
                409, json={"detail": {"code": "telemetry_not_offered", "message": message}}
            )
        }
    )

    code, output, _ = _run(["enable"], capsys, as_json=True)

    assert code != 0
    assert output["error"]["code"] == "telemetry_not_offered"
    assert message in output["error"]["message"]


def test_a_change_needs_a_signed_in_admin(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("PUT", _PATH): httpx.Response(
                403, json={"detail": {"code": "admin_required", "message": "Admins only."}}
            )
        }
    )

    code, output, _ = _run(["disable"], capsys, as_json=True)

    assert code != 0
    assert output["error"]["category"] == "organization_admin_required"
    assert "signed-in Organization admin" in output["error"]["message"]


def test_a_refusal_with_a_code_this_cli_does_not_know_keeps_clouds_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    said = "This Organization's plan doesn't include telemetry export."
    cloud(
        {
            ("PUT", _PATH): httpx.Response(
                403, json={"detail": {"code": "telemetry_not_in_plan", "message": said}}
            )
        }
    )

    code, output, _ = _run(["enable"], capsys, as_json=True)

    assert code != 0
    message = output["error"]["message"]
    assert message.endswith(f"(telemetry_not_in_plan): {said}")
    assert "signed-in Organization admin" not in message


@pytest.mark.parametrize("action", ["show", "enable"])
def test_an_older_cloud_says_it_has_no_telemetry_setting(
    cloud, capsys: pytest.CaptureFixture[str], action: str
) -> None:
    cloud({})
    code, output, _ = _run([action], capsys, as_json=True)
    assert code != 0
    assert output["error"]["category"] == "organization_telemetry_unsupported"


def test_changes_act_in_the_chosen_organization() -> None:
    from cayu.cli.cloud import _CHANGING_COMMANDS

    assert {
        action: _CHANGING_COMMANDS[("organizations", "telemetry", action)]
        for action in ("enable", "disable")
    } == {"enable": "organization", "disable": "organization"}
