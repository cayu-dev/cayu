"""`cayu cloud activity reader show|setup|restart` call the Agent's activity-reader route, which
Cloud serves only to the Agent's Organization admins."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import cloud as cloud_cli
from cayu.cli import main

cloud = _cloud

_APPS = "/v1/applications?lifecycle=all"
_AGENTS = {"items": [{"id": "month-end-close", "name": "Month-end close"}]}
_READER = "/v1/applications/month-end-close/activity-reader"


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "activity", "reader", *arguments, "--application", "Month-end close"])
    return code, json.loads(capsys.readouterr().out)


def _sent(fake: Any) -> tuple[str, str, object]:
    request = fake.requests[-1]
    body = json.loads(request.content) if request.content else None
    return request.method, request.url.raw_path.decode(), body


def test_show_and_setup(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _READER): httpx.Response(200, json={"reader": None}),
            ("PUT", _READER): httpx.Response(200, json={"reader": {"revision": 1}}),
        }
    )

    code, output = _run(["show"], capsys)
    assert code == 0, output
    assert output["operation"] == "activity.reader.show"
    assert output["result"] == {"reader": None}
    assert _sent(fake) == ("GET", _READER, None)

    code, output = _run(["setup"], capsys)
    assert code == 0, output
    assert output["operation"] == "activity.reader.setup"
    assert _sent(fake) == ("PUT", _READER, {"action": "setup"})


def test_restart_sends_the_revision_it_read(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _READER): httpx.Response(200, json={"reader": {"revision": 7}}),
            ("PUT", _READER): httpx.Response(200, json={"reader": {"revision": 8}}),
        }
    )

    code, output = _run(["restart"], capsys)

    assert code == 0, output
    assert _sent(fake) == ("PUT", _READER, {"action": "restart", "expected_revision": 7})


def test_restart_without_a_reader_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _READER): httpx.Response(200, json={"reader": None}),
        }
    )

    code, output = _run(["restart"], capsys)

    assert code == 2
    assert output["error"]["category"] == "activity_reader_not_set_up"
    assert "`cayu cloud activity reader setup`" in output["error"]["message"]
    assert all(request.method == "GET" for request in fake.requests)


@pytest.mark.parametrize(("action", "method"), [("show", "GET"), ("setup", "PUT")])
def test_anyone_but_an_organization_admin_is_told_who_may(
    cloud, capsys: pytest.CaptureFixture[str], action: str, method: str
) -> None:
    refusal = {
        "detail": {
            "code": "organization_admin_required",
            "message": "A signed-in organization administrator is required.",
        }
    }
    cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            (method, _READER): httpx.Response(403, json=refusal),
        }
    )

    code, output = _run([action], capsys)

    assert code == 2
    assert output["error"]["code"] == "organization_admin_required"
    assert "A signed-in organization administrator is required" in output["error"]["message"]
    assert "Organization API key can't act as an administrator" in output["error"]["message"]


@pytest.mark.parametrize("action", ["setup", "restart"])
def test_a_change_is_checked_against_where_the_agent_deploys(action: str) -> None:
    arguments = cloud_cli._build_parser().parse_args(
        ["activity", "reader", action, "--application", "x", "--organization", "org_2"]
    )

    assert arguments._cloud_change == "agent"
    assert arguments.intended_organization == "org_2"


def test_show_acts_in_the_organization_named_after_it() -> None:
    arguments = cloud_cli._build_parser().parse_args(
        ["activity", "reader", "show", "--application", "x", "--organization", "org_2"]
    )

    assert arguments._cloud_change is None
    assert arguments.intended_organization == "org_2"
