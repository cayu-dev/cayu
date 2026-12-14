"""`cayu cloud runtimes hold|release-hold|retire` change a retained runtime artifact of the
resolved Agent through its own route."""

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
_ARTIFACTS = "/v1/applications/month-end-close/runtime-artifacts"


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "runtimes", *arguments])
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("arguments", "action", "body"),
    [
        (
            ["hold", "rta_1", "--reason", "Keep for review."],
            "hold",
            {"reason": "Keep for review."},
        ),
        (["release-hold", "rta_1"], "release-hold", None),
        (["retire", "rta_1"], "retire", None),
    ],
)
def test_a_change_posts_to_the_artifact_of_the_resolved_agent(
    cloud,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    action: str,
    body: object,
) -> None:
    route = f"{_ARTIFACTS}/rta_1/{action}"
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", route): httpx.Response(200, json={"id": "rta_1", "state": "held"}),
        }
    )

    code, output = _run([*arguments, "--application", "Month-end close"], capsys)

    assert code == 0, output
    request = fake.requests[-1]
    assert (request.method, request.url.raw_path.decode()) == ("POST", route)
    assert (json.loads(request.content) if request.content else None) == body
    assert output["operation"] == f"runtimes.{action}"
    assert output["result"] == {"id": "rta_1", "state": "held"}
    # A change says which Organization it acted in.
    assert output["organization"]["id"] == "org_test"


@pytest.mark.parametrize("action", ["hold", "release-hold", "retire"])
def test_a_change_is_checked_against_where_the_agent_deploys(action: str) -> None:
    reason = ["--reason", "Keep."] if action == "hold" else []
    arguments = cloud_cli._build_parser().parse_args(
        ["runtimes", action, "rta_1", "--application", "x", *reason, "--organization", "org_2"]
    )

    assert arguments._cloud_change == "agent"
    assert arguments.intended_organization == "org_2"


def test_hold_needs_a_reason(capsys: pytest.CaptureFixture[str]) -> None:
    code, output = _run(["hold", "rta_1", "--application", "month-end-close"], capsys)

    assert code == 2
    assert "--reason" in output["error"]["message"]


def test_an_empty_reason_is_refused_before_anything_changes(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _APPS): httpx.Response(200, json=_AGENTS)})

    code, output = _run(
        ["hold", "rta_1", "--application", "month-end-close", "--reason", " "], capsys
    )

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert all(request.method == "GET" for request in fake.requests)
