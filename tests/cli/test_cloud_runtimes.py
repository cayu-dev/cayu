"""`cayu cloud runtimes list|status` read the resolved Agent's retained runtime artifacts, and
nothing under `runtimes` changes one."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import main

cloud = _cloud

_APPS = "/v1/applications?lifecycle=all"
_AGENTS = {"items": [{"id": "month-end-close", "name": "Month-end close"}]}
_ARTIFACTS = "/v1/applications/month-end-close/runtime-artifacts"
_ARTIFACT = {"id": "rta_1", "status": "promoted"}


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "runtimes", *arguments])
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("arguments", "route", "answer"),
    [
        (["list"], _ARTIFACTS, {"items": [_ARTIFACT]}),
        (["status", "rta_1"], f"{_ARTIFACTS}/rta_1", _ARTIFACT),
    ],
)
def test_a_read_prints_what_cloud_answers_for_the_resolved_agent(
    cloud,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    route: str,
    answer: dict[str, object],
) -> None:
    fake = cloud(
        {
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", route): httpx.Response(200, json=answer),
        }
    )

    code, output = _run([*arguments, "--application", "Month-end close"], capsys)

    assert code == 0, output
    assert [(request.method, request.url.raw_path.decode()) for request in fake.requests] == [
        ("GET", _APPS),
        ("GET", route),
    ]
    assert output["operation"] == f"runtimes.{arguments[0]}"
    assert output["result"] == answer


def test_an_empty_artifact_id_is_refused(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("GET", _APPS): httpx.Response(200, json=_AGENTS)})

    code, output = _run(["status", " ", "--application", "month-end-close"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert all("runtime-artifacts" not in request.url.path for request in fake.requests)


@pytest.mark.parametrize("action", ["hold", "release-hold", "retire"])
def test_a_removed_change_is_an_unknown_command(
    cloud, capsys: pytest.CaptureFixture[str], action: str
) -> None:
    fake = cloud({})

    code, output = _run([action, "rta_1", "--application", "x", "--reason", "y"], capsys)

    assert code == 2
    assert f"invalid choice: '{action}'" in output["error"]["message"]
    assert fake.requests == []


def test_help_names_only_the_reads(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "runtimes", "--help"])

    assert raised.value.code == 0
    assert "{list,status}" in capsys.readouterr().out
