"""What `cayu cloud deploy` and `deployment status` say about the Organization's tool guards."""

from __future__ import annotations

from typing import Any

import pytest
from tests.cli.test_cloud_session_choice import _promoted_rerun
from tests.cli.test_cloud_worker_handoff import _run, _StatusCloud

from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_auth import CloudAuthError

WARNING = (
    "Admitted without checking the tool guard external_tools_guarded (turned on by an "
    "Organization admin (tool_guards)): The Release's project check didn't run."
)
# The decision Cloud keeps with a Release it couldn't check, as its read by id answers it.
UNCHECKED = {
    "outcome": "admitted_unchecked",
    "parts": {"external_tools_guarded": "organization_admin"},
    "findings": [],
    "unchecked": [
        {"part": "external_tools_guarded", "reason": "The Release's project check didn't run."}
    ],
    "warnings": [WARNING],
}


class _Reads:
    def __init__(self, answer: dict[str, Any] | Exception) -> None:
        self.answer = answer
        self.paths: list[str] = []

    def request(self, method: str, path: str, **kwargs: object) -> dict[str, Any]:
        del kwargs
        assert method == "GET"
        self.paths.append(path)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_each_unchecked_guard_is_a_warning() -> None:
    assert cloud_cli._tool_guard_warnings({"tool_guard": UNCHECKED}) == [WARNING]
    # No guard on, a Cloud without the field, or a malformed one: nothing.
    assert cloud_cli._tool_guard_warnings({"tool_guard": None}) == []
    assert cloud_cli._tool_guard_warnings({}) == []
    assert cloud_cli._tool_guard_warnings({"tool_guard": {"warnings": "x"}}) == []
    assert cloud_cli._tool_guard_warnings({"tool_guard": {"warnings": [3, "", WARNING]}}) == [
        WARNING
    ]


def test_the_decision_is_read_by_id_unless_the_release_carries_it() -> None:
    release = {"id": "dep_new", "tool_guard": None}

    carried = _Reads({})
    assert (
        cloud_cli._release_tool_guard(
            carried, application_id="acme-agent", release={"id": "dep_new", "tool_guard": UNCHECKED}
        )
        == UNCHECKED
    )
    assert carried.paths == []

    read = _Reads({"id": "dep_new", "tool_guard": UNCHECKED})
    assert cloud_cli._release_tool_guard(read, application_id="acme-agent", release=release) == (
        UNCHECKED
    )
    assert read.paths == ["/v1/applications/acme-agent/deployments/dep_new"]

    # No guard was on.
    assert (
        cloud_cli._release_tool_guard(
            _Reads({"id": "dep_new", "tool_guard": None}),
            application_id="acme-agent",
            release=release,
        )
        is None
    )

    # A Cloud from before tool guards answers no field, so nothing is read again.
    older = _Reads({"id": "dep_new"})
    assert (
        cloud_cli._release_tool_guard(older, application_id="acme-agent", release={"id": "dep_new"})
        is None
    )
    assert older.paths == []


@pytest.mark.parametrize(
    "failure",
    [
        CloudApiError("api_unavailable", "Cayu Cloud API is unavailable."),
        CloudAuthError("login_refresh_unavailable", "The login could not be refreshed."),
    ],
)
def test_an_unreadable_decision_loses_only_the_warning(failure: Exception) -> None:
    assert (
        cloud_cli._release_tool_guard(
            _Reads(failure),
            application_id="acme-agent",
            release={"id": "dep_new", "tool_guard": None},
        )
        is None
    )


def test_a_deploy_prints_the_warning_and_keeps_the_decision(tmp_path) -> None:
    _client, deploy = _promoted_rerun(tmp_path, on_promote={"tool_guard": UNCHECKED})

    output = deploy()

    assert WARNING in output["warnings"]
    assert output["result"]["tool_guard"] == UNCHECKED


def test_a_deploy_on_a_cloud_without_tool_guards_says_nothing_new(tmp_path) -> None:
    _client, deploy = _promoted_rerun(tmp_path, on_promote={})

    output = deploy()

    assert "tool_guard" not in output["result"]
    assert not any("tool guard" in line for line in output.get("warnings", ()))


def test_deployment_status_prints_the_warning(monkeypatch, capsys) -> None:
    def status(release: dict[str, Any]) -> dict[str, Any]:
        return _run(
            monkeypatch,
            capsys,
            _StatusCloud(release=release, service={}),
            "deployment",
            "status",
            "dep_new",
            "--application",
            "acme-agent",
        )

    output = status({"id": "dep_new", "status": "promoted", "tool_guard": UNCHECKED})
    assert output["warnings"] == [WARNING]
    assert output["result"]["tool_guard"] == UNCHECKED

    assert "warnings" not in status({"id": "dep_new", "status": "promoted"})
