"""What `service status` says when the install's system Agent setting changed after the service
was published."""

from __future__ import annotations

import json
import shlex
from typing import Any

import pytest

from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_system_agents import system_change_warning


class _Cloud:
    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        self.answers = answers

    def request(self, method: str, path: str, **kwargs: object) -> dict[str, Any]:
        del method, kwargs
        return self.answers[path]


def _run(monkeypatch, capsys, cloud: _Cloud, *argv: str) -> tuple[int, str]:
    monkeypatch.setattr(cloud_cli, "_cloud_client", lambda *_args, **_kwargs: cloud)
    code = main(["cloud", *argv])
    return code, capsys.readouterr().out


def test_the_admin_group_has_no_system_agents_command(capsys) -> None:
    code = main(["cloud", "admin", "system-agents", "--json"])

    assert code == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "invalid_input"
    assert "invalid choice: 'system-agents'" in error["message"]


def _status(monkeypatch, capsys, service: dict[str, Any]) -> dict[str, Any]:
    cloud = _Cloud(
        {
            "/v1/applications": {"items": [{"id": "compound", "name": "Compound"}]},
            "/v1/applications/compound/service": service,
            "/v1/applications/compound/worker-exits": {"items": []},
        }
    )
    code, out = _run(monkeypatch, capsys, cloud, "service", "status", "--application", "compound")
    assert code == 0
    return json.loads(out)


def test_service_status_warns_when_the_recorded_value_differs(monkeypatch, capsys) -> None:
    service = {
        "application_id": "compound",
        "deployment_id": "dep_1",
        "status": "running",
        "system": True,
        "recorded_system": False,
    }

    output = _status(monkeypatch, capsys, service)

    (warning,) = output["warnings"]
    assert "now names this Agent one of its system Agents" in warning
    assert "`cayu cloud service restart --application compound`" in warning
    assert output["result"]["system"] is True
    assert output["result"]["recorded_system"] is False


@pytest.mark.parametrize(
    "fields",
    [
        {"system": True, "recorded_system": True},
        # A Cloud that doesn't report the recorded value reports it as `system`.
        {"system": False},
    ],
)
def test_service_status_has_no_warning_when_they_agree(
    monkeypatch, capsys, fields: dict[str, Any]
) -> None:
    service = {"application_id": "compound", "deployment_id": "dep_1", "status": "running"}

    output = _status(monkeypatch, capsys, {**service, **fields})

    assert "warnings" not in output


def test_the_restart_it_names_keeps_the_selected_cloud(monkeypatch, capsys, tmp_path) -> None:
    context = tmp_path / "staging cloud.json"
    key_file = tmp_path / "key"
    key_file.write_text("cayu_test\n")
    context.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ready",
                "api_url": "https://staging.example.test",
                "api_key_file": str(key_file),
            }
        )
    )
    cloud = _Cloud(
        {
            "/v1/applications": {"items": [{"id": "compound", "name": "Compound"}]},
            "/v1/applications/compound/service": {
                "application_id": "compound",
                "deployment_id": "dep_1",
                "status": "running",
                "system": True,
                "recorded_system": False,
            },
            "/v1/applications/compound/worker-exits": {"items": []},
        }
    )
    argv = ["--context", str(context), "--api-key-file", str(key_file)]

    code, out = _run(
        monkeypatch, capsys, cloud, *argv, "service", "status", "--application", "compound"
    )

    assert code == 0, out
    (warning,) = json.loads(out)["warnings"]
    restart = shlex.join(
        ["cayu", "cloud", *argv, "service", "restart", "--application", "compound"]
    )
    assert f"`{restart}`" in warning


def test_the_warning_names_an_agent_no_longer_listed() -> None:
    warning = system_change_warning(
        {"system": False, "recorded_system": True}, application="my-agent"
    )

    assert warning is not None
    assert warning.startswith("The install no longer names this Agent")
    assert (
        system_change_warning({"system": False, "recorded_system": None}, application="x") is None
    )
