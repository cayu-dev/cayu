from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import tomllib
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from tests.cli._cloud_candidate import staged_candidate

from cayu.cli import _cloud_project as cloud_project
from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_evidence import EvidenceRecorder


def _write_build_inputs(root: Path) -> None:
    (root / "pyproject.toml").write_text('[project]\nname = "research-agent"\nversion = "1.0"\n')
    (root / "uv.lock").write_text("version = 1\n")


def _write_ready_context(
    path: Path,
    *,
    api_key_file: Path,
    api_url: str = "https://cloud.example.test",
) -> None:
    path.write_text(
        json.dumps(
            {
                "api_key_file": str(api_key_file),
                "api_url": api_url,
                "deployment_id": "cloud-test",
                "region": "us-west-2",
                "schema_version": 1,
                "status": "ready",
            }
        )
    )


def test_core_cli_owns_cloud_namespace(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "cloud" in help_text
    assert "Manage Cayu Cloud." in help_text


def test_cloud_help_exposes_first_party_customer_commands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for command in (
        "applications",
        "compass",
        "context",
        "deploy",
        "deployment",
        "doctor",
        "env",
        "evidence",
        "init",
        "login",
        "logout",
        "rollback",
        "runtimes",
        "sandboxes",
        "service",
        "settings",
        "whoami",
    ):
        assert command in help_text
    assert "--api-url" not in help_text
    subcommands = re.search(r"\{([a-z,-]+)\}", help_text)
    assert subcommands is not None
    assert not {"run", "runs"} & set(subcommands.group(1).split(","))

    with pytest.raises(SystemExit) as deploy_help:
        main(["cloud", "deploy", "--help"])

    assert deploy_help.value.code == 0
    deploy_help_text = " ".join(capsys.readouterr().out.split())
    assert "Create or update this application slug" in deploy_help_text


def test_core_cli_cloud_parse_errors_are_machine_readable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["cloud", "env", "set"]) == 2

    streams = capsys.readouterr()
    assert streams.err == ""
    assert json.loads(streams.out) == {
        "error": {
            "category": "invalid_input",
            "message": "the following arguments are required: assignment, --application",
        },
        "ok": False,
    }


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_cloud_wait_options_reject_nonfinite_values_before_authentication(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected_client(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("invalid wait input reached Cloud authentication")

    monkeypatch.setattr(cloud_cli, "_cloud_client", unexpected_client)

    assert (
        main(
            [
                "cloud",
                "deployment",
                "wait",
                "dep_one",
                "--application",
                "research-agent",
                "--poll-seconds",
                value,
            ]
        )
        == 2
    )

    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is False
    assert output["error"]["category"] == "invalid_input"


@pytest.mark.parametrize(
    "application",
    [
        "agent07",
        "../source-bundles/uploads",
        "nested/application",
        "research agent",
        "research?agent",
        "research#agent",
    ],
)
def test_cloud_deploy_rejects_noncanonical_application_before_authentication(
    application: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected_client(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("invalid application slug reached Cloud authentication")

    monkeypatch.setattr(cloud_cli, "_cloud_client", unexpected_client)

    assert main(["cloud", "deploy", ".", "--application", application]) == 2

    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "category": "invalid_input",
            "message": (
                "Application must be an 8-63 character lowercase Cayu Cloud slug "
                "containing only letters, numbers, and interior hyphens."
            ),
        },
        "ok": False,
    }


@pytest.mark.parametrize(
    ("application_value", "expected_message"),
    [
        (
            '"agent07"',
            "Manifest application slug must be 8-63 lowercase letters, numbers, "
            "or interior hyphens.",
        ),
        (
            "12345678",
            "cayu-cloud.toml application must be a string.",
        ),
    ],
)
def test_cloud_deploy_rejects_invalid_manifest_application_before_authentication(
    application_value: str,
    expected_message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_build_inputs(tmp_path)
    (tmp_path / "cayu-cloud.toml").write_text(
        f"""
schema_version = 1
application = {application_value}
name = "Invalid Agent"
version = "1.0.0"
entrypoint = "python agent.py"
capabilities = ["model.generate"]
cpu_millis = 1000
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""
    )

    def unexpected_client(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("invalid manifest slug reached Cloud authentication")

    monkeypatch.setattr(cloud_cli, "_cloud_client", unexpected_client)

    assert (
        main(
            [
                "cloud",
                "--evidence-dir",
                str(tmp_path / "evidence"),
                "deploy",
                str(tmp_path),
            ]
        )
        == 2
    )

    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "category": "manifest_invalid",
            "message": expected_message,
        },
        "ok": False,
    }


@pytest.mark.parametrize(
    ("application", "valid"),
    [
        ("a" * 7, False),
        ("a" * 8, True),
        ("a" * 63, True),
        ("a" * 64, False),
        ("agent---name", True),
        ("agent-name-", False),
    ],
)
def test_cloud_application_slug_contract(application: str, valid: bool) -> None:
    assert cloud_project.is_application_slug(application) is valid


@pytest.mark.parametrize(
    "command",
    [
        ["deploy", ".", "--poll-seconds", "2", "--wait-seconds", "1"],
        [
            "service",
            "destroy",
            "--application",
            "research-agent",
            "--poll-seconds",
            "2",
            "--wait-seconds",
            "1",
        ],
    ],
)
def test_cloud_wait_options_are_ordered_before_authentication_or_mutation(
    command: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected_client(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("invalid wait input reached Cloud authentication")

    monkeypatch.setattr(cloud_cli, "_cloud_client", unexpected_client)

    assert main(["cloud", *command]) == 2

    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "category": "invalid_wait",
            "message": "poll-seconds and wait-seconds must be positive and ordered.",
        },
        "ok": False,
    }


def test_cloud_env_secret_reads_value_from_file_and_never_returns_it(tmp_path: Path) -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict[str, object]]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            self.requests.append((method, path, kwargs))
            if path == "/v1/applications":
                return {"items": [{"id": "app_voice", "name": "Voice Agent"}]}
            return {
                "configuration": {"name": "VAPI_API_KEY", "secret": True, "value": None},
                "service": {"status": "deploying"},
            }

    value_file = tmp_path / "vapi-key"
    value_file.write_text("private-vapi-value\n")
    client = Client()

    result = cloud_cli._environment(
        SimpleNamespace(
            application="Voice Agent",
            assignments=["VAPI_API_KEY"],
            environment_command="set",
            secret=True,
            value_file=[value_file],
        ),
        client=client,
    )

    assert client.requests[-1] == (
        "PUT",
        "/v1/applications/app_voice/environment/VAPI_API_KEY",
        {"payload": {"secret": True, "value": "private-vapi-value"}},
    )
    assert result == {
        "operation": "env.set",
        "result": {
            "configuration": {"name": "VAPI_API_KEY", "secret": True, "value": None},
            "service": {"status": "deploying"},
        },
    }
    assert "private-vapi-value" not in json.dumps(result)


def test_cloud_env_plain_assignment_list_and_unset_use_agent_scope() -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict[str, object]]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            self.requests.append((method, path, kwargs))
            if path == "/v1/applications":
                return {"items": [{"id": "app_voice", "name": "Voice Agent"}]}
            if method == "GET":
                return {"items": [{"name": "MODE", "secret": False, "value": "demo"}]}
            if method == "DELETE":
                return {"configuration": None, "service": {"status": "deploying"}}
            return {
                "configuration": {"name": "MODE", "secret": False, "value": "demo"},
                "service": {"status": "deploying"},
            }

    client = Client()

    set_result = cloud_cli._environment(
        SimpleNamespace(
            application="app_voice",
            assignments=["MODE=demo"],
            environment_command="set",
            secret=False,
            value_file=None,
        ),
        client=client,
    )
    list_result = cloud_cli._environment(
        SimpleNamespace(application="app_voice", environment_command="list"),
        client=client,
    )
    unset_result = cloud_cli._environment(
        SimpleNamespace(
            application="app_voice",
            environment_command="unset",
            names=["MODE"],
        ),
        client=client,
    )

    assert set_result["result"]["configuration"] == {
        "name": "MODE",
        "secret": False,
        "value": "demo",
    }
    assert list_result["result"]["items"][0]["name"] == "MODE"
    assert unset_result["result"] == {
        "configuration": None,
        "service": {"status": "deploying"},
    }
    assert client.requests[-1][:2] == (
        "DELETE",
        "/v1/applications/app_voice/environment/MODE",
    )


def test_cloud_env_rejects_secret_material_in_argv() -> None:
    with pytest.raises(cloud_cli.CloudCommandError, match="value-file"):
        cloud_cli._environment(
            SimpleNamespace(
                application="app_voice",
                assignments=["VAPI_API_KEY=private"],
                environment_command="set",
                secret=True,
                value_file=None,
            ),
            client=object(),
        )


class _EnvironmentClient:
    """Records Cloud requests; answers a batch change, or refuses it like an older Cloud."""

    def __init__(self, *, batch_route: bool = True) -> None:
        self.batch_route = batch_route
        self.requests: list[tuple[str, str, dict[str, object]]] = []

    def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
        self.requests.append((method, path, kwargs))
        if path == "/v1/applications":
            return {"items": [{"id": "app_voice", "name": "Voice Agent"}]}
        if method == "PATCH" and not self.batch_route:
            raise CloudApiError(
                "api_request_rejected", "Cayu Cloud API returned HTTP 405.", status_code=405
            )
        if method == "PATCH":
            change = kwargs["payload"]
            assert isinstance(change, dict)
            return {
                "configuration": [
                    {"name": name, "secret": item["secret"], "value": None}
                    for name, item in sorted(change.get("set", {}).items())
                ],
                "unset": sorted(change.get("unset", [])),
                "service": {"status": "deploying"},
            }
        return {"configuration": None, "service": {"status": "deploying"}}

    def changes(self) -> list[tuple[str, str, dict[str, object]]]:
        return [request for request in self.requests if request[1] != "/v1/applications"]


def test_cloud_env_set_sends_several_values_and_secret_files_as_one_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key_file = tmp_path / "model-key"
    key_file.write_text("private-model-key\n")
    client = _EnvironmentClient()
    monkeypatch.setattr(cloud_cli, "_cloud_client", lambda *_args, **_kwargs: client)
    monkeypatch.setattr("sys.stdin", io.StringIO("private-webhook-secret\n"))

    assert (
        main(
            [
                "cloud",
                "env",
                "set",
                "MODEL_ENDPOINT=https://models.example.test/v1",
                "MODEL_API_KEY",
                "MODEL_PROVIDER=openai",
                "WEBHOOK_SECRET",
                "--secret",
                "--value-file",
                str(key_file),
                "--value-file",
                "-",
                "--application",
                "Voice Agent",
            ]
        )
        == 0
    )

    # One request, so Cloud applies every value or none and restarts the Agent once.
    assert client.changes() == [
        (
            "PATCH",
            "/v1/applications/app_voice/environment",
            {
                "payload": {
                    "set": {
                        "MODEL_ENDPOINT": {
                            "secret": False,
                            "value": "https://models.example.test/v1",
                        },
                        "MODEL_API_KEY": {"secret": True, "value": "private-model-key"},
                        "MODEL_PROVIDER": {"secret": False, "value": "openai"},
                        "WEBHOOK_SECRET": {"secret": True, "value": "private-webhook-secret"},
                    }
                }
            },
        )
    ]
    output = capsys.readouterr().out
    assert json.loads(output)["operation"] == "env.set"
    assert json.loads(output)["result"]["service"] == {"status": "deploying"}
    assert "private-model-key" not in output
    assert "private-webhook-secret" not in output


def test_cloud_env_set_one_value_keeps_the_single_variable_request() -> None:
    client = _EnvironmentClient(batch_route=False)

    cloud_cli._environment(
        SimpleNamespace(
            application="app_voice",
            assignments=["MODE=demo"],
            environment_command="set",
            secret=False,
            value_file=None,
        ),
        client=client,
    )

    assert client.changes() == [
        (
            "PUT",
            "/v1/applications/app_voice/environment/MODE",
            {"payload": {"secret": False, "value": "demo"}},
        )
    ]


@pytest.mark.parametrize(
    ("assignments", "secret", "value_files", "category", "message"),
    [
        (["A=1", "A=2"], False, [], "environment_name_repeated", "more than once: A."),
        (["KEY", "KEY"], True, ["a", "b"], "environment_name_repeated", "more than once: KEY"),
        (["A=1", "KEY"], False, [], "environment_assignment_invalid", "NAME=value"),
        (["A=1"], False, ["a"], "environment_assignment_invalid", "reserved for secrets"),
        (["A=1", "KEY=private"], True, [], "secret_value_source_required", "never put"),
        (["A=1", "KEY"], True, [], "secret_value_source_required", "same order"),
        (["ONE", "TWO"], True, ["a"], "secret_value_source_required", "same order"),
        (["ONE", "TWO"], True, ["-", "-"], "secret_value_source_invalid", "standard input"),
        (["A=1", "not-valid=2"], False, [], "environment_name_invalid", "letters"),
        (["A=1", "KEY"], True, ["missing"], "secret_value_unavailable", "Could not read"),
    ],
)
def test_cloud_env_set_refuses_a_bad_change_before_asking_cloud(
    tmp_path: Path,
    assignments: list[str],
    secret: bool,
    value_files: list[str],
    category: str,
    message: str,
) -> None:
    for name in ("a", "b"):
        (tmp_path / name).write_text("private-value")
    files = [path if path == "-" else tmp_path / path for path in value_files]

    with pytest.raises(cloud_cli.CloudCommandError, match=message) as refused:
        cloud_cli._environment(
            SimpleNamespace(
                application="app_voice",
                assignments=assignments,
                environment_command="set",
                secret=secret,
                value_file=[Path(path) for path in files] or None,
            ),
            client=object(),
        )

    assert refused.value.category == category
    assert "private" not in str(refused.value)


def test_a_cloud_secret_value_is_at_most_128_kib(tmp_path: Path) -> None:
    value_file = tmp_path / "ca-bundle"
    value_file.write_text("x" * 131_072 + "\n")
    assert cloud_cli._read_secret_value(value_file) == "x" * 131_072

    value_file.write_text("x" * 131_073)
    with pytest.raises(cloud_cli.CloudCommandError, match="limited to 128 KiB") as refused:
        cloud_cli._read_secret_value(value_file)
    assert refused.value.category == "secret_value_too_large"


def test_cloud_env_set_several_values_stops_on_an_older_cloud_without_changing_any(
    tmp_path: Path,
) -> None:
    key_file = tmp_path / "key"
    key_file.write_text("private-key")
    client = _EnvironmentClient(batch_route=False)

    with pytest.raises(cloud_cli.CloudCommandError, match="nothing changed") as refused:
        cloud_cli._environment(
            SimpleNamespace(
                application="app_voice",
                assignments=["A=1", "KEY"],
                environment_command="set",
                secret=True,
                value_file=[key_file],
            ),
            client=client,
        )

    assert refused.value.category == "environment_change_unsupported"
    # No per-variable fallback: that would restart the Agent for each and could apply some.
    assert [request[:2] for request in client.changes()] == [
        ("PATCH", "/v1/applications/app_voice/environment")
    ]
    assert "private-key" not in str(refused.value)


def test_cloud_env_unset_several_names_is_one_change_and_one_name_one_delete() -> None:
    client = _EnvironmentClient()

    several = cloud_cli._environment(
        SimpleNamespace(
            application="app_voice", environment_command="unset", names=["OLD_KEY", "MODE"]
        ),
        client=client,
    )
    cloud_cli._environment(
        SimpleNamespace(application="app_voice", environment_command="unset", names=["MODE"]),
        client=client,
    )

    assert several == {
        "operation": "env.unset",
        "result": {
            "configuration": [],
            "unset": ["MODE", "OLD_KEY"],
            "service": {"status": "deploying"},
        },
    }
    assert client.changes() == [
        (
            "PATCH",
            "/v1/applications/app_voice/environment",
            {"payload": {"unset": ["OLD_KEY", "MODE"]}},
        ),
        ("DELETE", "/v1/applications/app_voice/environment/MODE", {}),
    ]
    with pytest.raises(cloud_cli.CloudCommandError, match="more than once: MODE"):
        cloud_cli._environment(
            SimpleNamespace(
                application="app_voice", environment_command="unset", names=["MODE", "MODE"]
            ),
            client=object(),
        )


def test_cloud_init_generates_web_manifest_from_cayu_project(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """
[project]
name = "research-agent"
version = "1.2.3"
dependencies = ["cayu[postgres]==0.8.2"]

[tool.cayu]
factory = "research_agent:build_app"

[tool.cayu.serve]
startup_recovery_statuses = ["pending"]
recovery_inactive_after_seconds = 900
""".strip()
        + "\n"
    )

    assert main(["cloud", "init", str(tmp_path)]) == 0

    output = json.loads(capsys.readouterr().out)
    manifest_path = tmp_path / "cayu-cloud.toml"
    manifest = cloud_project.CloudProjectManifest.load(manifest_path)
    assert output["operation"] == "init"
    serve = output["result"].pop("serve")
    # The project has no uv.lock to compare, so the serve check passes on pyproject.toml.
    assert output["result"].pop("deploy_check")["status"] == "passed"
    assert output["result"] == {
        "application": "research-agent",
        "manifest": str(manifest_path),
        "name": "Research Agent",
        "notes": [
            "Cayu Cloud lets the web process sleep when it has been idle and wakes it on the "
            "next request, so work it starts stops while it sleeps. Declare work that must "
            "keep going without requests, such as polling or task workers, in "
            "[tool.cayu.workers]; init then writes it as [worker], with --until-idle when "
            "its entrypoint supports it, so Cloud starts it only when its work is due."
        ],
        "runtime": "web",
        "sign_in": "cloud",
    }
    assert serve["server_extra"] == {
        "status": "added",
        "requirement": "cayu[postgres,server]==0.8.2",
    }
    assert serve["auth"] == {
        "status": "added",
        "target": "cayu.server.environment_auth:OPERATOR_BASIC_AUTH",
    }
    assert serve["next_steps"] == ["uv lock"]
    assert any("cayu cloud service credentials" in note for note in serve["notes"])
    document = tomllib.loads((tmp_path / "pyproject.toml").read_text())
    assert document["project"]["dependencies"] == ["cayu[postgres,server]==0.8.2"]
    assert document["tool"]["cayu"]["serve"] == {
        "auth": "cayu.server.environment_auth:OPERATOR_BASIC_AUTH",
        "startup_recovery_statuses": ["pending"],
        "recovery_inactive_after_seconds": 900,
    }
    assert manifest.entrypoint == "cayu serve --deployment-kind cloud --host 0.0.0.0 --port 8000"
    assert manifest.web == cloud_project.CloudWebProcess(
        command="cayu serve --deployment-kind cloud --host 0.0.0.0 --port 8000",
        port=8000,
    )
    assert manifest.worker is None


def test_cloud_init_generates_worker_manifest_from_single_console_script(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """
[project]
name = "mail-agent"
version = "0.4.0"

[project.scripts]
mail-agent = "mail_agent.cli:main"
""".strip()
        + "\n"
    )

    assert main(["cloud", "init", str(tmp_path)]) == 0

    output = json.loads(capsys.readouterr().out)
    manifest = cloud_project.CloudProjectManifest.load(tmp_path / "cayu-cloud.toml")
    assert output["result"]["runtime"] == "worker"
    assert manifest.entrypoint == "mail-agent"
    assert manifest.worker == cloud_project.CloudWorkerProcess(command="mail-agent")
    assert manifest.version == "0.4.0"


_UNTIL_IDLE_SYNC_WORKER = """
from cayu.tasks import run_task_worker, run_task_worker_until_idle, worker_until_idle_requested


async def run_sync_worker(app, stop):
    run = run_task_worker_until_idle if worker_until_idle_requested() else run_task_worker
    return await run(app, app.task_store, None, stop=stop)
"""


@pytest.mark.parametrize("until_idle", [True, False])
def test_cloud_init_generates_a_worker_next_to_web_for_a_declared_worker(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    until_idle: bool,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """
[project]
name = "acme-agent"
version = "0.1.0"
dependencies = ["cayu[server]>=0.14"]

[tool.cayu]
factory = "app:build_app"

[tool.cayu.serve]
auth = "cayu.server.environment_auth:OPERATOR_BASIC_AUTH"

[tool.cayu.workers]
sync = "operations.sync_runs:run_sync_worker"
""".strip()
        + "\n"
    )
    (tmp_path / "operations").mkdir()
    (tmp_path / "operations" / "sync_runs.py").write_text(
        _UNTIL_IDLE_SYNC_WORKER
        if until_idle
        else "async def run_sync_worker(app, stop):\n    await stop.wait()\n"
    )

    assert main(["cloud", "init", str(tmp_path)]) == 0

    result = json.loads(capsys.readouterr().out)["result"]
    manifest = cloud_project.CloudProjectManifest.load(tmp_path / "cayu-cloud.toml")
    command = "cayu worker sync --until-idle" if until_idle else "cayu worker sync"
    assert result["runtime"] == "web"
    assert result["worker"] == {"command": command}
    assert result["notes"] == [
        f"Added [worker] with `{command}` next to [web], so the Agent runs its declared worker.",
        "Cayu Cloud starts the worker only when its work is due and stops it once "
        "nothing is left, so the Agent costs nothing while idle."
        if until_idle
        else "Cayu Cloud keeps `sync` running all the time: its entrypoint doesn't return "
        "run_task_worker_until_idle's result when worker_until_idle_requested() is true. "
        "Make it do so and run init again to write --until-idle, so Cloud starts it only "
        "when work is due.",
    ]
    assert manifest.entrypoint == "cayu serve --deployment-kind cloud --host 0.0.0.0 --port 8000"
    assert manifest.web is not None
    assert manifest.web.command == "cayu serve --deployment-kind cloud --host 0.0.0.0 --port 8000"
    assert manifest.worker == cloud_project.CloudWorkerProcess(command=command)


# Its timer worker answers --until-idle but creates the timers of a pause in its own
# sweep, so run until idle no task would start it after a pause in the web process,
# unless a hook in the app creates them too.
_SWEEPING_TIMERS = """
from cayu.tasks import (
    TaskCreate, run_task_worker, run_task_worker_until_idle, worker_until_idle_requested,
)


class PauseTimers:
    async def after_session_interrupted(self, context):
        await context.create_task(TaskCreate(type="timer"))


async def run_timer_worker(app, stop):
    await app.create_task(TaskCreate(type="timer"))
    run = run_task_worker_until_idle if worker_until_idle_requested() else run_task_worker
    return await run(app, app.task_store, None, stop=stop)
"""


@pytest.mark.parametrize("pause_hook", [True, False])
def test_cloud_init_writes_until_idle_only_when_pauses_create_the_timers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    pause_hook: bool,
) -> None:
    from cayu.cli._worker_process_check import worker_wake_findings
    from cayu.cli.scaffold import project_files

    files = project_files("acme-desk", without_capabilities=("web-app",))
    files["operations/timers.py"] = _SWEEPING_TIMERS
    files["pyproject.toml"] += (
        '\n[tool.cayu.workers]\ntimers = "operations.timers:run_timer_worker"\n'
    )
    if pause_hook:
        for line, added in (
            ("from cayu import CayuApp\n", "from operations.timers import PauseTimers\n"),
            (
                "            config=runtime.config,\n",
                "            runtime_hooks=(PauseTimers(),),\n",
            ),
        ):
            assert files["app.py"].count(line) == 1
            files["app.py"] = files["app.py"].replace(line, line + added)
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")

    assert main(["cloud", "init", str(tmp_path)]) == 0

    result = json.loads(capsys.readouterr().out)["result"]
    command = "cayu worker timers --until-idle" if pause_hook else "cayu worker timers"
    assert result["worker"] == {"command": command}
    if pause_hook:
        assert (
            "Cayu Cloud starts the worker only when its work is due and stops it once "
            "nothing is left, so the Agent costs nothing while idle."
        ) in result["notes"]
    else:
        assert (
            "Cayu Cloud keeps `timers` running all the time: its entrypoint creates tasks "
            "itself when it runs"
        ) in " ".join(result["notes"])
    # cayu check --deploy suggests the flag only where init would write it.
    codes = [item.code for item in worker_wake_findings(tmp_path, "cayu worker timers")]
    assert codes == (["WORKER_RUNS_CONTINUOUSLY"] if pause_hook else [])


@pytest.mark.parametrize("factory", [True, False])
def test_cloud_init_generates_the_first_of_several_workers_and_names_the_rest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    factory: bool,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'name = "acme-agent"\n'
        'version = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.14"]\n\n'
        "[tool.cayu]\n"
        + ('factory = "app:build_app"\n\n' if factory else "\n")
        + "[tool.cayu.serve]\n"
        'auth = "cayu.server.environment_auth:OPERATOR_BASIC_AUTH"\n\n'
        "[tool.cayu.workers]\n"
        'sync = "operations.sync:run"\n'
        'digest = "operations.digest:run"\n'
        '"nightly report" = "operations.report:run"\n'
    )

    assert main(["cloud", "init", str(tmp_path)]) == 0

    result = json.loads(capsys.readouterr().out)["result"]
    manifest = cloud_project.CloudProjectManifest.load(tmp_path / "cayu-cloud.toml")
    assert manifest.worker == cloud_project.CloudWorkerProcess(command="cayu worker sync")
    assert result["notes"][-1] == (
        "Cayu Cloud runs one worker process per Agent, so [worker] runs `sync`, the first "
        "declared worker, and leaves out `digest`, `nightly report`. Combine them into one "
        "worker entrypoint, or run the ones that work on a timetable as [[schedules]]."
    )
    # `[tool.cayu.serve]` alone also declares the web process.
    assert result["runtime"] == "web"
    assert manifest.web is not None


def test_cloud_init_says_the_web_process_sleeps_when_no_worker_is_declared(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "mail-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.14"]\n\n'
        '[tool.cayu]\nfactory = "app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "cayu.server.environment_auth:OPERATOR_BASIC_AUTH"\n'
    )

    assert main(["cloud", "init", str(tmp_path)]) == 0

    result = json.loads(capsys.readouterr().out)["result"]
    manifest = cloud_project.CloudProjectManifest.load(tmp_path / "cayu-cloud.toml")
    assert result["runtime"] == "web"
    assert manifest.worker is None
    assert result["notes"] == [
        "Cayu Cloud lets the web process sleep when it has been idle and wakes it on the "
        "next request, so work it starts stops while it sleeps. Declare work that must "
        "keep going without requests, such as polling or task workers, in "
        "[tool.cayu.workers]; init then writes it as [worker], with --until-idle when "
        "its entrypoint supports it, so Cloud starts it only when its work is due."
    ]


def test_cloud_init_quotes_a_worker_name_for_the_command(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "mail-agent"\nversion = "0.1.0"\n\n'
        '[tool.cayu.workers]\n"mail sync" = "mail.sync:run"\n'
    )

    assert main(["cloud", "init", str(tmp_path)]) == 0

    result = json.loads(capsys.readouterr().out)["result"]
    manifest = cloud_project.CloudProjectManifest.load(tmp_path / "cayu-cloud.toml")
    assert result["runtime"] == "worker"
    # mail/sync.py doesn't exist, so init can't tell whether the worker supports
    # --until-idle, and says so.
    assert result["notes"][0].startswith(
        "Cayu Cloud keeps `mail sync` running all the time: init can't tell whether its "
        "entrypoint supports --until-idle"
    )
    assert "worker" not in result
    assert manifest.web is None
    assert manifest.entrypoint == "cayu worker 'mail sync'"
    assert manifest.worker == cloud_project.CloudWorkerProcess(command="cayu worker 'mail sync'")


def test_cloud_init_refuses_to_replace_existing_manifest_without_force(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "agent"\nversion = "0.1.0"\n')
    manifest_path = tmp_path / "cayu-cloud.toml"
    manifest_path.write_text("keep me\n")

    assert main(["cloud", "init", str(tmp_path)]) == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"]["category"] == "manifest_exists"
    assert manifest_path.read_text() == "keep me\n"


def test_cloud_init_validates_generated_manifest_before_writing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "agent-app"\nversion = "not a valid version!"\n'
    )

    assert main(["cloud", "init", str(tmp_path)]) == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"]["category"] == "manifest_invalid"
    assert not (tmp_path / "cayu-cloud.toml").exists()


def test_cloud_init_rejects_a_project_name_shorter_than_the_agent_slug_minimum(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "agent"\nversion = "0.1.0"\n')

    assert main(["cloud", "init", str(tmp_path)]) == 2

    output = json.loads(capsys.readouterr().out)
    assert output["error"] == {
        "category": "project_invalid",
        "message": (
            'Cayu Cloud names the Agent after [project].name in pyproject.toml, "agent", '
            'which gives the application slug "agent". A slug is 8 to 63 characters: '
            "lowercase letters, digits and interior hyphens (other characters become "
            "hyphens). Rename the project in pyproject.toml so it gives such a slug, for "
            'example "agent-agent", then run `uv lock` so uv.lock names the new project '
            "too, and run `cayu cloud init` again."
        ),
    }
    assert not (tmp_path / "cayu-cloud.toml").exists()


@pytest.mark.parametrize(
    ("name", "example"),
    [("myagent", "myagent-agent"), ("My_Bot", "my-bot-agent"), ("__", "my-agent")],
)
def test_cloud_init_refusal_names_the_field_and_a_name_that_works(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, example: str
) -> None:
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "0.1.0"\n')

    assert main(["cloud", "init", str(tmp_path)]) == 2

    message = json.loads(capsys.readouterr().out)["error"]["message"]
    assert f"[project].name in pyproject.toml, {json.dumps(name)}" in message
    assert f'for example "{example}"' in message
    assert "`uv lock`" in message
    assert not (tmp_path / "cayu-cloud.toml").exists()


def test_deployment_promote_selects_the_release_with_an_optimistic_revision() -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict[str, object]]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            self.requests.append((method, path, kwargs))
            if path == "/v1/applications":
                return {"items": [{"id": "app_research", "name": "Research Agent"}]}
            if path == "/v1/applications/app_research":
                return {"id": "app_research", "revision": 7}
            return {"id": "app_research", "current_deployment_id": "dep_next", "revision": 8}

    client = Client()
    result = cloud_cli._deployment(
        SimpleNamespace(
            application="Research Agent",
            deployment_command="promote",
            deployment_id="dep_next",
        ),
        client=client,
    )

    assert result["operation"] == "deployment.promote"
    assert client.requests[-1] == (
        "POST",
        "/v1/applications/app_research/deployments/dep_next/promote",
        {"payload": {"expected_application_revision": 7}},
    )


def test_service_destroy_waits_until_the_application_is_stopped() -> None:
    class Client:
        def __init__(self) -> None:
            self.statuses = iter(("deleting", "stopped"))
            self.requests: list[tuple[str, str]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            self.requests.append((method, path))
            if path == "/v1/applications":
                return {
                    "items": [
                        {
                            "id": "app_research",
                            "name": "Research Agent",
                        }
                    ]
                }
            return {
                "application_id": "app_research",
                "status": next(self.statuses),
            }

    client = Client()
    clock = iter((0.0, 1.0))
    result = cloud_cli._service(
        SimpleNamespace(
            application="Research Agent",
            poll_seconds=1.0,
            service_command="destroy",
            wait=False,
            wait_seconds=10.0,
        ),
        client=client,
        sleep=lambda _: None,
        monotonic=lambda: next(clock),
    )

    assert result["result"]["status"] == "stopped"
    assert client.requests[-2:] == [
        ("DELETE", "/v1/applications/app_research/service"),
        ("GET", "/v1/applications/app_research/service"),
    ]


def test_service_destroy_is_idempotent_when_no_service_exists() -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            if path == "/v1/applications":
                return {"items": [{"id": "outbound-agent", "name": "Outbound Agent"}]}
            if method == "DELETE" and path.endswith("/service"):
                return {}
            raise AssertionError(f"unexpected Cloud request: {method} {path}")

    result = cloud_cli._service(
        SimpleNamespace(
            application="outbound-agent",
            poll_seconds=1.0,
            service_command="destroy",
            wait=False,
            wait_seconds=1.0,
        ),
        client=Client(),
    )

    assert result == {"operation": "service.destroy", "result": {}}


def test_service_destroy_timeout_reports_the_retained_cloud_operation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            if path == "/v1/applications":
                return {"items": [{"id": "outbound-agent", "name": "Outbound Agent"}]}
            if method == "DELETE" and path.endswith("/service"):
                return {"application_id": "outbound-agent", "status": "deleting"}
            raise AssertionError(f"unexpected Cloud request: {method} {path}")

    clock = iter((0.0, 10.0))
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._service(
            SimpleNamespace(
                application="outbound-agent",
                poll_seconds=1.0,
                service_command="destroy",
                wait=False,
                wait_seconds=1.0,
            ),
            client=Client(),
            sleep=lambda _: None,
            monotonic=lambda: next(clock),
        )

    assert cloud_cli._cloud_failure(raised.value) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "application": "outbound-agent",
            "category": "service_deletion_still_running",
            "commands": {
                "status": "cayu cloud service status --application outbound-agent",
            },
            "message": "Cayu Cloud is still deleting this Agent service.",
            "status": "deleting",
        },
        "ok": False,
    }


def test_service_status_preserves_structured_health_issues(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    issue = {
        "code": "process_start_failed",
        "failure_count": 4,
        "hint": "Check the worker logs and Agent environment configuration.",
        "message": "The Agent worker is repeatedly failing to start.",
        "process": "worker",
        "severity": "error",
    }

    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, kwargs
            if path == "/v1/applications":
                return {"items": [{"id": "outbound-agent", "name": "Outbound Agent"}]}
            if path.endswith("/worker-exits"):
                # A Cayu Cloud that predates the operator read of worker exits.
                raise CloudApiError(
                    "api_request_rejected", "Cayu Cloud API returned HTTP 404.", status_code=404
                )
            return {
                "application_id": "outbound-agent",
                "issues": [issue],
                "status": "degraded",
            }

    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kwargs: Client(),
    )

    assert main(["cloud", "service", "status", "--application", "outbound-agent"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "ok": True,
        "operation": "service.status",
        "result": {
            "application_id": "outbound-agent",
            "issues": [issue],
            # An older Cloud sends no last_request_at: none recorded.
            "last_request_at": None,
            "status": "degraded",
            "worker_exits": {
                "message": (
                    "This Cayu Cloud doesn't report worker exits yet; the Agent itself can "
                    "read them at CAYU_WORKER_EXITS_URL."
                ),
                "status": "unsupported",
            },
        },
    }


@pytest.mark.parametrize("action", ["sleep", "wake"])
def test_service_sleep_and_wake_use_the_agent_web_service_endpoints(action: str) -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            self.requests.append((method, path))
            if path == "/v1/applications":
                return {"items": [{"id": "app_research", "name": "Research Agent"}]}
            return {"application_id": "app_research", "status": "starting"}

    client = Client()
    result = cloud_cli._service(
        SimpleNamespace(
            application="Research Agent",
            poll_seconds=5.0,
            service_command=action,
            wait=False,
            wait_seconds=1800.0,
        ),
        client=client,
    )

    assert result["operation"] == f"service.{action}"
    assert client.requests[-1] == (
        "POST",
        f"/v1/applications/app_research/service/{action}",
    )


def test_cloud_without_selected_context_returns_machine_readable_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing.json"))

    assert main(["cloud", "doctor"]) == 2

    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["category"] == "login_required"


def test_cloud_context_use_persists_only_private_absolute_reference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_key_file = tmp_path / "api-key"
    api_key_file.write_text("customer-secret-material\n")
    context_path = tmp_path / "cloud-context.json"
    _write_ready_context(context_path, api_key_file=Path("api-key"))
    config_path = tmp_path / "config.json"
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(config_path))
    monkeypatch.chdir(tmp_path.parent)

    assert main(["cloud", "context", "use", str(context_path)]) == 0

    output = json.loads(capsys.readouterr().out)
    persisted = json.loads(config_path.read_text())
    assert output["result"]["status"] == "active"
    assert persisted == {
        "active_context": str(context_path.resolve()),
        "schema_version": 1,
    }
    assert stat.S_IMODE(config_path.stat().st_mode) == 0o600
    assert "customer-secret-material" not in config_path.read_text()


def test_cloud_context_show_and_clear_are_first_party(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_key_file = tmp_path / "api-key"
    api_key_file.write_text("customer-secret-material\n")
    context_path = tmp_path / "cloud-context.json"
    _write_ready_context(context_path, api_key_file=Path("api-key"))
    config_path = tmp_path / "config.json"
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(config_path))
    monkeypatch.chdir(tmp_path.parent)
    assert main(["cloud", "context", "use", str(context_path)]) == 0
    capsys.readouterr()

    assert main(["cloud", "context", "show"]) == 0
    shown = capsys.readouterr().out
    assert json.loads(shown)["result"]["status"] == "active"
    assert "customer-secret-material" not in shown

    assert main(["cloud", "context", "clear"]) == 0
    cleared = json.loads(capsys.readouterr().out)
    assert cleared["result"] == {"cleared": True, "status": "inactive"}
    assert not config_path.exists()

    assert main(["cloud", "context", "clear"]) == 0
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["result"] == {"cleared": False, "status": "inactive"}


def test_cloud_doctor_authenticates_through_the_core_package(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append((self.path, self.headers.get("Authorization")))
            payload = json.dumps({"items": [{"id": "app_one"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=Path("api-key"),
            api_url=f"http://127.0.0.1:{server.server_port}",
        )
        monkeypatch.chdir(tmp_path.parent)

        assert main(["cloud", "--context", str(context_path), "doctor"]) == 0
    finally:
        server.shutdown()
        thread.join()

    rendered = capsys.readouterr().out
    output = json.loads(rendered)
    assert output["result"]["api_reachable"] is True
    assert output["result"]["application_count"] == 1
    # It reads only the Agents; which revision Cloud runs is the install operator's.
    assert requests == [("/v1/applications", "Bearer customer-secret-material")]
    assert "customer-secret-material" not in rendered


def test_cloud_deploy_is_implemented_by_the_core_package(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str, dict[str, object] | None]] = []
    idempotency_keys: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(("GET", self.path, None))
            payload = json.dumps(
                {
                    "items": [
                        {
                            "id": "legacy-research",
                            "name": "Research Agent",
                            "revision": 1,
                        }
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_PUT(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if length else None
            requests.append(("PUT", self.path, body))
            payload = json.dumps(
                {"id": "research-agent", "name": "Research Agent", "revision": 1}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            if self.path == "/v1/repositories/manifest":
                # A Cayu Cloud without repository builds.
                missing = b'{"detail":"Not Found"}'
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(missing)))
                self.end_headers()
                self.wfile.write(missing)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if length else None
            requests.append(("POST", self.path, body))
            idempotency_keys.append(self.headers["Idempotency-Key"])
            payload = json.dumps(
                {"id": "dep_one", "status": "accepted", **staged_candidate(body)}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    gh = tmp_path / "gh"
    long_version = "v" * 128
    gh.write_text(
        f"""#!/bin/sh
cat <<'EOF'
schema_version = 1
application = "research-agent"
name = "Research Agent"
version = "{long_version}"
entrypoint = "python app.py"
capabilities = ["network"]
cpu_millis = 1000
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
EOF
"""
    )
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{server.server_port}",
        )
        revision = "a" * 40
        unavailable_evidence = tmp_path / "unavailable-evidence"
        unavailable_evidence.write_text("not a directory\n")

        assert (
            main(
                [
                    "cloud",
                    "--context",
                    str(context_path),
                    "--evidence-dir",
                    str(unavailable_evidence),
                    "deploy",
                    "https://github.com/example/research-agent",
                    "--revision",
                    revision,
                    "--no-wait",
                    "--no-promote",
                    "--evaluated-against",
                    "none",
                ]
            )
            == 2
        )
        failure = json.loads(capsys.readouterr().out)
        assert failure["error"]["category"] == "local_state_unavailable"
        assert requests == []

        assert (
            main(
                [
                    "cloud",
                    "--context",
                    str(context_path),
                    "--evidence-dir",
                    str(tmp_path / "evidence"),
                    "deploy",
                    "https://github.com/example/research-agent",
                    "--revision",
                    revision,
                    "--no-wait",
                    "--no-promote",
                    "--evaluated-against",
                    "none",
                ]
            )
            == 0
        )
        rendered = capsys.readouterr().out
        output = json.loads(rendered)

        assert (
            main(
                [
                    "cloud",
                    "--context",
                    str(context_path),
                    "--evidence-dir",
                    str(tmp_path / "second-evidence"),
                    "deploy",
                    "https://github.com/example/research-agent",
                    "--revision",
                    "b" * 40,
                    "--no-wait",
                    "--no-promote",
                    "--evaluated-against",
                    "none",
                ]
            )
            == 0
        )
        capsys.readouterr()
    finally:
        server.shutdown()
        thread.join()

    assert output["operation"] == "deploy"
    assert output["result"]["deployment"]["id"] == "dep_one"
    assert requests[0] == ("GET", "/v1/applications", None)
    assert requests[1] == (
        "PUT",
        "/v1/applications/research-agent",
        {"name": "Research Agent"},
    )
    assert requests[2][0:2] == (
        "POST",
        "/v1/applications/research-agent/deployments",
    )
    assert requests[2][2]["manifest"]["source"] == {
        "repository": "https://github.com/example/research-agent",
        "revision": revision,
    }
    # `--no-promote` stages a candidate against the new Agent's empty selection.
    assert requests[2][2]["candidate"] == {"evaluated_against_deployment_id": None}
    assert output["result"]["deployment"]["candidate"]["evaluated_against_deployment_id"] is None
    evidence_files = list((tmp_path / "evidence").glob("*.json"))
    assert len(evidence_files) == 1
    assert "customer-secret-material" not in evidence_files[0].read_text()
    assert len(idempotency_keys) == 2
    assert idempotency_keys[0] != idempotency_keys[1]
    assert all(len(key) <= 128 for key in idempotency_keys)


def test_local_project_bundle_is_deterministic_and_contains_the_working_directory(
    tmp_path: Path,
) -> None:
    _write_build_inputs(tmp_path)
    (tmp_path / "cayu-cloud.toml").write_text(
        """
schema_version = 1
application = "research-agent"
name = "Research Agent"
version = "1.0.0"
entrypoint = "python agent.py"
capabilities = ["model.generate"]
cpu_millis = 1000
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""
    )
    (tmp_path / "agent.py").write_text("print('patched locally')\n")
    (tmp_path / "notes.txt").write_text("uncommitted patch output\n")
    (tmp_path / ".env").write_text("SECRET=must-not-upload\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "agent.pyc").write_bytes(b"cache")

    first = cloud_project.resolve_project(str(tmp_path), manifest_path=None, revision=None)
    second = cloud_project.resolve_project(str(tmp_path), manifest_path=None, revision=None)

    assert first.bundle is not None
    assert first.bundle == second.bundle
    assert first.content_digest == "sha256:" + hashlib.sha256(first.bundle).hexdigest()
    assert first.repository.startswith("cayu-cloud://source-bundles/sha256/")
    assert first.revision == first.content_digest.removeprefix("sha256:")[:40]
    with tarfile.open(fileobj=io.BytesIO(first.bundle), mode="r:gz") as archive:
        names = archive.getnames()
        assert names == [
            "source/agent.py",
            "source/cayu-cloud.toml",
            "source/notes.txt",
            "source/pyproject.toml",
            "source/uv.lock",
        ]
        extracted = archive.extractfile("source/agent.py")
        assert extracted is not None
        assert extracted.read() == b"print('patched locally')\n"
    assert b"must-not-upload" not in first.bundle


def _write_local_agent(root: Path) -> None:
    _write_build_inputs(root)
    (root / "cayu-cloud.toml").write_text(
        """
schema_version = 1
application = "research-agent"
name = "Research Agent"
version = "1.0.0"
entrypoint = "python agent.py"
capabilities = ["model.generate"]
cpu_millis = 1000
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""
    )
    (root / "agent.py").write_text("print('local')\n")


def _bundle_names(root: Path) -> list[str]:
    project = cloud_project.resolve_project(str(root), manifest_path=None, revision=None)
    assert project.bundle is not None
    with tarfile.open(fileobj=io.BytesIO(project.bundle), mode="r:gz") as archive:
        return archive.getnames()


def _write_scaffold_local_state(root: Path) -> None:
    # What `uv sync` and local runs leave in a scaffolded project, which lists `.cayu/` and
    # `data/` in its .gitignore.
    (root / ".gitignore").write_text(".cayu/\ndata/\n")
    cache = root / ".cayu" / "uv-cache" / "wheels-v5"
    cache.mkdir(parents=True)
    (cache / "package.whl").write_bytes(b"cached wheel")
    (root / "data").mkdir()
    (root / "data" / "cayu.db").write_bytes(b"local database")
    (root / "tools").mkdir()
    (root / "tools" / ".gitignore").write_text("*.log\n")
    (root / "tools" / "run.log").write_text("local log\n")
    (root / "tools" / "helper.py").write_text("HELPER = 1\n")


def test_local_folder_outside_git_honours_gitignore_and_skips_cayu_state(
    tmp_path: Path,
) -> None:
    _write_local_agent(tmp_path)
    _write_scaffold_local_state(tmp_path)

    assert _bundle_names(tmp_path) == [
        "source/.gitignore",
        "source/agent.py",
        "source/cayu-cloud.toml",
        "source/pyproject.toml",
        "source/tools/.gitignore",
        "source/tools/helper.py",
        "source/uv.lock",
    ]
    # The deploy check reads the same listing.
    uploaded = cloud_project.deploy_upload_includes(tmp_path)
    assert uploaded(Path("tools/helper.py"))
    assert not uploaded(Path("data/cayu.db"))
    # Git lists the folder through a throwaway repository and leaves none behind in it.
    assert not (tmp_path / ".git").exists()


def test_local_folder_without_git_installed_still_skips_cayu_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _write_local_agent(tmp_path)
    _write_scaffold_local_state(tmp_path)

    def unavailable(*_args: object, **_kwargs: object) -> SimpleNamespace:
        raise FileNotFoundError("git is unavailable")

    monkeypatch.setattr(cloud_project.subprocess, "run", unavailable)

    names = _bundle_names(tmp_path)

    assert not any(name.startswith("source/.cayu/") for name in names)
    # Without Git nothing reads .gitignore, so the rest of the folder is uploaded.
    assert "source/data/cayu.db" in names
    assert "source/tools/run.log" in names


def test_local_git_project_never_uploads_cayu_state_even_when_tracked(tmp_path: Path) -> None:
    _write_local_agent(tmp_path)
    snapshot = tmp_path / ".cayu" / "connector-tools" / "ramp.json"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("{}\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)

    assert _bundle_names(tmp_path) == [
        "source/agent.py",
        "source/cayu-cloud.toml",
        "source/pyproject.toml",
        "source/uv.lock",
    ]


def test_describe_source_size_uses_kib_below_one_mib() -> None:
    assert cloud_project.describe_source_size(1536) == "1.5 KiB"
    assert cloud_project.describe_source_size(137 * 1024 * 1024) == "137.0 MiB"


def test_local_project_bundle_reflects_deleted_tracked_files(tmp_path: Path) -> None:
    _write_build_inputs(tmp_path)
    (tmp_path / "cayu-cloud.toml").write_text(
        """
schema_version = 1
application = "research-agent"
name = "Research Agent"
version = "1.0.0"
entrypoint = "python agent.py"
capabilities = ["model.generate"]
cpu_millis = 1000
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""
    )
    (tmp_path / "agent.py").write_text("print('local')\n")
    deleted = tmp_path / "removed.py"
    deleted.write_text("raise RuntimeError('old code')\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    deleted.unlink()

    project = cloud_project.resolve_project(str(tmp_path), manifest_path=None, revision=None)

    assert project.bundle is not None
    with tarfile.open(fileobj=io.BytesIO(project.bundle), mode="r:gz") as archive:
        assert archive.getnames() == [
            "source/agent.py",
            "source/cayu-cloud.toml",
            "source/pyproject.toml",
            "source/uv.lock",
        ]


def test_local_project_bundle_fails_closed_when_git_listing_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _write_build_inputs(tmp_path)
    (tmp_path / "cayu-cloud.toml").write_text(
        """
schema_version = 1
application = "research-agent"
name = "Research Agent"
version = "1.0.0"
entrypoint = "python agent.py"
capabilities = ["model.generate"]
cpu_millis = 1000
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""
    )
    (tmp_path / "agent.py").write_text("print('local')\n")
    ignored_secret = tmp_path / "private-token.txt"
    ignored_secret.write_text("ignored-credential-canary\n")
    (tmp_path / ".gitignore").write_text("private-token.txt\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)

    def unavailable(*_args: object, **_kwargs: object) -> SimpleNamespace:
        raise FileNotFoundError("git is unavailable")

    monkeypatch.setattr(cloud_project.subprocess, "run", unavailable)

    with pytest.raises(CloudApiError) as raised:
        cloud_project.resolve_project(str(tmp_path), manifest_path=None, revision=None)

    assert raised.value.category == "source_git_failed"
    assert "ignored-credential-canary" not in str(raised.value)


def test_cloud_deploy_uploads_a_local_bundle_before_creating_the_release(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            requests.append(("GET", self.path, None))
            self._reply(
                {
                    "items": [
                        {
                            "id": "research-agent",
                            "name": "Research Agent",
                            "revision": 1,
                        }
                    ]
                }
            )

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if length else None
            requests.append(("POST", self.path, body))
            if self.path == "/v1/source-bundles/uploads":
                assert isinstance(body, dict)
                digest = str(body["content_digest"])
                self._reply(
                    {
                        "content_digest": digest,
                        "repository": (
                            "cayu-cloud://source-bundles/sha256/" + digest.removeprefix("sha256:")
                        ),
                        "revision": digest.removeprefix("sha256:")[:40],
                        "size_bytes": body["size_bytes"],
                        "upload_url": f"http://127.0.0.1:{self.server.server_port}/upload",
                    }
                )
            else:
                self._reply({"id": "dep_local", "status": "accepted", **staged_candidate(body)})

        def do_PUT(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            requests.append(("PUT", self.path, body))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    _write_build_inputs(tmp_path)
    (tmp_path / "cayu-cloud.toml").write_text(
        """
schema_version = 1
application = "research-agent"
name = "Research Agent"
version = "1.0.0"
entrypoint = "python agent.py"
capabilities = ["model.generate"]
cpu_millis = 1000
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""
    )
    (tmp_path / "agent.py").write_text("print('local')\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{server.server_port}",
        )

        assert (
            main(
                [
                    "cloud",
                    "--context",
                    str(context_path),
                    "--evidence-dir",
                    str(tmp_path / "evidence"),
                    "deploy",
                    str(tmp_path),
                    "--no-wait",
                    "--no-promote",
                    "--evaluated-against",
                    "none",
                ]
            )
            == 0
        )
    finally:
        server.shutdown()
        thread.join()

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    upload_request = requests[1]
    uploaded = requests[2]
    deployment_request = requests[3]
    assert upload_request[0:2] == ("POST", "/v1/source-bundles/uploads")
    assert uploaded[0:2] == ("PUT", "/upload")
    assert isinstance(uploaded[2], bytes)
    assert upload_request[2]["content_digest"] == (
        "sha256:" + hashlib.sha256(uploaded[2]).hexdigest()
    )
    assert deployment_request[0:2] == (
        "POST",
        "/v1/applications/research-agent/deployments",
    )
    assert deployment_request[2]["manifest"]["source"]["repository"].startswith(
        "cayu-cloud://source-bundles/sha256/"
    )
    assert deployment_request[2]["candidate"] == {"evaluated_against_deployment_id": None}
    assert not any(path.endswith("/promote") for _, path, _ in requests)
    assert output["result"]["source"]["kind"] == "local_bundle"
    assert isinstance(uploaded[2], bytes)
    size = len(uploaded[2])
    assert output["result"]["source"]["size_bytes"] == size
    assert (
        f"cayu cloud: uploading the source, {cloud_project.describe_source_size(size)} compressed"
        in captured.err
    )


def test_cloud_manifest_v2_describes_the_complete_application_runtime() -> None:
    manifest = cloud_project.CloudProjectManifest.loads(
        """
schema_version = 2
application = "domain-research"
name = "Domain Research"
version = "1.0.0"
entrypoint = "vacancy 'demo' --target 3"
capabilities = ["model.generate", "domains.resolve"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"

[web]
command = "python -m vacancy"
port = 8000
idle_timeout_seconds = 60

[worker]
command = "sh -c 'while true; do vacancy --runs; sleep 60; done'"

[env]
CONTROL_PLANE = "on"
VACANCY_DB_PATH = "/data/domains.db"

[[schedules]]
name = "every-minute"
command = "vacancy --runs"
expression = "rate(1 minute)"
"""
    )

    assert manifest.runtime_payload() == {
        "environment": {
            "CONTROL_PLANE": "on",
            "VACANCY_DB_PATH": "/data/domains.db",
        },
        "schedules": [
            {
                "command": "vacancy --runs",
                "expression": "rate(1 minute)",
                "name": "every-minute",
            }
        ],
        "web": {
            "command": "python -m vacancy",
            "idle_timeout_seconds": 60,
            "port": 8000,
        },
        "worker": {"command": "sh -c 'while true; do vacancy --runs; sleep 60; done'"},
    }


def test_cloud_deploy_starts_the_complete_application_after_promotion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str, dict[str, object] | None]] = []

    class Handler(BaseHTTPRequestHandler):
        break_evidence_directory: Path | None = None
        deployment_manifest: dict[str, object] | None = None

        def _reply(self, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            requests.append(("GET", self.path, None))
            if self.path == "/v1/applications":
                self._reply(
                    {
                        "items": [
                            {
                                "current_deployment_id": None,
                                "id": "domain-research",
                                "name": "Domain Research",
                                "revision": 1,
                            }
                        ]
                    }
                )
            elif self.path.endswith("/service"):
                self._service()
            elif "/runtime-artifacts/" in self.path:
                self._reply({"id": "rta_two", "provider": "e2b"})
            else:
                self._reply(
                    {
                        "id": "dep_two",
                        "manifest": self.deployment_manifest,
                        "runtime_artifact_id": "rta_two",
                        "status": "promoted",
                    }
                )

        def do_POST(self) -> None:
            if self.path == "/v1/repositories/manifest":
                # A Cayu Cloud without repository builds.
                missing = b'{"detail":"Not Found"}'
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(missing)))
                self.end_headers()
                self.wfile.write(missing)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if length else None
            requests.append(("POST", self.path, body))
            if self.path.endswith("/promote"):
                self._reply(
                    {
                        "current_deployment_id": "dep_two",
                        "id": "domain-research",
                        "name": "Domain Research",
                        "revision": 2,
                    }
                )
            else:
                assert isinstance(body, dict)
                manifest = body.get("manifest")
                assert isinstance(manifest, dict)
                Handler.deployment_manifest = manifest
                self._reply(
                    {
                        "id": "dep_two",
                        "manifest": manifest,
                        "runtime_artifact_id": "rta_two",
                        "status": "smoke_tested",
                    }
                )

        def _service(self) -> None:
            if Handler.break_evidence_directory is not None:
                shutil.rmtree(Handler.break_evidence_directory)
                Handler.break_evidence_directory.write_text("not a directory\n")
            self._reply(
                {
                    "application_id": "domain-research",
                    "application_url": "https://agent.example.test",
                    "cayu_url": "https://agent.example.test/cayu",
                    "deployment_id": "dep_two",
                    "schedules": ["every-minute"],
                    "resources": {
                        "web": {
                            "requested": {"cpu_millis": 4000, "memory_mb": 8192},
                            "effective": {"cpu_units": 4096, "memory_mb": 8192},
                        }
                    },
                    "status": "running",
                    "web_service": "agent-web",
                    "worker_service": "agent-worker",
                }
            )

        def log_message(self, format: str, *args: object) -> None:
            return

    gh = tmp_path / "gh"
    gh.write_text(
        """#!/bin/sh
cat <<'EOF'
schema_version = 2
application = "domain-research"
name = "Domain Research"
version = "1.0.0"
entrypoint = "vacancy demo --target 3"
capabilities = ["model.generate", "domains.resolve"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
[env]
AUTH_TOKEN = "disabled"
MODE = "private-runtime-value"
[web]
command = "python -m vacancy"
port = 8000
[worker]
command = "sh -c 'while true; do vacancy --runs; sleep 60; done'"
[[schedules]]
name = "every-minute"
command = "vacancy --runs"
expression = "rate(1 minute)"
EOF
"""
    )
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{server.server_port}",
        )
        assert (
            main(
                [
                    "cloud",
                    "--context",
                    str(context_path),
                    "--evidence-dir",
                    str(tmp_path / "evidence"),
                    "deploy",
                    "https://github.com/example/domain-research",
                    "--revision",
                    "a" * 40,
                    "--no-wait",
                ]
            )
            == 0
        )
        output = json.loads(capsys.readouterr().out)

        late_evidence = tmp_path / "late-evidence"
        Handler.break_evidence_directory = late_evidence
        assert (
            main(
                [
                    "cloud",
                    "--context",
                    str(context_path),
                    "--evidence-dir",
                    str(late_evidence),
                    "deploy",
                    "https://github.com/example/domain-research",
                    "--revision",
                    "b" * 40,
                    "--no-wait",
                ]
            )
            == 0
        )
        late_output = json.loads(capsys.readouterr().out)
    finally:
        server.shutdown()
        thread.join()

    assert output["result"]["service"]["application_url"] == "https://agent.example.test"
    assert late_output["result"]["service"]["application_url"] == ("https://agent.example.test")
    assert late_output["evidence_id"] is None
    assert late_output["evidence"] == {
        "category": "local_state_unavailable",
        "message": "Deployment succeeded, but local evidence could not be recorded.",
        "status": "unavailable",
    }

    service_request = next(
        item
        for item in requests
        if item[0:2]
        == (
            "GET",
            "/v1/applications/domain-research/service",
        )
    )
    assert service_request[2] is None
    assert not any(method == "PUT" and path.endswith("/service") for method, path, _ in requests)
    assert output["result"]["service"]["resources"]["web"]["effective"] == {
        "cpu_units": 4096,
        "memory_mb": 8192,
    }
    deployment_request = next(
        item
        for item in requests
        if item[0:2]
        == (
            "POST",
            "/v1/applications/domain-research/deployments",
        )
    )
    runtime = deployment_request[2]["manifest"]["runtime"]
    assert runtime["web"] == {
        "command": "python -m vacancy",
        "port": 8000,
    }
    assert runtime["schedules"][0]["expression"] == "rate(1 minute)"
    output_environment = output["result"]["deployment"]["manifest"]["runtime"]["environment"]
    assert output_environment == {
        "AUTH_TOKEN": "[redacted]",
        "MODE": "[redacted]",
    }
    assert "disabled" not in json.dumps(output)
    evidence_files = list((tmp_path / "evidence").glob("*.json"))
    assert len(evidence_files) == 1
    evidence = json.loads(evidence_files[0].read_text())
    evidence_environment = evidence["result"]["deployment"]["manifest"]["runtime"]["environment"]
    assert evidence_environment == {
        "AUTH_TOKEN": "[redacted]",
        "MODE": "[redacted]",
    }
    assert "disabled" not in evidence_files[0].read_text()


def test_cloud_deploy_wait_preserves_every_degraded_process_issue(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    issues = [
        {
            "code": "process_start_failed",
            "failure_count": 3,
            "hint": "Check the web logs and Agent environment configuration.",
            "message": "The Agent web process is repeatedly failing to start.",
            "process": "web",
            "severity": "error",
        },
        {
            "code": "process_start_failed",
            "failure_count": 4,
            "hint": "Check the worker logs and Agent environment configuration.",
            "message": "The Agent worker is repeatedly failing to start.",
            "process": "worker",
            "severity": "error",
        },
    ]

    class Client:
        def __init__(self) -> None:
            self.deployment_reads = 0
            self.service_reads = 0

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            if path == "/v1/applications":
                return {
                    "items": [
                        {
                            "current_deployment_id": None,
                            "id": "outbound-agent",
                            "name": "Outbound Agent",
                            "revision": 1,
                        }
                    ]
                }
            if method == "POST" and path.endswith("/deployments"):
                return {"id": "dep_health", "status": "accepted"}
            if method == "POST" and path.endswith("/promote"):
                return {
                    "current_deployment_id": "dep_health",
                    "id": "outbound-agent",
                    "name": "Outbound Agent",
                    "revision": 2,
                }
            if path.endswith("/deployments/dep_health"):
                self.deployment_reads += 1
                return {
                    "id": "dep_health",
                    "status": "smoke_tested" if self.deployment_reads == 1 else "promoted",
                }
            if method == "PUT" and path.endswith("/service"):
                return {"issues": [], "status": "starting"}
            if method == "GET" and path.endswith("/service"):
                self.service_reads += 1
                return {"deployment_id": "dep_health", "issues": issues, "status": "degraded"}
            raise AssertionError(f"unexpected Cloud request: {method} {path}")

    manifest = cloud_project.CloudProjectManifest.loads(
        """
schema_version = 2
application = "outbound-agent"
name = "Outbound Agent"
version = "1.0.0"
entrypoint = "python -m outbound"
capabilities = ["model.generate"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
[worker]
command = "python -m outbound.worker"
"""
    )
    project = cloud_project.ResolvedCloudProject(
        root=None,
        manifest_path=tmp_path / "cayu-cloud.toml",
        manifest=manifest,
        repository="https://github.com/example/outbound-agent",
        revision="a" * 40,
    )
    client = Client()

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._deploy(
            SimpleNamespace(
                application=None,
                no_promote=False,
                no_wait=False,
                poll_seconds=0.01,
                wait_seconds=10.0,
            ),
            client=client,
            recorder=EvidenceRecorder(tmp_path / "evidence"),
            project=project,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    assert raised.value.category == "service_degraded"
    assert str(raised.value) == (
        "The Agent web process is repeatedly failing to start. "
        "Check the web logs and Agent environment configuration. "
        "The Agent worker is repeatedly failing to start. "
        "Check the worker logs and Agent environment configuration."
    )
    assert client.service_reads == 1

    assert cloud_cli._cloud_failure(raised.value) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "category": "service_degraded",
            "issues": issues,
            "message": (
                "The Agent web process is repeatedly failing to start. "
                "Check the web logs and Agent environment configuration. "
                "The Agent worker is repeatedly failing to start. "
                "Check the worker logs and Agent environment configuration."
            ),
        },
        "ok": False,
    }


def test_cloud_deploy_wait_reports_typed_deployment_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    failure = {
        "automatic_retryable": False,
        "code": "source_build_failed",
        "detail": "The Agent dependency set could not be resolved.",
        "hint": "Fix the Agent source and deploy again.",
        "message": "The Agent image could not be built.",
        "phase": "image_built",
    }

    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            self.requests.append((method, path))
            if path.endswith("/timeline"):
                return {"failure": failure, "items": []}
            return {"id": "dep_failed", "status": "failed"}

    client = Client()
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_deployment(
            client,
            application_id="outbound-agent",
            deployment_id="dep_failed",
            include_failure_diagnostics=True,
            poll_seconds=0.01,
            wait_seconds=10.0,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    assert cloud_cli._cloud_failure(raised.value) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "category": "source_build_failed",
            "application": "outbound-agent",
            "deployment_id": "dep_failed",
            "status": "failed",
            "commands": {
                "logs": "cayu cloud deployment logs dep_failed --application outbound-agent",
                "timeline": "cayu cloud deployment timeline dep_failed --application outbound-agent",
            },
            "failure": failure,
            "message": "The Agent image could not be built.",
        },
        "ok": False,
    }
    assert client.requests == [
        ("GET", "/v1/applications/outbound-agent/deployments/dep_failed"),
        ("GET", "/v1/applications/outbound-agent/deployments/dep_failed/timeline"),
    ]


def test_cloud_deploy_wait_falls_back_when_timeline_failure_is_unavailable() -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, kwargs
            if path.endswith("/timeline"):
                raise CloudApiError("api_unavailable", "Cayu Cloud API is unavailable.")
            return {"id": "dep_failed", "status": "failed"}

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_deployment(
            Client(),
            application_id="outbound-agent",
            deployment_id="dep_failed",
            include_failure_diagnostics=True,
            poll_seconds=0.01,
            wait_seconds=10.0,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    assert raised.value.category == "deployment_failed"
    assert str(raised.value) == "Deployment reached terminal status: failed"


def test_cloud_deploy_wait_reports_a_nonterminal_deployment_after_local_timeout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, path, kwargs
            return {"id": "dep_running", "status": "image_built"}

    times = iter((0.0, 10.0))
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_deployment(
            Client(),
            application_id="outbound-agent",
            deployment_id="dep_running",
            include_failure_diagnostics=True,
            poll_seconds=0.01,
            wait_seconds=1.0,
            sleep=lambda _: None,
            monotonic=lambda: next(times),
        )

    assert raised.value.category == "deployment_still_running"
    assert cloud_cli._cloud_failure(raised.value) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "application": "outbound-agent",
            "category": "deployment_still_running",
            "commands": {
                "status": ("cayu cloud deployment status dep_running --application outbound-agent"),
                "timeline": (
                    "cayu cloud deployment timeline dep_running --application outbound-agent"
                ),
                "wait": ("cayu cloud deployment wait dep_running --application outbound-agent"),
            },
            "deployment_id": "dep_running",
            "message": (
                "Cayu Cloud is still processing Release dep_running (`image_built`); the CLI "
                "stopped waiting after 10s, and Cloud keeps working on it."
            ),
            "status": "image_built",
            "waited_seconds": 10,
        },
        "ok": False,
    }


def test_cloud_deploy_timeout_exposes_recovery_for_a_real_application_slug(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            if path == "/v1/applications":
                return {
                    "items": [
                        {
                            "current_deployment_id": None,
                            "id": "outbound-agent",
                            "name": "Outbound Agent",
                            "revision": 1,
                        }
                    ]
                }
            if method == "POST" and path.endswith("/deployments"):
                return {"id": "dep_running", "status": "accepted"}
            if method == "GET" and path.endswith("/dep_running"):
                return {"id": "dep_running", "status": "image_scanned"}
            raise AssertionError(f"unexpected Cloud request: {method} {path}")

    manifest = cloud_project.CloudProjectManifest.loads(
        """
schema_version = 1
application = "outbound-agent"
name = "Outbound Agent"
version = "1.0.0"
entrypoint = "python -m outbound"
capabilities = ["model.generate"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""
    )
    project = cloud_project.ResolvedCloudProject(
        root=None,
        manifest_path=tmp_path / "cayu-cloud.toml",
        manifest=manifest,
        repository="https://github.com/example/outbound-agent",
        revision="a" * 40,
    )
    times = iter((0.0, 10.0))

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._deploy(
            SimpleNamespace(
                application=None,
                no_promote=False,
                no_wait=False,
                poll_seconds=0.01,
                wait_seconds=1.0,
            ),
            client=Client(),
            recorder=EvidenceRecorder(tmp_path / "evidence"),
            project=project,
            sleep=lambda _: None,
            monotonic=lambda: next(times),
        )

    assert cloud_cli._cloud_failure(raised.value) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["application"] == "outbound-agent"
    assert error["deployment_id"] == "dep_running"
    assert set(error["commands"]) == {"status", "timeline", "wait"}


def test_cloud_deploy_recovery_commands_preserve_explicit_connection_options() -> None:
    context = Path("private contexts/staging.json")
    api_key_file = Path("private keys/staging.key")
    error = cloud_cli._CloudDeploymentStillRunningError(
        application_id="outbound-agent",
        deployment_id="dep_running",
        recovery_arguments=(
            "--context",
            str(context),
            "--api-key-file",
            str(api_key_file),
        ),
        status="image_built",
    )

    commands = error.public_details()["commands"]
    assert isinstance(commands, dict)
    for action, command in commands.items():
        parsed = cloud_cli._build_parser().parse_args(shlex.split(str(command))[2:])
        assert parsed.context == context
        assert parsed.api_key_file == api_key_file
        assert parsed.deployment_command == action
        assert parsed.deployment_id == "dep_running"
        assert parsed.application == "outbound-agent"


@pytest.mark.parametrize("status", [None, 7, [], {}, "queued", "future_phase"])
def test_cloud_deploy_wait_rejects_an_invalid_status(status: object) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, path, kwargs
            return {"id": "dep_running", "status": status}

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_deployment(
            Client(),
            application_id="outbound-agent",
            deployment_id="dep_running",
            poll_seconds=0.01,
            wait_seconds=1.0,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    assert raised.value.category == "api_response_invalid"
    assert str(raised.value) == "Cayu Cloud returned an invalid deployment status."


@pytest.mark.parametrize("status", [[], "future_phase"])
@pytest.mark.parametrize(
    ("command", "message"),
    [
        (
            [
                "deployment",
                "status",
                "dep_running",
                "--application",
                "outbound-agent",
            ],
            "Cayu Cloud returned an invalid deployment status.",
        ),
        (
            ["service", "status", "--application", "outbound-agent"],
            "Cayu Cloud returned an invalid Agent service status.",
        ),
    ],
)
def test_cloud_status_commands_reject_invalid_statuses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
    message: str,
    status: object,
) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, kwargs
            if path == "/v1/applications":
                return {"items": [{"id": "outbound-agent", "name": "Outbound Agent"}]}
            return {"status": status}

    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kwargs: Client(),
    )

    assert main(["cloud", *command]) == 2

    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "category": "api_response_invalid",
            "message": message,
        },
        "ok": False,
    }


@pytest.mark.parametrize(
    ("application_id", "deployment_id", "unsafe_value"),
    [
        ("credential=customer-secret-material", "dep_running", "customer-secret-material"),
        ("app_" + "a" * 65, "dep_running", "app_" + "a" * 65),
        (
            "outbound-agent",
            "sk-proj-customer-secret-material",
            "sk-proj-customer-secret-material",
        ),
        ("outbound-agent", "dep_" + "a" * 65, "dep_" + "a" * 65),
    ],
)
def test_cloud_deploy_wait_omits_unsafe_recovery_identifiers(
    application_id: str,
    deployment_id: str,
    unsafe_value: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = cloud_cli._CloudDeploymentStillRunningError(
        application_id=application_id,
        deployment_id=deployment_id,
        status="image_built",
    )

    assert cloud_cli._cloud_failure(error) == 2
    rendered = capsys.readouterr().out
    error_payload = json.loads(rendered)["error"]
    assert error_payload["category"] == "deployment_still_running"
    assert error_payload["message"] == "Cayu Cloud is still processing this deployment."
    assert error_payload["status"] == "image_built"
    assert "commands" not in error_payload
    assert unsafe_value not in rendered


@pytest.mark.parametrize(
    "unsafe_detail",
    [
        "credential=customer-secret-material",
        "OPENAI_API_KEY=sk-customer-secret-material",
        "build_id=release-project:3d6f4cd4-524f-4b43-a081-dfb1dbd20c9c",
        "CodeBuild operation cayu-release-builder:build-123",
        "ERROR: raw Docker build output",
        "Dependency resolution failed for sk-proj-customer-secret-material.",
        "Dependency resolution failed for 3d6f4cd4-524f-4b43-a081-dfb1dbd20c9c.",
        "x" * 4097,
    ],
)
def test_cloud_deploy_wait_rejects_unsafe_timeline_failure(
    unsafe_detail: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    failure = {
        "automatic_retryable": False,
        "code": "source_build_failed",
        "detail": unsafe_detail,
        "hint": "Fix the Agent source and deploy again.",
        "message": "The Agent image could not be built.",
        "phase": "image_built",
    }

    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, kwargs
            if path.endswith("/timeline"):
                return {"failure": failure, "items": []}
            return {"id": "dep_failed", "status": "failed"}

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_deployment(
            Client(),
            application_id="outbound-agent",
            deployment_id="dep_failed",
            include_failure_diagnostics=True,
            poll_seconds=0.01,
            wait_seconds=10.0,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    assert cloud_cli._cloud_failure(raised.value) == 2
    rendered = capsys.readouterr().out
    assert json.loads(rendered) == {
        "error": {
            "category": "deployment_failed",
            "message": "Deployment reached terminal status: failed",
            "diagnostic_status": "unavailable_or_unsupported",
            "application": "outbound-agent",
            "deployment_id": "dep_failed",
            "status": "failed",
            "commands": {
                "logs": "cayu cloud deployment logs dep_failed --application outbound-agent",
                "timeline": "cayu cloud deployment timeline dep_failed --application outbound-agent",
                "retry": "cayu cloud deployment retry dep_failed --application outbound-agent",
            },
        },
        "ok": False,
    }
    assert unsafe_detail not in rendered


def test_cloud_deployment_wait_requests_terminal_failure_diagnostics() -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            self.requests.append((method, path))
            if path == "/v1/applications":
                return {"items": [{"id": "outbound-agent", "name": "Outbound Agent"}]}
            if path.endswith("/dep_failed"):
                return {"id": "dep_failed", "status": "failed"}
            if path.endswith("/timeline"):
                return {"failure": None}
            raise AssertionError(f"unexpected request: {method} {path}")

    client = Client()
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._deployment(
            SimpleNamespace(
                application="outbound-agent",
                deployment_command="wait",
                deployment_id="dep_failed",
                poll_seconds=0.01,
                wait_seconds=10.0,
            ),
            client=client,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    assert raised.value.category == "deployment_failed"
    assert client.requests == [
        ("GET", "/v1/applications"),
        ("GET", "/v1/applications/outbound-agent/deployments/dep_failed"),
        ("GET", "/v1/applications/outbound-agent/deployments/dep_failed/timeline"),
    ]


def test_cloud_deploy_wait_requires_the_agent_service_to_be_running() -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            self.requests.append((method, path))
            return {"issues": [], "status": "running"}

    client = Client()

    result = cloud_cli._wait_for_service(
        client,
        application_id="outbound-agent",
        initial={"issues": [], "status": "sleeping"},
        poll_seconds=0.01,
        wait_seconds=10.0,
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )

    assert result["status"] == "running"
    assert client.requests == [
        ("GET", "/v1/applications/outbound-agent/service"),
    ]


def test_cloud_deploy_wait_reports_a_service_that_is_still_starting(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, path, kwargs
            raise AssertionError("service wait should time out before another request")

    times = iter((0.0, 10.0))
    not_ready = "The promoted Agent web process is not ready yet (190s since startup)."
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            Client(),
            application_id="outbound-agent",
            initial={
                "issues": [
                    {
                        "code": "web_not_ready",
                        "failure_count": 0,
                        "hint": "Wait for the readiness probe.",
                        "message": not_ready,
                        "process": "web",
                        "severity": "warning",
                    }
                ],
                "status": "starting",
            },
            poll_seconds=0.01,
            wait_seconds=1.0,
            sleep=lambda _: None,
            monotonic=lambda: next(times),
        )

    assert cloud_cli._cloud_failure(raised.value) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "application": "outbound-agent",
            "category": "service_still_starting",
            "commands": {
                "status": "cayu cloud service status --application outbound-agent",
            },
            "last_issue": not_ready,
            "message": (
                "Cayu Cloud is still starting this Agent service after 10s. The CLI was "
                "waiting for the Agent's service to be running; Cayu Cloud reports it as "
                f"`starting`. Last report: {not_ready}"
            ),
            "status": "starting",
            "waited_seconds": 10,
        },
        "ok": False,
    }


@pytest.mark.parametrize("status", [None, 7, [], {}, "future_status"])
def test_cloud_deploy_wait_rejects_an_invalid_service_status(status: object) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del method, path, kwargs
            raise AssertionError("invalid initial status should fail before another request")

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            Client(),
            application_id="outbound-agent",
            initial={"issues": [], "status": status},
            poll_seconds=0.01,
            wait_seconds=1.0,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    assert raised.value.category == "api_response_invalid"
    assert str(raised.value) == "Cayu Cloud returned an invalid Agent service status."


def test_cloud_inspection_commands_are_implemented_by_the_core_package(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            # Resolving an Agent lists every lifecycle; plain `applications list` is active-only.
            if self.path in {"/v1/applications", "/v1/applications?lifecycle=all"}:
                result: dict[str, object] = {
                    "items": [{"id": "app_research", "name": "Research Agent"}]
                }
            elif self.path.endswith("/deployments/dep_one"):
                result = {"id": "dep_one", "status": "promoted"}
            elif self.path.endswith("/runtime-artifacts"):
                result = {"items": [{"id": "rta_one", "status": "ready"}]}
            else:
                self.send_error(404)
                return
            payload = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{server.server_port}",
        )
        common = ["cloud", "--context", str(context_path)]
        cases = (
            (["applications", "list"], "applications.list"),
            (
                [
                    "deployment",
                    "status",
                    "dep_one",
                    "--application",
                    "research-agent",
                ],
                "deployment.status",
            ),
            (
                ["runtimes", "list", "--application", "research-agent"],
                "runtimes.list",
            ),
            (
                [
                    "--evidence-dir",
                    str(tmp_path / "evidence"),
                    "evidence",
                    "list",
                ],
                "evidence.list",
            ),
        )
        for arguments, expected_operation in cases:
            assert main([*common, *arguments]) == 0
            assert json.loads(capsys.readouterr().out)["operation"] == expected_operation
    finally:
        server.shutdown()
        thread.join()


def test_cloud_deployment_timeline_and_logs_are_public_cli_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str]] = []
    timeline = {
        "can_cancel": False,
        "can_retry": True,
        "deployment_id": "dep_one",
        "items": [
            {
                "key": "image_building",
                "label": "Image building",
                "state": "failed",
            }
        ],
        "status": "failed",
    }
    logs = {
        "items": [
            {
                "level": "error",
                "message": "Image build failed",
                "phase": "image_built",
            }
        ],
        "service_items": [],
    }

    def request(
        _client: CloudApiClient,
        method: str,
        path: str,
        **_kwargs: object,
    ) -> dict[str, object]:
        requests.append((method, path))
        if path == "/v1/applications":
            return {"items": [{"id": "app_research", "name": "Research Agent"}]}
        if path.endswith("/timeline"):
            return timeline
        if path.endswith("/logs"):
            return logs
        raise AssertionError(f"unexpected request: {method} {path}")

    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_KEY", "customer-secret-material")
    monkeypatch.setattr(CloudApiClient, "request", request)

    for action, expected in (("timeline", timeline), ("logs", logs)):
        assert (
            main(
                [
                    "cloud",
                    "deployment",
                    action,
                    "dep_one",
                    "--application",
                    "research-agent",
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out) == {
            "ok": True,
            "operation": f"deployment.{action}",
            "result": expected,
        }

    assert requests == [
        ("GET", "/v1/applications"),
        ("GET", "/v1/applications/app_research/deployments/dep_one/timeline"),
        ("GET", "/v1/applications"),
        ("GET", "/v1/applications/app_research/deployments/dep_one/logs"),
    ]
    assert "customer-secret-material" not in capsys.readouterr().out


def test_cloud_api_key_uses_production_endpoint_without_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str, str]] = []

    def request(
        client: CloudApiClient,
        method: str,
        path: str,
        **_kwargs: object,
    ) -> dict[str, object]:
        requests.append((client.api_url, method, path))
        return {"items": []}

    monkeypatch.delenv("CAYU_CLOUD_API_URL", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_KEY", "customer-secret-material")
    monkeypatch.setattr(CloudApiClient, "request", request)

    assert main(["cloud", "applications", "list"]) == 0

    assert requests == [
        ("https://cloud.cayu.ai", "GET", "/v1/applications"),
    ]
    assert "customer-secret-material" not in capsys.readouterr().out


def test_cloud_context_endpoint_precedes_environment_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str, str]] = []

    def request(
        client: CloudApiClient,
        method: str,
        path: str,
        **_kwargs: object,
    ) -> dict[str, object]:
        requests.append((client.api_url, method, path))
        return {"items": []}

    api_key_file = tmp_path / "api-key"
    api_key_file.write_text("customer-secret-material\n")
    context_path = tmp_path / "cloud-context.json"
    _write_ready_context(
        context_path,
        api_key_file=api_key_file,
        api_url="https://context-cloud.example.test",
    )
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://environment-cloud.example.test")
    monkeypatch.setattr(CloudApiClient, "request", request)

    assert (
        main(
            [
                "cloud",
                "--context",
                str(context_path),
                "applications",
                "list",
            ]
        )
        == 0
    )

    assert requests == [
        ("https://context-cloud.example.test", "GET", "/v1/applications"),
    ]
    assert "customer-secret-material" not in capsys.readouterr().out


@pytest.mark.parametrize("environment_key_file", [None, ""])
def test_cloud_persisted_context_rejects_environment_endpoint_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    environment_key_file: str | None,
) -> None:
    requests: list[tuple[str, str, str]] = []

    def request(
        client: CloudApiClient,
        method: str,
        path: str,
        **_kwargs: object,
    ) -> dict[str, object]:
        requests.append((client.api_url, method, path))
        return {"items": []}

    api_key_file = tmp_path / "api-key"
    api_key_file.write_text("context-secret-canary\n")
    context_path = tmp_path / "cloud-context.json"
    _write_ready_context(
        context_path,
        api_key_file=api_key_file,
        api_url="https://context-cloud.example.test",
    )
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("CAYU_CLOUD_API_KEY", raising=False)
    if environment_key_file is None:
        monkeypatch.delenv("CAYU_CLOUD_API_KEY_FILE", raising=False)
    else:
        monkeypatch.setenv("CAYU_CLOUD_API_KEY_FILE", environment_key_file)
    monkeypatch.setattr(CloudApiClient, "request", request)

    assert main(["cloud", "context", "use", str(context_path)]) == 0
    capsys.readouterr()
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://other-cloud.example.test")

    assert main(["cloud", "applications", "list"]) == 2

    streams = capsys.readouterr()
    assert streams.err == ""
    assert requests == []
    assert json.loads(streams.out) == {
        "error": {
            "category": "context_api_mismatch",
            "message": (
                "CAYU_CLOUD_API_URL differs from the persisted context; provide "
                "an explicit API key for that Cayu Cloud or select a matching context."
            ),
        },
        "ok": False,
    }
    assert "context-secret-canary" not in streams.out


def test_cloud_explicit_api_credentials_do_not_require_a_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = json.dumps({"items": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
        monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing.json"))
        monkeypatch.setenv("CAYU_CLOUD_API_KEY", "customer-secret-material")
        monkeypatch.setenv(
            "CAYU_CLOUD_API_URL",
            f"http://127.0.0.1:{server.server_port}",
        )
        assert main(["cloud", "applications", "list"]) == 0
    finally:
        server.shutdown()
        thread.join()

    rendered = capsys.readouterr().out
    assert json.loads(rendered)["operation"] == "applications.list"
    assert "customer-secret-material" not in rendered


def test_cloud_api_does_not_forward_credentials_across_redirects(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    redirected_requests: list[str | None] = []

    class RedirectTargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            redirected_requests.append(self.headers.get("Authorization"))
            payload = json.dumps({"items": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    target = ThreadingHTTPServer(("127.0.0.1", 0), RedirectTargetHandler)

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header(
                "Location",
                f"http://127.0.0.1:{target.server_port}/v1/applications",
            )
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    redirect = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    target_thread = threading.Thread(target=target.serve_forever, daemon=True)
    redirect_thread = threading.Thread(target=redirect.serve_forever, daemon=True)
    target_thread.start()
    redirect_thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{redirect.server_port}",
        )

        assert main(["cloud", "--context", str(context_path), "doctor"]) == 2
    finally:
        redirect.shutdown()
        target.shutdown()
        redirect_thread.join()
        target_thread.join()

    rendered = capsys.readouterr().out
    assert json.loads(rendered)["error"]["category"] == "api_request_rejected"
    assert redirected_requests == []
    assert "customer-secret-material" not in rendered


def test_cloud_api_does_not_echo_credentials_from_error_responses(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = json.dumps({"detail": "invalid token customer-secret-material"}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{server.server_port}",
        )

        assert main(["cloud", "--context", str(context_path), "doctor"]) == 2
    finally:
        server.shutdown()
        thread.join()

    rendered = capsys.readouterr().out
    assert json.loads(rendered)["error"] == {
        "category": "api_request_rejected",
        "message": "Cayu Cloud API returned HTTP 401.",
    }
    assert "customer-secret-material" not in rendered


def test_cloud_api_surfaces_only_allowlisted_validation_detail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    responses = [
        {
            "detail": {
                "code": "agent_slug_invalid",
                "message": "server-controlled customer-secret-material",
            }
        },
        {
            "detail": {
                "code": "unknown_validation",
                "message": "invalid manifest containing customer-secret-material",
            }
        },
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = json.dumps(responses.pop(0)).encode()
            self.send_response(422)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{server.server_port}",
        )

        assert main(["cloud", "--context", str(context_path), "doctor"]) == 2
        safe = json.loads(capsys.readouterr().out)
        assert main(["cloud", "--context", str(context_path), "doctor"]) == 2
        unsafe_rendered = capsys.readouterr().out
    finally:
        server.shutdown()
        thread.join()

    assert safe["error"] == {
        "category": "api_request_rejected",
        "code": "agent_slug_invalid",
        "message": (
            "Cayu Cloud API returned HTTP 422: Agent application slugs must be 8-63 "
            "lowercase letters, digits, or interior hyphens."
        ),
    }
    # An unregistered code is shown, but not a message that repeats the request's credential.
    assert json.loads(unsafe_rendered)["error"] == {
        "category": "api_request_rejected",
        "message": "Cayu Cloud API returned HTTP 422 (unknown_validation).",
    }
    assert "customer-secret-material" not in unsafe_rendered


def test_cloud_source_upload_reports_only_safe_object_store_error_fields() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_PUT(self) -> None:
            payload = b"""<?xml version="1.0" encoding="UTF-8"?>
<Error>
  <Code>AccessDenied</Code>
  <Message>Denied for https://bucket.example/upload?signature=private-signed-query</Message>
  <RequestId>private-provider-request-id</RequestId>
</Error>"""
            self.send_response(403)
            self.send_header("Content-Type", "application/xml")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    signed_secret = "private-signed-query"
    try:
        client = CloudApiClient(
            api_url=f"http://127.0.0.1:{server.server_port}",
            api_key="customer-secret-material",
        )
        with pytest.raises(CloudApiError) as raised:
            client.upload_bytes(
                f"http://127.0.0.1:{server.server_port}/upload?signature={signed_secret}",
                b"source",
            )
    finally:
        server.shutdown()
        thread.join()

    assert raised.value.category == "source_upload_rejected"
    assert str(raised.value) == "Local source bundle upload returned HTTP 403: AccessDenied."
    assert "private-provider-request-id" not in str(raised.value)
    assert signed_secret not in str(raised.value)


def test_cloud_api_requires_https_outside_loopback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_KEY", "customer-secret-material")
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "http://cloud.example.test")

    assert main(["cloud", "applications", "list"]) == 2

    rendered = capsys.readouterr().out
    assert json.loads(rendered)["error"] == {
        "category": "invalid_input",
        "message": "Cayu Cloud API URL must use HTTPS outside loopback.",
    }
    assert "customer-secret-material" not in rendered


def test_cloud_source_commands_are_noninteractive_and_drop_cloud_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        if "ls-files" in command:
            return SimpleNamespace(stdout=b"")
        return SimpleNamespace(stdout="manifest")

    monkeypatch.setenv("CAYU_CLOUD_API_KEY", "customer-secret-material")
    monkeypatch.setenv("CAYU_CLOUD_API_KEY_FILE", "/private/cloud-key")
    monkeypatch.setattr(cloud_project.subprocess, "run", run)

    cloud_project._git_project_files(tmp_path)
    cloud_project._github_file(
        "https://github.com/example/project",
        revision="a" * 40,
        path="cayu-cloud.toml",
    )

    assert len(calls) == 3
    git_environment = calls[0][1]["env"]
    gh_auth_environment = calls[1][1]["env"]
    gh_api_environment = calls[2][1]["env"]
    assert isinstance(git_environment, dict)
    assert isinstance(gh_auth_environment, dict)
    assert isinstance(gh_api_environment, dict)
    assert calls[0][1]["stdin"] is subprocess.DEVNULL
    assert calls[1][1]["stdin"] is subprocess.DEVNULL
    assert calls[2][1]["stdin"] is subprocess.DEVNULL
    assert git_environment["GIT_TERMINAL_PROMPT"] == "0"
    assert git_environment["GCM_INTERACTIVE"] == "Never"
    assert git_environment["GIT_SSH_COMMAND"] == "ssh -oBatchMode=yes"
    assert gh_auth_environment["GH_PROMPT_DISABLED"] == "1"
    assert gh_api_environment["GH_PROMPT_DISABLED"] == "1"
    for environment in (git_environment, gh_auth_environment, gh_api_environment):
        assert "CAYU_CLOUD_API_KEY" not in environment
        assert "CAYU_CLOUD_API_KEY_FILE" not in environment


def test_cloud_github_file_preserves_public_access_without_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    requests: list[tuple[str, dict[str, str], dict[str, str]]] = []

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(command)
        if command[1:3] == ["auth", "status"]:
            raise subprocess.CalledProcessError(1, command)
        raise AssertionError("logged-out public access must not invoke `gh api`")

    class Client:
        def __init__(self, *, follow_redirects: bool, timeout: float) -> None:
            assert follow_redirects is False
            assert timeout == 30.0

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(
            self,
            url: str,
            *,
            headers: dict[str, str],
            params: dict[str, str],
        ) -> SimpleNamespace:
            requests.append((url, headers, params))
            return SimpleNamespace(status_code=200, content=b"public manifest")

    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(cloud_project.subprocess, "run", run)
    monkeypatch.setattr(
        cloud_project,
        "httpx",
        SimpleNamespace(Client=Client, RequestError=OSError),
        raising=False,
    )

    assert (
        cloud_project._github_file(
            "https://github.com/example/public-project",
            revision="a" * 40,
            path="cayu-cloud.toml",
        )
        == "public manifest"
    )
    assert calls[0] == ["gh", "auth", "status", "--hostname", "github.com"]
    assert len(calls) == 1
    assert requests == [
        (
            "https://api.github.com/repos/example/public-project/contents/cayu-cloud.toml",
            {"Accept": "application/vnd.github.raw+json"},
            {"ref": "a" * 40},
        )
    ]


@pytest.mark.parametrize("failure", ["transport", "service"])
def test_cloud_github_file_distinguishes_anonymous_source_unavailability_from_auth(
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        raise subprocess.CalledProcessError(1, command)

    class Client:
        def __init__(self, *, follow_redirects: bool, timeout: float) -> None:
            assert follow_redirects is False
            assert timeout == 30.0

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(
            self,
            _url: str,
            *,
            headers: dict[str, str],
            params: dict[str, str],
        ) -> SimpleNamespace:
            assert "Authorization" not in headers
            assert params == {"ref": "a" * 40}
            if failure == "transport":
                raise OSError("network unavailable")
            return SimpleNamespace(status_code=503, content=b"provider detail")

    monkeypatch.setattr(cloud_project.subprocess, "run", run)
    monkeypatch.setattr(
        cloud_project,
        "httpx",
        SimpleNamespace(Client=Client, RequestError=OSError),
        raising=False,
    )

    with pytest.raises(CloudApiError) as raised:
        cloud_project._github_file(
            "https://github.com/example/public-project",
            revision="a" * 40,
            path="cayu-cloud.toml",
        )

    assert raised.value.category == "source_unavailable"
    assert str(raised.value) == ("GitHub was unavailable while resolving the deployment source.")
    assert "provider detail" not in str(raised.value)


@pytest.mark.parametrize(
    "repository",
    [
        "https://github.com/owner/re po",
        "https://github.com/owner/%2e%2e",
        "https://github.com/owner/repo%2Fextra",
    ],
)
def test_cloud_remote_source_rejects_noncanonical_repository_components(
    repository: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("invalid repository reached source resolution")

    monkeypatch.setattr(cloud_project.subprocess, "run", unexpected)

    with pytest.raises(CloudApiError) as raised:
        cloud_project.resolve_project(
            repository,
            manifest_path=None,
            revision="a" * 40,
        )

    assert raised.value.category == "source_repository_invalid"


def test_cloud_github_file_accepts_explicit_gh_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        if command[1:3] == ["auth", "status"]:
            return SimpleNamespace(stdout="")
        return SimpleNamespace(stdout="private manifest")

    monkeypatch.setenv("GH_TOKEN", "github_pat_private_test_value")
    monkeypatch.setattr(cloud_project.subprocess, "run", run)

    assert (
        cloud_project._github_file(
            "https://github.com/example/private-project",
            revision="b" * 40,
            path="cayu-cloud.toml",
        )
        == "private manifest"
    )
    assert len(calls) == 2
    for _, kwargs in calls:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        assert environment["GH_TOKEN"] == "github_pat_private_test_value"


def test_cloud_github_file_keeps_manifest_error_when_authentication_is_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        if command[1:3] == ["auth", "status"]:
            return SimpleNamespace(stdout="")
        raise subprocess.CalledProcessError(1, command, stderr="authenticated 404")

    monkeypatch.setattr(cloud_project.subprocess, "run", run)

    with pytest.raises(cloud_project.CloudApiError) as raised:
        cloud_project._github_file(
            "https://github.com/example/private-project",
            revision="c" * 40,
            path="cayu-cloud.toml",
        )

    assert raised.value.category == "manifest_unavailable"


@pytest.mark.parametrize("authenticated", [True, False])
def test_cloud_optional_github_file_reports_a_file_the_revision_lacks(
    authenticated: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        if command[1:3] == ["auth", "status"]:
            if authenticated:
                return SimpleNamespace(stdout="")
            raise subprocess.CalledProcessError(1, command)
        raise subprocess.CalledProcessError(1, command, stderr="gh: Not Found (HTTP 404)")

    class Client:
        def __init__(self, *, follow_redirects: bool, timeout: float) -> None:
            pass

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, url: str, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(status_code=404 if "/contents/" in url else 200, content=b"")

    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(cloud_project.subprocess, "run", run)
    monkeypatch.setattr(
        cloud_project,
        "httpx",
        SimpleNamespace(Client=Client, RequestError=OSError),
        raising=False,
    )
    arguments = {
        "revision": "a" * 40,
        "path": "cayu-cloud.toml",
    }

    assert (
        cloud_project._optional_github_file("https://github.com/example/project", **arguments)
        is None
    )
    with pytest.raises(CloudApiError) as raised:
        cloud_project._github_file("https://github.com/example/project", **arguments)
    assert raised.value.category == "manifest_unavailable"


def test_cloud_deploy_reports_redacted_source_authentication_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "github_pat_must_never_be_rendered"
    api_key_file = tmp_path / "api-key"
    api_key_file.write_text("customer-secret-material\n")
    context_path = tmp_path / "cloud-context.json"
    _write_ready_context(context_path, api_key_file=api_key_file)
    isolated_home = tmp_path / "isolated-home"
    isolated_home.mkdir()
    monkeypatch.setenv("HOME", str(isolated_home))
    monkeypatch.setenv("GH_CONFIG_DIR", str(tmp_path / "gh-config"))
    monkeypatch.delenv("GH_TOKEN", raising=False)
    anonymous_requests: list[tuple[str, dict[str, str]]] = []

    class Client:
        def __init__(self, *, follow_redirects: bool, timeout: float) -> None:
            assert follow_redirects is False
            assert timeout == 30.0

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(
            self,
            url: str,
            *,
            headers: dict[str, str],
            params: dict[str, str],
        ) -> SimpleNamespace:
            del params
            anonymous_requests.append((url, headers))
            return SimpleNamespace(status_code=404, content=b"")

        def request(self, method: str, url: str, **_kwargs: object) -> httpx.Response:
            # A Cayu Cloud without repository builds answers its preview with a bare 404.
            assert (method, httpx.URL(url).path) == ("POST", "/v1/repositories/manifest")
            return httpx.Response(404, json={"detail": "Not Found"})

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        raise subprocess.CalledProcessError(1, command, stderr=f"credential={secret}")

    monkeypatch.setattr(cloud_project.subprocess, "run", run)
    monkeypatch.setattr(cloud_project.httpx, "Client", Client)

    assert (
        main(
            [
                "cloud",
                "--context",
                str(context_path),
                "deploy",
                "https://github.com/example/private-project",
                "--revision",
                "d" * 40,
            ]
        )
        == 2
    )

    rendered = capsys.readouterr().out
    assert json.loads(rendered)["error"] == {
        "category": "source_auth_unavailable",
        "message": (
            "GitHub authentication is unavailable. Run `gh auth login` or set "
            "`GH_TOKEN` for noninteractive use."
        ),
    }
    assert secret not in rendered
    assert len(anonymous_requests) == 2
    assert all("Authorization" not in headers for _, headers in anonymous_requests)


def test_cloud_local_state_failure_remains_machine_readable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_key_file = tmp_path / "api-key"
    api_key_file.write_text("customer-secret-material\n")
    context_path = tmp_path / "cloud-context.json"
    _write_ready_context(context_path, api_key_file=api_key_file)
    monkeypatch.setattr(
        cloud_cli,
        "_write_private_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError()),
    )

    assert main(["cloud", "context", "use", str(context_path)]) == 2

    rendered = capsys.readouterr().out
    assert json.loads(rendered)["error"] == {
        "category": "local_state_unavailable",
        "message": "Could not update local Cayu Cloud state.",
    }
    assert "customer-secret-material" not in rendered


def test_cloud_structurally_invalid_api_response_remains_machine_readable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def invalid_response(_arguments: object) -> dict[str, object]:
        raise KeyError("required_api_field")

    monkeypatch.setattr(cloud_cli, "_execute", invalid_response)

    assert main(["cloud", "doctor"]) == 2

    assert json.loads(capsys.readouterr().out)["error"] == {
        "category": "api_response_invalid",
        "message": "Cayu Cloud API response is missing required data.",
    }


@pytest.mark.parametrize(
    "path",
    [
        "",
        "relative",
        "//external.test",
        "/ready#fragment",
        "/ready#",
        "/bad\n",
        # The probe's urllib cannot send these, so every check would fail.
        "/a b",
        "/café",
        "/" + "a" * 1024,
    ],
)
def test_cloud_manifest_rejects_invalid_readiness_paths(path: str) -> None:
    with pytest.raises(CloudApiError, match="ready_path"):
        cloud_project._ready_path(path)


def test_cloud_manifest_accepts_percent_encoded_readiness_paths() -> None:
    assert cloud_project._ready_path("/caf%C3%A9?q=a%20b") == "/caf%C3%A9?q=a%20b"


_READY_MANIFEST = """
schema_version = 2
application = "ready-agent"
name = "Ready Agent"
version = "1.0.0"
entrypoint = "python app.py"
capabilities = ["network"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
[web]
command = "python app.py"
port = 8000
"""


def test_cloud_manifest_sends_probe_timing_only_when_it_is_not_the_default() -> None:
    default = cloud_project.CloudProjectManifest.loads(_READY_MANIFEST)
    assert (default.web.ready_timeout_seconds, default.web.ready_start_period_seconds) == (2, 180)
    assert set(default.runtime_payload()["web"]) == {"command", "port"}
    tuned = cloud_project.CloudProjectManifest.loads(
        _READY_MANIFEST + "ready_timeout_seconds = 10\nready_start_period_seconds = 300\n"
    )
    web = tuned.runtime_payload()["web"]
    assert (web["ready_timeout_seconds"], web["ready_start_period_seconds"]) == (10, 300)


@pytest.mark.parametrize(
    "line",
    [
        "ready_timeout_seconds = 0",
        "ready_timeout_seconds = 31",
        'ready_timeout_seconds = "5"',
        "ready_timeout_seconds = true",
        "ready_start_period_seconds = -1",
        "ready_start_period_seconds = 301",
    ],
)
def test_cloud_manifest_rejects_out_of_range_probe_timing(line: str) -> None:
    with pytest.raises(CloudApiError, match="seconds"):
        cloud_project.CloudProjectManifest.loads(_READY_MANIFEST + line + "\n")


def test_cloud_manifest_preserves_custom_readiness_path_and_default_payload() -> None:
    web = cloud_project.CloudWebProcess(
        command="python app.py", port=8000, ready_path="/ready?probe=1"
    )
    manifest = cloud_project.CloudProjectManifest.loads("""
schema_version = 2
application = "ready-agent"
name = "Ready Agent"
version = "1.0.0"
entrypoint = "python app.py"
capabilities = ["network"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
[web]
command = "python app.py"
port = 8000
ready_path = "/ready?probe=1"
""")
    assert manifest.web == web
    assert manifest.runtime_payload()["web"]["ready_path"] == web.ready_path
    default = cloud_project.CloudProjectManifest.loads(
        manifest_text := """
schema_version = 2
application = "ready-agent"
name = "Ready Agent"
version = "1.0.0"
entrypoint = "python app.py"
capabilities = ["network"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
[web]
command = "python app.py"
port = 8000
"""
    )
    assert "ready_path" not in default.runtime_payload()["web"]
    assert cloud_project.CloudProjectManifest.loads(manifest_text).web.ready_path == "/"


_STORAGE_MANIFEST = """
schema_version = 2
application = "ledger-agent"
name = "Ledger Agent"
version = "1.0.0"
entrypoint = "python app.py"
capabilities = ["network"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
"""


@pytest.mark.parametrize("schema_version", [1, 2])
def test_cloud_manifest_accepts_storage_local_file_acknowledgements(schema_version: int) -> None:
    manifest = cloud_project.CloudProjectManifest.loads(
        _STORAGE_MANIFEST.replace("schema_version = 2", f"schema_version = {schema_version}")
        + """
[storage]
local_files = [
  { path = " /data/cache/*.sqlite ", reason = " Rebuildable embedding cache " },
  { path = "index.sqlite", reason = "Rebuilt from fixtures on start" },
]
"""
    )
    assert manifest.local_files == (
        cloud_project.CloudLocalFile(
            path="/data/cache/*.sqlite", reason="Rebuildable embedding cache"
        ),
        cloud_project.CloudLocalFile(path="index.sqlite", reason="Rebuilt from fixtures on start"),
    )
    # Cloud reads [storage] from the uploaded source, not from the deployment request.
    assert "storage" not in json.dumps(
        manifest.deployment_payload(repository="https://github.com/example/a", revision="a" * 40)
    )


@pytest.mark.parametrize(
    "storage",
    ["[storage]\n", "[storage]\nlocal_files = []\n"],
)
def test_cloud_manifest_accepts_empty_storage_table(storage: str) -> None:
    manifest = cloud_project.CloudProjectManifest.loads(_STORAGE_MANIFEST + storage)
    assert manifest.local_files == ()
    assert cloud_project.CloudProjectManifest.loads(_STORAGE_MANIFEST).local_files == ()


def test_cloud_manifest_accepts_storage_array_of_tables_syntax() -> None:
    manifest = cloud_project.CloudProjectManifest.loads(
        _STORAGE_MANIFEST
        + '[[storage.local_files]]\npath = "/data/cache/*.db"\nreason = "Lookup cache"\n'
    )
    assert manifest.local_files == (
        cloud_project.CloudLocalFile(path="/data/cache/*.db", reason="Lookup cache"),
    )


@pytest.mark.parametrize(
    ("storage", "message"),
    [
        ('storage = "cache"\n', "must contain only local_files"),
        ("[storage]\ncaches = []\n", "must contain only local_files"),
        ('[storage]\nlocal_files = { path = "a", reason = "b" }\n', "must contain only"),
        (
            "[storage]\nlocal_files = ["
            + ", ".join('{ path = "a", reason = "b" }' for _ in range(51))
            + "]\n",
            "at most 50 tables",
        ),
        ('[storage]\nlocal_files = ["/data/cache.db"]\n', "needs a path"),
        ('[storage]\nlocal_files = [{ path = "a.db" }]\n', "needs a path"),
        ('[storage]\nlocal_files = [{ reason = "cache" }]\n', "needs a path"),
        ('[storage]\nlocal_files = [{ path = "  ", reason = "cache" }]\n', "needs a path"),
        ('[storage]\nlocal_files = [{ path = "a.db", reason = "" }]\n', "needs a path"),
        ('[storage]\nlocal_files = [{ path = 1, reason = "cache" }]\n', "needs a path"),
        (
            f'[storage]\nlocal_files = [{{ path = "{"a" * 257}", reason = "cache" }}]\n',
            "1-256 characters",
        ),
        (
            f'[storage]\nlocal_files = [{{ path = "a.db", reason = "{"r" * 501}" }}]\n',
            "1-500 characters",
        ),
        (
            '[storage]\nlocal_files = [{ path = "a.db", reason = "cache", ttl = 1 }]\n',
            "needs a path",
        ),
    ],
)
def test_cloud_manifest_rejects_invalid_storage_like_cloud_admission(
    storage: str, message: str
) -> None:
    with pytest.raises(CloudApiError, match=re.escape(message)) as raised:
        cloud_project.CloudProjectManifest.loads(_STORAGE_MANIFEST + storage)
    assert raised.value.category == "manifest_invalid"


def test_cloud_manifest_accepts_storage_at_length_limits() -> None:
    manifest = cloud_project.CloudProjectManifest.loads(
        _STORAGE_MANIFEST
        + "[storage]\nlocal_files = ["
        + ", ".join(f'{{ path = "{"p" * 256}", reason = "{"r" * 500}" }}' for _ in range(50))
        + "]\n"
    )
    assert len(manifest.local_files) == 50


@pytest.mark.parametrize("manifest_selection", ["default", "relative", "absolute"])
def test_local_project_bundle_keeps_storage_acknowledgements_verbatim(
    tmp_path: Path, manifest_selection: str
) -> None:
    _write_build_inputs(tmp_path)
    manifest_text = (
        _STORAGE_MANIFEST
        + '[storage]\nlocal_files = [{ path = "/data/cache/*.sqlite", reason = "Cache" }]\n'
    )
    (tmp_path / "cayu-cloud.toml").write_text(manifest_text)
    (tmp_path / "app.py").write_text("print('ok')\n")

    manifest_path = {
        "default": None,
        "relative": Path("cayu-cloud.toml"),
        "absolute": tmp_path / "cayu-cloud.toml",
    }[manifest_selection]
    project = cloud_project.resolve_project(
        str(tmp_path), manifest_path=manifest_path, revision=None
    )

    assert project.manifest.local_files == (
        cloud_project.CloudLocalFile(path="/data/cache/*.sqlite", reason="Cache"),
    )
    assert project.bundle is not None
    with tarfile.open(fileobj=io.BytesIO(project.bundle), mode="r:gz") as archive:
        uploaded = archive.extractfile("source/cayu-cloud.toml")
        assert uploaded is not None
        assert uploaded.read().decode() == manifest_text


@pytest.mark.parametrize("source_kind", ["local", "repository"])
@pytest.mark.parametrize("manifest_name", ["cloud-prod.toml", "deploy/cayu-cloud.toml"])
def test_cloud_source_rejects_storage_acknowledgements_in_custom_manifest(
    source_kind: str,
    manifest_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_text = (
        _STORAGE_MANIFEST
        + '[storage]\nlocal_files = [{ path = "/data/cache/*.sqlite", reason = "Cache" }]\n'
    )
    if source_kind == "local":
        selected = tmp_path / manifest_name
        selected.parent.mkdir(parents=True, exist_ok=True)
        selected.write_text(manifest_text)
        (tmp_path / "cayu-cloud.toml").write_text(_STORAGE_MANIFEST)
        source, revision = str(tmp_path), None
    else:
        source, revision = "https://github.com/example/project", "a" * 40

        def github_file(repository: str, *, revision: str, path: str) -> str:
            assert (repository, revision, path) == (source, "a" * 40, manifest_name)
            return manifest_text

        monkeypatch.setattr(cloud_project, "_github_file", github_file)

    def unexpected_archive(*_args: object, **_kwargs: object) -> bytes:
        raise AssertionError("invalid storage manifest reached source bundling")

    monkeypatch.setattr(cloud_project, "_archive_project", unexpected_archive)
    with pytest.raises(CloudApiError, match="cayu-cloud.toml at the deployment root") as raised:
        cloud_project.resolve_project(source, manifest_path=Path(manifest_name), revision=revision)
    assert raised.value.category == "manifest_invalid"


@pytest.mark.parametrize("source_kind", ["local", "repository"])
@pytest.mark.parametrize("storage", ["", "[storage]\n", "[storage]\nlocal_files = []\n"])
def test_cloud_source_preserves_custom_manifests_without_storage_acknowledgements(
    source_kind: str,
    storage: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_text = _STORAGE_MANIFEST + storage
    if source_kind == "local":
        _write_build_inputs(tmp_path)
        (tmp_path / "cloud-prod.toml").write_text(manifest_text)
        source, revision = str(tmp_path), None
    else:
        source, revision = "https://github.com/example/project", "a" * 40

        def github_file(repository: str, *, revision: str, path: str) -> str:
            assert (repository, revision, path) == (source, "a" * 40, "cloud-prod.toml")
            return manifest_text

        def root_manifest(repository: str, *, revision: str, path: str) -> None:
            assert (repository, revision, path) == (source, "a" * 40, "cayu-cloud.toml")

        monkeypatch.setattr(cloud_project, "_github_file", github_file)
        monkeypatch.setattr(cloud_project, "_optional_github_file", root_manifest)

    project = cloud_project.resolve_project(
        source, manifest_path=Path("cloud-prod.toml"), revision=revision
    )
    assert project.manifest.local_files == ()


@pytest.mark.parametrize("manifest_path", [None, Path("cayu-cloud.toml")])
def test_cloud_repository_accepts_storage_acknowledgements_in_root_manifest(
    manifest_path: Path | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def github_file(repository: str, *, revision: str, path: str) -> str:
        assert (repository, revision, path) == (
            "https://github.com/example/project",
            "a" * 40,
            "cayu-cloud.toml",
        )
        return (
            _STORAGE_MANIFEST
            + '[storage]\nlocal_files = [{ path = "/data/cache/*.sqlite", reason = "Cache" }]\n'
        )

    monkeypatch.setattr(cloud_project, "_github_file", github_file)
    project = cloud_project.resolve_project(
        "https://github.com/example/project", manifest_path=manifest_path, revision="a" * 40
    )
    assert project.manifest.local_files == (
        cloud_project.CloudLocalFile(path="/data/cache/*.sqlite", reason="Cache"),
    )


def test_cloud_local_source_rejects_storage_acknowledgements_in_symlinked_manifest(
    tmp_path: Path,
) -> None:
    (tmp_path / "cloud-prod.toml").write_text(
        _STORAGE_MANIFEST
        + '[storage]\nlocal_files = [{ path = "/data/cache/*.sqlite", reason = "Cache" }]\n'
    )
    (tmp_path / "cayu-cloud.toml").symlink_to("cloud-prod.toml")
    with pytest.raises(CloudApiError, match="cayu-cloud.toml at the deployment root") as raised:
        cloud_project.resolve_project(str(tmp_path), manifest_path=None, revision=None)
    assert raised.value.category == "manifest_invalid"


def test_cloud_wait_observes_exact_release_through_absent_and_old_service() -> None:
    class Client:
        def __init__(self) -> None:
            self.reads = 0
            self.publication_checks = 0

        def request(self, method: str, path: str) -> dict[str, object]:
            if path == "/v1/applications/ready-agent/deployments/dep-new":
                self.publication_checks += 1
                return {"id": "dep-new", "status": "promoted", "publication_error": None}
            assert method == "GET" and path.endswith("/service")
            self.reads += 1
            if self.reads == 1:
                raise CloudApiError("not_found", "not published", status_code=404)
            if self.reads == 2:
                return {"deployment_id": "dep-old", "status": "running", "issues": []}
            if self.reads == 3:
                return {
                    "deployment_id": "dep-new",
                    "status": "starting",
                    "issues": [{"code": "web_not_ready", "severity": "warning"}],
                }
            return {"deployment_id": "dep-new", "status": "running", "issues": []}

    client = Client()
    result = cloud_cli._wait_for_service(
        client,
        application_id="ready-agent",
        initial=None,
        expected_deployment_id="dep-new",
        poll_seconds=0.01,
        wait_seconds=10,
        sleep=lambda _: None,
        monotonic=lambda: 0,
    )
    assert result["deployment_id"] == "dep-new"
    assert client.reads == 4
    # Only while the promoted release is not yet the service's release.
    assert client.publication_checks == 3


def test_cloud_wait_reports_readiness_failure_for_current_release_only() -> None:
    issue = {
        "code": "process_start_failed",
        "severity": "error",
        "process": "web",
        "failure_count": 3,
        "message": "The Agent web process failed readiness.",
        "hint": "Check the web logs and startup recovery.",
    }

    class Client:
        def request(self, method: str, path: str) -> dict[str, object]:
            if path.endswith("/deployments/dep-new"):
                return {"id": "dep-new", "status": "promoted"}
            assert method == "GET" and path.endswith("/service")
            return {"deployment_id": "dep-new", "status": "degraded", "issues": [issue]}

    with pytest.raises(CloudApiError, match="startup recovery") as raised:
        cloud_cli._wait_for_service(
            Client(),
            application_id="ready-agent",
            initial={
                "deployment_id": "dep-old",
                "status": "degraded",
                "issues": [{"message": "old failure"}],
            },
            expected_deployment_id="dep-new",
            poll_seconds=0.01,
            wait_seconds=10,
            sleep=lambda _: None,
            monotonic=lambda: 0,
        )
    assert raised.value.issues == [issue]


def test_cloud_wait_reports_a_publication_failure_instead_of_timing_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Client:
        def request(self, method: str, path: str) -> dict[str, object]:
            assert method == "GET"
            if path.endswith("/service"):
                return {"deployment_id": "dep-old", "status": "running", "issues": []}
            assert path == "/v1/applications/ready-agent/deployments/dep-new"
            return {
                "id": "dep-new",
                "status": "promoted",
                "publication_error": {
                    "code": "database_migration_failed",
                    "detail": "`cayu storage migrate` exited with code 1.",
                    "hint": "Read the migration output in the release logs.",
                    "message": "The database migration failed.",
                },
            }

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            Client(),
            application_id="ready-agent",
            initial=None,
            expected_deployment_id="dep-new",
            poll_seconds=0.01,
            wait_seconds=600,
            sleep=lambda _: None,
            monotonic=lambda: 0,
        )

    assert cloud_cli._cloud_failure(raised.value) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "service_publication_failed"
    assert error["message"] == (
        "The database migration failed. `cayu storage migrate` exited with code 1. "
        "Read the migration output in the release logs. Deploying the same source again "
        "with `cayu cloud deploy` retries it."
    )
    assert error["publication_error"]["code"] == "database_migration_failed"


def test_cloud_wait_tolerates_a_bounded_run_of_transient_api_failures() -> None:
    class Client:
        def __init__(self, failures: list[CloudApiError]) -> None:
            self.failures = failures
            self.reads = 0

        def request(self, method: str, path: str) -> dict[str, object]:
            assert method == "GET" and path.endswith("/service")
            self.reads += 1
            if self.failures:
                raise self.failures.pop(0)
            return {"deployment_id": "dep-new", "status": "running", "issues": []}

    def wait(client: Client) -> dict[str, object]:
        return cloud_cli._wait_for_service(
            client,
            application_id="ready-agent",
            initial={"deployment_id": "dep-new", "status": "starting", "issues": []},
            expected_deployment_id="dep-new",
            poll_seconds=0.01,
            wait_seconds=600,
            sleep=lambda _: None,
            monotonic=lambda: 0,
        )

    def http(status_code: int) -> CloudApiError:
        return CloudApiError(
            "api_request_rejected",
            f"Cayu Cloud API returned HTTP {status_code}.",
            status_code=status_code,
        )

    transient = [http(500), http(502), CloudApiError("api_unavailable", "down"), http(503)]
    client = Client(transient)
    assert wait(client)["status"] == "running"
    assert client.reads == 5

    with pytest.raises(CloudApiError, match="HTTP 500"):
        wait(Client([http(500)] * 6))
    with pytest.raises(CloudApiError, match="HTTP 403"):
        wait(Client([http(403)]))


def test_cloud_deploy_wait_rides_out_a_bounded_run_of_transient_api_failures() -> None:
    # The Release keeps building in Cloud: one lost poll must not report the deploy failed.
    class Client:
        def __init__(self, failures: list[CloudApiError]) -> None:
            self.failures = failures
            self.reads = 0

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            del kwargs
            assert (method, path) == ("GET", "/v1/applications/ready-agent/deployments/dep-new")
            self.reads += 1
            if self.failures:
                raise self.failures.pop(0)
            return {"id": "dep-new", "status": "promoted"}

    def wait(client: Client, *, monotonic: Callable[[], float] = lambda: 0.0) -> object:
        return cloud_cli._wait_for_deployment(
            client,
            application_id="ready-agent",
            deployment_id="dep-new",
            poll_seconds=0.01,
            wait_seconds=600.0,
            sleep=lambda _: None,
            monotonic=monotonic,
        )

    def http(status_code: int) -> CloudApiError:
        return CloudApiError(
            "api_request_rejected",
            f"Cayu Cloud API returned HTTP {status_code}.",
            status_code=status_code,
        )

    unavailable = CloudApiError("api_unavailable", "down", transport_error="read_timeout")
    client = Client([unavailable, http(502), http(503)])
    assert wait(client) == {"id": "dep-new", "status": "promoted"}
    assert client.reads == 4

    with pytest.raises(CloudApiError, match="HTTP 502"):
        wait(Client([http(502)] * 6))
    with pytest.raises(CloudApiError, match="HTTP 403"):
        wait(Client([http(403)]))
    # Past the wait's deadline a transient failure is reported, not waited out.
    clock = iter([0.0, 601.0])
    with pytest.raises(CloudApiError, match="down"):
        wait(Client([unavailable]), monotonic=lambda: next(clock))


def test_cloud_api_names_how_a_request_failed_without_its_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private-transport-canary", request=request)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(fail), **kwargs),
    )
    with pytest.raises(CloudApiError) as raised:
        CloudApiClient(api_url="https://cloud.example", api_key="test").request(
            "GET",
            "/v1/applications/ready-agent/deployments/dep-new",
            query={"cursor": "private-query-canary"},
        )

    assert raised.value.category == "api_unavailable"
    assert raised.value.transport_error == "read_timeout"
    assert raised.value.request == "GET /v1/applications/ready-agent/deployments/dep-new"
    assert str(raised.value) == (
        "Cayu Cloud API is unavailable "
        "(read timeout on GET /v1/applications/ready-agent/deployments/dep-new)."
    )
    assert cloud_cli._cloud_failure(raised.value) == 2
    output = capsys.readouterr().out
    assert "canary" not in output
    error = json.loads(output)["error"]
    assert error["transport_error"] == "read_timeout"
    assert error["request"] == "GET /v1/applications/ready-agent/deployments/dep-new"


@pytest.mark.parametrize(
    ("failure", "name"),
    [
        (httpx.ConnectTimeout, "connect_timeout"),
        (httpx.ReadTimeout, "read_timeout"),
        (httpx.WriteTimeout, "write_timeout"),
        (httpx.PoolTimeout, "pool_timeout"),
        (httpx.ConnectError, "connect_failed"),
        (httpx.RemoteProtocolError, "connection_closed"),
        (httpx.ReadError, "read_failed"),
        (httpx.WriteError, "write_failed"),
        (httpx.UnsupportedProtocol, "request_failed"),
    ],
)
def test_cloud_api_transport_error_names(failure: type[httpx.RequestError], name: str) -> None:
    from cayu.cli._cloud_api import _transport_error

    assert _transport_error(failure("x")) == name


class _ArchiveClient:
    """Records archive requests; the archive completes after `pending` status reads."""

    def __init__(self, *, pending: int = 1, archived: bool = True) -> None:
        self.pending = pending
        self.archived = archived
        self.requests: list[tuple[str, str, dict[str, object]]] = []

    def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
        self.requests.append((method, path, kwargs))
        if path == "/v1/applications":
            return {"items": [{"id": "my-agent", "name": "My agent"}]}
        if path == "/v1/applications/my-agent":
            return {"id": "my-agent", "lifecycle": "archiving", "revision": 4}
        if not path.endswith("/archive"):
            raise AssertionError(f"unexpected Cloud request: {method} {path}")
        if not self.archived:
            raise CloudApiError("api_request_rejected", "HTTP 404.", status_code=404)
        status = "completed" if method == "GET" and self.pending == 0 else "in_progress"
        if method == "GET":
            self.pending -= 1
        return {
            "id": "arch_1",
            "status": status,
            "blockers": [{"code": "services_stopping", "message": "Stopping."}],
        }


def _archive_arguments(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "application": "my-agent",
        "application_command": "archive",
        "expected_revision": 3,
        "idempotency_key": None,
        "no_wait": False,
        "poll_seconds": 1.0,
        "wait_seconds": 10.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_applications_archive_replays_one_decision_and_waits_for_retirement() -> None:
    client = _ArchiveClient(pending=1)
    clock = iter((0.0, 1.0, 2.0))

    result = cloud_cli._applications(
        _archive_arguments(),
        client=client,
        sleep=lambda _: None,
        monotonic=lambda: next(clock),
    )

    assert result == {
        "operation": "applications.archive",
        "result": {
            "id": "arch_1",
            "status": "completed",
            "blockers": [{"code": "services_stopping", "message": "Stopping."}],
        },
    }
    assert client.requests[0] == (
        "POST",
        "/v1/applications/my-agent/archive",
        {
            "payload": {"expected_application_revision": 3},
            "idempotency_key": "archive:my-agent:3",
        },
    )
    assert [request[0] for request in client.requests[1:]] == ["GET", "GET"]


def test_applications_archive_timeout_reports_the_cloud_owned_operation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = iter((0.0, 10.0))
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._applications(
            _archive_arguments(wait_seconds=1.0),
            client=_ArchiveClient(pending=5),
            sleep=lambda _: None,
            monotonic=lambda: next(clock),
        )

    assert cloud_cli._cloud_failure(raised.value) == 2
    assert json.loads(capsys.readouterr().out)["error"] == {
        "application": "my-agent",
        "blockers": [{"code": "services_stopping", "message": "Stopping."}],
        "category": "archive_still_running",
        "commands": {"status": "cayu cloud applications archive-status my-agent"},
        "message": "Cayu Cloud is still archiving this Agent; it continues without the CLI.",
        "status": "in_progress",
    }


def test_applications_archive_status_reports_an_unarchived_agent() -> None:
    result = cloud_cli._applications(
        SimpleNamespace(application="my-agent", application_command="archive-status"),
        client=_ArchiveClient(archived=False),
    )

    assert result == {
        "operation": "applications.archive-status",
        "result": {
            "application": {"id": "my-agent", "lifecycle": "archiving", "revision": 4},
            "archive": None,
        },
    }


def test_application_lists_filter_lifecycle_and_resolution_includes_archived() -> None:
    client = _ArchiveClient()

    cloud_cli._applications(
        SimpleNamespace(application_command="list", lifecycle="archived"), client=client
    )
    cloud_cli._applications(
        SimpleNamespace(application_command="list", lifecycle="active"), client=client
    )
    resolved = cloud_cli._application_id(client, "my-agent")

    assert resolved == "my-agent"
    assert [request[2] for request in client.requests] == [
        {"query": {"lifecycle": "archived"}},
        {"query": None},
        {"query": {"lifecycle": "all"}},
    ]


class _ActiveArchiveClient(_ArchiveClient):
    """An Agent that is still active at revision 7 when the CLI reads it."""

    def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
        if path == "/v1/applications/my-agent":
            self.requests.append((method, path, kwargs))
            return {"id": "my-agent", "lifecycle": "active", "revision": 7}
        return super().request(method, path, **kwargs)


class _Terminal(io.StringIO):
    def __init__(self, answer: str, *, tty: bool = True) -> None:
        super().__init__(answer)
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


def _archive_asking(answer: str, *, tty: bool = True, monkeypatch: pytest.MonkeyPatch) -> Any:
    client = _ActiveArchiveClient(pending=0)
    monkeypatch.setattr(sys, "stdin", _Terminal(answer, tty=tty))
    return client, lambda: cloud_cli._applications(
        _archive_arguments(expected_revision=None),
        client=client,
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )


def test_applications_archive_asks_for_the_slug_and_archives_the_revision_it_showed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client, archive = _archive_asking("my-agent\n", monkeypatch=monkeypatch)

    result = archive()

    assert result["result"]["status"] == "completed"
    assert client.requests[1] == (
        "POST",
        "/v1/applications/my-agent/archive",
        {
            "payload": {"expected_application_revision": 7},
            "idempotency_key": "archive:my-agent:7",
        },
    )
    shown = capsys.readouterr()
    assert shown.out == ""
    assert "Archive Agent my-agent (revision 7)?" in shown.err
    assert "cayu cloud applications export my-agent" in shown.err


@pytest.mark.parametrize(
    ("answer", "tty", "category"),
    [
        ("yes\n", True, "confirmation_refused"),
        ("", True, "confirmation_refused"),
        ("my-agent\n", False, "confirmation_required"),
    ],
)
def test_applications_archive_without_a_revision_archives_nothing_unconfirmed(
    monkeypatch: pytest.MonkeyPatch, answer: str, tty: bool, category: str
) -> None:
    client, archive = _archive_asking(answer, tty=tty, monkeypatch=monkeypatch)

    with pytest.raises(cloud_cli.CloudCommandError) as raised:
        archive()

    assert raised.value.category == category
    assert "Nothing was archived." in str(raised.value)
    if not tty:
        assert "--expected-revision 7" in str(raised.value)
    assert [request[0] for request in client.requests] == ["GET"]


def test_applications_archive_without_a_revision_refuses_an_archiving_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _ArchiveClient()
    monkeypatch.setattr(sys, "stdin", _Terminal("my-agent\n"))

    with pytest.raises(cloud_cli.CloudCommandError, match="archive-status my-agent"):
        cloud_cli._applications(_archive_arguments(expected_revision=None), client=client)

    assert [request[0] for request in client.requests] == ["GET"]


def test_applications_archive_parses_without_a_revision() -> None:
    parsed = cloud_cli._build_parser().parse_args(["applications", "archive", "my-agent"])

    assert parsed.expected_revision is None


def test_applications_archive_requires_an_exact_slug() -> None:
    # A display name is not an Agent identity: archive never resolves one.
    with pytest.raises(cloud_cli.CloudCommandError):
        cloud_cli._build_parser().parse_args(
            ["applications", "archive", "My agent", "--expected-revision", "3"]
        )


def test_applications_archive_wait_tolerates_a_brief_api_outage() -> None:
    class FlakyArchiveClient(_ArchiveClient):
        def __init__(self, failures: list[CloudApiError]) -> None:
            super().__init__(pending=1)
            self.failures = failures

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            if method == "GET" and self.failures:
                self.requests.append((method, path, kwargs))
                raise self.failures.pop(0)
            return super().request(method, path, **kwargs)

    def unavailable(status_code: int) -> CloudApiError:
        return CloudApiError("api_request_rejected", "HTTP.", status_code=status_code)

    def archive(client: _ArchiveClient) -> dict[str, object]:
        return cloud_cli._applications(
            _archive_arguments(wait_seconds=600.0),
            client=client,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )

    recovered = archive(
        FlakyArchiveClient([unavailable(503), CloudApiError("api_unavailable", "")])
    )
    assert recovered["result"]["status"] == "completed"

    with pytest.raises(CloudApiError, match="HTTP"):
        archive(FlakyArchiveClient([unavailable(503)] * 6))
    with pytest.raises(CloudApiError) as refused:
        archive(FlakyArchiveClient([unavailable(403)]))
    assert refused.value.status_code == 403


def test_archived_service_is_readable_and_never_waited_on() -> None:
    archived = {"deployment_id": "dep-1", "status": "archived", "issues": []}

    assert cloud_cli._service_status(archived) == "archived"
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            _ArchiveClient(),
            application_id="my-agent",
            initial=archived,
            poll_seconds=0.01,
            wait_seconds=600,
            sleep=lambda _: None,
            monotonic=lambda: 0,
        )
    assert raised.value.code == "application_archived"


def test_source_retry_lookup_pages_the_retry_family_through_query_parameters() -> None:
    original = {
        "id": "dep-1",
        "version": "1.0.0",
        "manifest_digest": "sha256:a",
        "policy_version": "cayu-egress-v1",
        "created_at": "2026-10-01T10:00:00Z",
        "status": "failed",
    }
    retry = {
        **original,
        "id": "dep-2",
        "version": "1.0.0-retry-1",
        "created_at": "2026-10-01T11:00:00Z",
    }

    class PagedClient:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict[str, object]]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            self.requests.append((method, path, kwargs))
            if kwargs.get("query") == {"limit": "100"}:
                return {"items": [original], "next_cursor": "page-2"}
            return {"items": [retry], "next_cursor": None}

    client = PagedClient()

    latest = cloud_cli._latest_source_retry(client, "research-agent", original)

    assert latest == retry
    assert client.requests == [
        ("GET", "/v1/applications/research-agent/deployments", {"query": {"limit": "100"}}),
        (
            "GET",
            "/v1/applications/research-agent/deployments",
            {"query": {"limit": "100", "cursor": "page-2"}},
        ),
    ]


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (403, "organization_admin_required"),
        (409, "application_archived"),
        (409, "application_revision_stale"),
        (409, "idempotency_conflict"),
        (503, "organization_directory_unavailable"),
    ],
)
def test_documented_archive_codes_reach_the_error_envelope(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    status_code: int,
    code: str,
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            payload = json.dumps(
                {"detail": {"code": code, "message": "server-controlled customer-secret-material"}}
            ).encode()
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_key_file = tmp_path / "api-key"
        api_key_file.write_text("customer-secret-material\n")
        context_path = tmp_path / "cloud-context.json"
        _write_ready_context(
            context_path,
            api_key_file=api_key_file,
            api_url=f"http://127.0.0.1:{server.server_port}",
        )

        assert main(["cloud", "--context", str(context_path), "applications", "list"]) == 2
        rendered = capsys.readouterr().out
    finally:
        server.shutdown()
        thread.join()

    error = json.loads(rendered)["error"]
    assert (error["category"], error["code"]) == ("api_request_rejected", code)
    assert "customer-secret-material" not in rendered


def test_an_exact_slug_resolves_its_agent_before_display_name_matches() -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            return {
                "items": [
                    {"id": "my-agent", "name": "My Agent 2", "lifecycle": "active"},
                    # Archived Agents keep their names; this one slugifies to the new slug.
                    {"id": "my-agent-v1", "name": "My Agent", "lifecycle": "archived"},
                    {"id": "support-bot", "name": "Helper", "lifecycle": "active"},
                    {"id": "helper-two", "name": "Helper", "lifecycle": "archived"},
                ]
            }

    assert cloud_cli._application_id(Client(), "my-agent") == "my-agent"
    assert cloud_cli._application_id(Client(), "my-agent-v1") == "my-agent-v1"
    with pytest.raises(CloudApiError) as ambiguous:
        cloud_cli._application_id(Client(), "Helper")
    assert ambiguous.value.category == "application_ambiguous"


def test_the_id_an_agent_reads_from_its_environment_names_it_in_application() -> None:
    # Cloud gives an Agent its id as CAYU_CLOUD_APPLICATION_ID; that is the `application` slug
    # of its cayu-cloud.toml, so an app can print `--application $CAYU_CLOUD_APPLICATION_ID`
    # however its display name was written.
    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            return {"items": [{"id": "acme-reference-desk", "name": "Acme Reference Desk"}]}

    assert cloud_cli._application_id(Client(), "acme-reference-desk") == "acme-reference-desk"
    assert cloud_cli._application_id(Client(), "Acme Reference Desk") == "acme-reference-desk"


def test_deploy_to_an_archived_slug_reports_the_archived_code() -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            self.requests.append((method, path))
            if method == "GET":
                # Archived Agents leave the default list; Cloud keeps their slug reserved.
                return {"items": []}
            raise CloudApiError(
                "api_request_rejected",
                "Cayu Cloud API returned HTTP 409.",
                status_code=409,
                code="application_archived",
            )

    client = Client()
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._resolve_application(client, reference="my-agent", name="My agent")

    assert raised.value.code == "application_archived"
    assert client.requests == [
        ("GET", "/v1/applications"),
        ("PUT", "/v1/applications/my-agent"),
    ]


def test_a_deploy_wait_ends_at_once_when_archive_retires_the_service() -> None:
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            _ArchiveClient(),
            application_id="my-agent",
            initial={"deployment_id": "dep-old", "status": "archived", "issues": []},
            expected_deployment_id="dep-new",
            poll_seconds=0.01,
            wait_seconds=600,
            sleep=lambda _: None,
            monotonic=lambda: 0.0,
        )
    assert raised.value.code == "application_archived"


def test_deployment_logs_page_through_query_parameters() -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict[str, object]]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            self.requests.append((method, path, kwargs))
            if path == "/v1/applications":
                return {"items": [{"id": "research-agent", "name": "Research"}]}
            return {"diagnostics": [], "next_diagnostic_offset": None}

    client = Client()
    arguments = SimpleNamespace(
        application="research-agent",
        deployment_command="logs",
        deployment_id="dep_one",
        diagnostic_offset=40,
        diagnostic_limit=20,
    )

    cloud_cli._deployment(arguments, client=client)

    assert client.requests[-1] == (
        "GET",
        "/v1/applications/research-agent/deployments/dep_one/logs",
        {"query": {"diagnostic_offset": "40", "diagnostic_limit": "20"}},
    )


@pytest.mark.parametrize(
    "command",
    [
        ["deploy", "."],
        ["deployment", "retry", "dep_one", "--application", "research-agent"],
    ],
)
@pytest.mark.parametrize("value", ["0", "-1", "abc", "1.5", "+5", "0115", "1000001", ""])
def test_cloud_acknowledge_breaking_rejects_invalid_revisions_before_authentication(
    command: list[str],
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected_client(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("an invalid acknowledgement reached Cloud authentication")

    monkeypatch.setattr(cloud_cli, "_cloud_client", unexpected_client)

    assert main(["cloud", *command, f"--acknowledge-breaking={value}"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "invalid_input"
    assert "--acknowledge-breaking" in error["message"]


def test_cloud_acknowledge_breaking_accepts_cloud_bounds_and_limits_the_count(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parsed = cloud_cli._build_parser().parse_args(
        [
            "deploy",
            ".",
            *("--acknowledge-breaking", "1000000", "--acknowledge-breaking", "1"),
            *("--acknowledge-breaking", "115", "--acknowledge-breaking", "115"),
        ]
    )
    assert cloud_cli._acknowledged_revisions(parsed) == (1, 115, 1_000_000)
    assert cloud_cli._acknowledged_revisions(cloud_cli._build_parser().parse_args(["deploy"])) == ()

    def unexpected_client(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("an invalid acknowledgement reached Cloud authentication")

    monkeypatch.setattr(cloud_cli, "_cloud_client", unexpected_client)
    flags = [
        item for revision in range(1, 34) for item in ("--acknowledge-breaking", str(revision))
    ]
    assert main(["cloud", "deploy", ".", *flags]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error == {
        "category": "invalid_input",
        "message": "At most 32 distinct --acknowledge-breaking revisions can be given.",
    }


_DEPLOYMENT = "dep_0123456789abcdef0123456789abcdef"

_STORAGE_PUBLICATION_ERRORS = {
    "storage_breaking_acknowledgement_required": {
        "code": "storage_breaking_acknowledgement_required",
        "detail": (
            "Publishing this release migrates the Agent database from Cayu storage revision "
            "114 to 115 across breaking revision 115, and the release does not acknowledge "
            "115. Nothing was stopped or migrated; the previous release keeps serving."
        ),
        "hint": (
            "A breaking migration stops the previous release until this one starts, and "
            "releases built with the older Cayu can't be rolled back to afterwards. To "
            f'proceed, retry release {_DEPLOYMENT} with {{"acknowledge_breaking": [115]}} '
            f"(`cayu-cloud-operator deployment retry {_DEPLOYMENT} --application ready-agent "
            "--acknowledge-breaking 115`), or deploy again with that field. The database "
            "keeps a point-in-time backup."
        ),
        "message": (
            "The release crosses a breaking Cayu storage revision that it does not acknowledge."
        ),
    },
    "storage_newer_than_release": {
        "code": "storage_newer_than_release",
        "detail": (
            "The Agent database is at Cayu storage revision 115, past revision 114, the newest "
            "this release's Cayu supports, so this release can't open it. A release can't be "
            "rolled back to across a storage migration boundary."
        ),
        "hint": (
            "Deploy or roll back to a release built with a Cayu that supports the current "
            "storage revision. The running service was not changed."
        ),
        "message": "The release's Cayu can't open the Agent's current database.",
    },
    "storage_writers_not_stopped": {
        "code": "storage_writers_not_stopped",
        "detail": (
            "The running release did not stop within 300 seconds, so the breaking storage "
            "migration did not start. The previous release was restarted."
        ),
        "hint": (
            "Check the Agent's web, worker and scheduled task logs for a process that ignores "
            "SIGTERM, then retry the deployment. The database was not changed."
        ),
        "message": "The previous release did not stop for the breaking storage migration.",
    },
    "storage_migration_state_unknown": {
        "code": "storage_migration_state_unknown",
        "detail": (
            "`cayu storage migrate` exited with code 1. The database was at revision 114 "
            "before the migration and its status now could not be read, so Cloud can't "
            "confirm it is unchanged and left the previous release stopped rather than start "
            "it against it."
        ),
        "hint": (
            "Retry this release: its migration resumes with the same backup reference and "
            "acknowledgement and starts the release when it completes. Inspect the store with "
            "`cayu storage status` first if the failure repeats; do not start the previous "
            "release against it. The database's point-in-time backup is retained."
        ),
        "message": ("The breaking storage migration failed and the database state is unconfirmed."),
    },
}


class _PublicationClient:
    """An Agent still serving its old release while `_DEPLOYMENT` reports a publication error."""

    def __init__(self, publication_error: dict[str, str]) -> None:
        self.publication_error = publication_error
        self.requests: list[tuple[str, str, dict[str, object]]] = []

    def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
        self.requests.append((method, path, kwargs))
        if path == "/v1/applications":
            return {"items": [{"id": "ready-agent", "name": "Ready Agent", "revision": 3}]}
        if path == "/v1/applications/ready-agent":
            return {"id": "ready-agent", "revision": 3}
        if path.endswith("/rollback"):
            return {"id": "ready-agent", "current_deployment_id": _DEPLOYMENT}
        if path.endswith("/service"):
            return {"deployment_id": "dep_newer", "status": "running", "issues": []}
        assert (method, path) == ("GET", f"/v1/applications/ready-agent/deployments/{_DEPLOYMENT}")
        return {
            "id": _DEPLOYMENT,
            "status": "promoted",
            "publication_error": self.publication_error,
        }


def _publication_failure_envelope(
    raised: pytest.ExceptionInfo[CloudApiError], capsys: pytest.CaptureFixture[str]
) -> dict[str, object]:
    assert cloud_cli._cloud_failure(raised.value) == 2
    return json.loads(capsys.readouterr().out)["error"]


# A refused publication says that a deploy of the same source retries it.
_REDEPLOY_RETRIES = " Deploying the same source again with `cayu cloud deploy` retries it."


@pytest.mark.parametrize("code", sorted(_STORAGE_PUBLICATION_ERRORS))
def test_cloud_deploy_wait_renders_breaking_storage_publication_failures(
    code: str, capsys: pytest.CaptureFixture[str]
) -> None:
    publication_error = _STORAGE_PUBLICATION_ERRORS[code]
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            _PublicationClient(publication_error),
            application_id="ready-agent",
            initial=None,
            expected_deployment_id=_DEPLOYMENT,
            poll_seconds=0.01,
            recovery_arguments=("--context", "/private/cloud.json"),
            wait_seconds=600,
            sleep=lambda _: None,
            monotonic=lambda: 0,
        )

    error = _publication_failure_envelope(raised, capsys)
    assert error["category"] == "service_publication_failed"
    assert error["code"] == code
    assert error["publication_error"] == publication_error
    assert error["application"] == "ready-agent"
    assert error["deployment_id"] == _DEPLOYMENT
    message = str(error["message"])
    assert message.startswith(f"{publication_error['message']} {publication_error['detail']} ")
    base = f"cayu cloud --context /private/cloud.json deployment %s {_DEPLOYMENT} --application ready-agent"
    commands = error["commands"]
    assert isinstance(commands, dict)
    assert commands["status"] == base % "status"
    assert commands["timeline"] == base % "timeline"
    if code == "storage_breaking_acknowledgement_required":
        retry = base % "retry" + " --acknowledge-breaking 115"
        assert commands["retry"] == retry
        assert error["acknowledge_breaking"] == [115]
        assert "cayu-cloud-operator" not in message
        assert "stops the previous release" in message
        assert "can't be rolled back to afterwards" in message
        assert f"run `{retry}`" in message
        assert "run `cayu cloud deploy` again with `--acknowledge-breaking 115`" in message
    else:
        # The deploy step keeps the command's context, as the other steps do.
        assert message.endswith(
            f"{publication_error['hint']} Deploying the same source again with "
            "`cayu cloud --context /private/cloud.json deploy` retries it."
        )
        assert "acknowledge_breaking" not in error
        if code == "storage_newer_than_release":
            assert "retry" not in commands
        else:
            assert commands["retry"] == base % "retry"


def test_cloud_acknowledgement_refusal_without_parseable_revisions_keeps_cloud_hint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    publication_error = {
        **_STORAGE_PUBLICATION_ERRORS["storage_breaking_acknowledgement_required"],
        "hint": "Acknowledge the breaking revisions and retry the release.",
    }
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            _PublicationClient(publication_error),
            application_id="ready-agent",
            initial=None,
            expected_deployment_id=_DEPLOYMENT,
            poll_seconds=0.01,
            wait_seconds=600,
            sleep=lambda _: None,
            monotonic=lambda: 0,
        )

    error = _publication_failure_envelope(raised, capsys)
    assert error["code"] == "storage_breaking_acknowledgement_required"
    assert str(error["message"]).endswith(f"{publication_error['hint']}{_REDEPLOY_RETRIES}")
    assert "retry" not in error["commands"]


@pytest.mark.parametrize(
    "refusal",
    [
        _STORAGE_PUBLICATION_ERRORS["storage_breaking_acknowledgement_required"],
        _STORAGE_PUBLICATION_ERRORS["storage_writers_not_stopped"],
        {
            "acknowledge_sessions": ["s-input"],
            "code": "unfinished_sessions",
            "detail": "1 session is waiting for input.",
            "hint": "Answer the session, then retry.",
            "message": "The Agent has unfinished sessions.",
        },
    ],
    ids=lambda refusal: refusal["code"],
)
def test_a_refusal_cloud_says_no_retry_can_pass_suggests_none(
    refusal: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    # As Cloud reports any refusal of a candidate that has since expired.
    hint = "The candidate expired, so it can't be published. Stage a new candidate."
    publication_error = {**refusal, "hint": hint, "retryable": False}
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._wait_for_service(
            _PublicationClient(publication_error),
            application_id="ready-agent",
            initial=None,
            expected_deployment_id=_DEPLOYMENT,
            poll_seconds=0.01,
            wait_seconds=600,
            sleep=lambda _: None,
            monotonic=lambda: 0,
        )

    error = _publication_failure_envelope(raised, capsys)
    assert error["code"] == refusal["code"]
    assert error["message"] == f"{refusal['message']} {refusal['detail']} {hint}"
    assert set(error["commands"]) == {"status", "timeline"}
    assert "acknowledge_breaking" not in error and "acknowledge_sessions" not in error
    assert error["publication_error"]["retryable"] is False


def test_cloud_deployment_wait_reports_a_refused_publication(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _PublicationClient(
        _STORAGE_PUBLICATION_ERRORS["storage_breaking_acknowledgement_required"]
    )
    arguments = cloud_cli._build_parser().parse_args(
        ["deployment", "wait", _DEPLOYMENT, "--application", "ready-agent"]
    )
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._deployment(arguments, client=client)

    error = _publication_failure_envelope(raised, capsys)
    assert error["code"] == "storage_breaking_acknowledgement_required"
    assert error["commands"]["retry"] == (
        f"cayu cloud deployment retry {_DEPLOYMENT} --application ready-agent "
        "--acknowledge-breaking 115"
    )


def test_cloud_rollback_wait_reports_a_release_older_than_the_database(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _PublicationClient(_STORAGE_PUBLICATION_ERRORS["storage_newer_than_release"])
    arguments = cloud_cli._build_parser().parse_args(
        ["rollback", _DEPLOYMENT, "--application", "ready-agent", "--wait"]
    )
    with pytest.raises(CloudApiError) as raised:
        cloud_cli._rollback(arguments, client=client)

    error = _publication_failure_envelope(raised, capsys)
    assert error["code"] == "storage_newer_than_release"
    assert "retry" not in error["commands"]
    assert ("PUT", "/v1/applications/ready-agent/service", {}) in client.requests

    # Without --wait, rollback returns once Cloud accepts the selection, as before.
    quiet = _PublicationClient(_STORAGE_PUBLICATION_ERRORS["storage_newer_than_release"])
    result = cloud_cli._rollback(
        cloud_cli._build_parser().parse_args(
            ["rollback", _DEPLOYMENT, "--application", "ready-agent"]
        ),
        client=quiet,
    )
    assert result["operation"] == "rollback"
    # One target read checks the saved review risk. There is no service polling.
    assert sum(path.endswith(_DEPLOYMENT) for _, path, _ in quiet.requests) == 1


@pytest.mark.parametrize("code", sorted(_STORAGE_PUBLICATION_ERRORS))
def test_cloud_timeline_keeps_breaking_storage_failures(code: str) -> None:
    publication_error = _STORAGE_PUBLICATION_ERRORS[code]
    failure = {
        "schema_version": 1,
        **publication_error,
        "phase": "database_migrated",
        "automatic_retryable": False,
        "attempt": 1,
        "diagnostic_ref": "database_migrated:attempt-1",
        "diagnostic": {
            "status": "unavailable",
            "stage": "database_migration",
            "reason": "not_applicable",
            "exit_code": None,
            "excerpt": "",
            "truncated": False,
        },
    }
    result = cloud_cli._validated_deployment_diagnostics({"failure": failure, "items": []})
    assert result["failure"] == failure


@pytest.mark.parametrize("wrapper", ["compass", "settings", "retry"])
def test_cloud_error_wrappers_preserve_transport_diagnostics(wrapper, capsys):
    from cayu.cli._cloud_compass import CompassWriteError
    from cayu.cli._cloud_settings import CloudSettingsError

    cause = CloudApiError(
        "api_unavailable",
        "Cloud request timed out.",
        transport_error="read_timeout",
        request="POST /v1/example",
    )
    if wrapper == "compass":
        error = CompassWriteError(cause, idempotency_key="operation")
    elif wrapper == "settings":
        error = CloudSettingsError(cause, str(cause), {"operation_id": "operation"})
    else:
        error = cloud_cli._CloudRetrySubmissionError(
            cause, deployment_id="deployment", retry_key="operation"
        )
    assert cloud_cli._cloud_failure(error) == 2
    detail = json.loads(capsys.readouterr().out)["error"]
    assert detail["transport_error"] == "read_timeout"
    assert detail["request"] == "POST /v1/example"


@pytest.mark.parametrize(
    "arguments",
    [
        ["admin", "--help"],
        ["platform"],
        ["access-requests", "submit", "--name", "Ada", "--email", "a@example.com"],
    ],
)
def test_the_install_s_own_commands_are_not_in_cayu_cloud(
    capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    assert main(["cloud", *arguments]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "invalid_input"
    assert f"invalid choice: '{arguments[0]}'" in error["message"]


def test_cloud_env_eval_scope_uses_the_eval_only_routes_and_keeps_secrets_out_of_argv(
    tmp_path: Path,
) -> None:
    class Client:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict[str, object]]] = []

        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            self.requests.append((method, path, kwargs))
            if path == "/v1/applications":
                return {"items": [{"id": "app_voice", "name": "Voice Agent"}]}
            if method == "GET":
                return {"items": [], "secrets_available": True}
            if method == "DELETE":
                return {"configuration": None, "removed": True}
            name = path.rsplit("/", 1)[1]
            payload = kwargs["payload"]
            assert isinstance(payload, dict)
            return {
                "configuration": {
                    "name": name,
                    "scope": "eval",
                    "secret": payload["secret"],
                    "value": None if payload["secret"] else payload["value"],
                }
            }

    value_file = tmp_path / "sandbox-key.txt"
    value_file.write_text("sandbox-secret-value\n", encoding="utf-8")
    client = Client()
    set_result = cloud_cli._environment(
        SimpleNamespace(
            application="app_voice",
            assignments=["BROKER_KEY"],
            environment_command="set",
            secret=True,
            value_file=[value_file],
            scope="eval",
        ),
        client=client,
    )
    listed = cloud_cli._environment(
        SimpleNamespace(application="app_voice", environment_command="list", scope="eval"),
        client=client,
    )
    unset = cloud_cli._environment(
        SimpleNamespace(
            application="app_voice", environment_command="unset", names=["BROKER_KEY"], scope="eval"
        ),
        client=client,
    )

    calls = [(method, path) for method, path, _ in client.requests if path != "/v1/applications"]
    assert calls == [
        ("PUT", "/v1/applications/app_voice/evaluation-environment/BROKER_KEY"),
        ("GET", "/v1/applications/app_voice/evaluation-environment"),
        ("DELETE", "/v1/applications/app_voice/evaluation-environment/BROKER_KEY"),
    ]
    assert set_result["result"] == {
        "scope": "eval",
        "configuration": [{"name": "BROKER_KEY", "scope": "eval", "secret": True, "value": None}],
    }
    assert listed["result"]["secrets_available"] is True
    assert unset["result"] == {"scope": "eval", "unset": ["BROKER_KEY"], "removed": [True]}
    assert "sandbox-secret-value" not in json.dumps([set_result, listed, unset])


def test_cloud_env_eval_scope_names_what_was_stored_before_a_refusal(tmp_path: Path) -> None:
    from cayu.cli._cloud_api import CloudApiError

    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            if path == "/v1/applications":
                return {"items": [{"id": "app_voice", "name": "Voice Agent"}]}
            name = path.rsplit("/", 1)[1]
            if name == "A_KEY":
                raise CloudApiError(
                    "conflict",
                    "This installation keeps no eval secrets.",
                    code="evaluation_secrets_unsupported",
                )
            return {"configuration": {"name": name, "scope": "eval", "secret": False}}

    value_file = tmp_path / "k.txt"
    value_file.write_text("k\n", encoding="utf-8")
    with pytest.raises(cloud_cli.CloudCommandError) as raised:
        cloud_cli._environment(
            SimpleNamespace(
                application="app_voice",
                assignments=["STUB_URL=https://stub.example", "A_KEY"],
                environment_command="set",
                secret=True,
                value_file=[value_file],
                scope="eval",
            ),
            client=Client(),
        )
    assert raised.value.category == "conflict"
    message = str(raised.value)
    assert "keeps no eval secrets" in message
    assert "A_KEY and the variables after it were not set; STUB_URL already were" in message


def test_cloud_env_scope_is_agent_unless_eval_is_asked() -> None:
    assert main(["cloud", "env", "list", "--application", "a", "--scope", "live"]) == 2


def test_deployment_list_sends_a_large_limit_to_the_listing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[int] = []

    def listing(_client: object, application_id: str, *, limit: int) -> dict[str, Any]:
        asked.append(limit)
        return {"schema_version": 1, "application_id": application_id, "items": []}

    monkeypatch.setattr(cloud_cli, "_cloud_client", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(cloud_cli, "_application_id", lambda _client, name: name)
    monkeypatch.setattr(cloud_cli, "list_releases", listing)

    arguments = ["cloud", "deployment", "list", "--application", "my-agent", "--limit", "5000"]
    assert main([*arguments, "--json"]) == 0
    assert asked == [5000]
    capsys.readouterr()


@pytest.mark.parametrize("acknowledged", [True, False])
def test_retry_of_an_acknowledged_selection_needs_no_new_decision(acknowledged, capsys) -> None:
    writes = []

    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            if path == "/v1/applications":
                return {"items": [{"id": "demo", "name": "Research Agent"}]}
            if method == "GET":
                return {
                    "status": "promoted",
                    "candidate": {"unverified_controls": "a" * 64},
                    "selection_acknowledged": acknowledged,
                }
            writes.append(kwargs.get("payload"))
            return {"id": "candidate", "status": "promoted"}

    args = ["deployment", "retry", "candidate", "--application", "Research Agent"]
    parser = cloud_cli._build_parser()
    if acknowledged:
        cloud_cli._deployment(parser.parse_args(args), client=Client())
        assert writes == [None]
        assert not capsys.readouterr().err
    else:
        with pytest.raises(cloud_cli.CloudCommandError, match="rollback --acknowledge-unverified"):
            cloud_cli._deployment(
                parser.parse_args([*args, "--acknowledge-unverified"]), client=Client()
            )
        assert writes == []
        assert "bypass mandatory review" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["promote", "rollback", "retry"])
@pytest.mark.parametrize("risk", [True, False])
def test_selection_consent_is_explicit_and_bound_to_the_target(action, risk, capsys) -> None:
    writes = []

    class Client:
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, object]:
            if path == "/v1/applications":
                return {"items": [{"id": "demo", "name": "Research Agent"}]}
            if path == "/v1/applications/demo":
                return {"id": "demo", "revision": 7}
            if method == "GET":
                assert path.endswith("/deployments/candidate")
                return {
                    "status": "promoted",
                    "candidate": {"unverified_controls": "a" * 64} if risk else {},
                }
            if method == "POST":
                warning = capsys.readouterr()
                assert warning.out == ""
                assert ("bypass mandatory review" in warning.err) == risk
                assert len(warning.err.splitlines()) == int(risk)
                writes.append(kwargs.get("payload"))
            return {"id": "candidate", "status": "promoted", "revision": 8}

    args = (["rollback"] if action == "rollback" else ["deployment", action]) + [
        "candidate",
        "--application",
        "Research Agent",
    ]
    run = cloud_cli._rollback if action == "rollback" else cloud_cli._deployment
    parser = cloud_cli._build_parser()
    if risk:
        with pytest.raises(cloud_cli.CloudCommandError, match="--acknowledge-unverified"):
            run(parser.parse_args(args), client=Client())
        assert writes == []
        assert "bypass mandatory review" in capsys.readouterr().err
        args.append("--acknowledge-unverified")
    run(parser.parse_args(args), client=Client())
    expected = {} if action == "retry" else {"expected_application_revision": 7}
    if risk:
        expected.update(acknowledge_unverified=True, control_approval="a" * 64)
    assert writes == [expected or None]
