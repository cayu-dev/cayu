"""`cayu check --deploy` reports a `LocalArtifactStore` that `cayu-cloud.toml` would share
between separate containers, whose file locks don't see each other."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from cayu import AgentSpec, CayuApp
from cayu.artifacts import LocalArtifactStore
from cayu.cli import main
from cayu.cli._artifact_store_check import local_artifact_store_findings
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider

_MODULE = "artifact_store_check_app"

_APP = """\
from pathlib import Path

from cayu import AgentSpec, CayuApp
from cayu.artifacts import LocalArtifactStore
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.runtime import ExecutionProfileBehaviorIdentity


def build_app():
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"))
    store = LocalArtifactStore(Path(__file__).parent / "data" / "artifacts", store_id="files")
    app.register_environment(
        Environment(
            EnvironmentSpec(
                name="local",
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="local-env",
                    behavior_version="1",
                    implementation_version="1",
                ),
            ),
            artifact_store=store,
        ),
        default=True,
    )
    return app
"""

_MANIFEST = """\
schema_version = 2
application = "artifact-check"
name = "Artifact Check"
version = "0.1.0"
entrypoint = "python -m app"
capabilities = ["model.generate"]
cpu_millis = 1000
memory_mb = 2048
timeout_seconds = 900
environment = "python"
compatibility = "cayu>=0.1,<1"
policy_version = "cayu-egress-v1"
"""

_WEB = '\n[web]\ncommand = "python -m app"\nport = 8000\n'
_WORKER = '\n[worker]\ncommand = "python -m app worker"\n'
_SCHEDULE = (
    '\n[[schedules]]\nname = "digest"\ncommand = "python -m app digest"\n'
    'expression = "cron(0 8 * * ? *)"\n'
)


@pytest.fixture(autouse=True)
def _isolated() -> Iterator[None]:
    sys.modules.pop(_MODULE, None)
    yield
    sys.modules.pop(_MODULE, None)


def _app(tmp_path: Path, *, local: bool = True) -> CayuApp:
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"))
    store = LocalArtifactStore(tmp_path / "artifacts", store_id="files") if local else None
    app.register_environment(
        Environment(EnvironmentSpec(name="local"), artifact_store=store), default=True
    )
    return app


def _manifest(root: Path, *tables: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "cayu-cloud.toml").write_text(_MANIFEST + "".join(tables), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "tables,processes",
    [
        ((_WEB, _WORKER), ["[web]", "[worker]"]),
        (
            (_WORKER.replace('worker"\n', 'worker"\ndrain_seconds = 600\n'),),
            ["[worker]", "the draining [worker] of the release it replaces"],
        ),
        ((_WEB, _SCHEDULE), ["[web]", "1 [[schedules]] run"]),
        (
            (_SCHEDULE, _SCHEDULE.replace('"digest"', '"cleanup"')),
            ["2 [[schedules]] runs"],
        ),
    ],
)
def test_a_local_store_shared_by_separate_processes_is_reported(
    tmp_path: Path, tables: tuple[str, ...], processes: list[str]
) -> None:
    root = _manifest(tmp_path / "project", *tables)

    (finding,) = local_artifact_store_findings(root, _app(tmp_path))

    assert finding.code == "LOCAL_ARTIFACT_STORE_ACROSS_MACHINES"
    assert finding.severity.value == "info"
    assert finding.tags == ("deploy",)
    assert dict(finding.parameters) == {"environments": ("local",), "processes": tuple(processes)}
    assert "The environment local keeps artifacts" in finding.message
    assert finding.hint is not None and "S3ArtifactStore" in finding.hint
    assert finding.documentation_anchor == (
        "cayu guide diagnostics#local-artifact-store-across-machines"
    )
    anchor = finding.documentation_anchor.rpartition("#")[2]
    guide = Path(__file__).parents[2] / "src" / "cayu" / "guides" / "diagnostics.md"
    assert f"\n## {anchor}\n" in guide.read_text(encoding="utf-8")


@pytest.mark.parametrize("tables", [(_WEB,), (_WORKER,), (_SCHEDULE,), ()])
def test_one_process_is_not_reported(tmp_path: Path, tables: tuple[str, ...]) -> None:
    root = _manifest(tmp_path / "project", *tables)

    assert local_artifact_store_findings(root, _app(tmp_path)) == ()


def test_no_local_store_no_manifest_or_an_unreadable_one_is_not_reported(
    tmp_path: Path,
) -> None:
    root = _manifest(tmp_path / "project", _WEB, _WORKER)
    assert local_artifact_store_findings(root, _app(tmp_path, local=False)) == ()

    (root / "cayu-cloud.toml").write_text("schema_version = [", encoding="utf-8")
    assert local_artifact_store_findings(root, _app(tmp_path)) == ()

    (root / "cayu-cloud.toml").unlink()
    assert local_artifact_store_findings(root, _app(tmp_path)) == ()


def test_check_deploy_reports_it_as_information_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _manifest(tmp_path / "agent", _WEB, _WORKER)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "artifact-check"\nversion = "0.1.0"\ndependencies = ["cayu"]\n\n'
        f'[tool.cayu]\nfactory = "{_MODULE}:build_app"\n',
        encoding="utf-8",
    )
    (root / f"{_MODULE}.py").write_text(_APP, encoding="utf-8")
    monkeypatch.chdir(root)

    assert main(["check", "--deploy", "--fail-on", "warning", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "LOCAL_ARTIFACT_STORE_ACROSS_MACHINES" in [
        item["code"] for item in report["diagnostics"]
    ]

    assert main(["check", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "LOCAL_ARTIFACT_STORE_ACROSS_MACHINES" not in [
        item["code"] for item in report["diagnostics"]
    ]
