"""What a generated coding project declares on every app it builds."""

import importlib

import pytest
from tests.coding_scaffold_fixtures import admit_fixture_image
from tests.qualification.repository_maintenance_case import materialize_seed_repository

from cayu.applications import CayuApp
from cayu.artifacts.local import LocalArtifactStore
from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.evals.testing import ScriptedModelProvider
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.memory import InMemoryKnowledgeStore
from cayu.tasks.memory import InMemoryTaskStore

ENTRANCES = [
    (None, "build_app"),
    ("docker", "build_app"),
    ("docker", "build_coding_product_application"),
]


def _write_project(root, execution):
    for relative, content in project_files(
        "slot-coder", preset="coding", execution=execution, provider="anthropic"
    ).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def _build(tmp_path, monkeypatch, execution, entrance) -> CayuApp:
    source = tmp_path / "source"
    materialize_seed_repository(source)
    operations = importlib.import_module("operations.coding")
    if execution == "docker":
        admit_fixture_image(monkeypatch, operations)
    built = getattr(importlib.import_module("app"), entrance)(
        provider=ScriptedModelProvider([], name="anthropic"),
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        knowledge_store=InMemoryKnowledgeStore(access_scope=operations._knowledge_scope()),
        workspace_root=source,
        artifact_store=LocalArtifactStore(tmp_path / "artifacts", store_id="slot-artifacts"),
    )
    return built if entrance == "build_app" else built.app


@pytest.mark.parametrize("execution,entrance", ENTRANCES)
@pytest.mark.parametrize("override", [None, "claude-opus-5-5"])
def test_the_coding_agents_share_the_primary_model_slot(
    tmp_path, monkeypatch, execution, entrance, override
):
    root = tmp_path / "project"
    _write_project(root, execution)
    if override is None:
        monkeypatch.delenv("CAYU_MODEL", raising=False)
    else:
        monkeypatch.setenv("CAYU_MODEL", override)
    with project_context(root):
        app = _build(tmp_path, monkeypatch, execution, entrance)
        assert [slot.declaration() for slot in app.model_slots()] == [
            {
                "name": "primary",
                "default": override or "claude-sonnet-4-6",
                "label": "Primary model",
            }
        ]
        assert {agent.name: agent.model_slot for agent in app.describe().agents} == {
            "slot-coder": "primary",
            "slot-coder-reviewer": "primary",
        }


def test_a_reviewer_with_its_own_model_keeps_it(tmp_path, monkeypatch):
    root = tmp_path / "project"
    _write_project(root, None)
    reviewer = root / "agents/reviewer.py"
    source = reviewer.read_text()
    unset = "REVIEWER_MODEL: str | None = None"
    assert source.count(unset) == 1
    reviewer.write_text(source.replace(unset, 'REVIEWER_MODEL: str | None = "claude-haiku-5-5"'))
    # Also when the primary agent's default happens to be the same model.
    monkeypatch.setenv("CAYU_MODEL", "claude-haiku-5-5")
    with project_context(root):
        app = _build(tmp_path, monkeypatch, None, "build_app")
        agents = {agent.name: agent for agent in app.describe().agents}
        assert agents["slot-coder"].model_slot == "primary"
        assert agents["slot-coder-reviewer"].model_slot is None
        assert agents["slot-coder-reviewer"].model == "claude-haiku-5-5"


@pytest.mark.parametrize("execution,entrance", ENTRANCES)
def test_configure_application_declares_settings_on_every_app(
    tmp_path, monkeypatch, execution, entrance
):
    root = tmp_path / "project"
    _write_project(root, execution)
    hook = root / "configuration/application.py"
    # The only file an application changes to declare a setting.
    hook.write_text(
        hook.read_text()
        + """
    from cayu.managed_settings import ManagedSetting

    app.declare_settings(
        [
            ManagedSetting(
                key="dry_run", type="bool", label="Dry run", default=True, applies="live"
            )
        ]
    )
"""
    )
    with project_context(root):
        app = _build(tmp_path, monkeypatch, execution, entrance)
        assert app.managed_setting_value("app.dry_run") is True
