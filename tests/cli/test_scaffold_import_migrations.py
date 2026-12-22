"""Old application imports get repairs before application code can run."""

from pathlib import Path

import pytest

from cayu.cli import main
from cayu.cli.scaffold_check import _check_import_inertness, check_declared_scaffold_source


@pytest.mark.parametrize(
    ("source", "replacement"),
    [
        (
            "from cayu import ExecutionProfileBehaviorIdentity\n"
            "IDENTITY = ExecutionProfileBehaviorIdentity(name='local', version='1')\n",
            "from cayu.runtime import ExecutionProfileBehaviorIdentity",
        ),
        ("from cayu.runtime import RetryPolicy\n", "from cayu.providers import RetryPolicy"),
        (
            "from cayu import ModelProvider as Provider\n",
            "from cayu.providers import ModelProvider as Provider",
        ),
        (
            "def create():\n    from cayu import ModelProvider\n",
            "from cayu.providers import ModelProvider",
        ),
    ],
)
def test_removed_imports_have_exact_repairs_instead_of_side_effect_errors(
    tmp_path, source, replacement
):
    (tmp_path / "app.py").write_text(source)
    findings = _check_import_inertness(tmp_path)
    assert [item.code for item in findings] == ["SCAFFOLD_IMPORT_REMOVED"]
    assert replacement in findings[0].hint
    assert findings[0].path.startswith("app.py:")


def test_multiline_imports_report_each_removed_name_at_its_line(tmp_path):
    (tmp_path / "app.py").write_text(
        "from cayu import (\n    AgentSpec,\n    ModelProvider,\n    RetryPolicy as Policy,\n)\n"
    )
    findings = _check_import_inertness(tmp_path)
    assert [item.path for item in findings] == ["app.py:3", "app.py:4"]
    assert "from cayu.providers import RetryPolicy as Policy" in findings[1].hint


def test_explicit_local_helper_gets_its_own_migration_finding(tmp_path):
    (tmp_path / "support").mkdir()
    (tmp_path / "support/__init__.py").write_text("")
    (tmp_path / "support/declarations.py").write_text("from cayu import ModelProvider\n")
    (tmp_path / "app.py").write_text("from support.declarations import ModelProvider\n")
    findings = _check_import_inertness(tmp_path)
    migrations = [item for item in findings if item.code == "SCAFFOLD_IMPORT_REMOVED"]
    assert [item.path for item in migrations] == ["support/declarations.py:1"]


@pytest.mark.parametrize(
    "source", ["from .cayu import ModelProvider\n", "from cayu import ModelProvider\n"]
)
def test_local_modules_are_not_mistaken_for_removed_framework_imports(tmp_path, source):
    (tmp_path / "cayu.py").write_text("ModelProvider = 1\n")
    (tmp_path / "app.py").write_text(source)
    assert not any(
        item.code == "SCAFFOLD_IMPORT_REMOVED" for item in _check_import_inertness(tmp_path)
    )


@pytest.mark.parametrize("selection", [[], ["--tag", "security"], ["--deploy"]])
def test_old_generated_import_blocks_loading_under_check_filters(
    tmp_path, monkeypatch, capsys, selection
):
    assert main(["new", "probe", "--dir", str(tmp_path.resolve())]) == 0
    project = tmp_path / "probe"
    module = project / "environments/local.py"
    source = module.read_text()
    old = source.replace(
        "from cayu.runtime import ExecutionProfileBehaviorIdentity",
        "from cayu import ExecutionProfileBehaviorIdentity",
    )
    assert source != old
    module.write_text(old)
    marker = project / "loaded.txt"
    app = project / "app.py"
    app_source = app.read_text()
    body = "    knowledge_scope = build_knowledge_scope()"
    assert body in app_source
    app.write_text(app_source.replace(body, f"    open({str(marker)!r}, 'w').close()\n" + body))
    monkeypatch.chdir(project)
    capsys.readouterr()
    assert main(["check", "--json", *selection]) == 1
    output = capsys.readouterr().out
    assert "SCAFFOLD_IMPORT_REMOVED" in output
    assert "from cayu.runtime import ExecutionProfileBehaviorIdentity" in output
    assert "SCAFFOLD_APPLICATION_NOT_IMPORTED" in output
    assert not marker.exists()
    module.write_text(source)
    assert not any(
        item.code == "SCAFFOLD_IMPORT_REMOVED" for item in check_declared_scaffold_source(project)
    )


@pytest.mark.parametrize("argument", ["max_attempts=3", "**unknown", "max_attempts=construct()"])
def test_retry_policy_package_import_retains_declaration_safety(tmp_path: Path, argument: str):
    (tmp_path / "app.py").write_text(
        f"from cayu.providers import RetryPolicy\npolicy = RetryPolicy({argument})\n"
    )
    findings = _check_import_inertness(tmp_path)
    if argument == "max_attempts=3":
        assert findings == ()
    else:
        assert [item.code for item in findings] == ["SCAFFOLD_IMPORT_SIDE_EFFECT"]


# The model policy wiring `cayu new` generated before the module was removed.
_OLD_APP = """\
from cayu import CayuApp
from cayu.model_policy import configured_model_policy


def build_app(stores):
    return CayuApp(
        model_policy=configured_model_policy(
            None
            if stores.configured is None
            else stores.configured.model_policy_store
        ),
    )
"""
_OLD_STORAGE = """\
from cayu.storage import open_application_stores
from cayu.model_policy import model_policy_enabled


def build_stores(session_store=None, build_tasks=False):
    if session_store is not None and not build_tasks and not model_policy_enabled():
        return session_store
    return open_application_stores(None, model_policy=model_policy_enabled())
"""


def test_removed_module_imports_name_the_generated_lines_to_delete(tmp_path):
    (tmp_path / "configuration").mkdir()
    (tmp_path / "configuration/__init__.py").write_text("")
    (tmp_path / "configuration/storage.py").write_text(_OLD_STORAGE)
    (tmp_path / "app.py").write_text(
        _OLD_APP + "import cayu.model_policy\nfrom cayu import model_policy\n"
    )
    findings = sorted(_check_import_inertness(tmp_path), key=lambda item: item.path)
    assert [(item.code, item.path) for item in findings] == [
        ("SCAFFOLD_IMPORT_REMOVED", "app.py:13"),
        ("SCAFFOLD_IMPORT_REMOVED", "app.py:14"),
        ("SCAFFOLD_IMPORT_REMOVED", "app.py:2"),
        ("SCAFFOLD_IMPORT_REMOVED", "configuration/storage.py:2"),
    ]
    for finding in findings:
        assert finding.message == "Module `cayu.model_policy` was removed."
        assert finding.parameters == {"removed": "cayu.model_policy"}
        for line in (
            "from cayu.model_policy import configured_model_policy",
            "model_policy=configured_model_policy(...)",
            "from cayu.model_policy import model_policy_enabled",
            "and not model_policy_enabled()",
            "model_policy=model_policy_enabled()",
        ):
            assert line in finding.hint


def test_project_with_a_removed_module_import_gets_the_step_at_check_and_startup(
    tmp_path, monkeypatch, capsys
):
    assert main(["new", "probe", "--dir", str(tmp_path.resolve())]) == 0
    project = tmp_path / "probe"
    with (project / "pyproject.toml").open("a", encoding="utf-8") as pyproject:
        pyproject.write('\n[tool.cayu.workers]\njobs = "operations.jobs:run_jobs"\n')
    (project / "operations" / "jobs.py").write_text(
        "from app import build_app\n\n\nasync def run_jobs() -> None:\n    build_app()\n"
    )
    assert not any(
        item.code == "SCAFFOLD_IMPORT_REMOVED" for item in check_declared_scaffold_source(project)
    )
    app = project / "app.py"
    source = app.read_text()
    anchor = "from cayu import CayuApp\n"
    assert anchor in source
    app.write_text(
        source.replace(anchor, anchor + "from cayu.model_policy import configured_model_policy\n")
    )
    monkeypatch.chdir(project)
    capsys.readouterr()

    assert main(["check", "--json"]) == 1
    output = capsys.readouterr().out
    assert "SCAFFOLD_IMPORT_REMOVED" in output
    assert "and not model_policy_enabled()" in output
    assert "SCAFFOLD_APPLICATION_NOT_IMPORTED" in output

    for command in (["worker", "jobs"], ["serve", "--dev"]):
        assert main(command) == 1
        error = capsys.readouterr().err
        assert "No module named 'cayu.model_policy'. Cayu 0.24.0 removed" in error
        assert "`model_policy=configured_model_policy(...)` argument" in error
        assert "cayu guide diagnostics#scaffold-import-removed" in error

    # A missing module Cayu never removed keeps Python's own message.
    app.write_text(source.replace(anchor, anchor + "import cayu.not_a_module\n"))
    assert main(["worker", "jobs"]) == 1
    assert capsys.readouterr().err.strip().endswith("No module named 'cayu.not_a_module'")
