"""`cayu check --deploy` warns when a deploy would stop tasks that can't run again."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.cli.test_artifact_store_check import _MANIFEST

from cayu import CayuApp
from cayu.cli.check import _hand_over_findings
from cayu.tasks.types import TaskCreationDefaults, TaskTypeSpec

_WORKER = '\n[worker]\ncommand = "cayu worker jobs --until-idle"\n'


def _app() -> CayuApp:
    app = CayuApp(enable_logging=False)
    for name, creation in (
        ("safe", TaskCreationDefaults(restartable=True)),
        ("lost", None),
        ("also-lost", TaskCreationDefaults(title="Once")),
    ):
        app.register_task_type(
            TaskTypeSpec(name=name, input_schema={"type": "object"}, creation=creation)
        )
    return app


@pytest.mark.parametrize("handed_over", [True, False])
def test_only_a_worker_that_hands_over_is_warned_about(tmp_path: Path, handed_over: bool) -> None:
    declared = "until_idle = true\n" if handed_over else ""
    (tmp_path / "cayu-cloud.toml").write_text(_MANIFEST + _WORKER + declared, encoding="utf-8")
    findings = _hand_over_findings(tmp_path, _app())
    if not handed_over:
        assert findings == ()
        return
    (finding,) = findings
    assert finding.code == "WORKER_HAND_OVER_LOSES_TASKS"
    assert finding.severity.value == "warning"
    assert "also-lost, lost." in finding.message
    assert "safe" not in finding.message


def test_a_project_without_a_manifest_has_nothing_to_check(tmp_path: Path) -> None:
    assert _hand_over_findings(tmp_path, _app()) == ()
