from __future__ import annotations

from pathlib import Path

import pytest

from cayu.cli._editing_scope_check import CODE, editing_scope_findings
from cayu.runtime.checks import DiagnosticSeverity

_PYPROJECT = """[project]
name = "example"
version = "0.1.0"

[tool.cayu]
factory = "app:build_app"

[tool.cayu.improvement]
objectives = "cayu-objectives.toml"
eval_targets = ["evals.agent:build_eval"]
"""

_OBJECTIVES = """schema_version = 1
sampled_review_rate_bps = 500

[[correctness_floor]]
suite_id = "agent-output"
"""


def _project(tmp_path: Path, surface: str | None, *, pyproject: str = _PYPROJECT) -> Path:
    (tmp_path / "pyproject.toml").write_text(pyproject)
    objectives = _OBJECTIVES if surface is None else _OBJECTIVES + "\n" + surface + "\n"
    (tmp_path / "cayu-objectives.toml").write_text(objectives)
    return tmp_path


@pytest.mark.parametrize(
    ("surface", "inferred"),
    [
        (None, "whole Agent"),
        ("[mutable_surfaces]", "whole Agent"),
        ("[mutable_surfaces]\nbody_paths = []", "whole Agent"),
        ('[mutable_surfaces]\nbody_paths = ["prompts"]', "restricted"),
    ],
)
def test_an_unstated_scope_is_a_warning(tmp_path: Path, surface: str | None, inferred: str):
    (finding,) = editing_scope_findings(_project(tmp_path, surface))
    assert finding.code == CODE
    assert finding.severity is DiagnosticSeverity.WARNING
    assert finding.path == "cayu-objectives.toml:[mutable_surfaces].scope"
    assert inferred in finding.message
    assert 'scope = "whole_agent"' in (finding.hint or "")
    assert 'scope = "restricted"' in (finding.hint or "")
    assert finding.documentation_anchor == "cayu guide diagnostics#editing-scope-unstated"


@pytest.mark.parametrize(
    "surface",
    [
        '[mutable_surfaces]\nscope = "whole_agent"',
        '[mutable_surfaces]\nscope = "restricted"',
        '[mutable_surfaces]\nscope = "restricted"\nbody_paths = ["prompts"]',
    ],
)
def test_a_stated_scope_has_no_finding(tmp_path: Path, surface: str):
    assert editing_scope_findings(_project(tmp_path, surface)) == ()


def test_no_finding_without_a_readable_declaration(tmp_path: Path):
    without = _PYPROJECT.split("[tool.cayu.improvement]")[0]
    assert editing_scope_findings(_project(tmp_path, None, pyproject=without)) == ()
    project = _project(tmp_path, None)
    (project / "cayu-objectives.toml").write_text("not = [toml")
    assert editing_scope_findings(project) == ()
    (project / "cayu-objectives.toml").unlink()
    assert editing_scope_findings(project) == ()


def test_the_finding_is_in_the_guide():
    import cayu.guides

    text = (Path(cayu.guides.__file__).parent / "diagnostics.md").read_text(encoding="utf-8")
    assert "## editing-scope-unstated" in text
    assert CODE in text


def test_a_nested_application_is_not_held_to_the_enclosing_projects_objectives(tmp_path: Path):
    assert editing_scope_findings(_project(tmp_path, None))
    nested = tmp_path / "service"
    nested.mkdir()
    (nested / "pyproject.toml").write_text(_PYPROJECT.split("[tool.cayu.improvement]")[0])
    assert editing_scope_findings(nested) == ()
