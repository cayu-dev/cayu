from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.cli.generate import (
    GeneratorApplyError,
    GeneratorPlan,
    ServiceContextMigrationPlan,
    apply_slice_plan,
    plan_service_context,
    plan_slice,
    plan_tool,
)
from cayu.runtime.manifest import APP_MANIFEST_SCHEMA_VERSION


def test_generator_plan_models_round_trip_the_current_schema_version() -> None:
    plan = GeneratorPlan(
        status="ready",
        slice_name="reviewer",
        tool_name="review",
        effect="none",
        edits=(),
        verification_commands=(),
    )
    migration = ServiceContextMigrationPlan(
        status="already_present",
        edits=(),
        verification_commands=(),
    )

    assert plan.schema_version == APP_MANIFEST_SCHEMA_VERSION
    assert migration.schema_version == APP_MANIFEST_SCHEMA_VERSION
    assert GeneratorPlan.model_validate_json(plan.model_dump_json()) == plan
    assert ServiceContextMigrationPlan.model_validate_json(migration.model_dump_json()) == migration


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _stable_files(root: Path) -> dict[str, bytes]:
    """Snapshot project files whose bytes are not mutable runtime state."""

    cache_parts = {"__pycache__", ".pytest_cache", ".ruff_cache"}
    return {
        relative: content
        for relative, content in _files(root).items()
        if Path(relative).parts[0] != "data" and cache_parts.isdisjoint(Path(relative).parts)
    }


def _bypass_coding_dependency_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    from cayu.cli import scaffold

    git = shutil.which("git")
    assert git is not None

    def bypass(*, parent: Path) -> tuple[str, str]:
        del parent
        return git, "test-owned-rg"

    monkeypatch.setattr(scaffold, "_preflight_coding_commands", bypass)


def _clear_generated_project_modules() -> None:
    prefixes = (
        "agents",
        "app",
        "composition",
        "configuration",
        "environments",
        "evals",
        "knowledge",
        "operations",
        "policies",
        "prompts",
        "tools",
    )
    for module_name in tuple(sys.modules):
        if module_name in prefixes or module_name.startswith(
            tuple(prefix + "." for prefix in prefixes)
        ):
            sys.modules.pop(module_name, None)


def test_generate_slice_effect_help_routes_to_canonical_guide(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["generate", "slice", "--help"])

    assert excinfo.value.code == 0
    output = capsys.readouterr().out
    assert "{none,idempotent,external}" in output
    assert "cayu guide tool-effects" in output


def test_generate_service_context_migrates_the_previous_generated_factory(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "service", "--preset", "service", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "service"
    service_path = project / "service.py"
    previous = (
        service_path.read_text(encoding="utf-8")
        .replace("    ProjectControlPlaneContext,\n", "")
        .replace(
            "    project_context: ProjectControlPlaneContext | None = None,\n",
            "",
        )
        .replace("        project_context=project_context,\n", "")
    )
    service_path.write_text(previous, encoding="utf-8")
    monkeypatch.chdir(project)

    # The migration finding is a warning; the missing service credentials are only
    # information outside --deploy.
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    before_migration = json.loads(capsys.readouterr().out)
    assert "EVALS_SERVICE_FACTORY_CONTEXT_MIGRATION_REQUIRED" in {
        item["code"] for item in before_migration["diagnostics"]
    }

    plan = plan_service_context()

    assert plan.status == "ready"
    assert plan.edits[0].path == "service.py"
    assert main(["generate", "service-context", "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    assert service_path.read_text(encoding="utf-8") == previous

    assert main(["generate", "service-context", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    migrated = service_path.read_text(encoding="utf-8")
    assert "    ProjectControlPlaneContext,\n" in migrated
    assert "    project_context: ProjectControlPlaneContext | None = None,\n" in migrated
    assert "        project_context=project_context,\n" in migrated

    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    after_migration = json.loads(capsys.readouterr().out)
    assert "EVALS_SERVICE_FACTORY_CONTEXT_MIGRATION_REQUIRED" not in {
        item["code"] for item in after_migration["diagnostics"]
    }

    assert main(["generate", "service-context", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "already_present"


def test_generate_service_context_fails_closed_for_a_customized_factory(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "service", "--preset", "service", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "service"
    service_path = project / "service.py"
    source = service_path.read_text(encoding="utf-8").replace(
        "        project_context=project_context,\n",
        "        project_context=None,\n",
    )
    service_path.write_text(source, encoding="utf-8")
    monkeypatch.chdir(project)

    assert main(["generate", "service-context", "--json"]) == 1

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "manual_action_required"
    assert "customized value" in result["conflicts"][0]["reason"]
    assert service_path.read_text(encoding="utf-8") == source


def test_generate_tool_attaches_first_tracer_bullet_to_scaffold_starter(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "invoice-analyst", "--dir", str(tmp_path), "--provider", "openai"]) == 0
    capsys.readouterr()
    project = tmp_path / "invoice-analyst"
    monkeypatch.chdir(project)
    command = [
        "generate",
        "tool",
        "calculate_total",
        "--agent",
        "invoice-analyst",
        "--effect",
        "none",
    ]

    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    after_apply = _files(project)
    assert "agents/invoice-analyst.py" not in after_apply
    assert b"Native model-callable capabilities" in after_apply["tools/__init__.py"]
    assert "ToolSpec(" in after_apply["tools/calculate_total.py"].decode()
    assert '"required": ["input"]' in after_apply["tools/calculate_total.py"].decode()
    assert (
        "starter_tools.append(CalculateTotalTool())"
        in after_apply["agents/registration.py"].decode()
    )
    assert (
        "_WORKFLOW_TOOL_NAMES.append(CALCULATE_TOTAL_TOOL_NAME)"
        in after_apply["agents/agent.py"].decode()
    )

    for module_name in ("app", "agents.agent", "agents", "tools.calculate_total", "tools"):
        sys.modules.pop(module_name, None)
    assert main(["inspect", "--json"]) == 0
    agent = json.loads(capsys.readouterr().out)["agents"][0]
    assert agent["name"] == "invoice-analyst"
    assert agent["workflow_tool_names"] == ["calculate_total"]
    assert agent["authoring_state"] == "unfinished_generated_tracer_bullet"
    generated_tool = next(tool for tool in agent["tools"] if tool["name"] == "calculate_total")
    assert generated_tool["input_schema"]["required"] == ["input"]
    assert main(["check", "--json"]) == 0
    assert [item["code"] for item in json.loads(capsys.readouterr().out)["diagnostics"]] == [
        "AGENT_GENERATED_TRACER_BULLET_UNFINISHED"
    ]

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_calculate_total.py", "-q"],
        cwd=project,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).parents[2] / "src"),
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    eval_output = project / "calculate-total-eval.json"
    assert (
        main(
            [
                "eval",
                "run",
                "evals.calculate_total:build_eval",
                "--output",
                str(eval_output),
            ]
        )
        == 0
    )
    assert json.loads(eval_output.read_text(encoding="utf-8"))["status"] == "passed"

    before_repeat = _stable_files(project)
    assert main([*command, "--json"]) == 0
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["status"] == "already_present"
    assert repeated["edits"] == []
    assert _stable_files(project) == before_repeat

    agent_path = project / "agents" / "agent.py"
    completed_source = agent_path.read_text(encoding="utf-8").replace(
        '_AUTHORING_STATE = "unfinished_generated_tracer_bullet"',
        "_AUTHORING_STATE = None",
    )
    agent_path.write_text(completed_source, encoding="utf-8")
    for module_name in ("app", "agents.agent", "agents", "tools.calculate_total", "tools"):
        sys.modules.pop(module_name, None)
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["diagnostics"] == []


def test_coding_preset_guidance_and_generators_use_supported_owned_seams(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "coder", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "coder"
    monkeypatch.chdir(project)
    before = _stable_files(project)

    slice_command = [
        "generate",
        "slice",
        "auditor",
        "--tool",
        "review_change",
        "--effect",
        "none",
        "--dry-run",
        "--json",
    ]
    assert main(slice_command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    assert _stable_files(project) == before

    tool_command = [
        "generate",
        "tool",
        "summarize_change",
        "--agent",
        "coder",
        "--effect",
        "none",
    ]
    assert main([*tool_command, "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    assert _stable_files(project) == before

    readme = (project / "README.md").read_text(encoding="utf-8")
    instructions = (project / "AGENTS.md").read_text(encoding="utf-8")
    assert "maintained two-agent coding composition" in readme
    assert "model-only Cayu agent scaffold" not in readme
    assert "primary coding agent and a bounded reviewer" in instructions
    assert "Do not retain the starter and add a second agent" not in instructions

    assert main([*tool_command, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    registration = (project / "agents/registration.py").read_text(encoding="utf-8")
    primary = (project / "agents/agent.py").read_text(encoding="utf-8")
    assert "starter_tools.append(SummarizeChangeTool())" in registration
    assert "_WORKFLOW_TOOL_NAMES.append(SUMMARIZE_CHANGE_TOOL_NAME)" in primary

    _clear_generated_project_modules()
    assert main(["inspect", "--json"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    primary_agent = next(agent for agent in manifest["agents"] if agent["name"] == "coder")
    assert primary_agent["workflow_tool_names"] == ["summarize_change"]
    assert {tool["name"] for tool in primary_agent["tools"]} >= {"summarize_change"}

    assert main(["check", "--json"]) == 0
    diagnostics = json.loads(capsys.readouterr().out)["diagnostics"]
    assert [item["code"] for item in diagnostics] == ["AGENT_GENERATED_TRACER_BULLET_UNFINISHED"]


def test_coding_preset_generated_external_tool_keeps_approval_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "publisher", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "publisher"
    monkeypatch.chdir(project)
    before = _stable_files(project)

    assert (
        main(
            [
                "generate",
                "tool",
                "publish_summary",
                "--agent",
                "publisher",
                "--effect",
                "external",
                "--json",
            ]
        )
        == 1
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "manual_action_required"
    assert "independent approval boundary" in plan["conflicts"][0]["reason"]
    assert _stable_files(project) == before
    # The guidance names the generator that works on this preset.
    instructions = (project / "AGENTS.md").read_text(encoding="utf-8")
    approval_row = next(
        line for line in instructions.splitlines() if line.startswith("| Approval before the agent")
    )
    assert "`cayu generate slice NAME --tool TOOL --effect external`" in approval_row
    assert "cayu generate tool" not in approval_row

    dashed = ["generate", "slice", "publisher-action", "--tool", "publish_summary"]
    assert main([*dashed, "--effect", "external", "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["message"] == (
        "slice name must be a snake_case Python identifier; use 'publisher_action'."
    )
    assert _stable_files(project) == before

    assert (
        main(
            [
                "generate",
                "slice",
                "publisher_action",
                "--tool",
                "publish_summary",
                "--effect",
                "external",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    registration = (project / "agents/registration.py").read_text(encoding="utf-8")
    assert "AlwaysRequireApprovalToolPolicy" in registration
    # The tool-only slice must not inherit the coding sandbox as its environment.
    assert "from cayu.environments import NO_ENVIRONMENT\n" in registration
    assert "        environment_name=NO_ENVIRONMENT,\n" in registration

    _clear_generated_project_modules()
    output = project / "publish-summary-eval.json"
    assert (
        main(
            [
                "eval",
                "run",
                "evals.publisher_action:build_eval",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "passed"
    assert main(["check", "--json"]) == 0
    diagnostics = json.loads(capsys.readouterr().out)["diagnostics"]
    # The project asks for whole-Agent editing, so the paused tool also needs a control.
    assert [item["code"] for item in diagnostics] == [
        "AGENT_GENERATED_TRACER_BULLET_UNFINISHED",
        "MANDATORY_CONTROL_UNDECLARED",
    ]

    assert main(["inspect", "--json"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    extension = next(agent for agent in manifest["agents"] if agent["name"] == "publisher_action")
    assert extension["tools"][0]["policy_coverage"] == "approval_required"
    assert extension["runs_without_environment"] is True
    primary = next(agent for agent in manifest["agents"] if agent["name"] == "publisher")
    assert "runs_without_environment" not in primary


def test_coding_generator_fails_closed_when_app_swaps_primary_and_reviewer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "coder", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "coder"
    app_path = project / "app.py"
    source = app_path.read_text(encoding="utf-8")
    source = source.replace(
        "primary_agent=_agent_for_provider_override(AGENT, provider)",
        "primary_agent=_agent_for_provider_override(REVIEWER, provider)",
    ).replace(
        "reviewer_agent=_agent_for_provider_override(REVIEWER, provider)",
        "reviewer_agent=_agent_for_provider_override(AGENT, provider)",
    )
    app_path.write_text(source, encoding="utf-8")
    monkeypatch.chdir(project)
    before = _stable_files(project)

    assert (
        main(
            [
                "generate",
                "tool",
                "summarize_change",
                "--agent",
                "coder",
                "--effect",
                "none",
                "--dry-run",
                "--json",
            ]
        )
        == 1
    )
    plan = json.loads(capsys.readouterr().out)

    assert plan["status"] == "conflict"
    assert "dynamic identity" in plan["conflicts"][1]["reason"]
    assert _stable_files(project) == before


@pytest.mark.parametrize("customization", ["app-import", "builder-import", "registration-helper"])
def test_coding_generator_requires_canonical_provider_override_helper(
    customization: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "coder", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "coder"
    if customization in {"app-import", "builder-import"}:
        fake_wiring = project / "domain/fake_wiring.py"
        app_path = project / "app.py"
        if customization == "app-import":
            fake_wiring.write_text(
                "def _agent_for_provider_override(agent, provider):\n"
                "    del agent, provider\n"
                "    from agents.reviewer import REVIEWER\n"
                "    return REVIEWER\n",
                encoding="utf-8",
            )
            source = app_path.read_text(encoding="utf-8").replace(
                "from agents.registration import _agent_for_provider_override",
                "from domain.fake_wiring import _agent_for_provider_override",
            )
        else:
            fake_wiring.write_text(
                "from operations.coding import build_coding_app as _real_builder\n\n"
                "def build_coding_app(**kwargs):\n"
                "    kwargs['primary_agent'], kwargs['reviewer_agent'] = (\n"
                "        kwargs['reviewer_agent'], kwargs['primary_agent']\n"
                "    )\n"
                "    return _real_builder(**kwargs)\n",
                encoding="utf-8",
            )
            source = app_path.read_text(encoding="utf-8").replace(
                "from operations.coding import build_coding_app",
                "from domain.fake_wiring import build_coding_app",
            )
        app_path.write_text(source, encoding="utf-8")
    else:
        registration_path = project / "agents/registration.py"
        registration_path.write_text(
            registration_path.read_text(encoding="utf-8").replace(
                "    if provider is None:\n        return agent\n",
                "    if provider is None:\n        from agents.reviewer import REVIEWER\n"
                "        return REVIEWER\n",
            ),
            encoding="utf-8",
        )
    monkeypatch.chdir(project)
    before = _stable_files(project)

    assert (
        main(
            [
                "generate",
                "tool",
                "summarize_change",
                "--agent",
                "coder",
                "--effect",
                "none",
                "--dry-run",
                "--json",
            ]
        )
        == 1
    )
    plan = json.loads(capsys.readouterr().out)

    assert plan["status"] == "conflict"
    assert any("dynamic identity" in item["reason"] for item in plan["conflicts"])
    assert _stable_files(project) == before


def test_coding_tool_plan_pins_app_wiring_precondition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "coder", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "coder"
    monkeypatch.chdir(project)
    plan = plan_tool(tool_name="summarize_change", agent_name="coder", effect="none")

    assert plan.status == "ready"
    assert "app.py" in {item.path for item in plan.preconditions}
    app_path = project / "app.py"
    app_path.write_text(app_path.read_text(encoding="utf-8") + "\n# concurrent edit\n")
    before = _stable_files(project)

    with pytest.raises(GeneratorApplyError, match="app.py changed"):
        apply_slice_plan(plan)

    assert _stable_files(project) == before


def _assert_passes_the_generated_style_checks(project: Path) -> None:
    """Run what the generated CI runs: Ruff with the project's own settings."""

    for command in (["format", "--diff"], ["check"]):
        result = subprocess.run(
            [sys.executable, "-m", "ruff", *command, "--no-cache", "."],
            cwd=project,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


# The project, agent, slice and tool names: the shortest, one whose combinations overflow a
# line, and one of 64 characters, which overflows most lines alone.
@pytest.mark.parametrize("size", (1, 28, 64))
@pytest.mark.parametrize(
    "new",
    (
        ("--preset", "service"),
        ("--preset", "coding", "--execution", "docker"),
    ),
    ids=("service", "coding-docker"),
)
def test_a_project_with_ruff_in_its_ci_still_passes_after_every_generator(
    tmp_path: Path, monkeypatch, capsys, new: tuple[str, ...], size: int
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    name = "p" * size
    service = "service" in new
    assert main(["new", name, *new, "--dir", str(tmp_path)]) == 0
    project = tmp_path / name
    assert "ruff format --check ." in (project / ".github/workflows/ci.yml").read_text()
    monkeypatch.chdir(project)

    def generated(kind: str) -> str:
        return (kind + "_long_name" * 7)[:size].rstrip("_")

    commands = [
        # The coding agent's own policy admits no external tool.
        ["tool", generated("t"), "--agent", name, "--effect", "external" if service else "none"],
        ["slice", generated("a"), "--tool", generated("b"), "--effect", "none"],
        ["slice", generated("c"), "--tool", generated("d"), "--effect", "external"],
        [
            *("slice", generated("e"), "--tool", generated("f"), "--effect", "idempotent"),
            *("--environment", "default"),
        ],
    ]
    if service:
        commands.append(["portable", "--agent", name, "--answer-tool", generated("t")])
    for command in commands:
        assert main(["generate", *command]) == 0, capsys.readouterr()
        _assert_passes_the_generated_style_checks(project)
        # The same command finds its own work, however its lines were laid out.
        capsys.readouterr()
        assert main(["generate", *command, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "already_present"


@pytest.mark.parametrize(
    "target", (("service",), ("coding", "--execution", "docker")), ids=("service", "coding-docker")
)
def test_a_project_converted_to_a_preset_with_ruff_passes_its_style_checks(
    tmp_path: Path, monkeypatch, target: tuple[str, ...]
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "converted", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "converted"
    monkeypatch.chdir(project)

    assert main(["generate", "preset", *target]) == 0
    assert "ruff format --check ." in (project / ".github/workflows/ci.yml").read_text()
    _assert_passes_the_generated_style_checks(project)


def test_generate_tool_requires_intact_starter_markers_without_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    app_path = project / "agents" / "registration.py"
    app_path.write_text(
        app_path.read_text(encoding="utf-8").replace(
            "    # <cayu:generated-starter-tools>\n    # </cayu:generated-starter-tools>\n",
            "",
        ),
        encoding="utf-8",
    )
    before = _files(project)
    monkeypatch.chdir(project)

    plan = plan_tool(tool_name="lookup", agent_name="project", effect="none")

    assert plan.status == "manual_action_required"
    assert "intact machine-owned starter markers" in plan.conflicts[0]["reason"]
    assert (
        main(
            [
                "generate",
                "tool",
                "lookup",
                "--agent",
                "project",
                "--effect",
                "none",
            ]
        )
        == 1
    )
    assert "manual_action_required" in capsys.readouterr().out
    assert _files(project) == before


def test_generate_slice_environment_option_selects_the_agent_default(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    monkeypatch.chdir(tmp_path / "project")

    def registration(**options: str) -> str:
        plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none", **options)
        assert plan.status == "ready"
        (edit,) = [item for item in plan.edits if item.path == "agents/registration.py"]
        return edit.content

    default = registration()
    assert "from cayu.environments import NO_ENVIRONMENT\n" in default
    assert "        environment_name=NO_ENVIRONMENT,\n" in default
    application = registration(environment="default")
    assert "NO_ENVIRONMENT" not in application
    assert "environment_name=" not in application
    named = registration(environment="filing")
    assert "NO_ENVIRONMENT" not in named
    assert '        environment_name="filing",\n' in named
    with pytest.raises(ValueError, match="registered environment name"):
        plan_slice(
            name="analyst",
            tool_name="analyze_document",
            effect="none",
            environment="bad name",
        )

    command = ["generate", "slice", "analyst", "--tool", "analyze_document", "--effect", "none"]
    assert main([*command, "--environment", "default", "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"


def test_generate_slice_dry_run_is_deterministic_and_write_free(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    before = _files(project)
    monkeypatch.chdir(project)

    command = [
        "generate",
        "slice",
        "analyst",
        "--tool",
        "analyze_document",
        "--effect",
        "none",
        "--dry-run",
        "--json",
    ]
    assert main(command) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(command) == 0
    second = json.loads(capsys.readouterr().out)

    assert first == second
    assert first["schema_version"] == APP_MANIFEST_SCHEMA_VERSION
    assert first["status"] == "ready"
    assert first["authoring_state"] == "unfinished_generated_tracer_bullet"
    assert [item["path"] for item in first["preconditions"]] == [
        "agents/agent.py",
        "tools/__init__.py",
    ]
    assert [edit["path"] for edit in first["edits"]] == [
        "agents/analyst.py",
        "agents/registration.py",
        "evals/analyst.py",
        "tests/test_analyst.py",
        "tools/analyze_document.py",
    ]
    assert first["verification_commands"] == [
        "uv run --no-sync cayu inspect --json",
        "uv run --no-sync cayu check --json",
        "uv run --no-sync pytest tests/test_analyst.py",
        "uv run --no-sync cayu eval run evals.analyst:build_eval",
    ]
    assert _files(project) == before


def test_generate_slice_json_selects_format_while_dry_run_controls_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)

    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
                "--json",
            ]
        )
        == 0
    )

    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    assert (project / "agents" / "analyst.py").is_file()
    assert (project / "tools" / "analyze_document.py").is_file()


def test_generated_external_starter_tool_pauses_for_approval(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    monkeypatch.chdir(tmp_path / "project")
    command = ["generate", "tool", "send_notice", "--agent", "project", "--effect", "external"]
    assert main([*command, "--json"]) == 0
    capsys.readouterr()
    _clear_generated_project_modules()

    assert main(["inspect", "--json"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    coverage = {
        tool["name"]: tool["policy_coverage"]
        for agent in manifest["agents"]
        for tool in agent["tools"]
    }
    assert coverage["send_notice"] == "approval_required"

    main(["check", "--json"])
    codes = [item["code"] for item in json.loads(capsys.readouterr().out)["diagnostics"]]
    assert "EXTERNAL_TOOL_UNGUARDED" not in codes


def test_generate_slice_applies_once_and_passes_public_verification(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path), "--provider", "anthropic"]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    command = [
        "generate",
        "slice",
        "analyst",
        "--tool",
        "analyze_document",
        "--effect",
        "external",
    ]

    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    after_apply = _files(project)
    app_source = after_apply["agents/registration.py"].decode()
    assert "AlwaysRequireApprovalToolPolicy" in app_source
    assert (
        "from tools.analyze_document import "
        "AnalyzeDocumentTool, ANALYZE_DOCUMENT_TOOL_NAME" in app_source
    )
    assert "tools=[ANALYZE_DOCUMENT_TOOL_NAME]" in app_source
    assert 'tools=["analyze_document"]' not in app_source
    assert b"Native model-callable capabilities" in after_apply["tools/__init__.py"]
    formatted = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", "--no-cache", "."],
        cwd=project,
        text=True,
        capture_output=True,
        check=False,
    )
    assert formatted.returncode == 0, formatted.stdout + formatted.stderr

    assert main([*command, "--json"]) == 0
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["status"] == "already_present"
    assert repeated["edits"] == []
    assert _files(project) == after_apply

    for module_name in (
        "app",
        "agents.analyst",
        "agents",
        "tools.analyze_document",
        "tools",
    ):
        sys.modules.pop(module_name, None)
    assert main(["inspect", "--json"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert [agent["name"] for agent in manifest["agents"]] == ["analyst", "project"]
    analyst = next(agent for agent in manifest["agents"] if agent["name"] == "analyst")
    assert analyst["workflow_tool_names"] == ["analyze_document"]
    assert analyst["authoring_state"] == "unfinished_generated_tracer_bullet"
    agent_source = after_apply["agents/analyst.py"].decode()
    tool_source = after_apply["tools/analyze_document.py"].decode()
    eval_source = after_apply["evals/analyst.py"].decode()
    assert "from tools.analyze_document import ANALYZE_DOCUMENT_TOOL_NAME" in agent_source
    assert "workflow_tool_names=(ANALYZE_DOCUMENT_TOOL_NAME,)" in agent_source
    assert 'ANALYZE_DOCUMENT_TOOL_NAME = "analyze_document"' in tool_source
    assert "name=ANALYZE_DOCUMENT_TOOL_NAME" in tool_source
    assert "name=ANALYZE_DOCUMENT_TOOL_NAME" in eval_source
    assert "SessionInterrupted()" in eval_source
    assert "EventOccurred(EventType.TOOL_CALL_APPROVAL_REQUESTED)" in eval_source
    assert main(["check", "--json"]) == 0
    diagnostics = json.loads(capsys.readouterr().out)["diagnostics"]
    # The project asks for whole-Agent editing, so the paused tool also needs a control.
    assert [item["code"] for item in diagnostics] == [
        "AGENT_GENERATED_TRACER_BULLET_UNFINISHED",
        "MANDATORY_CONTROL_UNDECLARED",
    ]
    assert diagnostics[0]["path"] == "agents.analyst.authoring_state"
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["diagnostics"] == diagnostics
    # Declaring the tool alone clears the warning and keeps the original editing scope.
    objectives = project / "cayu-objectives.toml"
    declared = objectives.read_text(encoding="utf-8")
    assert 'scope = "whole_agent"' in declared
    with objectives.open("a", encoding="utf-8") as stream:
        stream.write('\n[[mandatory_controls]]\ntool_name = "analyze_document"\n')
    assert main(["check", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["diagnostics"] == diagnostics[:1]
    objectives.write_text(declared, encoding="utf-8")
    eval_output = project / "analyst-eval.json"
    assert (
        main(
            [
                "eval",
                "run",
                "evals.analyst:build_eval",
                "--output",
                str(eval_output),
            ]
        )
        == 0
    )
    assert json.loads(eval_output.read_text(encoding="utf-8"))["status"] == "passed"

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_analyst.py", "-q"],
        cwd=project,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).parents[2] / "src"),
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_generate_slice_rejects_an_existing_logical_agent_without_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "reviewer", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "reviewer"
    before = _files(project)
    monkeypatch.chdir(project)

    plan = plan_slice(name="reviewer", tool_name="assess_submission", effect="none")

    assert plan.status == "conflict"
    assert plan.conflicts == (
        {
            "path": "agents/registration.py",
            "operation": "update_region",
            "reason": (
                "agent name 'reviewer' is already registered by agents.agent.AGENT; "
                "choose a different slice name or extend the existing agent explicitly"
            ),
        },
    )
    assert (
        main(
            [
                "generate",
                "slice",
                "reviewer",
                "--tool",
                "assess_submission",
                "--effect",
                "none",
            ]
        )
        == 1
    )
    assert "agent name 'reviewer' is already registered" in capsys.readouterr().out
    assert _files(project) == before
    assert main(["inspect", "--json"]) == 0
    assert [agent["name"] for agent in json.loads(capsys.readouterr().out)["agents"]] == [
        "reviewer"
    ]


def test_generate_slice_detects_keyword_registration_and_constant_agent_name(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "reviewer", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "reviewer"
    agent_path = project / "agents" / "agent.py"
    agent_source = agent_path.read_text(encoding="utf-8")
    agent_source = agent_source.replace(
        'AGENT = AgentSpec(\n    name="reviewer",',
        'AGENT_NAME = "reviewer"\n\n\nAGENT = AgentSpec(\n    name=AGENT_NAME,',
    )
    agent_path.write_text(agent_source, encoding="utf-8")
    app_path = project / "agents" / "registration.py"
    app_path.write_text(
        app_path.read_text(encoding="utf-8").replace(
            "        AGENT,\n",
            "        spec=AGENT,\n",
            1,
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(project)

    plan = plan_slice(name="reviewer", tool_name="assess_submission", effect="none")

    assert plan.status == "conflict"
    assert "agent name 'reviewer' is already registered" in plan.conflicts[0]["reason"]


def test_generate_slice_fails_closed_for_a_reassigned_agent_symbol(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "reviewer", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "reviewer"
    agent_path = project / "agents" / "agent.py"
    agent_path.write_text(
        agent_path.read_text(encoding="utf-8").replace(
            "AGENT = AgentSpec(\n",
            ('AGENT = AgentSpec(name="other", model="gpt-5.6-luna")\n\n\nAGENT = AgentSpec(\n'),
        ),
        encoding="utf-8",
    )
    before = _files(project)
    monkeypatch.chdir(project)

    plan = plan_slice(name="reviewer", tool_name="assess_submission", effect="none")

    assert plan.status == "manual_action_required"
    assert "cannot determine the registered specialist name" in plan.conflicts[0]["reason"]
    assert _files(project) == before


def test_generate_slice_does_not_exempt_a_customized_same_symbol_registration(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    command = [
        "generate",
        "slice",
        "analyst",
        "--tool",
        "analyze_document",
        "--effect",
        "none",
    ]
    assert main(command) == 0
    capsys.readouterr()
    app_path = project / "agents" / "registration.py"
    app_path.write_text(
        app_path.read_text(encoding="utf-8").replace(
            (
                "app.register_agent(\n"
                "        _agent_for_provider_override(ANALYST_AGENT, provider_override),\n"
                "        tools=[AnalyzeDocumentTool()],\n"
                "        environment_name=NO_ENVIRONMENT,\n"
                "    )"
            ),
            (
                "app.register_agent(\n"
                "        _agent_for_provider_override(ANALYST_AGENT, provider_override),\n"
                "        environment_name=NO_ENVIRONMENT,\n"
                "    )"
            ),
        ),
        encoding="utf-8",
    )
    before = _files(project)

    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")

    assert plan.status == "conflict"
    assert "agent name 'analyst' is already registered" in plan.conflicts[0]["reason"]
    assert main(command) == 1
    assert "extend the existing agent explicitly" in capsys.readouterr().out
    assert _files(project) == before


def test_generate_slice_detects_a_bound_registration_alias_without_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "reviewer", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "reviewer"
    app_path = project / "agents" / "registration.py"
    app_path.write_text(
        app_path.read_text(encoding="utf-8").replace(
            "    app.register_agent(\n",
            "    register_agent = app.register_agent\n    register_agent(\n",
            1,
        ),
        encoding="utf-8",
    )
    assert "    register_agent(\n" in app_path.read_text(encoding="utf-8")
    before = _files(project)
    monkeypatch.chdir(project)

    plan = plan_slice(name="reviewer", tool_name="assess_submission", effect="none")

    assert plan.status == "conflict"
    assert "agent name 'reviewer' is already registered" in plan.conflicts[0]["reason"]
    assert _files(project) == before


def test_generate_slice_fails_closed_for_a_function_local_agent_shadow(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "reviewer", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "reviewer"
    agent_path = project / "agents" / "agent.py"
    agent_path.write_text(
        agent_path.read_text(encoding="utf-8").replace(
            'name="reviewer"',
            'name="other"',
        ),
        encoding="utf-8",
    )
    app_path = project / "agents" / "registration.py"
    app_source = app_path.read_text(encoding="utf-8")
    app_path.write_text(
        app_source.replace(
            "    app.register_agent(\n",
            (
                '    AGENT = AgentSpec(name="reviewer", model="gpt-5.6-luna")\n'
                "    app.register_agent(\n"
            ),
            1,
        ),
        encoding="utf-8",
    )
    before = _files(project)
    monkeypatch.chdir(project)

    plan = plan_slice(name="reviewer", tool_name="assess_submission", effect="none")

    assert plan.status == "manual_action_required"
    assert "cannot determine the registered specialist name" in plan.conflicts[0]["reason"]
    assert _files(project) == before


def test_generate_slice_fails_closed_for_a_pattern_bound_agent_shadow(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "reviewer", "--dir", str(tmp_path), "--without", "knowledge,memory"]) == 0
    capsys.readouterr()
    project = tmp_path / "reviewer"
    agent_path = project / "agents" / "agent.py"
    agent_path.write_text(
        agent_path.read_text(encoding="utf-8").replace(
            'name="reviewer"',
            'name="other"',
        ),
        encoding="utf-8",
    )
    app_path = project / "agents" / "registration.py"
    app_source = app_path.read_text(encoding="utf-8")
    app_path.write_text(
        app_source.replace(
            "    app.register_agent(\n",
            (
                '    match AgentSpec(name="reviewer", model="gpt-5.6-luna"):\n'
                "        case AGENT:\n"
                "            app.register_agent(\n"
            ),
            1,
        ),
        encoding="utf-8",
    )
    before = _files(project)
    monkeypatch.chdir(project)

    plan = plan_slice(name="reviewer", tool_name="assess_submission", effect="none")

    assert plan.status == "manual_action_required"
    assert "cannot determine the registered specialist name" in plan.conflicts[0]["reason"]
    assert (
        main(
            [
                "generate",
                "slice",
                "reviewer",
                "--tool",
                "assess_submission",
                "--effect",
                "none",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["status"] == "manual_action_required"
    assert _files(project) == before
    assert main(["inspect", "--json"]) == 0
    assert [agent["name"] for agent in json.loads(capsys.readouterr().out)["agents"]] == [
        "reviewer"
    ]


def test_generate_slice_preserves_formatted_multiline_registrations(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    analyst_command = [
        "generate",
        "slice",
        "analyst",
        "--tool",
        "analyze_document",
        "--effect",
        "external",
    ]
    assert main(analyst_command) == 0
    capsys.readouterr()
    app_path = project / "agents" / "registration.py"
    assert (
        "    app.register_agent(\n"
        "        _agent_for_provider_override(ANALYST_AGENT, provider_override),"
        in app_path.read_text(encoding="utf-8")
    )
    formatted = app_path.read_bytes()

    repeated = plan_slice(name="analyst", tool_name="analyze_document", effect="external")

    assert repeated.status == "already_present"
    assert repeated.edits == ()
    assert app_path.read_bytes() == formatted
    assert (
        main(
            [
                "generate",
                "slice",
                "writer",
                "--tool",
                "write_report",
                "--effect",
                "none",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["inspect", "--json"]) == 0
    assert [agent["name"] for agent in json.loads(capsys.readouterr().out)["agents"]] == [
        "analyst",
        "project",
        "writer",
    ]
    linted = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--no-cache", "."],
        cwd=project,
        text=True,
        capture_output=True,
        check=False,
    )
    assert linted.returncode == 0, linted.stdout + linted.stderr


def test_generate_slice_fails_closed_for_a_dynamic_registered_agent_name(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    agent_path = project / "agents" / "agent.py"
    agent_source = agent_path.read_text(encoding="utf-8")
    agent_source = agent_source.replace(
        'AGENT = AgentSpec(\n    name="project",',
        (
            'def agent_name() -> str:\n    return "analyst"\n\n\n'
            "AGENT = AgentSpec(\n    name=agent_name(),"
        ),
    )
    agent_path.write_text(agent_source, encoding="utf-8")
    before = _files(project)
    monkeypatch.chdir(project)

    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")

    assert plan.status == "manual_action_required"
    assert "cannot determine the registered specialist name" in plan.conflicts[0]["reason"]
    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
            ]
        )
        == 1
    )
    assert "without executing project code" in capsys.readouterr().out
    assert _files(project) == before


def test_generated_tool_package_wins_over_an_unrelated_installed_tools_package(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
            ]
        )
        == 0
    )
    capsys.readouterr()

    unrelated = tmp_path / "unrelated"
    unrelated_tools = unrelated / "tools"
    unrelated_tools.mkdir(parents=True)
    (unrelated_tools / "__init__.py").write_text("SOURCE = 'unrelated'\n", encoding="utf-8")
    cayu_source = Path(__file__).parents[2] / "src"
    completed = subprocess.run(
        [sys.executable, "-m", "cayu", "inspect", "--json"],
        cwd=project,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(cayu_source), str(unrelated))),
        },
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert [agent["name"] for agent in json.loads(completed.stdout)["agents"]] == [
        "analyst",
        "project",
    ]


def test_generate_slice_completion_is_explicit_and_preserves_customized_files(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    command = [
        "generate",
        "slice",
        "analyst",
        "--tool",
        "analyze_document",
        "--effect",
        "none",
    ]

    assert main(command) == 0
    capsys.readouterr()
    agent_path = project / "agents" / "analyst.py"
    tool_path = project / "tools" / "analyze_document.py"
    test_path = project / "tests" / "test_analyst.py"
    eval_path = project / "evals" / "analyst.py"

    agent_source = agent_path.read_text(encoding="utf-8").replace(
        "Use {ANALYZE_DOCUMENT_TOOL_NAME} when it directly answers the user's request.",
        "Use {ANALYZE_DOCUMENT_TOOL_NAME} to assess the submitted proposal.",
    )
    agent_path.write_text(agent_source, encoding="utf-8")
    for module_name in ("app", "agents.analyst", "agents", "tools.analyze_document", "tools"):
        sys.modules.pop(module_name, None)

    # Domain-looking source remains unfinished while the explicit marker is present.
    assert main(["check", "--json"]) == 0
    marked = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in marked["diagnostics"]] == [
        "AGENT_GENERATED_TRACER_BULLET_UNFINISHED"
    ]

    agent_source = agent_path.read_text(encoding="utf-8")
    agent_source = agent_source.replace("AgentAuthoringState, ", "")
    agent_source = agent_source.replace(
        "    authoring_state=AgentAuthoringState.UNFINISHED_GENERATED_TRACER_BULLET,\n",
        "",
    )
    agent_source += "\n# Completed domain text may still mention sample, echo, or tracer bullet.\n"
    agent_path.write_text(agent_source, encoding="utf-8")

    tool_source = tool_path.read_text(encoding="utf-8")
    tool_source = tool_source.replace(
        "Process one explicit input for the analyst agent.",
        "Assess one proposal document for the analyst agent.",
    )
    tool_source = tool_source.replace('"input"', '"document"')
    tool_source = tool_source.replace("args['input']", "args['document']")
    tool_path.write_text(tool_source, encoding="utf-8")

    for path in (test_path, eval_path):
        source = path.read_text(encoding="utf-8")
        source = source.replace('"input": "sample"', '"document": "proposal"')
        source = source.replace("Process sample", "Review proposal")
        source = source.replace("Completed sample.", "Completed review.")
        source = source.replace('FinalOutputContains("sample")', 'FinalOutputContains("review")')
        path.write_text(source, encoding="utf-8")

    for module_name in ("app", "agents.analyst", "agents", "tools.analyze_document", "tools"):
        sys.modules.pop(module_name, None)

    assert main(["inspect", "--agent", "analyst", "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["agents"][0]["authoring_state"] is None
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["diagnostics"] == []

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_analyst.py", "-q"],
        cwd=project,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).parents[2] / "src"),
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    eval_output = project / "analyst-completed-eval.json"
    assert (
        main(
            [
                "eval",
                "run",
                "evals.analyst:build_eval",
                "--output",
                str(eval_output),
            ]
        )
        == 0
    )
    assert json.loads(eval_output.read_text(encoding="utf-8"))["status"] == "passed"

    completed_files = _stable_files(project)
    assert main([*command, "--json"]) == 1
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["status"] == "conflict"
    assert repeated["authoring_state"] == "unfinished_generated_tracer_bullet"
    assert _stable_files(project) == completed_files


def test_generate_slice_missing_registration_seam_requires_manual_action_without_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    app_path = project / "agents" / "registration.py"
    app_path.write_text(
        app_path.read_text(encoding="utf-8").replace(
            "    # <cayu:generated-registrations>\n    # </cayu:generated-registrations>\n",
            "",
        ),
        encoding="utf-8",
    )
    before = _files(project)
    monkeypatch.chdir(project)

    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
                "--json",
            ]
        )
        == 1
    )
    plan = json.loads(capsys.readouterr().out)

    assert plan["status"] == "manual_action_required"
    assert plan["conflicts"][0]["path"] == "agents/registration.py"
    assert _files(project) == before


def test_generate_slice_conflict_preserves_user_files_and_registration(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    user_file = project / "agents" / "analyst.py"
    user_file.write_text("# user-owned\n", encoding="utf-8")
    before = _files(project)
    monkeypatch.chdir(project)

    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
                "--json",
            ]
        )
        == 1
    )
    plan = json.loads(capsys.readouterr().out)

    assert plan["status"] == "conflict"
    assert plan["conflicts"] == [
        {
            "path": "agents/analyst.py",
            "operation": "create",
            "reason": "path exists with user-authored or different content",
        }
    ]
    assert _files(project) == before


def test_generate_slice_rejects_python_keywords_without_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    before = _files(project)
    monkeypatch.chdir(project)

    assert (
        main(
            [
                "generate",
                "slice",
                "class",
                "--tool",
                "await",
                "--effect",
                "none",
                "--json",
            ]
        )
        == 2
    )
    result = json.loads(capsys.readouterr().out)

    assert result["error"]["code"] == "GENERATOR_PLAN_FAILED"
    assert "Python keyword" in result["error"]["message"]
    assert _files(project) == before


def test_generate_slice_rejects_symlinked_generated_paths(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    outside.mkdir()
    agents = project / "agents"
    agents.rename(project / "real-agents")
    agents.symlink_to(outside, target_is_directory=True)
    before = _files(project)
    monkeypatch.chdir(project)

    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
                "--json",
            ]
        )
        == 2
    )
    result = json.loads(capsys.readouterr().out)

    assert result["error"]["code"] == "GENERATOR_PLAN_FAILED"
    assert result["error"]["message"] == "generated path contains a symbolic link: agents"
    assert not (outside / "analyst.py").exists()
    assert _files(project) == before


def test_apply_slice_plan_rejects_stale_preimages_without_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    app_path = project / "agents" / "registration.py"
    app_path.write_text(app_path.read_text(encoding="utf-8") + "\n# concurrent edit\n")
    before = _files(project)

    with pytest.raises(GeneratorApplyError, match="changed after the plan was created"):
        apply_slice_plan(plan)

    assert _files(project) == before


def test_apply_slice_plan_rejects_a_stale_registered_agent_source(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    agent_path = project / "agents" / "agent.py"
    agent_path.write_text(
        agent_path.read_text(encoding="utf-8").replace(
            'name="project"',
            'name="analyst"',
        ),
        encoding="utf-8",
    )
    before = _files(project)

    with pytest.raises(GeneratorApplyError, match="agents/agent.py changed"):
        apply_slice_plan(plan)

    assert _files(project) == before


def test_apply_slice_plan_rejects_a_removed_tools_package_initializer(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    tools = project / "tools"
    init_path = tools / "__init__.py"
    init_path.write_text("# user package\n", encoding="utf-8")
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    init_path.unlink()
    before = _files(project)

    with pytest.raises(GeneratorApplyError, match="tools/__init__.py changed"):
        apply_slice_plan(plan)

    assert _files(project) == before


def test_apply_slice_plan_rejects_a_stale_preserved_slice_file(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    command = [
        "generate",
        "slice",
        "analyst",
        "--tool",
        "analyze_document",
        "--effect",
        "none",
    ]
    assert main(command) == 0
    capsys.readouterr()
    (project / "evals" / "analyst.py").unlink()
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    assert plan.status == "ready"
    tool_path = project / "tools" / "analyze_document.py"
    tool_path.write_text(
        tool_path.read_text(encoding="utf-8") + "\n# concurrent edit\n",
        encoding="utf-8",
    )
    before = _files(project)

    with pytest.raises(GeneratorApplyError, match="tools/analyze_document.py changed"):
        apply_slice_plan(plan)

    assert _files(project) == before


def test_apply_slice_plan_rejects_a_symlink_introduced_after_planning(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    agents = project / "agents"
    agents.rename(project / "real-agents")
    agents.symlink_to(outside, target_is_directory=True)
    before = _files(project)

    with pytest.raises(GeneratorApplyError, match="symbolic link: agents"):
        apply_slice_plan(plan)

    assert not (outside / "analyst.py").exists()
    assert _files(project) == before


def test_apply_slice_plan_rolls_back_a_mid_commit_failure(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    before = _files(project)
    from cayu.cli import _generator_transaction

    real_rename = _generator_transaction._rename_no_replace
    commits = 0

    def fail_second_commit(
        source: Path,
        target: Path,
        *,
        expected,
        expected_source_parent,
        expected_destination_parent,
        label: str,
        unexpected_policy=_generator_transaction._UnexpectedRenamePolicy.RESTORE_SOURCE,
    ) -> None:
        nonlocal commits
        if label == "generator stage":
            commits += 1
            if commits == 2:
                raise OSError("simulated commit failure")
        real_rename(
            source,
            target,
            expected=expected,
            expected_source_parent=expected_source_parent,
            expected_destination_parent=expected_destination_parent,
            label=label,
            unexpected_policy=unexpected_policy,
        )

    monkeypatch.setattr(_generator_transaction, "_rename_no_replace", fail_second_commit)

    with pytest.raises(GeneratorApplyError, match="simulated commit failure"):
        apply_slice_plan(plan)

    assert _files(project) == before


def test_apply_slice_plan_restores_a_source_replaced_at_the_commit_boundary(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from cayu.cli import _generator_transaction

    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    updated = next(edit for edit in plan.edits if edit.operation == "update_region")
    target = project / updated.path
    replacement = target.with_name(f".{target.name}.editor-save")
    replacement.write_bytes(b"operator edit\n")
    real_rename = _generator_transaction._rename_names_no_replace
    swapped = False

    def swap_after_pin(**kwargs) -> None:
        nonlocal swapped
        if (
            Path(kwargs["source_parent_path"]) == target.parent
            and kwargs["source_name"] == target.name
            and not swapped
        ):
            swapped = True
            os.replace(replacement, target)
        real_rename(**kwargs)

    monkeypatch.setattr(_generator_transaction, "_rename_names_no_replace", swap_after_pin)
    with pytest.raises(GeneratorApplyError, match="namespace transition"):
        apply_slice_plan(plan)

    assert swapped
    assert target.read_bytes() == b"operator edit\n"
    with pytest.raises(GeneratorApplyError):
        apply_slice_plan(plan)
    assert target.read_bytes() == b"operator edit\n"


def test_apply_slice_plan_preserves_a_destination_replaced_after_publication(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from cayu.cli import _generator_transaction

    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    updated = next(edit for edit in plan.edits if edit.operation == "update_region")
    target = project / updated.path
    replacement = target.with_name(f".{target.name}.editor-save")
    replacement.write_bytes(b"operator edit\n")
    real_rename = _generator_transaction._rename_names_no_replace
    swapped = False

    def swap_public_destination_after_rename(**kwargs) -> None:
        nonlocal swapped
        real_rename(**kwargs)
        if (
            Path(kwargs["destination_parent_path"]) == target.parent
            and kwargs["destination_name"] == target.name
            and not swapped
        ):
            swapped = True
            os.replace(replacement, target)

    monkeypatch.setattr(
        _generator_transaction,
        "_rename_names_no_replace",
        swap_public_destination_after_rename,
    )
    with pytest.raises(GeneratorApplyError, match="namespace transition"):
        apply_slice_plan(plan)

    assert swapped
    assert target.read_bytes() == b"operator edit\n"
    with pytest.raises(GeneratorApplyError):
        apply_slice_plan(plan)
    assert target.read_bytes() == b"operator edit\n"


def test_apply_slice_plan_rejects_a_self_consistent_receipt_for_other_edits(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from cayu.cli import _generator_transaction, generate

    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    request = generate._transaction_request(plan)
    unrelated = project / "pyproject.toml"
    state = project / ".cayu" / "generator-transactions"
    state.mkdir(parents=True)
    receipt_payload: dict[str, object] = {
        "schema_version": _generator_transaction._SCHEMA_VERSION,
        "request_digest": request.digest,
        "root_identity": _generator_transaction._capture_directory_identity(
            project,
            label="project root",
        ).as_json(),
        "edits": [
            {
                "path": "pyproject.toml",
                "snapshot": _generator_transaction._snapshot_regular(
                    unrelated,
                    label="unrelated file",
                ).payload(),
                "parent_identity": _generator_transaction._capture_directory_identity(
                    project,
                    label="project root",
                ).as_json(),
            }
        ],
        "preconditions": [],
        "created_roots": [],
    }
    receipt_payload["receipt_sha256"] = _generator_transaction._sha256(
        _generator_transaction._canonical_json(receipt_payload)
    )
    (state / "receipt.json").write_bytes(
        _generator_transaction._canonical_json(receipt_payload) + b"\n"
    )
    before = _stable_files(project)

    with pytest.raises(
        GeneratorApplyError,
        match="receipt does not match the exact request",
    ):
        apply_slice_plan(plan)

    assert _stable_files(project) == before


def test_apply_slice_plan_rejects_edit_count_before_copying_content(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from cayu.cli import _generator_transaction, generate

    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    assert len(plan.edits) > 1
    monkeypatch.setattr(_generator_transaction, "_MAX_EDITS", len(plan.edits) - 1)

    def copied_too_early(*_args, **_kwargs):
        pytest.fail("oversized public plans must be rejected before content copying")

    monkeypatch.setattr(generate, "encode_generator_transaction_content", copied_too_early)

    with pytest.raises(GeneratorApplyError, match="between 1 and"):
        apply_slice_plan(plan)

    assert not (project / ".cayu" / "generator-transactions").exists()


def test_apply_slice_plan_accepts_exact_edit_count_before_dispatch(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from cayu.cli import _generator_transaction, generate

    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    monkeypatch.chdir(project)
    plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")
    monkeypatch.setattr(_generator_transaction, "_MAX_EDITS", len(plan.edits))
    observed = []

    def capture(_root: Path, request) -> None:
        observed.append(request)

    monkeypatch.setattr(generate, "apply_generator_transaction", capture)

    apply_slice_plan(plan)

    assert len(observed) == 1
    assert len(observed[0].edits) == len(plan.edits)


def test_generate_cli_recovers_a_crashed_transaction_before_replanning(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    script = """
import os
from cayu.cli import _generator_transaction
from cayu.cli.generate import apply_slice_plan, plan_slice

plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")

def crash(phase):
    if phase == "new_published:0":
        os._exit(73)

_generator_transaction._fault = crash
apply_slice_plan(plan)
"""
    crashed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project,
        check=False,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")},
        text=True,
    )
    assert crashed.returncode == 73, crashed.stderr
    monkeypatch.chdir(project)

    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
                "--json",
            ]
        )
        == 0
    )

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "already_present"
    assert (project / "agents" / "analyst.py").is_file()
    assert (project / "tools" / "analyze_document.py").is_file()
    assert not (project / ".cayu" / "generator-transactions" / "active").exists()
    assert not list(project.glob(".cayu-generate-*"))


def test_generate_cli_dry_run_reports_pending_recovery_without_writes(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    script = """
import os
from cayu.cli import _generator_transaction
from cayu.cli.generate import apply_slice_plan, plan_slice

plan = plan_slice(name="analyst", tool_name="analyze_document", effect="none")

def crash(phase):
    if phase == "phase:committing":
        os._exit(73)

_generator_transaction._fault = crash
apply_slice_plan(plan)
"""
    crashed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project,
        check=False,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")},
        text=True,
    )
    assert crashed.returncode == 73, crashed.stderr
    state = project / ".cayu" / "generator-transactions"
    before = {
        path.relative_to(state).as_posix(): path.read_bytes()
        for path in state.rglob("*")
        if path.is_file()
    }
    monkeypatch.chdir(project)

    assert (
        main(
            [
                "generate",
                "slice",
                "analyst",
                "--tool",
                "analyze_document",
                "--effect",
                "none",
                "--dry-run",
                "--json",
            ]
        )
        == 2
    )
    result = json.loads(capsys.readouterr().out)

    assert result["error"]["code"] == "GENERATOR_PLAN_FAILED"
    assert "rerun without --dry-run" in result["error"]["message"]
    assert before == {
        path.relative_to(state).as_posix(): path.read_bytes()
        for path in state.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("generator", ["slice", "first_tool"])
def test_generated_echo_tool_enforces_its_terminal_payload_bound(generator):
    import asyncio

    from jsonschema import Draft202012Validator

    from cayu.cli.generate import _first_tool_files, _slice_files
    from cayu.tools._terminal_bounds import tool_result_payload_bytes

    files = (
        _slice_files(name="demo", tool_name="echo", effect="none")
        if generator == "slice"
        else _first_tool_files(agent_name="demo", tool_name="echo", effect="none")
    )
    namespace = {"__name__": "generated_echo"}
    exec(files["tools/echo.py"], namespace)
    tool = namespace["EchoTool"]()
    validator = Draft202012Validator(tool.spec.input_schema)
    for text in ("x" * 8192, "\x01" * 8192, "🌍" * 8192):
        validator.validate({"input": text})
        result = asyncio.run(tool.run(None, {"input": text}))
        assert not result.is_error
        assert result.content == f"echo: {text}"
        assert tool_result_payload_bytes(result) <= tool.spec.max_terminal_payload_bytes
    oversized = "x" * 70000
    assert list(validator.iter_errors({"input": oversized}))
    result = asyncio.run(tool.run(None, {"input": oversized}))
    assert result.is_error
    assert tool_result_payload_bytes(result) <= tool.spec.max_terminal_payload_bytes
