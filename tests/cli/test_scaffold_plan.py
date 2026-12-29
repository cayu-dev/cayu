from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from cayu import CayuApp
from cayu.cli import main
from cayu.cli._constant_branches import has_constant_branches
from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.cli.scaffold_plan import (
    PRESETS,
    ScaffoldPlanError,
    declared_plan,
    normalize_application_plan,
)
from cayu.connections import LocalConnections


def _json_output(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    return json.loads(capsys.readouterr().out)


def test_dry_run_and_apply_use_the_same_normalized_plan(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = [
        "new",
        "observed",
        "--dir",
        str(tmp_path),
        "--with",
        "observability",
        "--dry-run",
        "--json",
    ]
    assert main(command) == 0
    dry_run = _json_output(capsys)
    assert dry_run["status"] == "planned"
    assert not (tmp_path / "observed").exists()

    command.remove("--dry-run")
    assert main(command) == 0
    applied = _json_output(capsys)
    assert applied["status"] == "created"
    assert applied["plan"] == dry_run["plan"]
    assert applied["agent_context"] == dry_run["agent_context"]
    assert applied["plan"]["capabilities"] == [
        "approvals",
        "artifacts",
        "evals",
        "human-input",
        "knowledge",
        "memory",
        "observability",
        "recovery",
        "tasks",
        "web-app",
    ]
    assert applied["plan"]["private_files"] == ["data/memory-evidence.key"]
    runtime = (tmp_path / "observed/configuration/runtime.py").read_text(encoding="utf-8")
    assert "enable_logging=True" in runtime
    instructions = (tmp_path / "observed/AGENTS.md").read_text(encoding="utf-8")
    expected_reference = (
        "uv run --no-sync cayu new observed_reference --preset agent "
        "--provider neutral --execution none --json "
        '--agent-name "observed" --dir "$reference_parent"'
    )
    assert f"{expected_reference} --dry-run" in instructions
    assert expected_reference in instructions
    assert "installed, exactly pinned Cayu version" in instructions
    assert "project-local uv cache" in instructions


def test_dry_run_rejects_the_same_nonempty_target_as_apply(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "occupied"
    target.mkdir()
    existing = target / "existing.txt"
    existing.write_text("user-owned\n", encoding="utf-8")

    assert (
        main(
            [
                "new",
                target.name,
                "--dir",
                str(tmp_path),
                "--dry-run",
                "--json",
            ]
        )
        == 1
    )

    payload = _json_output(capsys)
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "TARGET_NOT_EMPTY"
    assert existing.read_text(encoding="utf-8") == "user-owned\n"


def test_default_agent_plan_is_the_complete_safe_local_profile() -> None:
    plan = normalize_application_plan(name="standard", agent_name="standard")

    assert plan.capabilities == (
        "approvals",
        "artifacts",
        "evals",
        "human-input",
        "knowledge",
        "memory",
        "observability",
        "recovery",
        "tasks",
        "web-app",
    )
    files = project_files("standard", application_plan=plan)
    assert "AutomaticRecallContextPolicy" in files["memory/context.py"]
    assert "open_application_stores(" in files["configuration/storage.py"]
    assert "knowledge_scope=knowledge_scope if build_knowledge" in files["configuration/storage.py"]
    assert "LocalArtifactStore" in files["environments/local.py"]
    assert "StaticToolExposurePolicy" in files["policies/tools.py"]
    assert "tests/test_memory.py" in files


def test_without_memory_removes_its_files_and_composition_wiring() -> None:
    plan = normalize_application_plan(
        name="no-memory",
        agent_name="no-memory",
        without_capabilities=("memory",),
    )
    files = project_files("no-memory", application_plan=plan)

    assert "memory" not in plan.capabilities
    assert not [path for path in files if path.startswith("memory/")]
    assert "tests/test_memory.py" not in files
    assert "memory.context" not in files["app.py"]
    assert "memory.context" not in files["agents/registration.py"]
    # Compaction doesn't depend on memory either.
    assert "        context_policy=build_compaction_policy(\n" in files["agents/registration.py"]
    # Tool-result projection doesn't depend on memory.
    assert "build_tool_result_projection_policy()" in files["app.py"]
    assert '    "memory",\n' not in files["tests/test_architecture.py"]
    assert "`--without` turned off `memory`" in files["README.md"]
    # Knowledge stays, and so does its retrieval seam.
    assert "from knowledge.retrieval import build_knowledge_scope" in files["app.py"]
    assert "knowledge/retrieval.py" in files


def test_without_removes_only_files_no_selected_capability_still_owns() -> None:
    without_approvals = project_files("shared", without_capabilities=("approvals",))
    without_both = project_files("shared", without_capabilities=("approvals", "human-input"))

    assert "operations/APPROVALS.md" not in without_approvals
    assert "operations/approvals.py" in without_approvals
    assert "operations/approvals.py" not in without_both


def test_coding_without_knowledge_keeps_the_package_its_own_module_needs() -> None:
    files = project_files("coder", preset="coding", without_capabilities=("knowledge",))

    assert "knowledge/coding.py" in files
    assert "knowledge/__init__.py" in files
    assert "knowledge/retrieval.py" not in files
    assert "knowledge/CAPABILITY.md" not in files


def test_dry_run_groups_files_by_the_flag_that_removes_them(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "grouped", "--dir", str(tmp_path), "--dry-run", "--json"]) == 0
    groups = {
        (item["name"], tuple(item["capabilities"])): item
        for item in _json_output(capsys)["plan"]["file_groups"]
    }

    memory = groups[("memory", ("memory",))]
    assert memory["remove_with"] == "--without memory"
    assert "tests/test_memory.py" in memory["files"]
    assert memory["private_files"] == ["data/memory-evidence.key"]
    assert groups[("knowledge", ("knowledge",))]["remove_with"] == "--without knowledge,memory"
    together = groups[("together", ("human-input", "approvals"))]
    assert together["files"] == ["operations/approvals.py"]
    assert "app.py" in groups[("core", ())]["files"]
    # Every planned file lands in exactly one group, and every group is accurate.
    grouped = [path for item in groups.values() for path in item["files"]]
    assert len(grouped) == len(set(grouped))
    for (name, _), item in groups.items():
        if name in {"core", "any"} or item["required"]:
            continue
        excluded = item["remove_with"].removeprefix("--without ")
        reduced = project_files("grouped", without_capabilities=(excluded,))
        assert reduced.keys().isdisjoint(item["files"]), name

    assert main(["new", "grouped", "--dir", str(tmp_path), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "  capabilities: approvals, artifacts, evals, human-input, knowledge," in text
    assert "  memory (5 files and 1 private; remove with --without memory):\n" in text
    assert "    create private data/memory-evidence.key (content generated on apply)\n" in text


def test_standard_capability_acceptance_is_emitted_only_for_its_complete_profile() -> None:
    default_files = project_files("standard")
    without_memory = project_files("standard", without_capabilities=("memory",))
    without_observability = project_files(
        "standard",
        without_capabilities=("observability",),
    )

    assert "tests/test_standard_capabilities.py" in default_files
    assert "tests/test_standard_capabilities.py" not in without_memory
    assert "tests/test_standard_capabilities.py" not in without_observability


def test_joint_dependency_exclusions_are_order_independent() -> None:
    knowledge_first = normalize_application_plan(
        name="reduced",
        agent_name="reduced",
        without_capabilities=("knowledge", "memory"),
    )
    memory_first = normalize_application_plan(
        name="reduced",
        agent_name="reduced",
        without_capabilities=("memory", "knowledge"),
    )

    assert knowledge_first == memory_first
    assert "knowledge" not in knowledge_first.capabilities
    assert "memory" not in knowledge_first.capabilities


def test_recovery_opt_out_changes_the_generated_runtime_profile() -> None:
    selected = project_files("standard")
    excluded = project_files("standard", without_capabilities=("recovery",))
    changed = {
        path for path in set(selected) | set(excluded) if selected.get(path) != excluded.get(path)
    }

    assert {
        "policies/tools.py",
    } <= changed
    # Recovery changes policy pinning, not the tool or environment declared
    # behavior identities, which also support eval comparison without recovery.
    assert selected["tools/registration.py"] == excluded["tools/registration.py"]
    assert selected["environments/local.py"] == excluded["environments/local.py"]
    assert (
        "_REMEMBER_KNOWLEDGE_IDENTITY = ExecutionProfileBehaviorIdentity("
        in excluded["tools/registration.py"]
    )
    assert (
        "_LOCAL_ENVIRONMENT_IDENTITY = ExecutionProfileBehaviorIdentity("
        in excluded["environments/local.py"]
    )
    for path in (
        "environments/local.py",
        "policies/tools.py",
        "tools/registration.py",
    ):
        assert not has_constant_branches(selected[path])
        assert not has_constant_branches(excluded[path])


def test_user_names_cannot_collide_with_internal_capability_tokens() -> None:
    name = "project__TASKS_ENABLED__"
    files = project_files(name)

    assert f'name="{name}"' in files["agents/agent.py"]
    assert f'agent_name="{name}"' in files["tests/test_agent.py"]
    assert "projectTrue" not in "\n".join(files.values())


@pytest.mark.parametrize("execution", ("none", "docker"))
def test_coding_knowledge_opt_out_reaches_the_overlay(execution: str) -> None:
    files = project_files(
        "coder",
        preset="coding",
        execution=execution,
        without_capabilities=("knowledge",),
    )

    assert "_KNOWLEDGE_ENABLED = False" in files["operations/coding.py"]
    assert '"list_knowledge"' not in files["tools/coding.py"]
    assert "No knowledge store or knowledge tools are configured" in files["README.md"]


def test_without_flags_disable_each_safe_default_deterministically(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    excluded = (
        "approvals",
        "artifacts",
        "evals",
        "human-input",
        "memory",
        "observability",
        "recovery",
        "tasks",
        "web-app",
    )
    command = ["new", "reduced", "--dir", str(tmp_path), "--json"]
    for capability in excluded:
        command.extend(("--without", capability))

    assert main(command) == 0
    payload = _json_output(capsys)
    project = tmp_path / "reduced"
    assert payload["plan"]["capabilities"] == ["knowledge"]
    assert not (project / "data" / "memory-evidence.key").exists()
    assert not (project / "data" / "artifacts").exists()
    assert not (project / "tests" / "test_memory.py").exists()
    assert not (project / "evals" / "agent.py").exists()
    assert not (project / "web").exists()
    assert not (project / "integrations" / "http").exists()
    pyproject = (project / "pyproject.toml").read_text(encoding="utf-8")
    assert "eval_target" not in pyproject
    assert "enable_logging=False" in (project / "configuration" / "runtime.py").read_text(
        encoding="utf-8"
    )
    assert "build_tasks = False\n" in (project / "configuration" / "storage.py").read_text(
        encoding="utf-8"
    )
    for removed in (
        "memory",
        "evals",
        "observability",
        "operations/approvals.py",
        "operations/recovery.py",
        "operations/tasks.py",
        "operations/APPROVALS.md",
        "operations/HUMAN_INPUT.md",
        "operations/RECOVERY.md",
        "operations/TASKS.md",
        "environments/ARTIFACTS.md",
    ):
        assert not (project / removed).exists(), removed
    assert (project / "knowledge" / "CAPABILITY.md").is_file()
    # The reduced project still passes the source contract `cayu check` enforces.
    monkeypatch.chdir(project)
    assert main(["check", "--fail-on", "warning", "--json"]) == 0, capsys.readouterr().out


def test_excluding_a_required_default_fails_before_writes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "new",
                "broken-scope",
                "--without",
                "knowledge",
                "--dir",
                str(tmp_path),
                "--json",
            ]
        )
        == 1
    )
    payload = _json_output(capsys)
    assert payload["error"]["code"] == "CAPABILITY_DEPENDENCY_CONFLICT"
    assert "memory" in payload["error"]["message"]
    assert not (tmp_path / "broken-scope").exists()


def test_service_can_disable_selectable_observability_and_its_home() -> None:
    plan = normalize_application_plan(
        name="service",
        agent_name="service",
        preset="service",
        without_capabilities=("observability",),
    )
    files = project_files("service", application_plan=plan)

    assert "observability" not in plan.capabilities
    assert not [path for path in files if path.startswith("observability/")]
    assert "enable_logging=False" in files["configuration/runtime.py"]


def test_presets_keep_homes_of_capabilities_they_do_not_turn_on() -> None:
    # Memory isn't a coding default, so its home stays for later wiring.
    files = project_files("coder", preset="coding")

    assert "memory/context.py" in files
    assert "available but not configured" in files["memory/CAPABILITY.md"]


def test_legacy_coding_flags_normalize_to_the_canonical_plan(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    canonical = [
        "new",
        "coder",
        "--dir",
        str(tmp_path),
        "--preset",
        "coding",
        "--execution",
        "docker",
        "--dry-run",
        "--json",
    ]
    legacy = [
        "new",
        "coder",
        "--dir",
        str(tmp_path),
        "--preset",
        "coding",
        "--execution",
        "docker",
        "--dry-run",
        "--json",
    ]

    assert main(canonical) == 0
    canonical_payload = _json_output(capsys)
    assert main(legacy) == 0
    assert _json_output(capsys) == canonical_payload


@pytest.mark.parametrize("preset", ("agent", "service", "coding"))
def test_every_plan_selects_its_database_at_runtime(preset: str) -> None:
    plan = normalize_application_plan(name="app", agent_name="app", preset=preset)
    files = project_files("app", application_plan=plan)
    pyproject = tomllib.loads(files["pyproject.toml"])
    storage = files[
        "configuration/coding_storage.py" if preset == "coding" else "configuration/storage.py"
    ]
    local_database = ".cayu/runtime/cayu.db" if preset == "coding" else "data/cayu.db"

    assert pyproject["project"]["dependencies"][0].startswith("cayu[otel,postgres,server]==")
    assert "database" not in pyproject["tool"]["cayu"]["scaffold"]
    assert pyproject["tool"]["cayu"]["session_store"] == {
        "backend": "sqlite",
        "path": local_database,
    }
    assert "open_application_stores(" in storage
    assert "configured_database_url()" in storage
    for fixed in ("SQLiteSessionStore", "PostgresSessionStore", "cayu-unconfigured"):
        assert fixed not in storage
    assert "SCAFFOLDED_DATABASE" not in files["configuration/settings.py"]
    assert "cayu[otel,postgres,server]" in plan.as_dict()["dependencies"][0]
    assert "CAYU_DATABASE_URL" in plan.as_dict()["environment"]
    assert "database" not in plan.as_dict()["adapters"]
    for guidance in (files["README.md"], files["AGENTS.md"]):
        assert "## Durable data" in guidance
        assert "CAYU_DATABASE_URL" in guidance
        assert "CAYU_REQUIRE_POSTGRES=1" in guidance
        assert "CAYU_DATABASE_DIRECT_URL" in guidance
        assert "`cayu_` prefix" in guidance
        assert "Do not open SQLite files there for durable application state" in guidance
        assert f"`{local_database}`" in guidance
        assert "--database" not in guidance
    if "memory" in plan.capabilities:
        assert "Cayu Cloud sets it for each deployed Agent" in files["AGENTS.md"]


@pytest.mark.parametrize("database", ("sqlite", "postgres"))
@pytest.mark.parametrize("preset", ("agent", "service", "coding"))
def test_retired_database_flag_is_accepted_and_ignored(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    preset: str,
    database: str,
) -> None:
    command = ["new", "app", "--preset", preset, "--dir", str(tmp_path), "--dry-run", "--json"]

    assert main(command) == 0
    canonical = _json_output(capsys)
    assert main([*command, "--database", database]) == 0
    captured = capsys.readouterr()

    assert json.loads(captured.out) == canonical
    assert "--database is deprecated and ignored" in captured.err
    assert not (tmp_path / "app").exists()


def test_service_plan_declares_and_supplies_non_secret_auth_proof_environment() -> None:
    plan = normalize_application_plan(
        name="service",
        agent_name="service",
        preset="service",
    )

    payload = plan.as_dict()
    assert payload["environment"] == [
        "CAYU_DATABASE_URL",
        "CAYU_OPERATOR_BEARER_TOKEN",
        "PRODUCT_AUTH_TOKENS_JSON",
    ]
    # The documented check needs no environment; CI runs the deploy check
    # with throwaway values.
    assert "uv run --no-sync cayu check --fail-on warning --json" in plan.verification_commands()
    assert not any("--deploy" in command for command in plan.verification_commands())
    assert not any(
        "PRODUCT_AUTH_TOKENS_JSON" in command for command in plan.verification_commands()
    )
    assert plan.ci_check_command() == "uv run --no-sync cayu check --deploy --fail-on warning"
    assert dict(plan.ci_check_environment())["CAYU_OPERATOR_BEARER_TOKEN"] == (
        "local-operator-token"
    )
    assert "PRODUCT_AUTH_TOKENS_JSON" in dict(plan.ci_check_environment())


@pytest.mark.parametrize("preset", [spec.name for spec in PRESETS])
def test_every_preset_documents_the_same_check_without_environment(preset: str) -> None:
    plan = normalize_application_plan(name="app", agent_name="app", preset=preset)

    assert plan.check_command() == "uv run --no-sync cayu check --fail-on warning"
    assert plan.check_command() + " --json" in plan.verification_commands()
    if preset == "service":
        assert plan.ci_check_command() == "uv run --no-sync cayu check --deploy --fail-on warning"
    else:
        assert plan.ci_check_command() == plan.check_command()
        assert plan.ci_check_environment() == ()


@pytest.mark.parametrize("preset", ("agent", "coding"))
def test_served_plans_protect_cayu_serve_with_environment_operator_auth(preset: str) -> None:
    plan = normalize_application_plan(name="app", agent_name="app", preset=preset)
    pyproject = tomllib.loads(project_files("app", application_plan=plan)["pyproject.toml"])

    assert pyproject["tool"]["cayu"]["serve"] == {
        "auth": "cayu.server.environment_auth:OPERATOR_BASIC_AUTH",
        # The web app and its routes, served by `cayu serve` at / and under /app.
        "routers": ["integrations.http:build_router"],
        "ui": "web/static",
    }
    assert pyproject["dependency-groups"]["dev"][0] == "pytest"
    assert pyproject["project"]["optional-dependencies"]["dev"] == []
    payload = plan.as_dict()
    assert {"CAYU_OPERATOR_USERNAME", "CAYU_OPERATOR_PASSWORD"} <= set(payload["environment"])
    assert payload["dependencies"][0] == "cayu[otel,postgres,server]"


def test_service_plan_keeps_its_own_access_policies_instead_of_serve_auth() -> None:
    plan = normalize_application_plan(name="service", agent_name="service", preset="service")
    pyproject = tomllib.loads(project_files("service", application_plan=plan)["pyproject.toml"])

    assert "serve" not in pyproject["tool"]["cayu"]
    assert pyproject["tool"]["cayu"]["service_factory"] == "service:build_service"


def test_docker_plan_puts_image_construction_before_runtime_verification() -> None:
    plan = normalize_application_plan(
        name="coder",
        agent_name="coder",
        preset="coding",
        execution="docker",
    )

    commands = plan.verification_commands()
    assert commands[:3] == (
        "uv lock",
        "uv sync",
        "uv run --no-sync python build_coding_image.py",
    )
    assert commands.index("uv run --no-sync python build_coding_image.py") < commands.index(
        "uv run --no-sync cayu inspect --json"
    )


def test_agent_docker_plan_pins_the_sandbox_image_before_verification() -> None:
    plan = normalize_application_plan(
        name="auditor",
        agent_name="auditor",
        preset="agent",
        execution="docker",
    )

    commands = plan.verification_commands()
    assert commands[:2] == (
        "uv sync",
        "uv run --no-sync python sandbox_image.py --resolve",
    )
    assert plan.coding_toolchain is None
    assert plan.coding_command_authority is None


def test_docker_coding_plan_records_explicit_toolchain_and_command_authority() -> None:
    plan = normalize_application_plan(
        name="coder",
        agent_name="coder",
        preset="coding",
        execution="docker",
        coding_toolchain="python",
        coding_command_authority="structured",
    )

    assert plan.as_dict()["coding"] == {
        "toolchain": "python",
        "command_authority": "structured",
    }
    files = project_files("coder", application_plan=plan)
    instructions = files["AGENTS.md"]
    assert "--coding-toolchain python" in instructions
    assert "--coding-command-authority structured" in instructions


def test_remote_git_delivery_is_an_explicit_docker_coding_capability() -> None:
    plan = normalize_application_plan(
        name="coder",
        agent_name="coder",
        preset="coding",
        execution="docker",
        with_capabilities=("remote-git-delivery",),
    )
    files = project_files("coder", application_plan=plan)

    assert "remote-git-delivery" in plan.capabilities
    assert "integrations/remote_git.py" in files
    assert "REMOTE_GIT_DELIVERY_ENABLED = True" in files["integrations/remote_git.py"]
    assert "--with remote-git-delivery" in files["README.md"]


def test_github_delivery_implies_remote_git_and_emits_both_host_boundaries() -> None:
    plan = normalize_application_plan(
        name="coder",
        agent_name="coder",
        preset="coding",
        execution="docker",
        with_capabilities=("github-delivery",),
    )
    files = project_files("coder", application_plan=plan)

    assert {"github-delivery", "remote-git-delivery"} <= set(plan.capabilities)
    assert "GITHUB_DELIVERY_ENABLED = True" in files["integrations/github.py"]
    assert "REMOTE_GIT_DELIVERY_ENABLED = True" in files["integrations/remote_git.py"]
    assert "--with github-delivery" in files["README.md"]
    assert "github_pull_request_delivery_request" in files["README.md"]
    assert "GitHub delivery invariants" in files["AGENTS.md"]
    assert "generic GitHub API seam" in files["AGENTS.md"]
    # Both deliveries call GitHub through one declared slot, with no token of their own.
    assert "        declare_github_slot(app)\n" in files["app.py"]
    assert "        declare_github_slot(composition.app)\n" in files["app.py"]
    assert "RemoteGitSlotCredentials(" in files["integrations/github.py"]
    assert "GitHubSlotCredentials(" in files["integrations/github.py"]
    assert "SecretRef" not in files["integrations/github.py"]
    assert "github_push_credentials()" in files["README.md"]


def test_generated_github_credentials_call_the_configured_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = project_files(
        "coder", preset="coding", execution="docker", with_capabilities=("github-delivery",)
    )
    generated: dict[str, Any] = {"__name__": "integrations.github"}
    exec(files["integrations/github.py"], generated)
    asked = []

    def connections(**settings: Any) -> LocalConnections:
        asked.append(settings["api_url"])
        return LocalConnections({})

    generated["connections_from_environment"] = connections
    generated["github_push_credentials"](api_base_url="https://github.example/api/v3")
    generated["github_push_credentials"]()
    assert asked == ["https://github.example/api/v3", "https://api.github.com"]


def test_only_github_delivery_declares_the_github_slot() -> None:
    plan = normalize_application_plan(
        name="coder",
        agent_name="coder",
        preset="coding",
        execution="docker",
        with_capabilities=("remote-git-delivery",),
    )
    files = project_files("coder", application_plan=plan)

    assert "github" not in files["app.py"]
    assert "RemoteGitSlotCredentials" not in files["integrations/remote_git.py"]


def test_unconfigured_extension_only_capability_fails_before_target_creation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "new",
                "invalid",
                "--with",
                "mcp",
                "--dir",
                str(tmp_path),
                "--json",
            ]
        )
        == 1
    )
    payload = _json_output(capsys)
    assert payload["error"]["code"] == "CAPABILITY_NOT_SELECTABLE"
    assert not (tmp_path / "invalid").exists()


def test_discovery_reports_truthful_capability_status_and_complete_metadata(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "--list-capabilities", "--json"]) == 0
    payload = _json_output(capsys)
    by_name = {item["name"]: item for item in payload["capabilities"]}

    assert by_name["observability"]["status"] == "selectable"
    assert by_name["memory"]["status"] == "preset-owned"
    assert by_name["memory"]["requires"] == ["knowledge"]
    for field in (
        "files",
        "dependencies",
        "environment",
        "requires",
        "conflicts",
        "supported_presets",
        "supported_executions",
        "verification",
    ):
        assert field in by_name["observability"]


def test_discovery_offers_no_generation_time_database_choice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "--list-presets", "--json"]) == 0
    payload = _json_output(capsys)

    assert all("supported_databases" not in item for item in payload["presets"])
    assert main(["new", "--list-capabilities", "--json"]) == 0
    capabilities = _json_output(capsys)["capabilities"]
    assert all("supported_databases" not in item for item in capabilities)


def test_importing_every_default_project_module_is_inert(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "inert", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "inert"
    modules = []
    for path in sorted(project.rglob("*.py")):
        relative = path.relative_to(project)
        if relative.parts[0] == "tests" or relative.name == "__init__.py":
            continue
        modules.append(".".join(relative.with_suffix("").parts))

    with project_context(project):
        for name in modules:
            module = importlib.import_module(name)
            assert not any(isinstance(value, CayuApp) for value in vars(module).values())

    for name in modules:
        sys.modules.pop(name, None)


def test_non_coding_publication_failure_leaves_no_new_target(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold

    def fail_publish(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("forced publication failure")

    monkeypatch.setattr(scaffold, "publish_guarded_tree", fail_publish)
    assert main(["new", "atomic", "--dir", str(tmp_path), "--json"]) == 1
    assert _json_output(capsys)["error"]["code"] == "SCAFFOLD_PUBLICATION_FAILED"
    assert not (tmp_path / "atomic").exists()


def test_non_coding_publication_preserves_bounded_recovery_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold
    from cayu.cli._guarded_tree_publication import GuardedTreePublicationError

    cleanup_failure = OSError("retained cleanup owner")
    publication_failure = GuardedTreePublicationError(
        "publication_conflict",
        "publication ownership changed",
        paths=(".cayu-tree-stage-owned",),
    )
    publication_failure.add_note("guarded publication remains recoverable by exact retry")

    def fail_publish(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise publication_failure from cleanup_failure

    monkeypatch.setattr(scaffold, "publish_guarded_tree", fail_publish)
    assert main(["new", "diagnostic", "--dir", str(tmp_path), "--json"]) == 1

    payload = _json_output(capsys)
    message = payload["error"]["message"]
    assert payload["error"]["code"] == "SCAFFOLD_PUBLICATION_FAILED"
    assert "affected paths: '.cayu-tree-stage-owned'" in message
    assert "guarded publication remains recoverable by exact retry" in message
    assert not (tmp_path / "diagnostic").exists()


def test_scaffold_publication_translation_retains_ordered_failure_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold
    from cayu.cli._guarded_tree_publication import GuardedTreePublicationError

    cleanup_failure = OSError("retained cleanup owner")
    publication_failure = GuardedTreePublicationError(
        "publication_conflict",
        "publication ownership changed",
        paths=(".cayu-tree-stage-owned",),
    )
    publication_failure.add_note("guarded publication remains recoverable by exact retry")

    def fail_publish(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise publication_failure from cleanup_failure

    monkeypatch.setattr(scaffold, "publish_guarded_tree", fail_publish)
    plan = normalize_application_plan(name="diagnostic", agent_name="diagnostic")

    with pytest.raises(scaffold._ScaffoldCommandError) as raised:
        scaffold._publish_new_project(
            target=tmp_path / "diagnostic",
            files={"app.py": "# generated\n"},
            plan=plan,
        )

    assert raised.value.__cause__ is publication_failure
    assert publication_failure.__cause__ is cleanup_failure
    assert raised.value.__notes__ == publication_failure.__notes__
    assert "affected paths: '.cayu-tree-stage-owned'" in str(raised.value)


@pytest.mark.parametrize(
    "destination_state",
    ("unchanged", "modified", "empty", "absent", "recreated_empty"),
)
def test_non_coding_scaffold_retry_authenticates_published_destination(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    destination_state: str,
) -> None:
    command = ["new", "retryable", "--dir", str(tmp_path), "--json"]
    target = tmp_path / "retryable"

    assert main(command) == 0
    _json_output(capsys)
    original_private_key = (target / "data" / "memory-evidence.key").read_bytes()

    if destination_state == "modified":
        (target / "operator-owned.txt").write_text("keep\n", encoding="utf-8")
    elif destination_state == "empty":
        for child in target.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    elif destination_state in {"absent", "recreated_empty"}:
        shutil.rmtree(target)
        if destination_state == "recreated_empty":
            target.mkdir()

    result = main(command)
    payload = _json_output(capsys)

    if destination_state == "modified":
        assert result == 1
        assert payload["error"]["code"] == "TARGET_NOT_EMPTY"
        assert (target / "operator-owned.txt").read_text(encoding="utf-8") == "keep\n"
        return

    assert result == 0
    assert payload["status"] == "created"
    assert (target / "app.py").is_file()
    if destination_state == "unchanged":
        assert (target / "data" / "memory-evidence.key").read_bytes() == original_private_key


def test_coding_preflight_failure_retains_recoverable_settlement_diagnostic(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import _guarded_tree_publication as publication
    from cayu.cli import scaffold

    git = shutil.which("git")
    assert git is not None
    monkeypatch.setattr(
        scaffold.LocalWorkspace,
        "require_path_operations_supported",
        staticmethod(lambda: None),
    )
    preflight_calls = 0

    def fail_once_preflight(*, parent: Path) -> tuple[str, str]:
        nonlocal preflight_calls
        del parent
        preflight_calls += 1
        if preflight_calls == 1:
            raise scaffold._ScaffoldCommandError("dependency probe failed")
        return git, "test-owned-rg"

    monkeypatch.setattr(scaffold, "_preflight_coding_commands", fail_once_preflight)
    original_rollback = publication._rollback_before_publication
    rollback_calls = 0

    def fail_once_rollback(journal: Any, *, parent: Any) -> str:
        nonlocal rollback_calls
        rollback_calls += 1
        if rollback_calls == 1:
            raise OSError("retained cleanup owner")
        return original_rollback(journal, parent=parent)

    monkeypatch.setattr(publication, "_rollback_before_publication", fail_once_rollback)
    command = [
        "new",
        "recoverable-coder",
        "--preset",
        "coding",
        "--dir",
        str(tmp_path),
        "--json",
    ]

    assert main(command) == 1
    failure = _json_output(capsys)
    assert failure["error"]["code"] == "CODING_PREFLIGHT_FAILED"
    assert "dependency probe failed" in failure["error"]["message"]
    assert "guarded publication remains recoverable" in failure["error"]["message"]
    target = tmp_path / "recoverable-coder"
    assert not target.exists()
    assert list(tmp_path.glob(".cayu-tree-publication-*.jsonl"))

    assert main(command) == 0
    _json_output(capsys)
    assert (target / "app.py").is_file()
    assert not [
        path
        for path in tmp_path.glob(".cayu-tree-publication-*.jsonl")
        if not path.name.endswith("-receipt.jsonl")
    ]


@pytest.mark.parametrize("crash_phase", ("original_backed_up", "tree_renamed"))
def test_non_coding_scaffold_recovers_publication_after_process_death(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    crash_phase: str,
) -> None:
    project = tmp_path / "recoverable"
    if crash_phase == "original_backed_up":
        project.mkdir()
    repository_root = Path(__file__).resolve().parents[2]
    script = f"""
import os
from cayu.cli import main
from cayu.cli import _guarded_tree_publication as publication

def fault(phase):
    if phase == {crash_phase!r}:
        os._exit(83)

publication._publication_fault = fault
main(["new", "recoverable", "--dir", {str(tmp_path)!r}])
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository_root,
        env={**os.environ, "PYTHONPATH": str(repository_root / "src")},
        check=False,
    )
    assert completed.returncode == 83
    private_key = (
        (project / "data" / "memory-evidence.key").read_bytes()
        if crash_phase == "tree_renamed"
        else None
    )

    assert main(["new", "recoverable", "--dir", str(tmp_path), "--json"]) == 0

    assert _json_output(capsys)["status"] == "created"
    recovered_private_key = (project / "data" / "memory-evidence.key").read_bytes()
    if private_key is not None:
        assert recovered_private_key == private_key
    assert not list(tmp_path.glob(".cayu-tree-stage-*"))
    assert not list(tmp_path.glob(".cayu-tree-backup-*"))
    active_journals = [
        path
        for path in tmp_path.glob(".cayu-tree-publication-*.jsonl")
        if not path.name.endswith("-receipt.jsonl")
    ]
    assert active_journals == []


def test_non_coding_scaffold_settles_different_active_request_before_publication(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "recoverable"
    project.mkdir()
    repository_root = Path(__file__).resolve().parents[2]
    script = f"""
import os
from cayu.cli import main
from cayu.cli import _guarded_tree_publication as publication

def fault(phase):
    if phase == "original_backed_up":
        os._exit(84)

publication._publication_fault = fault
main(["new", "recoverable", "--dir", {str(tmp_path)!r}])
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository_root,
        env={**os.environ, "PYTHONPATH": str(repository_root / "src")},
        check=False,
    )
    assert completed.returncode == 84
    assert list(tmp_path.glob(".cayu-tree-publication-*.jsonl"))

    assert main(["new", "recoverable", "--dir", str(tmp_path), "--json"]) == 0

    assert _json_output(capsys)["status"] == "created"
    assert (project / "data" / "memory-evidence.key").is_file()
    assert not [
        path
        for path in tmp_path.glob(".cayu-tree-publication-*.jsonl")
        if not path.name.endswith("-receipt.jsonl")
    ]


def _coding_record(**fields: object) -> dict[str, object]:
    """A `[tool.cayu.scaffold]` record of a coding project on Docker, with *fields* set."""

    plan = normalize_application_plan(
        name="project", agent_name="project", preset="coding", execution="docker"
    )
    record: dict[str, object] = {
        "preset": "coding",
        "provider": "neutral",
        "execution": "docker",
        "capabilities": list(plan.capabilities),
    }
    return {**record, **fields}


@pytest.mark.parametrize(
    "options", ({}, {"coding_toolchain": "python", "coding_command_authority": "structured"})
)
def test_a_coding_record_reads_with_its_recorded_or_default_coding_options(
    options: dict[str, object],
) -> None:
    plan = declared_plan(_coding_record(**options), name="project", agent_name="project")

    assert (plan.coding_toolchain, plan.coding_command_authority) == ("python", "structured")


@pytest.mark.parametrize(
    ("options", "reason"),
    (
        ({"coding_toolchain": "rust"}, "unknown_coding_toolchain"),
        ({"coding_command_authority": "shell"}, "unknown_coding_command_authority"),
        ({"coding_toolchain": 7}, "invalid_coding_toolchain"),
        ({"coding_command_authority": ["structured"]}, "invalid_coding_command_authority"),
    ),
)
def test_recorded_coding_options_are_validated_not_ignored(
    options: dict[str, object], reason: str
) -> None:
    with pytest.raises(ScaffoldPlanError) as raised:
        declared_plan(_coding_record(**options), name="project", agent_name="project")

    assert raised.value.code == reason


@pytest.mark.parametrize(
    ("preset", "execution"), (("coding", "none"), ("agent", "docker"), ("agent", "none"))
)
def test_coding_options_left_on_a_project_off_coding_or_docker_are_ignored(
    preset: str, execution: str
) -> None:
    # A project moved off the coding preset or Docker by hand may keep them.
    capabilities = normalize_application_plan(
        name="project", agent_name="project", preset=preset, execution=execution
    ).capabilities
    record = {
        "preset": preset,
        "provider": "neutral",
        "execution": execution,
        "capabilities": list(capabilities),
        "coding_toolchain": "rust",
        "coding_command_authority": 7,
    }

    plan = declared_plan(record, name="project", agent_name="project")

    assert (plan.coding_toolchain, plan.coding_command_authority) == (None, None)
